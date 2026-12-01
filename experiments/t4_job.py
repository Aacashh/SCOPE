"""Execute or verify one source-locked T4 campaign job."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from types import SimpleNamespace

from run_pair import DEBT, ENDPOINTS, OURS, read_json, simulator_flags, write_json
from t4_bundle import DEFAULT_REPO, HERE, manifest_bytes, source_paths


BALANCED = {
    OURS, DEBT, "fd_native.scope_fd", "fd_native.scope_fd_no_server",
    "fd_native.scope_fd_no_diversity",
}
METHODS = BALANCED | {
    "fd_native.unionfl_fd", "fd_native.divfl_fd", "fd_native.subtrunc_fd",
    "heuristic.random", "system_aware.oort",
}
VARIANTS = {"default", "server_only", "recipient_only", "zero_radio_penalty"}
EVAL_EVERY = 12
TIMINGS = ("selection_time", "round_time", "t_clients_phase", "t_server_phase",
           "t_eval_phase", "t_other_phase")
HISTORIES = ("selected", "responded", "delivered")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_job(path, number):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    matches = [row for index, row in enumerate(rows, 1) if int(row.get("job", index)) == number]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for job {number} in {path}")
    row = matches[0]
    job = {
        "job": number, "block": row.get("block", "mechanism"),
        "dataset": row["dataset"], "seed": int(row["seed"]), "method": row["method"],
        "rounds": int(row["rounds"]), "bs_antennas": int(row["bs_antennas"]),
        "total_clients": int(row.get("total_clients", 30)),
        "clients_per_round": int(row["clients_per_round"]),
        "evaluation": row.get("evaluation", "official-test"),
        "variant": row.get("planned_variant", "default"),
    }
    if (job["dataset"] not in {"Fashion-MNIST", "CIFAR-100"} or job["method"] not in METHODS
            or job["evaluation"] not in {"train-validation", "official-test"}
            or job["variant"] not in VARIANTS
            or (job["variant"] != "default" and job["method"] != OURS)
            or job["rounds"] < 1
            or not 1 <= job["clients_per_round"] <= min(job["total_clients"], job["bs_antennas"])):
        raise ValueError(f"Invalid campaign job settings: {job}")
    return job


def job_flags(job, device):
    phase = "confirmation" if job["evaluation"] == "official-test" else "development"
    flags = simulator_flags(SimpleNamespace(**job, phase=phase, device=device))
    overrides = {
        "--total-clients": job["total_clients"], "--clients-per-round": job["clients_per_round"],
        "--n-bs-antennas": job["bs_antennas"], "--eval-every": EVAL_EVERY,
    }
    for option, value in overrides.items():
        flags[flags.index(option) + 1] = str(value)
    return [
        *flags, "--fd-eval-cycle-boundaries", "--scope-gain-variant", job["variant"],
        "--profile", "--method", job["method"], "--name", f"t4_{job['method'].split('.')[-1]}",
    ]


def source_digest(repo):
    paths = source_paths(repo)
    source = {name: path.read_bytes() for name, path in paths.items()}
    canonical = manifest_bytes(source)
    locked = repo / "source_manifest.json"
    if HERE == repo and not locked.is_file():
        raise ValueError(f"Bundle is missing its source lock: {locked}")
    if locked.exists():
        shipped = locked.read_bytes()
        if shipped != canonical or any(
            (repo / name).read_bytes() != data for name, data in source.items()
        ):
            raise ValueError(f"Source does not match the bundled manifest: {locked}")
    return hashlib.sha256(canonical).hexdigest()


def validate_result(result, job, device):
    if (result["method"] != job["method"] or result["paradigm"] != "fd"
            or result["stopped_early"] is not False or str(result["device"]).split(":")[0] != device):
        raise ValueError("Result method, paradigm, device, or completion status differs from protocol")
    count, streams, rounds = (job[key] for key in ("total_clients", "clients_per_round", "rounds"))
    official_test = job["evaluation"] == "official-test"
    expected = {
        "dataset": job["dataset"], "seed": job["seed"], "rounds": rounds,
        "device": device, "total_clients": count, "clients_per_round": streams,
        "n_bs_antennas": job["bs_antennas"], "n_device_antennas": 1,
        "fd_eval_test": official_test, "fd_eval_cycle_boundaries": True,
        "scope_gain_variant": job["variant"], "eval_every": EVAL_EVERY, "eval_subsample": 0,
        "public_dataset": "train-heldout", "public_dataset_size": 512, "fd_validation_size": 2000,
        "partition": "dirichlet", "dirichlet_alpha": 0.5, "channel_noise": True,
        "spatial_zf": True, "ul_snr_db": -8, "dl_snr_db": -20, "quantization_bits": 8,
        "model_heterogeneous": True, "model_pool": "FD-CNN1,FD-CNN2,FD-CNN3",
        "parallel_clients": 1, "dropout_prob": 0, "staleness_window": 0,
        "model": "FD-CNN1", "batch_size": 64, "local_epochs": 1, "dynamic_steps": False,
        "fd_optimizer": "adam", "lr": 0.001, "distillation_lr": 0.001,
        "distillation_epochs": 2, "distillation_batch_size": 128, "temperature": 1,
        "num_workers": 0, "performance_mode": False,
    }
    for key, value in expected.items():
        if result["config"][key] != value:
            raise ValueError(f"Unexpected configuration value for {key}")
    split = result["split_manifest"]
    for name in ("public_sha256", "private_sha256", "validation_sha256",
                 "partition_sha256", "initial_models_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", split[name]):
            raise ValueError(f"Missing or invalid pairing digest: {name}")
    if (split["evaluation_split"], split["public_size"], split["validation_size"],
            split["evaluation_size"]) != (
            job["evaluation"], 512, 2000, 10000 if official_test else 2000):
        raise ValueError("Unexpected public, validation, or evaluation split")

    initial, *rows = result["metrics"]
    if (initial["round"] != -1 or initial["num_clients_evaluated"] != count
            or not 0 <= initial["avg_per_client_accuracy"] <= 1):
        raise ValueError("Invalid initialization evaluation")
    if [row["round"] for row in rows] != list(range(rounds)):
        raise ValueError("Missing or duplicated round records")
    history = result["history"]
    if any(len(history[name]) != rounds for name in HISTORIES):
        raise ValueError("Missing cohort history")

    visits = [0] * count
    for index, row in enumerate(rows):
        cohorts = [history[name][index] for name in HISTORIES]
        for cohort in cohorts:
            if (len(cohort) != streams or len(set(cohort)) != streams
                    or any(type(client) is not int or not 0 <= client < count for client in cohort)):
                raise ValueError(f"Invalid cohort at round {index + 1}")
        cohort = set(cohorts[0])
        if any(set(ids) != cohort for ids in cohorts[1:]) or any(
            row["num_" + name] != streams for name in HISTORIES
        ):
            raise ValueError(f"Inconsistent full-cohort delivery at round {index + 1}")
        completed = index + 1
        evaluated = completed in (1, rounds) or completed % EVAL_EVERY == 0
        if row["evaluated_this_round"] is not evaluated:
            raise ValueError(f"Invalid evaluation cadence at completed round {completed}")
        if evaluated and (row["num_clients_evaluated"] != count or
                          any(not 0 <= row[key] <= 1 for key in ENDPOINTS)):
            raise ValueError(f"Incomplete or invalid evaluation at completed round {completed}")
        for client in cohort:
            visits[client] += 1
        total_visits = streams * completed
        ordered = sorted(visits)
        gini = sum((2 * i + 1 - count) * v for i, v in enumerate(ordered)) / (count * total_visits)
        if not math.isclose(row["participation_gini"], gini, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Gini disagrees with cohort history after round {completed}")
        if job["method"] in BALANCED and max(visits) - min(visits) > 1:
            raise ValueError(f"Balanced service violated after round {completed}")
        if (any(not math.isfinite(row[key]) or row[key] < 0 for key in TIMINGS)
                or row["zf_pilot_symbols"] != streams or row["zf_payload_symbols"] <= 0
                or row["zf_scale_control_bits"] != 32 * streams):
            raise ValueError(f"Invalid timing or spatial ZF diagnostics after round {completed}")
    if result["participation_counts"] != visits:
        raise ValueError("Final participation counts disagree with history")
    if device == "cuda" and not (
        0 < result["cuda_peak_allocated_bytes"] <= result["cuda_peak_reserved_bytes"]
    ):
        raise ValueError("Missing CUDA peak memory diagnostics")
    return rows


def verify_completion(output, job, device, expected_protocol):
    saved = output / "protocol.json"
    result = output / "result.json"
    protocol = read_json(saved)
    if any(protocol.get(key) != value for key, value in expected_protocol.items()):
        raise ValueError(f"Protocol or source mismatch in {output}")
    receipt = read_json(output / "complete.json")
    expected_receipt = {
        "exit_status": 0, "protocol_sha256": digest(saved), "result_sha256": digest(result),
        "source_manifest_sha256": protocol["source_manifest_sha256"],
    }
    if any(receipt.get(key) != value for key, value in expected_receipt.items()):
        raise ValueError(f"Invalid completion digest in {output}")
    validate_result(read_json(result), job, device)
    return receipt


@contextmanager
def output_lock(output):
    """Release the job lock automatically if the local Python process exits."""
    with (output / ".job.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Job already running in {output}") from exc
        yield


def gpu_details(device):
    if device == "cpu":
        return []
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True, timeout=15,
    ).strip().splitlines()


def run_job(output, repo, job, device, expected):
    protocol_path = output / "protocol.json"
    result_path = output / "result.json"
    receipt_path = output / "complete.json"
    if receipt_path.exists():
        return verify_completion(output, job, device, expected)
    if protocol_path.exists():
        saved = read_json(protocol_path)
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Refusing to mix protocols in {output}")

    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()
    protocol = {
        **expected, "python": platform.python_version(),
        "runtime": {key: importlib.metadata.version(key) for key in ("torch", "torchvision", "numpy")},
        "gpu": gpu_details(device),
    }
    write_json(protocol_path, protocol)
    pending = output / f"result.{os.getpid()}.partial"
    pending.unlink(missing_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    command = [sys.executable, "-m", "csfl_simulator", "run",
               *protocol["simulator_flags"], "--output", str(pending)]
    with (output / "run.log").open("a", encoding="utf-8") as log:
        log.write(f"\nJob {job['job']} started at {started_at}\n")
        log.flush()
        subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess_seconds = time.perf_counter() - wall_start
    result = read_json(pending)
    rows = validate_result(result, job, device)
    if source_digest(repo) != protocol["source_manifest_sha256"]:
        raise ValueError("Source changed during the job")
    pending.replace(result_path)
    phase_seconds = {key: sum(row[key] for row in rows) for key in TIMINGS}
    # Some simulator builds time evaluation bookkeeping even on carried-forward rows.
    phase_seconds["t_eval_phase"] = sum(row["t_eval_phase"] for row in rows if row["evaluated_this_round"])
    receipt = {
        "exit_status": 0, "protocol_sha256": digest(protocol_path), "result_sha256": digest(result_path),
        "source_manifest_sha256": protocol["source_manifest_sha256"], "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": time.perf_counter() - wall_start,
        "startup_and_cli_io_seconds": max(0.0, subprocess_seconds - phase_seconds["round_time"]),
        "phase_seconds": phase_seconds,
        "evaluation_rounds": [row["round"] + 1 for row in rows if row["evaluated_this_round"]],
        "evaluation_size": result["split_manifest"]["evaluation_size"],
        "cuda_peak_allocated_bytes": result["cuda_peak_allocated_bytes"],
        "cuda_peak_reserved_bytes": result["cuda_peak_reserved_bytes"],
    }
    write_json(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--manifest", type=Path, default=HERE / "t4_campaign_jobs.csv")
    parser.add_argument("--job", type=int, required=True, help="Manifest job ID or one-based mechanism row")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    repo, output, manifest = args.repo.resolve(), args.out.resolve(), args.manifest.resolve()
    job = load_job(manifest, args.job)
    expected = {
        "job": job, "job_manifest_sha256": digest(manifest),
        "source_manifest_sha256": source_digest(repo), "simulator_flags": job_flags(job, args.device),
    }
    if args.verify_only:
        receipt = verify_completion(output, job, args.device, expected)
    else:
        output.mkdir(parents=True, exist_ok=True)
        with output_lock(output):
            receipt = run_job(output, repo, job, args.device, expected)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
