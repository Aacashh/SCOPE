"""Run one matched 64-antenna FD comparison through the simulator CLI."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path


OURS = "fd_native.scope_gain_fd"
DEBT = "fd_native.scope_fd_debt_only"
ENDPOINTS = ("avg_per_client_accuracy", "server_accuracy")


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def simulator_flags(args):
    flags = [
        "--paradigm", "fd", "--dataset", args.dataset, "--device", args.device,
        "--seed", str(args.seed), "--rounds", str(args.rounds),
        "--total-clients", "30", "--clients-per-round", "5",
        "--partition", "dirichlet", "--dirichlet-alpha", "0.5",
        "--public-dataset", "train-heldout", "--public-dataset-size", "512",
        "--fd-validation-size", "2000",
        "--model-heterogeneous", "--model-pool", "FD-CNN1,FD-CNN2,FD-CNN3",
        "--model", "FD-CNN1", "--batch-size", "64", "--local-epochs", "1",
        "--no-dynamic-steps", "--fd-optimizer", "adam", "--lr", "0.001",
        "--distillation-lr", "0.001", "--distillation-epochs", "2",
        "--distillation-batch-size", "128", "--temperature", "1",
        "--channel-noise", "--spatial-zf", "--n-bs-antennas", "64",
        "--n-device-antennas", "1", "--ul-snr-db", "-8", "--dl-snr-db=-20",
        "--quantization-bits", "8", "--eval-every", "6", "--eval-subsample", "0",
        "--num-workers", "0", "--parallel-clients", "1", "--no-performance-mode",
    ]
    if args.phase == "confirmation":
        flags.append("--fd-eval-test")
    return flags


def validate_result(result, method, rounds):
    if result["method"] != method or result["stopped_early"]:
        raise ValueError("Wrong method or truncated execution")
    split = result.get("split_manifest") or {}
    for name in ("public_sha256", "private_sha256", "validation_sha256",
                 "partition_sha256", "initial_models_sha256"):
        if len(split.get(name, "")) != 64:
            raise ValueError(f"Missing pairing signature {name}")
    cfg = result["config"]
    expected_split = "official-test" if cfg["fd_eval_test"] else "train-validation"
    if split["evaluation_split"] != expected_split or (
        split["public_size"], split["validation_size"]
    ) != (cfg["public_dataset_size"], cfg["fd_validation_size"]):
        raise ValueError("Unexpected public or evaluation split")
    rows = [m for m in result["metrics"] if m["round"] >= 0]
    if [m["round"] for m in rows] != list(range(rounds)):
        raise ValueError("Missing round records")
    for row in rows:
        if (row["num_selected"], row["num_responded"], row["num_delivered"]) != (5, 5, 5):
            raise ValueError(f"Partial cohort at round {row['round']}")
        if row["num_clients_evaluated"] != 30:
            raise ValueError("Accuracy must include all 30 client models")
        if any(not math.isfinite(row[k]) or not 0 <= row[k] <= 1 for k in ENDPOINTS):
            raise ValueError("Invalid endpoint")
        completed_slots = 5 * (row["round"] + 1)
        remainder = completed_slots % 30
        expected_gini = remainder * (30 - remainder) / (30 * completed_slots)
        if not math.isclose(row["participation_gini"], expected_gini, abs_tol=1e-8):
            raise ValueError(f"Participation guarantee violated at round {row['round']}")
    selections = result["history"]["selected"]
    if len(selections) != rounds or any(len(set(s)) != 5 for s in selections):
        raise ValueError("Incomplete or repeated client selections")
    return rows


def paired_summary(results, rounds):
    rows = {m: validate_result(results[m], m, rounds) for m in results}
    if results[DEBT]["split_manifest"] != results[OURS]["split_manifest"]:
        raise ValueError("Paired data or initialization signatures differ")
    for key in ("avg_per_client_accuracy", "loss", "num_clients_evaluated"):
        if results[DEBT]["metrics"][0][key] != results[OURS]["metrics"][0][key]:
            raise ValueError(f"Initial metric differs: {key}")
    configs = [
        {k: v for k, v in r["config"].items() if k != "name"} for r in results.values()
    ]
    if configs[0] != configs[1]:
        raise ValueError("Paired simulator settings differ")
    eval_every = configs[0]["eval_every"]
    trajectory = []
    for rnd in range(rounds):
        if rnd % eval_every != 0 and rnd != rounds - 1:
            continue  # Skipped evaluation rows carry the previous observation in the CLI.
        trajectory.append({
            "round": rnd + 1,
            **{m: {key: rows[m][rnd][key] for key in ENDPOINTS} for m in results},
            "delta_pp": {
                key: 100 * (rows[OURS][rnd][key] - rows[DEBT][rnd][key])
                for key in ENDPOINTS
            },
        })
    traces = {}
    for m in results:
        selected = results[m]["history"]["selected"]
        traces[m] = [{
            "round": row["round"] + 1, "cohort": selected[row["round"]],
            "gini": row["participation_gini"], "selection_seconds": row["selection_time"],
            **{k: v for k, v in row.items() if k.startswith(("scope_gain", "zf_"))},
        } for row in rows[m]]
    return {
        "initial": {k: results[DEBT]["metrics"][0][k] for k in ("avg_per_client_accuracy", "loss")},
        "split_manifest": results[DEBT]["split_manifest"], "trajectory": trajectory,
        "final_delta_pp": trajectory[-1]["delta_pp"], "traces": traces,
        "final_counts": {m: results[m]["participation_counts"] for m in results},
        "different_cohort_rounds": sum(
            set(a) != set(b) for a, b in zip(
                results[OURS]["history"]["selected"], results[DEBT]["history"]["selected"]
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    default_repo = here.parent if (here.parent / "csfl_simulator").is_dir() else here
    parser.add_argument("--repo", type=Path, default=default_repo)
    parser.add_argument("--dataset", choices=["Fashion-MNIST", "CIFAR-100"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--phase", choices=["development", "replication", "confirmation"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="Distinct output directory for this pair")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = repo / "source_manifest.json"
    if source.exists():
        manifest = read_json(source)
        for name, expected in manifest.items():
            if hashlib.sha256((repo / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Source changed after bundling: {name}")
    flags = simulator_flags(args)
    methods = [DEBT, OURS] if args.seed % 2 else [OURS, DEBT]
    protocol = {
        "phase": args.phase, "methods": methods, "simulator_flags": flags,
        "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest() if source.exists() else None,
        "python": platform.python_version(),
        "runtime": {k: importlib.metadata.version(k) for k in ("torch", "torchvision", "numpy")},
    }
    saved = output / "protocol.json"
    if saved.exists() and read_json(saved) != protocol:
        raise ValueError(f"Existing output has a different protocol or source: {output}")
    write_json(saved, protocol)
    env = dict(os.environ, PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    results = {}
    for method in methods:
        raw = output / (method + ".json")
        if not raw.exists():
            pending = raw.with_suffix(".partial")
            command = [sys.executable, "-m", "csfl_simulator", "run", *flags,
                       "--method", method, "--name", method.split(".")[-1], "--output", str(pending)]
            print(f"Starting {method} for {args.dataset} seed {args.seed}", flush=True)
            with (output / (method + ".log")).open("a", encoding="utf-8") as log:
                subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            validate_result(read_json(pending), method, args.rounds)
            pending.replace(raw)
        results[method] = read_json(raw)
        validate_result(results[method], method, args.rounds)
        print(f"Completed {method}", flush=True)
    summary = paired_summary(results, args.rounds)
    write_json(output / "pair.json", {"protocol": protocol, **summary})
    print(json.dumps(summary["final_delta_pp"]), flush=True)


if __name__ == "__main__":
    main()
