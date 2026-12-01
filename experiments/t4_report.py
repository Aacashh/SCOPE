"""Summarize verified T4 evidence after the campaign's terminal receipt."""

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import mean, stdev
import zipfile

from run_pair import DEBT, ENDPOINTS, OURS, read_json
from t4_bundle import DEFAULT_REPO, HERE
from t4_job import digest, job_flags, load_job, source_digest, verify_completion


LABELS = {
    OURS: "SCOPE-FD gain selector",
    DEBT: "Debt only",
    "fd_native.scope_fd_no_server": "Debt + coverage",
    "fd_native.scope_fd_no_diversity": "Debt + under-prediction",
    "fd_native.scope_fd": "Original SCOPE-FD",
    "fd_native.unionfl_fd": "UnionFL-FD",
    "fd_native.divfl_fd": "DivFL-FD",
    "fd_native.subtrunc_fd": "SubTrunc-FD",
    "heuristic.random": "Uniform random",
    "system_aware.oort": "Oort utility port",
}
PAIR_FIELDS = (
    "public_sha256", "private_sha256", "validation_sha256",
    "partition_sha256", "initial_models_sha256",
)
DATASETS = ("Fashion-MNIST", "CIFAR-100")
CADENCE = (24, 60, 120)
INFO_FILES = ("protocol.json", "result.json", "complete.json", "launcher.rc")
BLOCKS = ("pilot", "core1", "core3", "ablation", "16_antennas", "100_clients", "core5")


def audit_export(path, manifest, job, source):
    export = read_json(path / "export.json")
    if digest(path / "export.zip") != export["sha256"]:
        raise ValueError(f"Export checksum mismatch in {path}")
    with zipfile.ZipFile(path / "export.zip") as archive:
        for name in INFO_FILES:
            if archive.read(name) != (path / name).read_bytes():
                raise ValueError(f"Extracted file {name} differs from the archived original in {path}")
    if (path / "launcher.rc").read_text().strip() != "0":
        raise ValueError(f"Launcher exit status is nonzero in {path}")
    expected = {
        "job": job, "job_manifest_sha256": digest(manifest),
        "source_manifest_sha256": source, "simulator_flags": job_flags(job, "cuda"),
    }
    receipt = verify_completion(path, job, "cuda", expected)
    protocol = read_json(path / "protocol.json")
    if len(protocol["gpu"]) != 1 or "T4" not in protocol["gpu"][0]:
        raise ValueError(f"Expected exactly one T4 in {path}")
    return (read_json(path / "result.json"), protocol, receipt)


def verify_pair(runs, same_partition=True):
    """Require a common model/environment fingerprint for each paired contrast."""
    fingerprints = set()
    for result, protocol, _ in runs:
        split = result["split_manifest"]
        config = result["config"]
        fields = PAIR_FIELDS if same_partition else PAIR_FIELDS[:3]
        fingerprints.add((
            protocol["source_manifest_sha256"], protocol["python"], tuple(protocol["gpu"]),
            tuple(sorted(protocol["runtime"].items())),
            config["dataset"], config["seed"], config["fd_eval_test"],
            tuple(split[field] for field in fields),
        ))
    if len(fingerprints) != 1:
        raise ValueError("Pairing mismatch in source, runtime, seed, or fixed data/model inputs")


def collect(live, repo, budget):
    source = source_digest(repo)
    if source != budget["source_manifest_sha256"]:
        raise ValueError("Local and campaign source manifests disagree")
    inventory = []
    evidence_dir = live / "evidence"
    for stem, count in (("t4_campaign_jobs", 104), ("t4_mechanism_jobs", 14)):
        manifest = HERE / f"{stem}.csv"
        for number in range(1, count + 1):
            job = load_job(manifest, number)
            key = f"{stem}-{number}"
            path = evidence_dir / key
            evidence = audit_export(path, manifest, job, source) if path.exists() else None
            inventory.append((key, job, evidence))
    found = {key for key, _, evidence in inventory if evidence is not None}
    if found != set(budget["completed"]) or len(found) != len(budget["completed"]):
        raise ValueError("Verified export inventory disagrees with the terminal completion ledger")
    return inventory


def block_of(job):
    if job["block"] != "mechanism":
        return job["block"]
    if job["total_clients"] == 100:
        return "100_clients"
    if job["bs_antennas"] == 16:
        return "16_antennas"
    return "ablation"


def at(evidence, round_no):
    return evidence[0]["metrics"][round_no]


def accuracy(evidence, round_no):
    row = at(evidence, round_no)
    return tuple(100 * row[key] for key in ENDPOINTS)


def delta(left, right, round_no):
    return tuple(a - b for a, b in zip(accuracy(left, round_no), accuracy(right, round_no)))


def uncertainty(points):
    return f"{mean(points):.3f}" + (f" ± {stdev(points):.3f}" if len(points) > 1 else "")


def pair_cells(values):
    return " | ".join(f"{value:+.3f}" for value in values)


def core_tables(inventory, completed_blocks):
    print("## Official-test core results\n")
    grouped = {}
    for _, job, evidence in inventory:
        if job["block"].startswith("core") and job["block"] in completed_blocks and evidence is not None:
            grouped.setdefault(job["seed"], {}).setdefault(job["dataset"], {})[job["method"]] = evidence
    matched = {}
    for seed, datasets in grouped.items():
        if any(set(datasets.get(dataset, {})) != LABELS.keys() for dataset in DATASETS):
            continue
        for runs in datasets.values():
            verify_pair(runs.values())
        matched[seed] = datasets
    if not matched:
        print("No complete two-dataset, ten-method seed matrix.\n")
        return
    print(f"Complete paired seeds: {', '.join(map(str, sorted(matched)))}. Accuracy is in percent.")
    print("Where available, ± gives the sample standard deviation across seeds.\n")
    for dataset in DATASETS:
        print(f"### {dataset}\n")
        print("| Method | Client accuracy | Server accuracy | Participation Gini | Min. visits | Mean selector seconds/round | Mean UL ZF symbols/run |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for method, label in LABELS.items():
            runs = [matched[seed][dataset][method] for seed in sorted(matched)]
            client, server = zip(*(accuracy(run, 120) for run in runs))
            gini = mean(at(run, 120)["participation_gini"] for run in runs)
            visits = min(min(run[0]["participation_counts"]) for run in runs)
            selector = mean(run[2]["phase_seconds"]["selection_time"] / 120 for run in runs)
            symbols = mean(sum(row["zf_pilot_symbols"] + row["zf_payload_symbols"]
                               for row in run[0]["metrics"][1:]) for run in runs)
            print(f"| {label} | {uncertainty(client)} | {uncertainty(server)} | "
                  f"{gini:.4f} | {visits} | {selector:.4f} | {symbols:,.0f} |")
        print("\nPaired gain selector minus baseline in percentage points.\n")
        print("| Seed | Baseline | Round | Client Δ | Server Δ |\n|---:|---|---:|---:|---:|")
        for seed in sorted(matched):
            runs = matched[seed][dataset]
            for baseline in LABELS:
                if baseline == OURS:
                    continue
                for round_no in CADENCE:
                    print(f"| {seed} | {LABELS[baseline]} | {round_no} | "
                          f"{pair_cells(delta(runs[OURS], runs[baseline], round_no))} |")
        print()


def secondary_tables(inventory):
    print("## Pilot and mechanism contrasts\n")
    rows = []
    for dataset in DATASETS:
        runs = {}
        for _, job, evidence in inventory:
            if job["dataset"] == dataset and evidence is not None:
                key = (job["seed"], job["bs_antennas"], job["total_clients"], job["method"], job["variant"])
                runs[key] = evidence
        pilot = ((11, 64, 30, OURS, "default"), (11, 64, 30, DEBT, "default"))
        if all(key in runs for key in pilot):
            left, right = (runs[key] for key in pilot)
            verify_pair((left, right))
            rows.append((dataset, "Gain − debt, train-validation pilot", 24, delta(left, right, 24)))
        control = (101, 64, 30, OURS, "default")
        for variant in ("server_only", "recipient_only", "zero_radio_penalty"):
            variant_key = (101, 64, 30, OURS, variant)
            if control in runs and variant_key in runs:
                verify_pair((runs[variant_key], runs[control]))
                rows.append((dataset, f"{variant.replace('_', ' ').capitalize()} − full selector", 120,
                             delta(runs[variant_key], runs[control], 120)))
        pair64 = ((101, 64, 30, OURS, "default"), (101, 64, 30, DEBT, "default"))
        for antennas, clients, shape in ((16, 30, "16 antennas / 5 slots"), (64, 100, "100 clients / 20 slots")):
            pair = ((101, antennas, clients, OURS, "default"), (101, antennas, clients, DEBT, "default"))
            if all(key in runs for key in pair):
                left, right = (runs[key] for key in pair)
                verify_pair((left, right))
                within_shape = delta(left, right, 120)
                rows.append((dataset, f"Gain − debt, {shape}", 120, within_shape))
                if all(key in runs for key in pair64):
                    left64, right64 = (runs[key] for key in pair64)
                    verify_pair((left64, right64, left, right), same_partition=clients == 30)
                    contrast = tuple(a - b for a, b in zip(within_shape, delta(left64, right64, 120)))
                    rows.append((dataset, f"Change in gain − debt gap at {shape} vs. the 64/5/30 control",
                                 120, contrast))
    if not rows:
        print("No verified paired pilot or mechanism contrasts.\n")
        return
    print("| Dataset | Contrast | Round | Client Δ (pp) | Server Δ (pp) |\n|---|---|---:|---:|---:|")
    for dataset, contrast, round_no, values in rows:
        print(f"| {dataset} | {contrast} | {round_no} | {pair_cells(values)} |")
    print("\nMechanisms use one exploratory seed. The 100-client comparison changes the partition and model population.\n")


def resource_tables(inventory, budget):
    measured = [(key, job, evidence[2]) for key, job, evidence in inventory
                if evidence is not None and block_of(job) in ("pilot", "100_clients")]
    if not measured:
        return
    print("## Pilot and high-load resource measurements\n")
    print("| Block | Dataset | Method | Runner wall seconds | Evaluation seconds | Dispatch-to-export seconds | Peak reserved VRAM (GiB) |")
    print("|---|---|---|---:|---:|---:|---:|")
    for key, job, receipt in measured:
        billed_window = budget["timings"].get(key, {}).get("seconds")
        tracked = f"{billed_window:.2f}" if billed_window is not None else "—"
        print(f"| {block_of(job)} | {job['dataset']} | {LABELS[job['method']]} | "
              f"{receipt['wall_seconds']:.2f} | {receipt['phase_seconds']['t_eval_phase']:.2f} | "
              f"{tracked} | {receipt['cuda_peak_reserved_bytes'] / 2**30:.2f} |")
    print()


def audit_budget(budget):
    observed = budget["account_start"] - budget["balance"]
    modeled = budget["modeled_spend"]
    sampled_peak = max((sample["spend"] for sample in budget["samples"]), default=0)
    estimated = budget["estimated_spend"]
    worker_lower_bound = sum(max(0, worker["elapsed_s"] - .05) * worker["conservative_rate_cu_h"] / 3600
                             for worker in budget["workers"])
    last = budget["events"][-1]
    if (not all(math.isfinite(x) for x in (observed, modeled, sampled_peak, estimated, worker_lower_bound))
            or modeled + 1e-7 < worker_lower_bound
            or estimated + 1e-7 < max(0, observed, modeled, sampled_peak)
            or last["active_assignments"] != 0 or last["rate"] != 0 or last["balance"] != budget["balance"]
            or not math.isclose(last["spend_cu"], estimated, rel_tol=0, abs_tol=.00005)):
        raise ValueError("Budget receipt disagrees with account, worker, sample, or shutdown records")
    return observed, modeled, estimated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, default=HERE / "t4_live")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    args = parser.parse_args()
    budget_path = args.live / "budget.json"
    if not budget_path.exists():
        parser.exit(2, "Campaign budget receipt is pending. Results remain sealed.\n")
    budget = read_json(budget_path)
    last_event = (budget.get("events") or [{}])[-1]
    if (budget.get("shutdown_verified") is not True or last_event.get("event") != "shutdown"
            or last_event.get("verified") is not True or budget["account_rate"] or budget["active_assignments"]):
        parser.exit(2, "Results remain sealed pending terminal dispatch and verified teardown.\n")
    observed, modeled, estimated = audit_budget(budget)
    inventory = collect(args.live, args.repo, budget)
    print("# T4 campaign results\n")
    print(f"Account balance moved from {budget['account_start']:.2f} to {budget['balance']:.2f} CU. "
          f"The observed drop was {observed:.2f} CU and the worker model estimated {modeled:.3f} CU. "
          f"The conservative campaign estimate was {estimated:.3f} CU.\n")
    print(f"Termination: {budget['reason']}. Final active assignments: 0.\n")
    if estimated >= 50:
        print("**Campaign CU ceiling reached or exceeded.**\n")
    complete = Counter(block_of(job) for _, job, evidence in inventory if evidence is not None)
    planned = Counter(block_of(job) for _, job, _ in inventory)
    closed = {block for block in BLOCKS if complete[block] == planned[block]}
    print("| Block | Verified | Planned |\n|---|---:|---:|")
    for block in BLOCKS:
        print(f"| {block} | {complete[block]} | {planned[block]} |")
    missing = [job for _, job, evidence in inventory if evidence is None]
    print(f"\nUncompleted manifest jobs ({len(missing)}).\n")
    for block in BLOCKS:
        keys = [str(job["job"]) for job in missing if block_of(job) == block]
        if keys:
            manifest = "Mechanism" if block in ("ablation", "16_antennas", "100_clients") else "Campaign"
            print(f"- {block}, {manifest.lower()} manifest rows {', '.join(keys)}.")
    print()
    core_tables(inventory, closed)
    secondary_tables(inventory)
    resource_tables(inventory, budget)


if __name__ == "__main__":
    main()
