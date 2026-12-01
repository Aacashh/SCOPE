"""Multi-method single-setup FDSimulator runner for Colab GPU jobs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time


COMPACT_CIFAR100_POOL = "Compact-FD48,Compact-FD32,Compact-FD24"
FAST_PROFILE = "fast-mixer-cifar100"
CIFAR100_MODEL_POOLS = {
    "compact-cifar100": COMPACT_CIFAR100_POOL,
    "mixer-cifar100": "SplitMixer-Tiny-FD,ConvMixer-Tiny-FD,ShuffleNetV2-Tiny-FD",
    FAST_PROFILE: "ConvMixer-P2-FD,MLPMixer-Tiny-FD,ConvMixer-Lite-FD",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--dataset", required=True, choices=["Fashion-MNIST", "CIFAR-100", "FSDD", "MNIST"])
    p.add_argument("--model-profile", choices=["locked", *CIFAR100_MODEL_POOLS], default="locked")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rounds", type=int, default=120)
    p.add_argument("--total-clients", type=int, default=30)
    p.add_argument("--clients-per-round", type=int, default=5)
    p.add_argument("--n-bs-antennas", type=int, default=64)
    p.add_argument("--dirichlet-alpha", type=float, default=0.5)
    p.add_argument("--ul-snr-db", type=float, default=-8.0)
    p.add_argument("--dl-snr-db", type=float, default=-20.0)
    p.add_argument("--mimo-shadow-db", type=float, default=6.0)
    p.add_argument("--mimo-temporal-rho", type=float, default=0.7)
    p.add_argument("--spatial-zf", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--spatial-zf-dl", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--channel-noise", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--public-dataset-size", type=int, default=None)
    p.add_argument("--fd-validation-size", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=12)
    p.add_argument("--fd-eval-test", action="store_true", default=False)
    p.add_argument("--parallel-clients", type=int, default=1)
    p.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--performance-mode", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--methods", required=True, help="Comma-separated method keys (or method:variant)")
    p.add_argument("--progress", action="store_true", help="Print cumulative timing on evaluation rounds")
    return p.parse_args()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def build_config(args):
    from csfl_simulator.core.simulator import SimConfig

    ds = args.dataset
    if ds == "Fashion-MNIST":
        model_het, pool, model, bs, dbs, le = True, "FD-CNN1,FD-CNN2,FD-CNN3", "FD-CNN1", 64, 500, 1
        pub_sz = args.public_dataset_size or 2000
        val_sz = args.fd_validation_size or 2000
        clast = False if args.channels_last is None else args.channels_last
    elif ds == "CIFAR-100":
        model_het, pool, model, bs, dbs, le = True, "ResNet18-FD,MobileNetV2-FD,ShuffleNetV2-FD", "ResNet18-FD", 128, 500, 1
        pub_sz = args.public_dataset_size or 2000
        val_sz = args.fd_validation_size or 2000
        clast = True if args.channels_last is None else args.channels_last
    elif ds == "FSDD":
        model_het, pool, model, bs, dbs, le = False, "", "AudioCNN", 32, 150, 3
        pub_sz = args.public_dataset_size or 150
        val_sz = args.fd_validation_size or 150
        clast = False if args.channels_last is None else args.channels_last
    else:
        model_het, pool, model, bs, dbs, le = True, "FD-CNN1,FD-CNN2,FD-CNN3", "FD-CNN1", 64, 500, 1
        pub_sz = args.public_dataset_size or 2000
        val_sz = args.fd_validation_size or 2000
        clast = False if args.channels_last is None else args.channels_last

    profile = getattr(args, "model_profile", "locked")
    if profile in CIFAR100_MODEL_POOLS:
        if ds != "CIFAR-100":
            raise ValueError(f"The {profile} model profile requires CIFAR-100")
        pool = CIFAR100_MODEL_POOLS[profile]
        model = pool.split(",")[0]
    fast = profile == FAST_PROFILE
    if fast:
        bs, dbs, clast, pub_sz = 64, 128, False, args.public_dataset_size or 4000

    return SimConfig(
        dataset=ds,
        partition="dirichlet",
        dirichlet_alpha=args.dirichlet_alpha,
        total_clients=args.total_clients,
        clients_per_round=args.clients_per_round,
        rounds=args.rounds,
        local_epochs=le,
        batch_size=bs,
        lr=0.001,
        model=model,
        device=args.device,
        seed=args.seed,
        parallel_clients=args.parallel_clients,
        num_workers=0,
        paradigm="fd",
        public_dataset="train-heldout",
        public_dataset_size=pub_sz,
        fd_validation_size=val_sz,
        fd_eval_test=args.fd_eval_test,
        fd_eval_cycle_boundaries=True,
        distillation_epochs=2,
        distillation_batch_size=dbs,
        temperature=args.temperature,
        distillation_lr=0.001,
        dynamic_steps=True,
        dynamic_steps_base=3 if fast else 5,
        fd_weight_decay=1e-4 if fast else 0.0,
        fd_augment_distillation=fast,
        fd_shuffle_private_cache=fast,
        fd_stratified_public=fast,
        fd_update_server_bn=fast,
        subtrunc_loss_cap=10.0 if fast else None,
        dynamic_steps_period=25,
        model_heterogeneous=model_het,
        model_pool=pool,
        channel_noise=args.channel_noise,
        spatial_zf=args.spatial_zf if args.channel_noise else False,
        spatial_zf_dl=args.spatial_zf_dl if args.channel_noise else False,
        mimo_shadow_db=args.mimo_shadow_db if args.channel_noise else 0.0,
        mimo_temporal_rho=args.mimo_temporal_rho if args.channel_noise else 0.0,
        n_bs_antennas=args.n_bs_antennas,
        n_device_antennas=1,
        ul_snr_db=args.ul_snr_db,
        dl_snr_db=args.dl_snr_db,
        quantization_bits=8,
        fd_optimizer="adam",
        eval_every=args.eval_every,
        use_amp=args.use_amp,
        performance_mode=args.performance_mode,
        channels_last=clast,
        profile=False,
        name=f"bundle_{ds}_{args.seed}",
    )


def summarize_result(res: dict) -> dict:
    rows = [m for m in res["metrics"] if m.get("round", -1) >= 0]
    final = rows[-1]
    milestones = {}
    for target_r in (12, 24, 36, 48, 60, 96, 120):
        if target_r <= len(rows) and rows[target_r - 1].get("evaluated_this_round"):
            rrow = rows[target_r - 1]
            milestones[str(target_r)] = {
                "client_acc": rrow.get("avg_per_client_accuracy", 0.0),
                "server_acc": rrow.get("server_accuracy", 0.0),
                "worst10_acc": rrow.get("worst_10pct_client_accuracy", 0.0),
                "gini": rrow.get("participation_gini", 0.0),
            }
    return {
        "method": res["method"],
        "variant": res["config"].get("scope_gain_variant", "default"),
        "final_client_acc": final.get("avg_per_client_accuracy", 0.0),
        "final_server_acc": final.get("server_accuracy", 0.0),
        "final_worst10_acc": final.get("worst_10pct_client_accuracy", 0.0),
        "final_gini": final.get("participation_gini", 0.0),
        "min_visits": min(res["participation_counts"]),
        "max_visits": max(res["participation_counts"]),
        "wall_clock_s": final.get("wall_clock", 0.0),
        "selection_s": sum(r.get("selection_time", 0.0) for r in rows),
        "milestones": milestones,
    }


def main():
    args = parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from csfl_simulator.core.fd_simulator import FDSimulator

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = []
    for item in [s.strip() for s in args.methods.split(",") if s.strip()]:
        if ":" in item:
            m, v = item.split(":", 1)
        else:
            m, v = item, "default"
        specs.append((m, v))

    # Check if all target files already exist
    def tag_of(m, v):
        return m if v == "default" else f"{m}__{v}"

    cfg = build_config(args)
    cached = {}
    for method, variant in specs:
        tag = tag_of(method, variant)
        path = args.out_dir / f"{tag}.json"
        if path.is_file():
            res = json.loads(path.read_text(encoding="utf-8"))
            cfg.scope_gain_variant = variant
            expected = asdict(cfg)
            observed = res.get("config", {})
            fields = expected if args.model_profile != "locked" else ("model", "model_pool", "rounds", "seed")
            added_defaults = dict(fd_weight_decay=0.0, fd_augment_distillation=False,
                                  fd_shuffle_private_cache=False, fd_stratified_public=False,
                                  fd_update_server_bn=False, subtrunc_loss_cap=None)
            valid_config = all(observed.get(key, added_defaults.get(key)) == expected[key] for key in fields)
            if not valid_config or res.get("method") != method or res.get("stopped_early"):
                raise ValueError(f"Cached result does not match this run: {path}")
            if [row["round"] for row in res["metrics"] if row["round"] >= 0] != list(range(args.rounds)):
                raise ValueError(f"Cached result has an incomplete round sequence: {path}")
            if not res["metrics"][-1].get("evaluated_this_round"):
                raise ValueError(f"Cached result lacks final evaluation: {path}")
            cached[tag] = res

    summary_path = args.out_dir / "bundle_summary.json"
    if len(cached) == len(specs) and summary_path.is_file():
        print(f"[SKIP] All {len(specs)} methods already complete in {args.out_dir}", flush=True)
        return

    cfg.scope_gain_variant = "default"
    t_setup0 = time.perf_counter()
    sim = FDSimulator(cfg)
    sim.setup()
    setup_s = time.perf_counter() - t_setup0
    print(f"[SETUP] {args.dataset} seed={args.seed} setup={setup_s:.1f}s device={sim.device}", flush=True)

    def progress(round_index, payload):
        metrics = payload["metrics"]
        if metrics["evaluated_this_round"]:
            print(f"[ROUND] {tag} {round_index + 1}/{args.rounds} "
                  f"wall={metrics['wall_clock']:.1f}s", flush=True)

    summaries = {}
    for m, v in specs:
        tag = tag_of(m, v)
        out_file = args.out_dir / f"{tag}.json"
        if tag in cached:
            res = cached[tag]
            if res.get("split_manifest") != sim.split_manifest:
                raise ValueError(f"Cached result has different data or initial weights: {out_file}")
            summaries[tag] = summarize_result(res)
            print(f"[CACHED] {tag}: client={summaries[tag]['final_client_acc']*100:.2f}% server={summaries[tag]['final_server_acc']*100:.2f}%", flush=True)
            continue

        sim.cfg.scope_gain_variant = v
        t0 = time.perf_counter()
        res = sim.run(method_key=m, on_progress=progress if args.progress else None)
        dt = time.perf_counter() - t0
        write_json(out_file, res)
        s = summarize_result(res)
        s["run_wall_s"] = dt
        summaries[tag] = s
        print(
            f"[DONE] {tag} ({dt:.1f}s): client={s['final_client_acc']*100:.2f}% "
            f"server={s['final_server_acc']*100:.2f}% worst10={s['final_worst10_acc']*100:.2f}% "
            f"gini={s['final_gini']:.4f}",
            flush=True,
        )
        del res
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_payload = {
        "dataset": args.dataset,
        "seed": args.seed,
        "rounds": args.rounds,
        "setup_seconds": setup_s,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "split_manifest": sim.split_manifest,
        "config": asdict(cfg),
        "summaries": summaries,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(summary_path, summary_payload)
    sim.cleanup()


if __name__ == "__main__":
    main()
