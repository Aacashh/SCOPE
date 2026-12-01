"""Build a reproducible, source-locked T4 campaign archive."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parent if (HERE.parent / "csfl_simulator").is_dir() else HERE
CAMPAIGN_FILES = ("run_pair.py", "t4_bundle.py", "t4_job.py",
                  "t4_campaign_jobs.csv", "t4_mechanism_jobs.csv")


def source_paths(repo):
    paths = {name: HERE / name for name in CAMPAIGN_FILES}
    for name in (
        "csfl_simulator/__init__.py",
        "csfl_simulator/__main__.py",
        "csfl_simulator/selection/__init__.py",
        "csfl_simulator/selection/common.py",
        "csfl_simulator/selection/registry.py",
        "csfl_simulator/selection/heuristic/random_select.py",
        "csfl_simulator/selection/system_aware/oort.py",
        "presets/methods.yaml",
    ):
        paths[name] = repo / name
    for relative in ("csfl_simulator/core", "csfl_simulator/selection/fd_native"):
        for path in (repo / relative).glob("*.py"):
            paths[path.relative_to(repo).as_posix()] = path
    return paths


def manifest_bytes(source):
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in source.items()}
    return (json.dumps(hashes, sort_keys=True, indent=2) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output", type=Path, default=HERE / "t4_source_bundle.zip")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    source = {name: path.read_bytes() for name, path in source_paths(args.repo.resolve()).items()}
    source["source_manifest.json"] = manifest_bytes(source)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".partial", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in sorted(source.items()):
                archive.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(output, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
