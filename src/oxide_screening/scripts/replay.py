"""Recompute downstream outputs from a saved raw run and compare frozen artifacts."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

STAGES = [
    ("data.audit", ["full", "--output", "full/ingestion_audit.json"]),
    ("descriptors.composition", ["full", "composition"]),
    ("descriptors.geometry", ["full", "composition", "geometry"]),
    ("scripts.audit_descriptors", ["full", "composition", "geometry", "audit"]),
    ("models.baselines", ["composition", "geometry", "baseline"]),
    ("models.graph", ["full", "geometry", "baseline", "graph"]),
    (
        "models.identity_control",
        ["full", "geometry", "baseline", "graph", "identity-control"],
    ),
    ("uncertainty.conformal", ["composition", "baseline", "graph", "uncertainty"]),
    (
        "ranking.triage",
        ["composition", "geometry", "baseline", "graph", "uncertainty", "triage"],
    ),
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def replay(runs, suffix):
    """Verify exact downstream artifacts, including fitted model weights."""
    result = {}
    with TemporaryDirectory(prefix="oxide-replay-") as tmp:
        base = Path(tmp)

        def run_path(name):
            stage, _, tail = name.partition("/")
            return base / (stage + "-" + suffix) / tail

        shutil.copytree(runs / ("full-" + suffix) / "data", run_path("full/data"))
        for module, args in STAGES:
            cmd = [sys.executable, "-m", "oxide_screening." + module]
            cmd.extend(
                str(run_path(arg)) if not arg.startswith("--") else arg for arg in args
            )
            subprocess.run(cmd, check=True)
        for stage in (
            "full",
            "composition",
            "geometry",
            "baseline",
            "graph",
            "identity-control",
            "uncertainty",
            "triage",
        ):
            actual_dir = run_path(stage)
            reference = runs / actual_dir.name
            if not reference.is_dir():
                raise FileNotFoundError(reference)
            files = {
                p.relative_to(reference) for p in reference.rglob("*") if p.is_file()
            }
            actual_files = {
                p.relative_to(actual_dir) for p in actual_dir.rglob("*") if p.is_file()
            }
            if actual_files != files:
                raise ValueError(f"File inventory differs for {stage}")
            for name in sorted(files):
                digest = sha(actual_dir / name)
                if digest != sha(reference / name):
                    raise ValueError(f"Replay hash differs for {stage}/{name}")
                result[f"{stage}/{name.as_posix()}"] = digest
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("suffix", help="Run-directory suffix, for example 20261209")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    hashes = replay(args.runs, args.suffix)
    print(f"Verified {len(hashes)} archived files.")
    if args.report:
        with args.report.open("x", encoding="utf8") as stream:
            json.dump(
                {"verified_files": len(hashes), "sha256": hashes}, stream, indent=2
            )
            stream.write("\n")


if __name__ == "__main__":
    main()
