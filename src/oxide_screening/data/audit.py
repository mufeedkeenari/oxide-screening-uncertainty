"""Verify a saved Materials Project parent-oxide run, without contacting the API."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from pymatgen.core import Composition, Structure

LABEL_UNITS = {
    "formation_energy_per_atom": "eV/atom",
    "energy_above_hull": "eV/atom",
    "band_gap": "eV",
}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path, required):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not required.issubset(header):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(
                    f"{path.name}, line {reader.line_num}: wrong field count"
                )
            yield row


def _verify_composition(row):
    reduced = json.loads(row["reduced_composition"])
    if (
        len(reduced) != 3
        or "O" not in reduced
        or not all(
            math.isclose(amount, 3 if el == "O" else 1, abs_tol=1e-8, rel_tol=0)
            for el, amount in reduced.items()
        )
    ):
        raise ValueError("expected reduced ABO3 stoichiometry")
    target = Composition(reduced).fractional_composition
    crystal = Structure.from_str(row["structure"], fmt="json")
    for field, composition in (
        ("composition", Composition(json.loads(row["composition"]))),
        ("formula_pretty", Composition(row["formula_pretty"])),
        ("structure", crystal.composition.element_composition),
    ):
        if not target.almost_equals(
            composition.fractional_composition, rtol=0, atol=1e-8
        ):
            raise ValueError(f"{field} disagrees with reduced composition")


def audit_run(run):
    """Return independent counts after verifying the tables and structure contents."""
    raw = Path(run) / "data" / "raw"
    meta_path = raw / "query_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    candidate_path = Path(run) / meta["config"]["outputs"]["raw_candidates_csv"]
    rejected_path = candidate_path.with_name("rejections.csv")
    hashes = {path.name: _sha256(path) for path in (candidate_path, rejected_path)}
    for name, digest in hashes.items():
        if digest != meta["sha256"].get(name):
            raise ValueError(f"SHA-256 mismatch for {name}")
    if meta["units"] != LABEL_UNITS:
        raise ValueError("unexpected label units")

    # Large unit cells can exceed the csv module's small default field size.
    csv.field_size_limit(max(csv.field_size_limit(), 64 * 1024 * 1024))
    accepted_ids = set()
    missing = dict.fromkeys(LABEL_UNITS, 0)
    cols = {
        "material_id",
        "formula_pretty",
        "composition",
        "reduced_composition",
        "structure",
        *LABEL_UNITS,
    }
    for row in _rows(candidate_path, cols):
        mid = row["material_id"].strip()
        if not mid or mid in accepted_ids:
            raise ValueError(f"missing or duplicate accepted material ID: {mid!r}")
        accepted_ids.add(mid)
        try:
            _verify_composition(row)
            for label in LABEL_UNITS:
                if row[label] == "":
                    missing[label] += 1
                elif not math.isfinite(float(row[label])):
                    raise ValueError(f"non-finite {label}")
        except Exception as exc:
            raise ValueError(f"invalid candidate {mid}: {exc}") from exc

    reasons = Counter()
    for row in _rows(rejected_path, {"material_id", "reason"}):
        reason = row["reason"].strip()
        if not reason or row["material_id"].strip() in accepted_ids:
            raise ValueError(f"inconsistent rejection record: {row}")
        reasons[reason] += 1
    rejected = sum(reasons.values())
    accepted = len(accepted_ids)
    if (
        dict(reasons) != meta["rejections"]
        or accepted != meta["accepted"]
        or accepted + rejected != meta["fetched"]
    ):
        raise ValueError("candidate/rejection counts disagree with run metadata")

    return {
        "database_version": meta.get("database_version"),
        "fetched": accepted + rejected,
        "accepted_unique_ids": accepted,
        "structures_verified": accepted,
        "rejected": rejected,
        "rejection_reasons": dict(reasons),
        "missing_labels": missing,
        "sha256_verified": hashes,
        "query_metadata_sha256": _sha256(meta_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="path to the saved ingestion run")
    parser.add_argument("--output", type=Path, help="save report to a new JSON file")
    args = parser.parse_args()
    report = json.dumps(audit_run(args.run), indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
