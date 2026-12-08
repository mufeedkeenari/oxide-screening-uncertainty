"""Independently reconcile saved material IDs and audit the Ni-containing subset."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

LABELS = ("formation_energy_per_atom", "energy_above_hull", "band_gap")


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(path):
    with path.open(encoding="utf8", newline="") as src:
        rows = {}
        for row in csv.DictReader(src):
            mid = row["material_id"]
            check(mid and mid not in rows, f"Missing or duplicate ID in {path.name}")
            rows[mid] = row
        return rows


def audit(raw_run, descriptor_run, geometry_run, destination):
    csv.field_size_limit(2**31 - 1)
    raw_dir = raw_run / "data/raw"
    processed = descriptor_run / "data/processed"
    sources = {
        "accepted": raw_dir / "abo3_candidates_raw.csv",
        "rejected": raw_dir / "rejections.csv",
        "described": processed / "abo3_with_descriptors.csv",
        "held": processed / "abo3_descriptor_failures.csv",
        "removed": processed / "abo3_removed_by_filter.csv",
        "retained": processed / "abo3_filtered_perovskite_like.csv",
        "geometry": geometry_run / "geometry.csv",
    }
    hashes = {k: checksum(path) for k, path in sources.items()}
    mp = json.loads((raw_dir / "query_metadata.json").read_text())
    comp = json.loads((descriptor_run / "reports/descriptor_metadata.json").read_text())
    geom = json.loads((geometry_run / "geometry_metadata.json").read_text())
    for k in ("accepted", "rejected"):
        check(hashes[k] == mp["sha256"][sources[k].name], f"Ingestion hash: {k}")
    check(
        hashes["accepted"] == comp["raw_csv_sha256"] == geom["raw_sha256"],
        "Input snapshot hash disagreement",
    )
    for k in ("described", "held", "removed", "retained"):
        rel = sources[k].relative_to(descriptor_run).as_posix()
        check(hashes[k] == comp["output_sha256"][rel], f"Composition hash: {k}")
    check(
        hashes["retained"] == geom["retained_sha256"]
        and hashes["geometry"] == geom["geometry_sha256"],
        "Geometry hash disagreement",
    )

    tables = {k: indexed(p) for k, p in sources.items()}
    accepted, rejected = tables["accepted"], tables["rejected"]
    described, held = tables["described"], tables["held"]
    kept, cut, geometry = tables["retained"], tables["removed"], tables["geometry"]
    check(
        len(accepted) + len(rejected) == mp["fetched"]
        and not (accepted.keys() & rejected.keys()),
        "Ingestion partition",
    )
    check(
        described.keys() | held.keys() == accepted.keys()
        and not (described.keys() & held.keys()),
        "Descriptor partition",
    )
    check(
        kept.keys() | cut.keys() == described.keys() and not (kept.keys() & cut.keys()),
        "Filter partition",
    )
    check(geometry.keys() == kept.keys(), "Geometry coverage")

    signatures = {}
    for mid, src in accepted.items():
        amounts = json.loads(src["reduced_composition"])
        cations = tuple(sorted(set(amounts) - {"O"}))
        check(
            len(cations) == 2
            and math.isclose(amounts.get("O", 0), 3, abs_tol=1e-8)
            and all(math.isclose(amounts[k], 1, abs_tol=1e-8) for k in cations),
            f"Reduced composition {mid}",
        )
        signatures[mid] = cations
        tgt = described[mid] if mid in described else held[mid]
        check(src["formula_pretty"] == tgt["formula_pretty"], f"Formula label {mid}")
    err = {
        "tolerance_factor": 0.0,
        "octahedral_factor": 0.0,
        "volume_per_atom": 0.0,
        "radius_mean": 0.0,
    }
    for mid, row in described.items():
        check(row == (kept[mid] if mid in kept else cut[mid]), f"Filtered row {mid}")
        check(
            tuple(sorted([row["A_element"], row["B_element"]])) == signatures[mid],
            f"Assigned cations {mid}",
        )
        check(all(row[k] == accepted[mid][k] for k in LABELS), f"MP labels {mid}")
        check(
            row["B_element"] in comp["config"]["molecular_oxyanion_b_elements"]
            if mid in cut
            else row["B_element"]
            not in comp["config"]["molecular_oxyanion_b_elements"],
            f"Filter rule {mid}",
        )
        check(
            sum(
                float(row[k + "_oxidation_state"]) * n
                for k, n in [("A", 1), ("B", 1), ("O", 3)]
            )
            == 0,
            f"Charge {mid}",
        )
        ra, rb, ro = [float(row["r_" + k]) for k in "ABO"]
        check(min(ra, rb, ro) > 0, f"Radius {mid}")
        for site, radius in zip("ABO", (ra, rb, ro), strict=True):
            entries = list(json.loads(row[f"r_{site}_entries"]).values())
            err["radius_mean"] = max(err["radius_mean"], abs(fmean(entries) - radius))
        crystal = json.loads(accepted[mid]["structure"])
        # Direct scalar triple product, independent of pymatgen's volume routine.
        a, b, c = crystal["lattice"]["matrix"]
        volume = abs(
            sum(
                a[i]
                * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3])
                for i in range(3)
            )
        )
        atoms = sum(sp["occu"] for site in crystal["sites"] for sp in site["species"])
        for k, val in [
            ("tolerance_factor", (ra + ro) / ((rb + ro) * math.sqrt(2))),
            ("octahedral_factor", rb / ro),
            ("volume_per_atom", volume / atoms),
        ]:
            err[k] = max(err[k], abs(float(row[k]) - val))
        if mid in kept:
            check(
                all(row[k] == geometry[mid][k] for k in ("A_element", "B_element")),
                f"Geometry roles {mid}",
            )
    check(max(err.values()) < 1e-8, f"Numerical disagreement: {err}")
    stage_ids = {
        k: set(tables[k])
        for k in ("accepted", "described", "held", "retained", "removed")
    }
    stage_ids["network_pass"] = {
        k for k, v in geometry.items() if v["status"] == "passes_network_screen"
    }
    stage_ids["geometry_review"] = {
        k for k, v in geometry.items() if v["status"] == "review"
    }
    check(
        stage_ids["network_pass"] | stage_ids["geometry_review"] == kept.keys(),
        "Unknown geometry status",
    )
    ni_ids = {k for k, els in signatures.items() if "Ni" in els}
    ni_b = {k for k, v in described.items() if v["B_element"] == "Ni"}

    def count(ids):
        return {
            "material_ids": len(ids),
            "distinct_compositions": len({signatures[k] for k in ids}),
        }

    cohort = []
    for mid in sorted(ni_ids, key=lambda k: (accepted[k]["formula_pretty"], k)):
        row = described.get(mid, {})
        structure = geometry.get(mid, {})
        cohort.append(
            {
                "material_id": mid,
                "formula": accepted[mid]["formula_pretty"],
                "Ni_role": ("B" if mid in ni_b else "A") if row else "unassigned",
                "composition_status": ("retained" if mid in kept else "removed")
                if row
                else "held",
                "chemistry_reason": held[mid]["reason"]
                if mid in held
                else row["filter_reasons"],
                "warnings": row.get("warning_flags", ""),
                "geometry_status": structure.get("status", "not_evaluated"),
                "geometry_flags": structure.get("flags", ""),
                **{
                    k: row.get(k, "")
                    for k in (
                        "A_element",
                        "B_element",
                        "A_oxidation_state",
                        "B_oxidation_state",
                        "tolerance_factor",
                        "octahedral_factor",
                    )
                },
                **{k: accepted[mid][k] for k in LABELS},
            }
        )
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / "nickelates.csv"
    with csv_path.open("w", newline="", encoding="utf8") as dst:
        writer = csv.DictWriter(
            dst,
            fieldnames=[
                "material_id",
                "formula",
                "Ni_role",
                "composition_status",
                "chemistry_reason",
                "warnings",
                "geometry_status",
                "geometry_flags",
                "A_element",
                "B_element",
                "A_oxidation_state",
                "B_oxidation_state",
                "tolerance_factor",
                "octahedral_factor",
                *LABELS,
            ],
        )
        writer.writeheader()
        writer.writerows(cohort)
    report = {
        "database_version": mp["database_version"],
        "fetched_material_ids": mp["fetched"],
        "formula_counting": "Distinct cation pairs in verified 1:1:3 compositions.",
        "stage_counts": {k: count(v) for k, v in stage_ids.items()},
        "Ni_containing_stage_counts": {
            k: count(v & ni_ids) for k, v in stage_ids.items()
        },
        "assigned_Ni_B_stage_counts": {
            k: count(v & ni_b)
            for k, v in stage_ids.items()
            if k not in {"accepted", "held"}
        },
        "Ni_roles": dict(Counter(r["Ni_role"] for r in cohort)),
        "checks_passed": [
            "ID uniqueness and all stage partitions",
            "source and output hashes",
            "strict stoichiometry and assigned cations",
            "formal charge neutrality",
            "exact MP label preservation",
            "B-element exclusion",
            "radius means and factors",
            "cell volume per occupied atom from lattice determinant",
            "geometry ID and role joins",
        ],
        "max_absolute_discrepancies": err,
        "source_sha256": hashes,
        "nickelates_csv_sha256": checksum(csv_path),
        "cohort_definition": (
            "Every accepted Ni-containing parent is listed. "
            "Site roles and formal charges are inferred."
        ),
    }
    (destination / "descriptor_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw_run", "descriptor_run", "geometry_run", "destination"):
        parser.add_argument(name, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args()))["stage_counts"], indent=2))
