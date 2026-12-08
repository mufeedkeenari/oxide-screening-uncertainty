"""Build and validate formal descriptors from a complete MP parent snapshot."""

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median

from pymatgen.core import Composition, Structure

from oxide_screening.data.ingest import LABELS
from oxide_screening.descriptors import chemistry
from oxide_screening.descriptors.chemistry import DescriptorIssue, descriptors
from oxide_screening.utils.config import load_yaml_config
from oxide_screening.utils.paths import CONFIG_DIR

IDENTITY = ["material_id", "formula_pretty"]
FACTORS = ["tolerance_factor", "octahedral_factor", "volume_per_atom"]
COLUMNS = [
    *IDENTITY,
    *LABELS,
    "A_element",
    "B_element",
    "A_oxidation_state",
    "B_oxidation_state",
    "O_oxidation_state",
    "A_B_assignment_source",
    "oxidation_state_source",
    "r_A",
    "r_B",
    "r_O",
    "r_A_source",
    "r_B_source",
    "r_O_source",
    "r_A_entries",
    "r_B_entries",
    "r_O_entries",
    *FACTORS,
    "warning_flags",
    "filter_reasons",
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def volume_per_atom(raw, amounts):
    """Use occupied atoms (summed occupancies) as denominator for the cell."""
    try:
        structure = Structure.from_str(raw, fmt="json")
        actual = structure.composition.element_composition
        matches = actual.fractional_composition.almost_equals(
            Composition(amounts).fractional_composition, atol=1e-8, rtol=0
        )
        vol = float(structure.volume / actual.num_atoms)
    except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError) as exc:
        raise DescriptorIssue(
            "STRUCTURE_MISSING_OR_UNREADABLE", type(exc).__name__
        ) from exc
    if not matches:
        raise DescriptorIssue("STRUCTURE_COMPOSITION_MISMATCH", actual.formula)
    if not math.isfinite(vol) or vol <= 0:
        raise DescriptorIssue("INVALID_VOLUME_PER_ATOM", str(vol))
    return vol


def write_table(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def count_values(rows, name):
    return dict(sorted(Counter(row[name] for row in rows).items()))


def write_outputs(stage, config, rows, failures, meta):
    paths = config["outputs"]
    retained = [r for r in rows if not r["filter_reasons"]]
    removed = [r for r in rows if r["filter_reasons"]]
    for name, items in (
        ("descriptors_csv", rows),
        ("filtered_csv", retained),
        ("removed_by_filter_csv", removed),
    ):
        write_table(stage / paths[name], COLUMNS, items)
    write_table(
        stage / paths["descriptor_failures_csv"],
        [*IDENTITY, "reason", "detail"],
        failures,
    )
    meta.update(
        described=len(rows),
        retained=len(retained),
        removed=len(removed),
        failed=len(failures),
        failure_reasons=count_values(failures, "reason"),
        filter_reasons=count_values(removed, "filter_reasons"),
    )
    meta["source_counts"] = {
        k: count_values(rows, k)
        for k in ("oxidation_state_source", "r_A_source", "r_B_source", "r_O_source")
    }
    meta["element_counts"] = {
        k: count_values(rows, k) for k in ("A_element", "B_element")
    }
    meta["missing_labels_described"] = {
        k: sum(row[k] == "" for row in rows) for k in LABELS
    }
    meta["warning_counts"] = dict(
        Counter(
            flag for row in rows for flag in row["warning_flags"].split("|") if flag
        )
    )
    violations = sum(
        row["A_oxidation_state"]
        + row["B_oxidation_state"]
        + 3 * row["O_oxidation_state"]
        != 0
        for row in rows
    )
    if violations:
        raise ValueError("Charge neutrality failed in descriptor validation")
    meta["charge_violations_described"] = violations
    report_path = stage / paths["validation_report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Parent oxide composition descriptors",
        "",
        f"Database release {meta['database_version']}. Input had {meta['input_rows']} "
        f"unique material IDs. {len(rows)} received descriptors and {len(failures)} "
        f"were held for review. The B-element exclusion removed {len(removed)} "
        f"described rows and retained {len(retained)}.",
        "",
        "The assignment assumes O(−II) and selects the neutral positive-state pair "
        "with the fewest uncommon states. Ties are reported as ambiguous. A is "
        "assigned to the larger ion when its radius range lies wholly above the "
        "other. Comparison uses the preferred B coordination for both ions when "
        "available, then all tabulated radii at the selected charges, with "
        "sign-matched element ranges as a fallback.",
        "",
        "The point estimates use Shannon effective ionic radii in angstroms. When "
        "the configuration permits, the calculation averages tabulated spin "
        "variants at the requested coordination, then all available entries for "
        "the charge when that coordination is unavailable, then sign-matched "
        "element ionic radii when needed. The latter fallback can mix radius "
        "conventions. The entries columns give the coordination and spin or the "
        "fallback oxidation-state keys and all contributing values. "
        "[Shannon (1976)](https://doi.org/10.1107/S0567739476001551)",
        "",
        "Range flags use the scaffold thresholds for review. Only the assigned "
        "B-element exclusion removes a described row. The retained set still "
        "requires structural inspection. Volume per atom is cell volume in Å³ "
        "divided by summed site occupancy.",
        "",
        "| Quantity on described rows | Minimum | Median | Maximum |",
        "| --- | ---: | ---: | ---: |",
    ]
    if rows:
        for name in FACTORS:
            vals = [r[name] for r in rows]
            lines.append(
                f"| {name} | {min(vals):.6g} | {median(vals):.6g} | {max(vals):.6g} |"
            )
    lines.extend(["", "Rows with an inferred Ni B site in the retained table", ""])
    ni_rows = [r for r in retained if r["B_element"] == "Ni"]
    lines.extend(
        [f"- {r['material_id']} ({r['formula_pretty']})" for r in ni_rows] or ["None."]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf8")
    meta["output_sha256"] = {rel: digest(stage / rel) for rel in paths.values()}
    (report_path.parent / "descriptor_metadata.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def run(ingestion_run, destination):
    ingestion_run = Path(ingestion_run).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    config_path = CONFIG_DIR / "descriptors.yaml"
    config = load_yaml_config(config_path)
    data_paths = load_yaml_config(CONFIG_DIR / "data.yaml")["outputs"]
    input_meta = ingestion_run / data_paths["query_metadata_json"]
    provenance = json.loads(input_meta.read_text(encoding="utf8"))
    raw = ingestion_run / data_paths["raw_candidates_csv"]
    raw_hash = digest(raw)
    if provenance["sha256"][raw.name] != raw_hash:
        raise ValueError("Input candidate CSV checksum mismatch")
    rows, failures, ids = [], [], set()
    csv.field_size_limit(2**31 - 1)
    with raw.open(newline="", encoding="utf8") as handle:
        for record in csv.DictReader(handle):
            mid = record["material_id"]
            if not mid or mid in ids:
                raise ValueError("Input contains missing or repeated material_id")
            ids.add(mid)
            amounts = json.loads(record["reduced_composition"])
            try:
                row = descriptors(amounts, config)
                row["volume_per_atom"] = volume_per_atom(record["structure"], amounts)
                rows.append(row | {k: record[k] for k in (*IDENTITY, *LABELS)})
            except DescriptorIssue as exc:
                failures.append(
                    {
                        **{k: record[k] for k in IDENTITY},
                        "reason": exc.reason,
                        "detail": str(exc),
                    }
                )
    if len(ids) != provenance["accepted"]:
        raise ValueError("Input count differs from ingestion metadata")
    versions = {"pymatgen": version("pymatgen")}
    try:
        versions["pymatgen-core"] = version("pymatgen-core")
    except PackageNotFoundError:
        pass  # Older pymatgen releases bundle the core tables.
    meta = dict(
        input_rows=len(ids),
        input_run=os.path.relpath(ingestion_run, destination),
        database_version=provenance.get("database_version"),
        raw_csv_sha256=raw_hash,
        input_query_metadata_sha256=digest(input_meta),
        versions=versions,
        config_sha256=digest(config_path),
        config=config,
        code_sha256={
            p.name: digest(p) for p in (Path(__file__), Path(chemistry.__file__))
        },
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "run"
        write_outputs(stage, config, rows, failures, meta)
        stage.rename(destination)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ingestion_run", type=Path)
    parser.add_argument("destination", type=Path, help="New descriptor run directory")
    args = parser.parse_args()
    meta = run(args.ingestion_run, args.destination)
    print(
        f"{meta['input_rows']} inputs, {meta['described']} described, "
        f"{meta['retained']} retained, {meta['removed']} removed, "
        f"{meta['failed']} held."
    )


if __name__ == "__main__":
    main()
