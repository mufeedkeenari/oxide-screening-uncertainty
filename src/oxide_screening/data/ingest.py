"""Fetch a versioned parent-oxide snapshot into a new run directory."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from dotenv import load_dotenv
from pymatgen.core import Composition, Structure

from oxide_screening.utils.config import load_yaml_config
from oxide_screening.utils.paths import CONFIG_DIR

LABELS = ("formation_energy_per_atom", "energy_above_hull", "band_gap")
FIELDS = ["material_id", "formula_pretty", "composition", "structure", *LABELS]
COLUMNS = ["material_id", "formula_pretty", "composition", "reduced_composition",
           "structure", *LABELS]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidate(doc, filters):
    comp = Composition(doc.composition)
    counts = comp.element_composition.as_dict()
    oxygen = filters["oxygen_symbol"]
    others = [v for k, v in counts.items() if k != oxygen]
    if (len(counts) != filters["required_num_elements"] or oxygen not in counts
            or not others or min(others) <= 0):
        raise ValueError("wrong_elements")
    scale = min(others) / filters["non_oxygen_amount"]
    reduced = {k: v / scale for k, v in counts.items()}
    if any(abs(v - (filters["oxygen_amount"] if k == oxygen else
                    filters["non_oxygen_amount"])) > 1e-8 for k, v in reduced.items()):
        raise ValueError("wrong_stoichiometry")
    if not isinstance(doc.structure, Structure):
        raise ValueError("missing_structure")
    if not comp.fractional_composition.almost_equals(
            doc.structure.composition.element_composition.fractional_composition,
            rtol=0, atol=1e-8):
        raise ValueError("structure_composition_mismatch")
    return [str(doc.material_id), doc.formula_pretty, json.dumps(counts, sort_keys=True),
            json.dumps(reduced, sort_keys=True), doc.structure.to_json(),
            *(getattr(doc, k, None) for k in LABELS)]


def save_run(docs, config, destination, provenance):
    """Publish a complete directory once. Reject every occurrence of duplicate IDs."""
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    docs = sorted(docs, key=lambda d: str(d.material_id or ""))
    ids = Counter(str(d.material_id or "") for d in docs)
    reasons = Counter()
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "run"
        paths = config["outputs"]
        table = stage / paths["raw_candidates_csv"]
        metadata = stage / paths["query_metadata_json"]
        table.parent.mkdir(parents=True)
        rejected = table.with_name("rejections.csv")
        with table.open("w", newline="", encoding="utf8") as out, rejected.open(
                "w", newline="", encoding="utf8") as bad:
            writer, audit = csv.writer(out), csv.writer(bad)
            writer.writerow(COLUMNS)
            audit.writerow(["material_id", "reason"])
            for doc in docs:
                mid = str(doc.material_id or "")
                try:
                    if not mid:
                        raise ValueError("missing_id")
                    if ids[mid] > 1:
                        raise ValueError("duplicate_id")
                    writer.writerow(candidate(doc, config["filters"]))
                except ValueError as exc:
                    reason = str(exc)
                    reasons[reason] += 1
                    audit.writerow([mid, reason])
        report = dict(provenance, utc=datetime.now(timezone.utc).isoformat(),
                      fetched=len(docs), accepted=len(docs)-sum(reasons.values()),
                      rejections=dict(reasons), config=config, fields=FIELDS,
                      units=dict(zip(LABELS, ["eV/atom", "eV/atom", "eV"])),
                      code_sha256=digest(Path(__file__)),
                      versions={k: version(k) for k in ("mp-api", "pymatgen")},
                      sha256={p.name: digest(p) for p in (table, rejected)})
        metadata.write_text(json.dumps(report, indent=2), encoding="utf8")
        stage.rename(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--material-id", action="append")
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("destination already exists")
    config = load_yaml_config(CONFIG_DIR / "data.yaml")
    if args.env_file:
        load_dotenv(args.env_file)
    key = os.getenv(config["materials_project"]["api_key_env_var"])
    if not key:
        parser.error("Materials Project credential unavailable")
    from mp_api.client import MPRester

    n = config["query"]["num_elements"]
    query = dict(elements=[config["query"]["required_element"]], num_elements=(n, n))
    if args.material_id:
        query["material_ids"] = args.material_id
    with MPRester(key) as client:
        release = client.get_database_version()
        docs = client.materials.summary.search(**query, fields=FIELDS)
    report = save_run(docs, config, args.destination, dict(
        source="Materials Project materials/summary", database_version=str(release),
        query=query))
    print(f"Accepted {report['accepted']} of {report['fetched']} records.")


if __name__ == "__main__":
    main()
