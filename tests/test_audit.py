import csv
import hashlib
import json

import pytest
from pymatgen.core import Lattice, Structure

from oxide_screening.data.audit import audit_run


def snapshot(tmp_path, *, formula="SrTiO3", gap="0", duplicate=False, site="Sr"):
    """Generate hashed synthetic tables independently of ingestion."""
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    structure = Structure(
        Lattice.cubic(4),
        [site, "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )
    candidate = raw / "abo3_candidates_raw.csv"
    comp = json.dumps({"Sr": 1, "Ti": 1, "O": 3})
    with candidate.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "material_id",
                "formula_pretty",
                "composition",
                "reduced_composition",
                "structure",
                "formation_energy_per_atom",
                "energy_above_hull",
                "band_gap",
            ]
        )
        writer.writerows(
            [["sample", formula, comp, comp, structure.to_json(), "", 0, gap]]
            * (1 + duplicate)
        )
    rejected = raw / "rejections.csv"
    rejected.write_text(
        "material_id,reason\nother,wrong_stoichiometry\n", encoding="utf-8"
    )
    meta = {
        "fetched": 2 + duplicate,
        "accepted": 1 + duplicate,
        "rejections": {"wrong_stoichiometry": 1},
        "config": {
            "outputs": {"raw_candidates_csv": "data/raw/abo3_candidates_raw.csv"}
        },
        "units": {
            "formation_energy_per_atom": "eV/atom",
            "energy_above_hull": "eV/atom",
            "band_gap": "eV",
        },
        "sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (candidate, rejected)
        },
    }
    (raw / "query_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return raw


def test_accounting_and_missingness(tmp_path):
    snapshot(tmp_path)
    audit = audit_run(tmp_path)
    assert audit["rejection_reasons"] == {"wrong_stoichiometry": 1}
    assert audit["missing_labels"] == {
        "formation_energy_per_atom": 1,
        "energy_above_hull": 0,
        "band_gap": 0,
    }
    assert audit["fetched"] == 2
    assert audit["structures_verified"] == audit["accepted_unique_ids"] == 1


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"duplicate": True}, "duplicate accepted"),
        ({"gap": "nan"}, "non-finite band_gap"),
        ({"formula": "SrTiO2"}, "formula_pretty disagrees"),
        ({"site": "Ba"}, "structure disagrees"),
    ],
)
def test_semantic_corruption_even_if_hashes_match(tmp_path, options, error):
    snapshot(tmp_path, **options)
    with pytest.raises(ValueError, match=error):
        audit_run(tmp_path)


def test_reject_inconsistent_counts(tmp_path):
    raw = snapshot(tmp_path)
    path = raw / "query_metadata.json"
    meta = json.loads(path.read_text())
    meta["fetched"] += 1
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="counts disagree"):
        audit_run(tmp_path)


def test_reject_modified_table(tmp_path):
    raw = snapshot(tmp_path)
    (raw / "rejections.csv").write_text("material_id,reason\nother,other\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit_run(tmp_path)
