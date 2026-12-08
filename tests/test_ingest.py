import csv
import json
from types import SimpleNamespace

import pytest
from pymatgen.core import Composition, Lattice, Structure

from oxide_screening.data.ingest import digest, save_run
from oxide_screening.utils.config import load_yaml_config
from oxide_screening.utils.paths import CONFIG_DIR


def test_parent_snapshot(tmp_path):
    structure = Structure(Lattice.cubic(4), ["Sr", "Ti", "O", "O", "O"],
                          [[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    def record(mid, formula="Sr2Ti2O6", crystal=structure):
        return SimpleNamespace(material_id=mid, composition=Composition(formula),
                               formula_pretty=formula, structure=crystal, band_gap=0)
    docs = [record("z"), record("a"), record("dup"), record("dup"), record(None),
            record("bad", "SrTiO2"), record("lost", crystal=None),
            record("mismatch", "BaTiO3")]
    config = load_yaml_config(CONFIG_DIR / "data.yaml")
    dest = tmp_path / "snapshot"
    save_run(docs, config, dest, {"source": "synthetic test"})
    raw = dest / "data/raw"
    metadata = json.loads((raw / "query_metadata.json").read_text())
    assert metadata["accepted"] == 2
    assert metadata["fetched"] == 8
    assert metadata["rejections"] == dict(duplicate_id=2, missing_id=1,
        wrong_stoichiometry=1, missing_structure=1, structure_composition_mismatch=1)
    table = raw / "abo3_candidates_raw.csv"
    assert digest(table) == metadata["sha256"][table.name]
    with table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["material_id"] for r in rows] == ["a", "z"]
    assert rows[0]["band_gap"] == "0" and rows[0]["energy_above_hull"] == ""
    assert Structure.from_str(rows[0]["structure"], fmt="json") == structure
    assert json.loads(rows[0]["reduced_composition"]) == {"Sr": 1, "Ti": 1, "O": 3}
    with pytest.raises(FileExistsError):
        save_run([], config, dest, {})
