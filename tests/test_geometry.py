import csv
import json

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from oxide_screening.descriptors.geometry import (
    measure,
    run,
    sha256,
    translation_lattice,
)


def cubic():
    return Structure(
        Lattice.cubic(4),
        ["Sr", "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )


@pytest.mark.parametrize("supercell", [(1, 1, 1), (2, 3, 1)])
def test_ideal_periodic_network(supercell):
    """A physical B neighbor may be an image of the very same basis site."""
    crystal = cubic() * supercell
    crystal.translate_sites(range(len(crystal)), [0.67, 0.81, 0.24], to_unit_cell=True)
    result = measure(crystal, "Sr", "Ti")
    assert result["status"] == "passes_network_screen"
    assert result["bo_bonds"] == 6 * np.prod(supercell)
    assert result["bob_bridges"] == 3 * np.prod(supercell)
    assert result["mean_bo_angstrom"] == pytest.approx(2)
    assert result["population_sd_bo_angstrom"] == pytest.approx(0, abs=1e-12)
    assert result["mean_bob_degrees"] == pytest.approx(180)
    assert result["tilt_proxy_degrees"] == pytest.approx(0, abs=1e-6)
    assert result["min_translation_rank"] == 3


def test_periodic_bridge_angle():
    """Offset one oxygen perpendicular to a B–O–B line crossing the cell boundary."""
    crystal = cubic()
    crystal.translate_sites([2], [0, 0.05, 0])
    result = measure(crystal, "Sr", "Ti")
    bent_angle = float(2 * np.degrees(np.arctan(2 / 0.2)))
    expected = (360 + bent_angle) / 3
    assert result["mean_bob_degrees"] == pytest.approx(expected)
    assert result["tilt_proxy_degrees"] == pytest.approx((180 - expected) / 2)


def test_face_sharing_column():
    """A face-sharing chain has six oxygen neighbors and a one-dimensional B network."""
    lattice = Lattice.orthorhombic(8, 8, 2.8)
    coords = [[0, 0, 0], [4, 4, 0]]
    for theta in [0, 2 * np.pi / 3, 4 * np.pi / 3]:
        coords.append([4 + 1.4 * np.cos(theta), 4 + 1.4 * np.sin(theta), 1.4])
    crystal = Structure(
        lattice, ["Sr", "Ti", "O", "O", "O"], coords, coords_are_cartesian=True
    )
    result = measure(crystal, "Sr", "Ti")
    assert result["fraction_six_coordinate_b"] == result["fraction_two_b_oxygen"] == 1
    assert result["status"] == "review"
    assert result["multiply_bridged_b_pairs"] == 1
    assert result["max_translation_rank"] == 1


def test_no_bridges():
    crystal = cubic()
    crystal.scale_lattice(1000)
    result = measure(crystal, "Sr", "Ti")
    assert result["min_b_oxygen_coordination"] == 0
    assert result["mean_bob_degrees"] is result["tilt_proxy_degrees"] is None
    assert result["mean_bo_angstrom"] is None


def test_interpenetrating_quotient_component():
    """A full-rank index-two sublattice still has two disconnected infinite nets."""
    assert translation_lattice(np.diag([2, 1, 1])) == (3, False)


def test_artifact_lineage_and_missing_structure(tmp_path):
    raw = tmp_path / "ingest/data/raw/abo3_candidates_raw.csv"
    retained = tmp_path / "desc/data/processed/abo3_filtered_perovskite_like.csv"
    metadata = tmp_path / "desc/reports/descriptor_metadata.json"
    for path in [raw, retained, metadata]:
        path.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows([["material_id", "structure"], ["sample1", cubic().to_json()]])
    retained.write_text(
        "material_id,A_element,B_element\nsample1,Sr,Ti\nsample2,Sr,Ti\n"
    )
    metadata.write_text(
        json.dumps(
            {
                "raw_csv_sha256": sha256(raw),
                "output_sha256": {
                    retained.relative_to(tmp_path / "desc").as_posix(): sha256(retained)
                },
            }
        )
    )
    output = tmp_path / "result"
    report = run(tmp_path / "ingest", tmp_path / "desc", output)
    assert report["status_counts"] == {"passes_network_screen": 1, "unresolved": 1}
    with (output / "geometry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["material_id"] for r in rows] == ["sample1", "sample2"]
    assert rows[1]["flags"] == "missing_source_id"
    assert rows[1]["tilt_proxy_degrees"] == ""
    raw.write_text("")
    with pytest.raises(ValueError, match="source"):
        run(tmp_path / "ingest", tmp_path / "desc", tmp_path / "tampered")
