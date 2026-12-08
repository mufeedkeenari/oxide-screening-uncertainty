"""Offline checks for inference of formal descriptors and ID-level lineage."""

import csv
import json
import math

import pytest
from pymatgen.core import Element, Lattice, Structure

from oxide_screening.data.ingest import COLUMNS
from oxide_screening.descriptors.chemistry import DescriptorIssue, descriptors, radius
from oxide_screening.descriptors.composition import digest, run, volume_per_atom
from oxide_screening.utils.config import load_yaml_config
from oxide_screening.utils.paths import CONFIG_DIR


@pytest.fixture
def config():
    return load_yaml_config(CONFIG_DIR / "descriptors.yaml")


def test_site_inference_and_independent_values(config):
    for comp in ({"Ti": 1, "Sr": 1, "O": 3}, {"Sr": 1, "O": 3, "Ti": 1}):
        row = descriptors(comp, config)
        assert (row["A_element"], row["B_element"]) == ("Sr", "Ti")
        assert row["A_oxidation_state"] + row["B_oxidation_state"] == 6
        assert [row[k] for k in ("r_A", "r_B", "r_O")] == [1.44, 0.605, 1.40]
        assert row["tolerance_factor"] == pytest.approx(2.84 / (math.sqrt(2) * 2.005))
        assert row["octahedral_factor"] == pytest.approx(0.605 / 1.4)
        assert row["warning_flags"] == row["filter_reasons"] == ""


def test_charge_fallback_and_spin_average_are_traceable(config):
    row = descriptors({"Ni": 1, "O": 3, "La": 1}, config)
    assert row["B_element"] == "Ni" and row["B_oxidation_state"] == 3
    assert row["oxidation_state_source"] == "positive_fallback"
    assert row["r_B_source"] == "shannon_mean_over_spin"
    assert row["r_B"] == pytest.approx((0.56 + 0.60) / 2)
    assert json.loads(row["r_B_entries"]) == {"VI/High Spin": 0.60, "VI/Low Spin": 0.56}
    config["oxidation_states"]["allow_positive_fallback_states"] = False
    with pytest.raises(DescriptorIssue) as error:
        descriptors({"Ni": 1, "La": 1, "O": 3}, config)
    assert error.value.reason == "NO_CHARGE_NEUTRAL_PAIR"


@pytest.mark.parametrize(
    ("amounts", "reason"),
    [
        ({"Mn": 1, "Sn": 1, "O": 3}, "AMBIGUOUS_OXIDATION_PAIR"),
        ({"Fe": 1, "Co": 1, "O": 3}, "AMBIGUOUS_A_B_ASSIGNMENT"),
        ({"Ca": 1, "Mg": 1, "O": 3}, "NO_CHARGE_NEUTRAL_PAIR"),
        ({"Ca": 1, "Ti": 1, "O": 2}, "FORMULA_OUTSIDE_PARENT_ABO3"),
    ],
)
def test_held_cases(amounts, reason, config):
    with pytest.raises(DescriptorIssue) as error:
        descriptors(amounts, config)
    assert error.value.reason == reason


def test_radius_fallback_switches(config):
    policy = config["ionic_radii"]
    ion = (Element("Ni"), 2)
    r, method, entries = radius(ion, 12, policy)
    assert method == "shannon_mean_over_tabulated_CN_and_spin"
    assert r == pytest.approx(sum(json.loads(entries).values()) / 4)
    policy["allow_average_shannon_fallback"] = False
    _, method, entries = radius(ion, 12, policy)
    assert method == "mean_sign_matched_element_ionic_radii"
    assert all(int(k) > 0 for k in json.loads(entries))
    policy["allow_average_ionic_radius_fallback"] = False
    with pytest.raises(DescriptorIssue) as error:
        radius(ion, 12, policy)
    assert error.value.reason == "MISSING_RADIUS"


def test_chemistry_exclusion_and_numeric_warning(config):
    carbonate = descriptors({"Ca": 1, "C": 1, "O": 3}, config)
    assert carbonate["filter_reasons"] == "MOLECULAR_OXYANION_DOMAIN_EXCLUSION"
    assert "OCTAHEDRAL_FACTOR_OUTSIDE_CONFIGURED_RANGE" in carbonate["warning_flags"]
    config["descriptor_filters"]["tolerance_factor_max"] = 0.95
    titanate = descriptors({"Ca": 1, "Ti": 1, "O": 3}, config)
    assert titanate["filter_reasons"] == ""
    assert "TOLERANCE_FACTOR_OUTSIDE_CONFIGURED_RANGE" in titanate["warning_flags"]


def test_checksum_partition_and_recoverable_join(tmp_path):
    source = tmp_path / "ingestion"
    folder = source / "data/raw"
    folder.mkdir(parents=True)
    raw = folder / "abo3_candidates_raw.csv"
    with raw.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for i, (a, b) in enumerate(
            [("Sr", "Ti"), ("Sr", "Ti"), ("Ca", "C"), ("Mn", "Sn")]
        ):
            comp = {a: 1, b: 1, "O": 3}
            s = Structure(
                Lattice.cubic(4),
                [a, b, "O", "O", "O"],
                [
                    [0, 0, 0],
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, 0],
                    [0.5, 0, 0.5],
                    [0, 0.5, 0.5],
                ],
            )
            writer.writerow(
                dict(
                    material_id=f"mock-{i}",
                    formula_pretty=f"{a}{b}O3",
                    structure=s.to_json(),
                    composition=json.dumps(comp),
                    reduced_composition=json.dumps(comp),
                    band_gap=0,
                )
            )
    (folder / "query_metadata.json").write_text(
        json.dumps(
            dict(
                accepted=4, database_version="synthetic", sha256={raw.name: digest(raw)}
            )
        )
    )
    dest = tmp_path / "descriptors"
    meta = run(source, dest)
    assert (meta["described"], meta["retained"], meta["removed"], meta["failed"]) == (
        3,
        2,
        1,
        1,
    )
    assert meta["failure_reasons"] == {"AMBIGUOUS_OXIDATION_PAIR": 1}
    assert all(
        digest(dest / path) == sha for path, sha in meta["output_sha256"].items()
    )
    with (dest / "data/processed/abo3_filtered_perovskite_like.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["material_id"] for r in rows] == ["mock-0", "mock-1"]
    assert float(rows[0]["volume_per_atom"]) == pytest.approx(64 / 5)
    assert rows[0]["band_gap"] == "0" and rows[0]["energy_above_hull"] == ""
    with pytest.raises(FileExistsError):
        run(source, dest)
    raw.write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        run(source, tmp_path / "bad-output")
    assert not (tmp_path / "bad-output").exists()


def test_volume_requires_recoverable_matching_structure():
    with pytest.raises(DescriptorIssue) as error:
        volume_per_atom("", {"Sr": 1, "Ti": 1, "O": 3})
    assert error.value.reason == "STRUCTURE_MISSING_OR_UNREADABLE"
