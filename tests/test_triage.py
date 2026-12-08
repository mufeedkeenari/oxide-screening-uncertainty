from copy import deepcopy

import pytest

from oxide_screening.ranking.triage import (
    CONFIG_DIR,
    DOMAIN_FEATURES,
    HULL,
    UNITS,
    prioritize,
    score,
    train_support,
)
from oxide_screening.utils.config import load_yaml_config


@pytest.fixture
def inputs():
    c = load_yaml_config(CONFIG_DIR / "ranking.yaml")
    chem = dict.fromkeys(DOMAIN_FEATURES, 1.0)
    chem.update(
        material_id="mock",
        formula_pretty="LaNiO3",
        A_element="La",
        B_element="Ni",
        warning_flags="",
        energy_above_hull=999,
    )
    train = [dict(chem, energy_above_hull=x) for x in (0.0, 0.4)]
    ref = train_support(train)
    ref["hull_training_spread_reference"] = {"mean": 0.01, "population_sd": 0.01}
    pred = {
        k: dict(predicted=0.05, spread=0.04, lower=-0.02, upper=0.12, observed=999.0)
        for k in UNITS
    }
    geom = dict(status="passes_network_screen", flags="")
    return chem, geom, pred, ref, c


def test_utility_uses_only_predicted_hull_with_train_reference(inputs):
    chem, geom, pred, ref, c = inputs
    row = score(*inputs)
    assert ref["hull_train_population_sd"] == pytest.approx(0.2)
    assert row["conservative_score"] == pytest.approx(-0.45)
    assert row["exploration_score"] == pytest.approx(-0.2)
    assert row["high_hull_spread"] and row["hull_spread_train_z"] == pytest.approx(3)
    pred["band_gap"]["predicted"] = -90
    pred[HULL]["observed"] = -1000
    chem[HULL] = -1000
    assert score(*inputs)["conservative_score"] == row["conservative_score"]
    pred[HULL]["predicted"] = -0.02
    assert score(*inputs)["utility_component"] == 0
    assert score(*inputs)["hull_mean_below_zero"]


def test_review_domain_and_spread_ordering(inputs):
    first = score(*inputs)
    alternate = deepcopy(inputs)
    alternate[0]["material_id"] = "other"
    alternate[2][HULL]["spread"] = 0.09
    high = score(*alternate)
    inputs[1]["status"] = "review"
    review = score(*inputs)
    inputs[0]["A_element"] = "X"
    outside = score(*inputs)
    ordered = prioritize([review, high, first, outside])
    assert ordered[0] is first and first["conservative_rank"] == 1
    assert high["exploration_rank"] == 1
    assert review["triage_group"] == "chemistry_or_network_review"
    assert review["conservative_rank"] == ""
    assert outside["triage_group"] == "outside_training_support"
    assert outside["exploration_rank"] == ""
    assert outside["domain_flags"] == "UNSEEN_A_element"


def test_unsupported_volume_and_undefined_z(inputs):
    inputs[0]["volume_per_atom"] = 5
    inputs[3]["hull_training_spread_reference"]["population_sd"] = 0
    row = score(*inputs)
    assert row["domain_flags"] == "OUTSIDE_TRAIN_RANGE_volume_per_atom"
    assert row["hull_spread_train_z"] is None


def test_invalid_prediction_aborts(inputs):
    inputs[2][HULL]["spread"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        score(*inputs)
