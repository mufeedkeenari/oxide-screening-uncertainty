import numpy as np
import pandas as pd
import pytest

from oxide_screening.uncertainty.conformal import (
    LABEL_UNITS,
    MEMBERS,
    checked_rows,
    evaluate,
    half_width,
)


def example():
    records, predictions = [], []
    for g in range(13):
        for j in range(2):
            mid = f"m{g}.{j}"
            split = "train" if g == 0 else "validation" if g <= 10 else "test"
            key = dict(material_id=mid, chemistry_group=f"A{g}-Ni", split=split)
            value = float(g * j)
            records.append(
                dict(
                    **key,
                    A_element=f"A{g}",
                    B_element="Ni",
                    **dict.fromkeys(LABEL_UNITS, value),
                )
            )
            if split == "train":
                continue
            for target in LABEL_UNITS:
                predictions.append(
                    dict(
                        **key,
                        target=target,
                        observed=value,
                        **dict.fromkeys(MEMBERS, 0.0),
                        predicted=0.0,
                        spread=0.0,
                    )
                )
    data = pd.DataFrame(records)
    return (
        pd.DataFrame(predictions),
        data[["material_id", "chemistry_group", "split"]],
        data,
    )


def test_calibration_by_group_maximum_and_test_coverage():
    held = checked_rows(*example())
    intervals, groups, diagnostics = evaluate(held)
    all_targets = diagnostics.query("subset == 'all'")
    assert all_targets.quantile_rank.eq(10).all()
    assert all_targets.half_width.eq(10).all()
    assert (
        all_targets.test_groups.eq(2).all() and all_targets.groups_covered.eq(0).all()
    )
    assert (
        all_targets.test_materials.eq(4).all()
        and all_targets.materials_covered.eq(2).all()
    )
    assert all_targets.spearman_spread_abs_error.isna().all()
    assert all_targets.higher_spread_mae.isna().all()
    assert (
        groups.query("split == 'validation'")
        .groupby("target")
        .max_abs_error.max()
        .eq(10)
        .all()
    )
    assert intervals.split.eq("test").all()
    assert (intervals.upper - intervals.lower).eq(20).all()
    assert intervals.nickelate_b_site.all()
    held.loc[held.split.eq("test"), "abs_error"] = 1000
    assert evaluate(held)[2].half_width.eq(10).all()


def test_exact_finite_sample_rank_and_minimum_groups():
    assert half_width(np.arange(19)) == (17.0, 18)
    with pytest.raises(ValueError, match="nine calibration"):
        half_width(np.arange(8))
    with pytest.raises(ValueError, match="finite"):
        half_width([np.nan] * 10)


@pytest.mark.parametrize(
    "corruption", ["spread", "mean", "label", "id", "target", "overlap", "missing"]
)
def test_verify_ensemble_and_heldout_alignment(corruption):
    pred, splits, data = example()
    if corruption == "spread":
        pred.loc[0, "spread"] = -1
    if corruption == "mean":
        pred.loc[0, MEMBERS[0]] = 1
    if corruption == "label":
        pred.loc[0, "observed"] = 3
    if corruption == "id":
        pred.loc[0, "material_id"] = "unknown"
    if corruption == "target":
        pred = pd.concat([pred, pred.iloc[[0]]], ignore_index=True)
    if corruption == "overlap":
        splits.loc[2, "split"] = "test"
    if corruption == "missing":
        pred = pred.iloc[1:]
    with pytest.raises(ValueError):
        checked_rows(pred, splits, data)
