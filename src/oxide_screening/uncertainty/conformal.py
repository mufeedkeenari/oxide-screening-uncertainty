"""Calibrate fixed ensemble predictions using one maximum residual per chemistry."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from oxide_screening.data.audit import LABEL_UNITS
from oxide_screening.descriptors.composition import digest

MEMBERS = ["member_42", "member_43", "member_44"]
ROLES = {"train", "validation", "test"}


def half_width(scores):
    """90% split-conformal order statistic with the finite-sample correction."""
    values = np.asarray(scores, dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("calibration needs a finite nonnegative score per group")
    # ceil(9*(n+1)/10), evaluated using integers.
    rank = (9 * (len(values) + 1) + 9) // 10
    if rank > len(values):
        raise ValueError("fewer than nine calibration groups; no finite 90% interval")
    return float(np.partition(values, rank - 1)[rank - 1]), rank


def checked_rows(pred, splits, descriptors):
    """Validate the model inputs against the split manifest and source labels."""
    splits = splits.set_index("material_id")
    if (
        splits.empty
        or set(splits.split) != ROLES
        or not splits.index.is_unique
        or splits.index.hasnans
        or splits.chemistry_group.isna().any()
        or splits.groupby("chemistry_group").split.nunique().max() != 1
    ):
        raise ValueError(
            "split manifest has overlapping or incomplete chemistry groups"
        )
    descriptors = descriptors.set_index("material_id")
    if (
        not descriptors.index.is_unique
        or not splits.index.isin(descriptors.index).all()
    ):
        raise ValueError("split material missing from descriptor table")
    chemistry = descriptors.loc[splits.index, ["A_element", "B_element"]].itertuples(
        index=False, name=None
    )
    if [
        "-".join(sorted(pair)) for pair in chemistry
    ] != splits.chemistry_group.tolist():
        raise ValueError("split chemistry groups disagree with unordered cation pairs")
    if (
        pred.duplicated(["material_id", "target"]).any()
        or not pred.material_id.isin(splits.index).all()
        or not pred.target.isin(LABEL_UNITS).all()
    ):
        raise ValueError("unexpected or duplicate prediction rows")
    matched = splits.loc[pred.material_id]
    for column in ("split", "chemistry_group"):
        if not np.array_equal(matched[column].values, pred[column].values):
            raise ValueError(f"prediction {column} differs from split manifest")
    held = pred.loc[pred.split.isin(["validation", "test"])].copy()
    expected_rows = splits.split.ne("train").sum() * len(LABEL_UNITS)
    if len(held) != expected_rows:
        raise ValueError("incomplete held-out material/target prediction grid")
    numeric = [*MEMBERS, "observed", "predicted", "spread"]
    held[numeric] = held[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(held[numeric]).all().all() or held.spread.lt(0).any():
        raise ValueError("non-finite predictions, labels, or invalid spread")
    values = held[MEMBERS].to_numpy()
    if not np.allclose(
        held.predicted, values.mean(axis=1), rtol=1e-5, atol=1e-6
    ) or not np.allclose(held.spread, values.std(axis=1), rtol=1e-5, atol=1e-6):
        raise ValueError("ensemble summary disagrees with member predictions")
    for target, group in held.groupby("target"):
        if not np.allclose(
            group.observed,
            descriptors.loc[group.material_id, target],
            rtol=1e-6,
            atol=1e-6,
        ):
            raise ValueError(f"observed {target} differs from descriptor labels")
    held["nickelate_b_site"] = (
        descriptors.loc[held.material_id, "B_element"].eq("Ni").values
    )
    held["abs_error"] = (held.observed - held.predicted).abs()
    return held.sort_values(["target", "split", "material_id"])


def evaluate(held):
    """Keep calibration separate from test metrics and descriptive spread checks."""
    intervals, groups, diagnostics = [], [], []
    for target, rows in held.groupby("target"):
        validation = rows.loc[rows.split.eq("validation")]
        test = rows.loc[rows.split.eq("test")].copy()
        maxima = (
            rows.groupby(["split", "chemistry_group"])
            .agg(max_abs_error=("abs_error", "max"), materials=("material_id", "size"))
            .reset_index()
        )
        cal = maxima[maxima.split.eq("validation")]
        q, rank = half_width(cal.max_abs_error)
        # Residual comparison avoids boundary-rounding differences in closed intervals.
        test["half_width"] = q
        test["lower"], test["upper"] = test.predicted - q, test.predicted + q
        test["covered"] = test.abs_error.le(q)
        maxima["target"] = target
        maxima["covered"] = maxima.max_abs_error.le(q)
        groups.append(maxima)
        intervals.append(test.drop(columns=MEMBERS))
        threshold = float(validation.spread.median())
        for subset, frame in [
            ("all", test),
            ("nickelate_b_site", test[test.nickelate_b_site]),
        ]:
            complete = frame.groupby("chemistry_group").covered.all()
            high = frame.spread.gt(threshold)
            # Ties receive average ranks. Constant inputs have undefined correlation.
            rho = (
                frame.abs_error.rank().corr(frame.spread.rank())
                if frame.abs_error.nunique() > 1 and frame.spread.nunique() > 1
                else None
            )
            diagnostics.append(
                dict(
                    target=target,
                    subset=subset,
                    units=LABEL_UNITS[target],
                    calibration_groups=len(cal),
                    quantile_rank=rank,
                    calibration_materials=len(validation),
                    half_width=q,
                    full_width=2 * q,
                    test_groups=len(complete),
                    groups_covered=int(complete.sum()),
                    group_coverage=complete.mean(),
                    test_materials=len(frame),
                    materials_covered=int(frame.covered.sum()),
                    material_coverage=frame.covered.mean(),
                    mae=frame.abs_error.mean(),
                    mean_spread=frame.spread.mean(),
                    spearman_spread_abs_error=rho,
                    validation_median_spread=threshold,
                    lower_spread_materials=int((~high).sum()),
                    lower_spread_mae=frame.loc[~high, "abs_error"].mean(),
                    higher_spread_materials=int(high.sum()),
                    higher_spread_mae=frame.loc[high, "abs_error"].mean(),
                )
            )
    return pd.concat(intervals), pd.concat(groups), pd.DataFrame(diagnostics)


def render_report(diagnostics):
    lines = [
        "# Held-out ensemble uncertainty",
        "",
        "Each target uses one score per validation cation pair, the largest "
        "absolute residual among its polymorphs. The half-width is the order statistic "
        "at ceil(0.90 × (number of calibration groups + 1)). Every test material gets "
        "the ensemble mean ± that half-width. Each target is calibrated separately.",
        "",
        "| Target | Units | Half-width | Test groups covered | Materials covered | "
        "MAE | Mean ensemble SD | Spread–error Spearman ρ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in diagnostics.query("subset == 'all'").itertuples():
        rho = (
            f"{r.spearman_spread_abs_error:.3f}"
            if pd.notna(r.spearman_spread_abs_error)
            else "undefined"
        )
        lines.append(
            f"| {r.target} | {r.units} | {r.half_width:.4f} | "
            f"{r.groups_covered}/{r.test_groups} | "
            f"{r.materials_covered}/{r.test_materials} | {r.mae:.4f} | "
            f"{r.mean_spread:.4f} | {rho} |"
        )
    ni = diagnostics.query("subset == 'nickelate_b_site'").iloc[0]
    lines.extend(
        [
            "",
            f"The test set has {ni.test_materials} materials with an inferred Ni "
            f"B site across {ni.test_groups} cation pairs. The subgroup counts "
            "and coverages in `diagnostics.csv` use the common calibration groups.",
            "",
            "Spread is the population standard deviation of member predictions. "
            "The validation median separates the lower and higher spread bins. "
            "The test MAE and counts for each bin are in `diagnostics.csv`. "
            "Empty bins and undefined correlations are blank.",
            "",
            "The nominal 90% concerns all observed polymorphs of a new exchangeable "
            "group for one target. It requires a predictor fitted independently "
            "of calibration and test. These intervals target Materials Project "
            "labels on the structurally screened cohort. Transfer to doped, reduced, "
            "or otherwise shifted chemistries requires new evidence. Wide intervals "
            "can cover most materials and still offer little resolution for ranking.",
            "",
        ]
    )
    return "\n".join(lines)


def run(descriptor_run, baseline_run, graph_run, destination):
    if destination.exists():
        raise FileExistsError(destination)
    bm = baseline_run / "baseline_metadata.json"
    gm = graph_run / "graph_metadata.json"
    dm = descriptor_run / "reports/descriptor_metadata.json"
    baseline, graph, desc = [
        json.loads(p.read_text(encoding="utf8")) for p in (bm, gm, dm)
    ]
    relative = desc["config"]["outputs"]["filtered_csv"]
    desc_csv = descriptor_run / relative
    splits, pred = baseline_run / "splits.csv", graph_run / "predictions.csv"
    hashes = dict(
        graph_predictions=digest(pred),
        baseline_splits=digest(splits),
        descriptor_table=digest(desc_csv),
        graph_manifest=digest(gm),
        baseline_manifest=digest(bm),
        descriptor_manifest=digest(dm),
    )
    if (
        hashes["graph_predictions"] != graph["output_sha256"]["predictions.csv"]
        or hashes["baseline_splits"] != graph["inputs_sha256"]["splits.csv"]
        or hashes["baseline_manifest"] != graph["inputs_sha256"][bm.name]
        or hashes["baseline_splits"] != baseline["outputs_sha256"]["splits.csv"]
        or hashes["descriptor_table"] != baseline["input_sha256"][desc_csv.name]
        or hashes["descriptor_table"] != desc["output_sha256"][relative]
    ):
        raise ValueError("input hash mismatch")
    held = checked_rows(pd.read_csv(pred), pd.read_csv(splits), pd.read_csv(desc_csv))
    intervals, groups, diagnostics = evaluate(held)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        for name, frame in [
            ("intervals", intervals),
            ("group_scores", groups),
            ("diagnostics", diagnostics),
        ]:
            frame.to_csv(stage / f"{name}.csv", index=False)
        (stage / "report.md").write_text(render_report(diagnostics), encoding="utf8")
        meta = dict(
            confidence_level=0.9,
            units=LABEL_UNITS,
            members=MEMBERS,
            calibration="validation chemistry-group maxima of absolute errors",
            half_width_by_target=diagnostics.query("subset == 'all'")
            .set_index("target")
            .half_width.to_dict(),
            input_sha256=hashes,
            module_sha256=digest(Path(__file__)),
            output_sha256={p.name: digest(p) for p in stage.iterdir()},
        )
        (stage / "uncertainty_metadata.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False), encoding="utf8"
        )
        stage.rename(destination)
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("descriptor_run", "baseline_run", "graph_run", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(
        run(args.descriptor_run, args.baseline_run, args.graph_run, args.destination)
        .query("subset == 'all'")[
            ["target", "half_width", "group_coverage", "material_coverage"]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
