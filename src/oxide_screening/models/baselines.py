"""Fit tabular baselines on a fixed chemistry-grouped, network-screened cohort."""

import argparse
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oxide_screening.data.audit import LABEL_UNITS
from oxide_screening.descriptors.composition import digest
from oxide_screening.utils.config import load_yaml_config
from oxide_screening.utils.paths import CONFIG_DIR

CHEMISTRY_FEATURES = {
    "A_oxidation_state",
    "B_oxidation_state",
    "r_A",
    "r_B",
    "r_O",
    "tolerance_factor",
    "octahedral_factor",
}
GEOMETRY_COLUMNS = {
    "B_O_distance_mean": "mean_bo_angstrom",
    "B_O_distance_std": "population_sd_bo_angstrom",
    "B_O_B_angle_mean": "mean_bob_degrees",
    "octahedral_tilt_proxy": "tilt_proxy_degrees",
}


def feature_sets(config):
    """Use explicit predictor allowlists. Volume per atom requires a structure."""
    composition = config["features"]["composition_descriptors"]
    structural = config["features"]["structural_descriptors"]
    chemistry = [col for col in composition if col != "volume_per_atom"]
    augmented = [*composition, *structural]
    if (
        not set(chemistry) <= CHEMISTRY_FEATURES
        or not chemistry
        or not set(structural) <= {*GEOMETRY_COLUMNS, "B_O_coordination_mean"}
        or len(set(augmented)) != len(augmented)
    ):
        raise ValueError("unsupported or duplicate predictor in training config")
    return {"composition": chemistry, "composition_geometry": augmented}


def load_cohort(descriptor_run, geometry_run, config):
    """Verify upstream hashes and IDs. Keep complete cases common to all targets."""
    descriptor_meta = descriptor_run / "reports/descriptor_metadata.json"
    geometry_meta = geometry_run / "geometry_metadata.json"
    descriptor_info = json.loads(descriptor_meta.read_text(encoding="utf8"))
    geometry_info = json.loads(geometry_meta.read_text(encoding="utf8"))
    relative = descriptor_info["config"]["outputs"]["filtered_csv"]
    retained, geometry = descriptor_run / relative, geometry_run / "geometry.csv"
    hashes = {
        p.name: digest(p) for p in (descriptor_meta, geometry_meta, retained, geometry)
    }
    if (
        hashes[retained.name] != descriptor_info["output_sha256"][relative]
        or hashes[retained.name] != geometry_info["retained_sha256"]
        or hashes[geometry.name] != geometry_info["geometry_sha256"]
        or descriptor_info["raw_csv_sha256"] != geometry_info["raw_sha256"]
    ):
        raise ValueError("input tables or manifests disagree on source hashes")
    rows, geom = [
        pd.read_csv(p, dtype=str, keep_default_na=False).set_index("material_id")
        for p in (retained, geometry)
    ]
    if (
        not rows.index.is_unique
        or not geom.index.is_unique
        or "" in rows.index
        or set(rows.index) != set(geom.index)
    ):
        raise ValueError(
            "material ID coverage differs between descriptor and geometry tables"
        )
    geom = geom.loc[rows.index]
    if not rows[["A_element", "B_element"]].equals(geom[["A_element", "B_element"]]):
        raise ValueError(
            "site assignments differ between descriptor and geometry tables"
        )
    if set(config["targets"]) != set(LABEL_UNITS) or len(config["targets"]) != 3:
        raise ValueError("expected the three Materials Project target columns")
    excluded = pd.Series("", index=rows.index, dtype=str)
    passed = geom.status.eq("passes_network_screen")
    excluded.loc[~passed] = "geometry:" + geom.loc[~passed, "status"]
    rows = rows.loc[passed].copy().sort_index()
    geom = geom.loc[rows.index]
    for target, column in GEOMETRY_COLUMNS.items():
        rows[target] = geom[column]
    rows["B_O_coordination_mean"] = pd.to_numeric(geom.bo_bonds) / pd.to_numeric(
        geom.b_sites
    )
    cols = feature_sets(config)["composition_geometry"] + config["targets"]
    rows[cols] = rows[cols].apply(pd.to_numeric, errors="raise")
    for mid, invalid in (~np.isfinite(rows[cols])).iterrows():
        if invalid.any():
            excluded.loc[mid] = "incomplete:" + ",".join(invalid.index[invalid])
    excluded = excluded[excluded.ne("")].sort_index().rename("reason")
    rows = rows.loc[~rows.index.isin(excluded.index)].copy()
    rows["chemistry_group"] = [
        "-".join(sorted(pair))
        for pair in rows[["A_element", "B_element"]].itertuples(index=False, name=None)
    ]
    return rows, excluded, hashes, descriptor_info.get("database_version")


def split_groups(groups, config):
    """Shuffle sorted chemistry groups once and apportion fractions of the total."""
    unique = np.array(sorted(set(groups)))
    size = len(unique)
    if size < 3:
        raise ValueError(
            "at least three distinct cation pairs are needed for three splits"
        )
    vf, tf = (config["split"][k] for k in ("validation_size", "test_size"))
    if vf <= 0 or tf <= 0 or vf + tf >= 1:
        raise ValueError("invalid train/validation/test fractions")
    n_valid = max(1, round(size * vf))
    n_test = max(1, round(size * tf))
    if size - n_valid - n_test < 1:
        raise ValueError("configured split would leave no training groups")
    shuffled = np.random.default_rng(config["random_seed"]).permutation(unique)
    labels = (
        ["test"] * n_test
        + ["validation"] * n_valid
        + ["train"] * (size - n_test - n_valid)
    )
    return groups.map(dict(zip(shuffled, labels, strict=True)))


def estimators(config):
    params = config["models"]
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(**params["ridge"])),
        "random_forest": RandomForestRegressor(**params["random_forest"]),
        "gradient_boosting": GradientBoostingRegressor(**params["gradient_boosting"]),
    }


def fit_and_score(rows, config, stage):
    features = feature_sets(config)
    paths = config["outputs"]
    model_dir = stage / paths["models_dir"]
    model_dir.mkdir(parents=True)
    metrics, predictions = [], []
    train = rows.loc[rows.split.eq("train")]
    for arm, names in features.items():
        for target in config["targets"]:
            for model_name, model in estimators(config).items():
                model.fit(train[names], train[target])
                name = f"{arm}__{target}__{model_name}.joblib"
                joblib.dump(model, model_dir / name, compress=3)
                for split in ("validation", "test"):
                    test = rows.loc[rows.split.eq(split)]
                    y = test[target]
                    pred = model.predict(test[names])
                    key = dict(
                        features=arm, model=model_name, target=target, split=split
                    )
                    metrics.append(
                        dict(
                            **key,
                            rows=len(y),
                            groups=test.chemistry_group.nunique(),
                            units=LABEL_UNITS[target],
                            mae=mean_absolute_error(y, pred),
                            rmse=float(np.sqrt(mean_squared_error(y, pred))),
                            r2=r2_score(y, pred) if y.nunique() > 1 else None,
                        )
                    )
                    predictions.append(
                        pd.DataFrame(
                            {
                                **key,
                                "material_id": test.index,
                                "chemistry_group": test.chemistry_group.values,
                                "observed": y.values,
                                "predicted": pred,
                            }
                        )
                    )
    metrics_dir = stage / paths["metrics_dir"]
    metrics_dir.mkdir(parents=True)
    pd.concat(predictions, ignore_index=True).to_csv(
        metrics_dir / "predictions.csv", index=False
    )
    scores = pd.DataFrame(metrics)
    scores.to_csv(metrics_dir / "metrics.csv", index=False)
    return scores


def write_report(stage, rows, excluded, scores, config):
    counts = rows.groupby("split")[["chemistry_group"]].nunique()
    counts["materials"] = rows.groupby("split").size()
    text = [
        "# Parent-oxide baseline evaluation",
        "",
        f"The cohort has {len(rows)} complete parent structures passing the periodic "
        f"network screen. {len(excluded)} other retained rows appear in "
        "`excluded.csv`. Each split holds out entire unordered cation pairs.",
        "",
        "| Split | Cation pairs | Materials |",
        "| --- | ---: | ---: |",
        *[
            f"| {s} | {r.chemistry_group} | {r.materials} |"
            for s, r in counts.iterrows()
        ],
        "",
        "Both feature sets use the same materials for every target. The augmented "
        "set includes volume per atom and local geometry. MAE and RMSE weight each "
        "material equally. Ridge standardization uses training rows. Tree models use "
        "the training features directly. The dummy predicts the training mean.",
        "",
        "## Validation-selected models evaluated on the test split",
        "",
        "For each feature set and target, the model with the lowest validation "
        "MAE is selected, with model name breaking ties. All held-out predictions "
        "and both splits’ metrics are saved in the metrics directory.",
        "",
        "| Target | Features | Model | MAE | RMSE | R² | Error units |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    best = (
        scores[scores.split.eq("validation")]
        .sort_values(["mae", "model"])
        .drop_duplicates(["target", "features"])
    )
    chosen = scores[scores.split.eq("test")].merge(
        best[["target", "features", "model"]]
    )
    for r in chosen.itertuples():
        r2 = f"{r.r2:.4f}" if pd.notna(r.r2) else "undefined"
        text.append(
            f"| {r.target} | {r.features} | {r.model} | {r.mae:.4f} | "
            f"{r.rmse:.4f} | {r2} | {r.units} |"
        )
    text += [
        "",
        "These scores estimate database-label error on held-out cation pairs "
        "within the measured screening cohort. Coverage is conditional on the "
        "chemistry and geometry screens. A single split gives no estimate of "
        "variation across alternative splits.",
        "",
    ]
    report = stage / config["outputs"]["evaluation_report"]
    report.parent.mkdir(parents=True)
    report.write_text("\n".join(text), encoding="utf8")


def run(descriptor_run, geometry_run, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    config_path = CONFIG_DIR / "training.yaml"
    config = load_yaml_config(config_path)
    rows, excluded, hashes, db = load_cohort(
        Path(descriptor_run), Path(geometry_run), config
    )
    rows["split"] = split_groups(rows.chemistry_group, config)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "run"
        stage.mkdir()
        rows[["formula_pretty", "chemistry_group", "split"]].to_csv(
            stage / "splits.csv"
        )
        excluded.to_csv(stage / "excluded.csv")
        scores = fit_and_score(rows, config, stage)
        write_report(stage, rows, excluded, scores, config)
        meta = dict(
            input_sha256=hashes,
            config=config,
            feature_sets=feature_sets(config),
            geometry_sources={
                **GEOMETRY_COLUMNS,
                "B_O_coordination_mean": "bo_bonds / b_sites",
            },
            database_version=db,
            retained_inputs=len(rows) + len(excluded),
            cohort_rows=len(rows),
            groups=rows.chemistry_group.nunique(),
            excluded_by_reason=excluded.value_counts().to_dict(),
            training_yaml_sha256=digest(config_path),
            module_sha256=digest(Path(__file__)),
            versions={
                k: version(k) for k in ("scikit-learn", "numpy", "pandas", "joblib")
            },
            outputs_sha256={
                p.relative_to(stage).as_posix(): digest(p)
                for p in stage.rglob("*")
                if p.is_file()
            },
        )
        (stage / "baseline_metadata.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False), encoding="utf8"
        )
        stage.rename(destination)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("descriptor_run", "geometry_run", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    metadata = run(args.descriptor_run, args.geometry_run, args.destination)
    print(
        f"{metadata['cohort_rows']} materials in {metadata['groups']} chemistry groups"
    )


if __name__ == "__main__":
    main()
