import json

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from oxide_screening.models import baselines as base


def make_inputs(tmp_path, monkeypatch):
    desc, geom = tmp_path / "desc", tmp_path / "geom"
    (desc / "reports").mkdir(parents=True)
    geom.mkdir()
    cfg = base.load_yaml_config(base.CONFIG_DIR / "training.yaml")
    for model in ("random_forest", "gradient_boosting"):
        cfg["models"][model]["n_estimators"] = 3
    (tmp_path / "training.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(base, "CONFIG_DIR", tmp_path)
    d_rows, g_rows = [], []
    cations = ["Ca", "Ba", "Sr", "Mg", "Cd", "Zn", "Mn", "Fe", "Co", "Ni"]
    for i in range(13):
        ident = {
            "material_id": f"sample-{i}",
            "A_element": cations[i % 10],
            "B_element": "Ti",
        }
        if i == 10:
            ident["A_element"], ident["B_element"] = (
                ident["B_element"],
                ident["A_element"],
            )
        d_rows.append(
            {
                **ident,
                "formula_pretty": cations[i % 10] + "TiO3",
                **dict.fromkeys(cfg["features"]["composition_descriptors"], i + 1),
                **dict.fromkeys(cfg["targets"], i / 3 if i != 12 else ""),
            }
        )
        g_rows.append(
            {
                **ident,
                "status": "passes_network_screen" if i != 11 else "review",
                **dict.fromkeys(base.GEOMETRY_COLUMNS.values(), 2.5),
                "bo_bonds": 6,
                "b_sites": 1,
            }
        )
    retained = desc / "retained.csv"
    geometry = geom / "geometry.csv"
    pd.DataFrame(d_rows).to_csv(retained, index=False)
    pd.DataFrame(g_rows[::-1]).to_csv(geometry, index=False)
    (desc / "reports/descriptor_metadata.json").write_text(
        json.dumps(
            {
                "raw_csv_sha256": "source",
                "config": {"outputs": {"filtered_csv": "retained.csv"}},
                "output_sha256": {"retained.csv": base.digest(retained)},
            }
        )
    )
    (geom / "geometry_metadata.json").write_text(
        json.dumps(
            {
                "raw_sha256": "source",
                "retained_sha256": base.digest(retained),
                "geometry_sha256": base.digest(geometry),
            }
        )
    )
    return desc, geom, cfg


def test_model_artifacts_share_heldout_chemistries(tmp_path, monkeypatch):
    desc, geom, cfg = make_inputs(tmp_path, monkeypatch)
    out = tmp_path / "baseline"
    manifest = base.run(desc, geom, out)
    assert manifest["cohort_rows"] == 11
    assert manifest["groups"] == 10
    assert "volume_per_atom" not in manifest["feature_sets"]["composition"]
    assert "volume_per_atom" in manifest["feature_sets"]["composition_geometry"]
    assert all(
        not set(fs).intersection(cfg["targets"])
        for fs in manifest["feature_sets"].values()
    )
    splits = pd.read_csv(out / "splits.csv", index_col="material_id")
    assert splits.loc["sample-0", "split"] == splits.loc["sample-10", "split"]
    assert splits.groupby("chemistry_group").split.nunique().max() == 1
    assert splits.groupby("split").chemistry_group.nunique().to_dict() == {
        "train": 6,
        "validation": 2,
        "test": 2,
    }
    shuffled = splits.chemistry_group.sample(frac=1, random_state=9)
    assert (
        base.split_groups(shuffled, cfg).sort_index().equals(splits.split.sort_index())
    )
    excluded = pd.read_csv(out / "excluded.csv", index_col="material_id")
    assert set(excluded.index) == {"sample-11", "sample-12"}
    pred = pd.read_csv(out / "artifacts/metrics/predictions.csv")
    test = pred.query("split == 'test' and target == 'band_gap'")
    assert (
        test.groupby(["model", "features"])
        .material_id.agg(set)
        .map(lambda ids: ids == set(splits.index[splits.split.eq("test")]))
        .all()
    )
    rows, *_ = base.load_cohort(desc, geom, cfg)
    features = manifest["feature_sets"]["composition"]
    ridge = joblib.load(out / "artifacts/models/composition__band_gap__ridge.joblib")
    assert np.allclose(
        ridge[0].mean_, rows.loc[splits.split.eq("train"), features].mean()
    )
    expect = test.query("features == 'composition' and model == 'ridge'")
    assert np.allclose(
        ridge.predict(rows.loc[expect.material_id, features]), expect.predicted
    )
    scores = pd.read_csv(out / "artifacts/metrics/metrics.csv")
    assert len(scores) == 2 * 4 * 3 * 2
    subset = scores.query(
        "features == 'composition' and target == 'band_gap' "
        "and model == 'ridge' and split == 'test'"
    ).iloc[0]
    assert subset.mae == pytest.approx(
        (expect.predicted - expect.observed).abs().mean()
    )
    assert len(list((out / "artifacts/models").glob("*.joblib"))) == 24
    with pytest.raises(FileExistsError):
        base.run(desc, geom, out)


def test_reject_modified_inputs_and_label_features(tmp_path, monkeypatch):
    desc, geom, cfg = make_inputs(tmp_path, monkeypatch)
    cfg["features"]["composition_descriptors"].append("formation_energy_per_atom")
    with pytest.raises(ValueError, match="unsupported"):
        base.feature_sets(cfg)
    with (geom / "geometry.csv").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="hashes"):
        base.run(desc, geom, tmp_path / "out")
