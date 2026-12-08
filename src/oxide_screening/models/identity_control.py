"""Repeat the fixed graph ensemble training with only center-element channels active."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from oxide_screening.data.audit import LABEL_UNITS
from oxide_screening.descriptors.composition import digest
from oxide_screening.models import graph


def center_only(matrix):
    """Retain the original tensor shape, center one-hot and Z/100 channels."""
    result = matrix.copy()
    result.data[result.indices >= graph.SPECIES_WIDTH] = 0
    result.eliminate_zeros()
    return result


def run(ingest, geometry, baseline, graph_run, destination):
    if destination.exists():
        raise FileExistsError(destination)
    splits, graphs, labels, targets, meta = graph.load_graphs(
        ingest, geometry, baseline
    )
    meta_file = graph_run / "graph_metadata.json"
    reference = json.loads(meta_file.read_text())
    reference_file = graph_run / "predictions.csv"
    if (
        reference["output_sha256"]["predictions.csv"] != digest(reference_file)
        or reference["inputs_sha256"] != meta["inputs_sha256"]
        or reference["graph_input_sha256"] != meta["graph_input_sha256"]
        or reference["module_sha256"] != digest(Path(graph.__file__))
    ):
        raise ValueError(
            "full graph run and control differ in graph inputs or implementation"
        )
    held = splits[splits.split != "train"]
    train_ids = splits.index[splits.split == "train"]
    train_graphs = [center_only(graphs[i]) for i in train_ids]
    train_labels = np.array([labels[i] for i in train_ids])
    held_graphs = graph.graph_batch([center_only(graphs[i]) for i in held.index])
    true = np.array([labels[i] for i in held.index])
    seeds = tuple(reference["seeds"])
    if seeds != graph.SEEDS:
        raise ValueError("ensemble seeds differ")
    ref = pd.read_csv(reference_file).set_index(["material_id", "target"])
    if not ref.index.is_unique or len(ref) != len(held) * len(targets):
        raise ValueError("unexpected reference prediction coverage")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=destination.parent) as tmp,
        threadpool_limits(limits=1),
    ):
        stage = Path(tmp) / "control"
        stage.mkdir()
        members = []
        for seed in seeds:
            params, mean, scale = graph.fit(train_graphs, train_labels, seed)
            artifact = stage / f"member_{seed}.npz"
            np.savez_compressed(
                artifact, **params, target_mean=mean, target_scale=scale
            )
            with np.load(artifact, allow_pickle=False) as model:
                members.append(
                    graph.network(model, held_graphs) * model["target_scale"]
                    + model["target_mean"]
                )
        ensemble = np.mean(members, axis=0)
        metrics, predictions = [], []
        for j, target in enumerate(targets):
            compare = ref.xs(target, level="target").loc[held.index]
            if not np.allclose(
                compare.observed, true[:, j], rtol=1e-12, atol=1e-12
            ) or not compare[["split", "chemistry_group"]].equals(
                held[["split", "chemistry_group"]]
            ):
                raise ValueError("held-out observations or chemistry groups differ")
            table = compare[["chemistry_group", "split", "observed"]].copy()
            table["target"] = target
            table["periodic_predicted"] = compare["predicted"]
            table["identity_predicted"] = ensemble[:, j]
            for seed, predicted in zip(seeds, members, strict=True):
                table[f"identity_member_{seed}"] = predicted[:, j]
            predictions.append(table)
            for split, frame in table.groupby("split"):
                periodic = (frame.periodic_predicted - frame.observed).abs().mean()
                identity = (frame.identity_predicted - frame.observed).abs().mean()
                metrics.append(
                    dict(
                        split=split,
                        target=target,
                        units=LABEL_UNITS[target],
                        rows=len(frame),
                        groups=frame.chemistry_group.nunique(),
                        periodic_mae=periodic,
                        identity_mae=identity,
                        identity_minus_periodic_mae=identity - periodic,
                    )
                )
        pd.concat(predictions).to_csv(stage / "predictions.csv")
        pd.DataFrame(metrics).to_csv(stage / "metrics.csv", index=False)
        meta.update(
            control="Zero all periodic neighbor channels. Center species and "
            "Z/100, node pooling, matrix dimensions, seeds, splits, training "
            "labels, scale, minibatches, optimizer and schedule are unchanged.",
            graph_metadata_sha256=digest(meta_file),
            graph_predictions_sha256=digest(reference_file),
            graph_module_sha256=reference["module_sha256"],
            module_sha256=digest(Path(__file__)),
            seeds=seeds,
            targets=targets,
            output_sha256={p.name: digest(p) for p in sorted(stage.iterdir())},
        )
        (stage / "identity_control_metadata.json").write_text(
            json.dumps(meta, indent=2)
        )
        stage.rename(destination)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ingestion", "geometry", "baseline", "graph", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = run(
        args.ingestion, args.geometry, args.baseline, args.graph, args.destination
    )
    print(f"Evaluated identity-only control on {result['cohort']} parents.")


if __name__ == "__main__":
    main()
