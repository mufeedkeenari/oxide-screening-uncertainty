"""Train a one-hop periodic crystal message-passing ensemble on fixed parent splits."""

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from scipy.sparse import coo_matrix, csr_matrix, vstack
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from oxide_screening.data.audit import LABEL_UNITS
from oxide_screening.descriptors.composition import digest
from oxide_screening.utils.config import load_yaml_config
from oxide_screening.utils.paths import CONFIG_DIR

CUTOFF = 3.6
CENTERS = np.array([1.6, 2.2, 2.8, 3.4])
WIDTH = 0.45
MAX_NEIGHBORS = 64
SPECIES_WIDTH = 119  # 118 elemental channels plus a smooth atomic-number channel
HIDDEN = 32
EPOCHS = 70
LEARNING_RATE = 0.003
BATCH = 32
SEEDS = (42, 43, 44)


def message_inputs(structure):
    """Collect fixed radial factors for the learned distance-dependent edge messages.

    At each site i, a center channel holds its elemental one-hot and Z/100.
    For each radial basis k, collect the sum of neighbor features multiplied by
    exp(-0.5*((d_ij-center_k)/width)^2)/6. Multiplication by a trainable
    element-by-hidden matrix per channel then gives the sum of learned incoming
    messages. Multiplicities include distinct periodic images of the same site.
    """
    if not structure.is_ordered:
        raise ValueError("graph requires ordered species")
    z = np.array([site.specie.Z for site in structure])
    n = len(z)
    center, neighbor, _, distance = structure.get_neighbor_list(CUTOFF)
    degree = np.bincount(center, minlength=n)
    if np.any(degree > MAX_NEIGHBORS) or np.any(degree == 0) or np.any(distance < 1e-8):
        raise ValueError("unsupported graph degree or coincident nodes")
    rows = [np.arange(n), np.arange(n)]
    columns = [z - 1, np.full(n, SPECIES_WIDTH - 1)]
    values = [np.ones(n), z / 100]
    for k, radial_center in enumerate(CENTERS, 1):
        weight = np.exp(-0.5 * ((distance - radial_center) / WIDTH) ** 2) / 6
        offset = k * SPECIES_WIDTH
        rows.extend([center, center])
        columns.extend(
            [z[neighbor] - 1 + offset, np.full(len(center), offset + SPECIES_WIDTH - 1)]
        )
        values.extend([weight, weight * z[neighbor] / 100])
    result = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
        shape=(n, SPECIES_WIDTH * (len(CENTERS) + 1)),
    ).tocsr()
    return result, len(center), int(degree.max())


def graph_batch(graphs):
    """Disjoint union of crystal node matrices and mean-pooling operator."""
    sizes = np.array([g.shape[0] for g in graphs])
    graph_ids = np.repeat(np.arange(len(sizes)), sizes)
    pooling = csr_matrix(
        (1 / sizes[graph_ids], (graph_ids, np.arange(len(graph_ids)))),
        shape=(len(sizes), len(graph_ids)),
    )
    return vstack(graphs, format="csr"), pooling


def initialize(inputs, targets, rng):
    return {
        "message": rng.normal(0, 0.15, (inputs, HIDDEN)),
        "node_bias": np.zeros(HIDDEN),
        "hidden": rng.normal(0, 1 / np.sqrt(HIDDEN), (HIDDEN, HIDDEN)),
        "hidden_bias": np.zeros(HIDDEN),
        "out": rng.normal(0, 1 / np.sqrt(HIDDEN), (HIDDEN, targets)),
        "out_bias": np.zeros(targets),
    }


def network(params, batch, labels=None):
    """Forward regression and optional exact gradient of standardized target MSE."""
    x, pooling = batch
    nodes = np.tanh(x @ params["message"] + params["node_bias"])
    pooled = pooling @ nodes
    hidden = np.tanh(pooled @ params["hidden"] + params["hidden_bias"])
    predicted = hidden @ params["out"] + params["out_bias"]
    if labels is None:
        return predicted
    residual = predicted - labels
    d_out = 2 * residual / residual.size
    d_hidden = (d_out @ params["out"].T) * (1 - hidden**2)
    d_nodes = (pooling.T @ (d_hidden @ params["hidden"].T)) * (1 - nodes**2)
    grads = {
        "out": hidden.T @ d_out,
        "out_bias": d_out.sum(axis=0),
        "hidden": pooled.T @ d_hidden,
        "hidden_bias": d_hidden.sum(axis=0),
        "message": x.T @ d_nodes,
        "node_bias": d_nodes.sum(axis=0),
    }
    return np.mean(residual**2), grads


def fit(graphs, y, seed):
    """Use training structures and training labels exclusively."""
    mean = y.mean(axis=0)
    scale = y.std(axis=0)
    scale[scale == 0] = 1
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(graphs))
    batches = []
    for ids in np.array_split(order, int(np.ceil(len(order) / BATCH))):
        batches.append((graph_batch([graphs[i] for i in ids]), (y[ids] - mean) / scale))
    params = initialize(graphs[0].shape[1], y.shape[1], rng)
    active = np.unique(np.concatenate([g.indices for g in graphs]))
    params["message"][~np.isin(np.arange(graphs[0].shape[1]), active)] = 0
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(value) for k, value in params.items()}
    step = 0
    for _epoch in range(EPOCHS):
        for i in rng.permutation(len(batches)):
            step += 1
            _, grads = network(params, *batches[i])
            for name, grad in grads.items():
                m[name] = 0.9 * m[name] + 0.1 * grad
                v[name] = 0.999 * v[name] + 0.001 * grad**2
                corrected_m = m[name] / (1 - 0.9**step)
                corrected_v = v[name] / (1 - 0.999**step)
                params[name] -= (
                    LEARNING_RATE * corrected_m / (np.sqrt(corrected_v) + 1e-8)
                )
    return params, mean, scale


def load_graphs(ingest, geometry, baseline):
    paths = load_yaml_config(CONFIG_DIR / "data.yaml")["outputs"]
    raw, query_file = (
        ingest / paths["raw_candidates_csv"],
        ingest / paths["query_metadata_json"],
    )
    split_file, base_file = baseline / "splits.csv", baseline / "baseline_metadata.json"
    geometry_file = geometry / "geometry_metadata.json"
    base, geom, query = [
        json.loads(p.read_text()) for p in (base_file, geometry_file, query_file)
    ]
    raw_sha = digest(raw)
    if (
        digest(split_file) != base["outputs_sha256"]["splits.csv"]
        or digest(geometry_file) != base["input_sha256"]["geometry_metadata.json"]
        or raw_sha != geom["raw_sha256"]
        or raw_sha != query["sha256"][raw.name]
    ):
        raise ValueError("source graph, geometry or split lineage mismatch")
    splits = pd.read_csv(split_file, dtype=str, keep_default_na=False).set_index(
        "material_id"
    )
    if (
        not splits.index.is_unique
        or "" in splits.index
        or set(splits.split) != {"train", "validation", "test"}
        or splits.groupby("chemistry_group").split.nunique().max() != 1
    ):
        raise ValueError("invalid baseline splits")
    targets = base["config"]["targets"]
    if len(targets) != 3 or set(targets) != set(LABEL_UNITS):
        raise ValueError("expected three parent targets")
    graphs, labels, nodes, edges = {}, {}, [], []
    max_degree = 0
    graph_hash = hashlib.sha256()
    csv.field_size_limit(max(csv.field_size_limit(), 32 * 1024 * 1024))
    with raw.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            mid = row["material_id"]
            if mid not in splits.index:
                continue
            if mid in graphs:
                raise ValueError(f"duplicate raw record {mid}")
            crystal = Structure.from_str(row["structure"], fmt="json")
            cations = sorted(
                e.symbol for e in crystal.composition.elements if e.symbol != "O"
            )
            if "-".join(cations) != splits.loc[mid, "chemistry_group"]:
                raise ValueError(f"wrong chemistry group for {mid}")
            try:
                matrix, count, degree = message_inputs(crystal)
            except ValueError as exc:
                raise ValueError(f"unsupported parent graph {mid}: {exc}") from exc
            graphs[mid] = matrix
            labels[mid] = [float(row[t]) for t in targets]
            edges.append(count)
            nodes.append(len(crystal))
            max_degree = max(max_degree, degree)
            graph_hash.update(mid.encode("utf8") + b"\0")
            for values in (matrix.indptr, matrix.indices, matrix.data):
                graph_hash.update(values.tobytes())
    if graphs.keys() != set(splits.index) or not np.all(
        np.isfinite(list(labels.values()))
    ):
        raise ValueError("incomplete raw cohort")
    provenance = {
        "inputs_sha256": {
            p.name: digest(p)
            for p in (raw, split_file, query_file, geometry_file, base_file)
        },
        "database_version": query["database_version"],
        "graph_input_sha256": graph_hash.hexdigest(),
        "cohort": len(splits),
        "atoms": sum(nodes),
        "directed_edges": sum(edges),
        "max_degree": max_degree,
        "split_counts": dict(Counter(splits.split)),
        "groups": splits.chemistry_group.nunique(),
    }
    return splits, graphs, labels, targets, provenance


def train(ingest, geometry, baseline, destination):
    if destination.exists():
        raise FileExistsError(destination)
    splits, graphs, labels, targets, meta = load_graphs(ingest, geometry, baseline)
    train_ids = splits.index[splits.split == "train"]
    held = splits[splits.split != "train"]
    test_inputs = graph_batch([graphs[mid] for mid in held.index])
    observed = np.array([labels[mid] for mid in held.index])
    train_inputs = graph_batch([graphs[mid] for mid in train_ids])
    train_predictions = []
    members, metrics = {}, []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=destination.parent) as tmp,
        threadpool_limits(limits=1),
    ):
        stage = Path(tmp) / "graph"
        stage.mkdir()
        for seed in SEEDS:
            params, mean, scale = fit(
                [graphs[mid] for mid in train_ids],
                np.array([labels[mid] for mid in train_ids]),
                seed,
            )
            artifact = stage / f"member_{seed}.npz"
            np.savez_compressed(
                artifact, **params, target_mean=mean, target_scale=scale
            )
            with np.load(artifact, allow_pickle=False) as restored:
                train_predictions.append(network(restored, train_inputs) * scale + mean)
                members[f"member_{seed}"] = (
                    network(restored, test_inputs) * restored["target_scale"]
                    + restored["target_mean"]
                )
        values = np.array(list(members.values()))
        pred, spread = values.mean(axis=0), values.std(axis=0)
        train_spread = np.std(train_predictions, axis=0)
        meta["train_spread_reference"] = {
            t: {"mean": s.mean(), "median": np.median(s), "population_sd": s.std()}
            for t, s in zip(targets, train_spread.T, strict=True)
        }
        tables = []
        for i, target in enumerate(targets):
            table = held[["chemistry_group", "split"]].copy()
            table["target"] = target
            table["observed"] = observed[:, i]
            for name, member in members.items():
                table[name] = member[:, i]
            table["predicted"], table["spread"] = pred[:, i], spread[:, i]
            tables.append(table)
            for split, rows in table.groupby("split"):
                metrics.append(
                    dict(
                        target=target,
                        split=split,
                        rows=len(rows),
                        groups=rows.chemistry_group.nunique(),
                        units=LABEL_UNITS[target],
                        mae=mean_absolute_error(rows.observed, rows.predicted),
                        rmse=np.sqrt(mean_squared_error(rows.observed, rows.predicted)),
                        r2=r2_score(rows.observed, rows.predicted),
                    )
                )
        pd.concat(tables).to_csv(stage / "predictions.csv")
        pd.DataFrame(metrics).to_csv(stage / "metrics.csv", index=False)
        meta.update(
            targets=targets,
            seeds=list(SEEDS),
            hidden=HIDDEN,
            epochs=EPOCHS,
            batch_size_limit=BATCH,
            optimizer="Adam",
            learning_rate=LEARNING_RATE,
            beta1=0.9,
            beta2=0.999,
            epsilon=1e-8,
            cutoff_angstrom=CUTOFF,
            degree_limit=MAX_NEIGHBORS,
            radial_centers_angstrom=CENTERS.tolist(),
            radial_width_angstrom=WIDTH,
            edge_normalizer=6,
            atom_features="element one-hot and Z/100",
            graph="Directed periodic neighbors include translated images. "
            "Reject isolated or over-limit nodes; no neighbor truncation.",
            architecture="tanh(center and radial neighbor messages), "
            "mean atom pool, tanh dense, "
            "linear three-target readout. Absent training channels zero-initialized.",
            fit="Training-only target mean and SD, equal standardized-target MSE. "
            "Fixed epochs. Random grouping of train batches per seed, "
            "reshuffle batch order each epoch.",
            uncertainty="Population standard deviation over three ensemble members.",
            versions={
                k: version(k)
                for k in ("numpy", "scipy", "pymatgen", "scikit-learn", "pandas")
            },
            module_sha256=digest(Path(__file__)),
            output_sha256={p.name: digest(p) for p in sorted(stage.iterdir())},
        )
        (stage / "graph_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf8"
        )
        stage.rename(destination)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ingestion_run", "geometry_run", "baseline_run", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    meta = train(
        args.ingestion_run, args.geometry_run, args.baseline_run, args.destination
    )
    print(
        f"Trained {len(meta['seeds'])} members "
        f"using {meta['split_counts']['train']} parents."
    )


if __name__ == "__main__":
    main()
