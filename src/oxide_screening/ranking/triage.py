"""Case-study triage for held-out, structure-bearing Materials Project parents."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median, pstdev

from scipy.stats import spearmanr

from oxide_screening.utils.config import load_yaml_config
from oxide_screening.utils.paths import CONFIG_DIR

HULL = "energy_above_hull"
UNITS = {"formation_energy_per_atom": "eV/atom", HULL: "eV/atom", "band_gap": "eV"}
DOMAIN_FEATURES = (
    "r_A",
    "r_B",
    "r_O",
    "tolerance_factor",
    "octahedral_factor",
    "volume_per_atom",
)
DESIGNS = [
    ("Nd0.8Sr0.2NiO3", "Mixed A-site composition"),
    ("Nd0.8Sr0.2NiO2", "Mixed A site and reduced oxygen stoichiometry"),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def by_id(rows):
    indexed = {r["material_id"]: r for r in rows}
    check(len(indexed) == len(rows) and "" not in indexed, "Duplicate or blank ID")
    return indexed


def table(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def train_support(train_rows):
    # Only the training rows and their target values define these references.
    values = [float(r[HULL]) for r in train_rows]
    scale = pstdev(values)
    check(scale > 0 and math.isfinite(scale), "Invalid train hull scale")
    bounds = {
        k: [min(float(r[k]) for r in train_rows), max(float(r[k]) for r in train_rows)]
        for k in DOMAIN_FEATURES
    }
    return dict(
        hull_train_population_sd=scale,
        train_rows=len(values),
        role_elements={
            k: sorted({r[k] for r in train_rows}) for k in ("A_element", "B_element")
        },
        bounds=bounds,
    )


def score(row, geom, estimates, support, config):
    flags = [
        f"UNSEEN_{k}"
        for k, elements in support["role_elements"].items()
        if row[k] not in elements
    ]
    for k, (low, high) in support["bounds"].items():
        if not low <= float(row[k]) <= high:
            flags.append(f"OUTSIDE_TRAIN_RANGE_{k}")
    warnings = row["warning_flags"].split("|")
    network = geom["status"] == "passes_network_screen"
    within_range = not any(x.endswith("_OUTSIDE_CONFIGURED_RANGE") for x in warnings)
    physics = (int(network) + int(within_range)) / 2
    means = {}
    for target, prediction in estimates.items():
        for key in ("predicted", "spread", "lower", "upper"):
            value = float(prediction[key])
            check(math.isfinite(value), f"Nonfinite {target} {key}")
            means[f"{target}_{key}"] = value
        check(means[f"{target}_spread"] >= 0, f"Negative spread for {target}")
        check(means[f"{target}_lower"] <= means[f"{target}_upper"], "Inverted interval")
    y = means[f"{HULL}_predicted"]
    sd = means[f"{HULL}_spread"]
    scale = support["hull_train_population_sd"]
    u, s = -max(y, 0) / scale, sd / scale
    weights = config["ranking"]
    gates = config["warning_flags"]
    ref = support["hull_training_spread_reference"]
    z = (sd - ref["mean"]) / ref["population_sd"] if ref["population_sd"] > 0 else None
    if flags:
        group = "outside_training_support"
    elif physics < gates["low_physics_score_threshold"]:
        group = "chemistry_and_network_review"
    elif physics < gates["structural_review_score_threshold"] or not (
        network and within_range
    ):
        group = "chemistry_or_network_review"
    else:
        group = "eligible"
    return dict(
        material_id=row["material_id"],
        formula=row["formula_pretty"],
        inferred_A=row["A_element"],
        inferred_B=row["B_element"],
        nickelate_B=row["B_element"] == "Ni",
        triage_group=group,
        domain_flags="|".join(flags),
        chemistry_warnings=row["warning_flags"],
        network_status=geom["status"],
        network_flags=geom["flags"],
        hull_mean_below_zero=y < 0,
        hull_spread_train_z=z,
        high_hull_spread=z > gates["high_uncertainty_threshold_zscore"]
        if z is not None
        else None,
        physics_score=physics,
        utility_component=u,
        scaled_hull_spread=s,
        conservative_score=u
        - weights["uncertainty_penalty_weight"] * s
        - weights["physics_penalty_weight"] * (1 - physics),
        exploration_score=u
        + weights["exploration_bonus_weight"] * s
        - weights["physics_penalty_weight"] * (1 - physics),
        conservative_rank="",
        exploration_rank="",
        **means,
    )


def prioritize(rows):
    eligible = [r for r in rows if r["triage_group"] == "eligible"]
    for kind in ("conservative", "exploration"):
        ordered = sorted(
            eligible, key=lambda r: (-r[f"{kind}_score"], r["material_id"])
        )
        for number, row in enumerate(ordered, 1):
            row[f"{kind}_rank"] = number
    return sorted(
        rows,
        key=lambda r: (
            r["conservative_rank"] or math.inf,
            r["triage_group"],
            r["material_id"],
        ),
    )


def retrospective(ranked, estimates):
    """Evaluate the frozen order at a prespecified descriptive review budget."""
    budget = 20
    actual = [float(estimates[r["material_id"]][HULL]["observed"]) for r in ranked]
    check(all(math.isfinite(y) for y in actual), "Invalid evaluation target")
    rho = None
    if len(set(actual)) > 1:
        rho = float(
            spearmanr([r["conservative_rank"] for r in ranked], actual).statistic
        )
    return dict(
        descriptive_budget=budget,
        reviewed=min(budget, len(ranked)),
        eligible=len(ranked),
        rank_vs_observed_hull_spearman=rho,
        first_20_observed_hull_median=median(actual[:budget]) if actual else None,
        eligible_observed_hull_median=median(actual) if actual else None,
        eligible_below_zero_raw_hull_means=sum(
            r["hull_mean_below_zero"] for r in ranked
        ),
    )


def run(comp_run, geom_run, baseline_run, graph_run, uncertainty_run, destination):
    if destination.exists():
        raise FileExistsError(destination)
    cfg_file = CONFIG_DIR / "ranking.yaml"
    cfg = load_yaml_config(cfg_file)
    paths = dict(
        descriptors=comp_run / "data/processed/abo3_filtered_perovskite_like.csv",
        geometry=geom_run / "geometry.csv",
        splits=baseline_run / "splits.csv",
        intervals=uncertainty_run / "intervals.csv",
        graph_manifest=graph_run / "graph_metadata.json",
    )
    base = json.loads((baseline_run / "baseline_metadata.json").read_text())
    unc = json.loads((uncertainty_run / "uncertainty_metadata.json").read_text())
    hashes = {k: digest(p) for k, p in paths.items()}
    check(
        hashes["graph_manifest"] == unc["input_sha256"]["graph_manifest"],
        "Graph reference lineage",
    )
    check(
        digest(baseline_run / "baseline_metadata.json")
        == unc["input_sha256"]["baseline_manifest"],
        "Baseline lineage",
    )
    for name in ("descriptors", "geometry"):
        check(hashes[name] == base["input_sha256"][paths[name].name], f"{name} lineage")
    check(hashes["splits"] == unc["input_sha256"]["baseline_splits"], "Split lineage")
    check(
        hashes["intervals"] == unc["output_sha256"]["intervals.csv"],
        "Prediction lineage",
    )
    splits = by_id(read_rows(paths["splits"]))
    chemistry = by_id(read_rows(paths["descriptors"]))
    geometry = by_id(read_rows(paths["geometry"]))
    train_ids = {k for k, v in splits.items() if v["split"] == "train"}
    test_ids = {k for k, v in splits.items() if v["split"] == "test"}
    check(
        not (
            {splits[k]["chemistry_group"] for k in train_ids}
            & {splits[k]["chemistry_group"] for k in test_ids}
        ),
        "Group leakage",
    )
    support = train_support([chemistry[k] for k in sorted(train_ids)])
    graph = json.loads(paths["graph_manifest"].read_text())
    support["hull_training_spread_reference"] = graph["train_spread_reference"][HULL]
    estimates = {}
    for p in read_rows(paths["intervals"]):
        mid = p["material_id"]
        check(
            mid in test_ids
            and p["split"] == "test"
            and splits[mid]["chemistry_group"] == p["chemistry_group"],
            "Prediction split",
        )
        targets = estimates.setdefault(mid, {})
        check(p["target"] not in targets, "Duplicate target prediction")
        targets[p["target"]] = p
    check(
        estimates.keys() == test_ids
        and all(v.keys() == UNITS.keys() for v in estimates.values()),
        "Incomplete held-out prediction coverage",
    )
    rows = prioritize(
        [
            score(chemistry[mid], geometry[mid], targets, support, cfg)
            for mid, targets in estimates.items()
        ]
    )
    group_counts = dict(sorted(Counter(r["triage_group"] for r in rows).items()))
    ranked = [r for r in rows if r["conservative_rank"]]
    diagnostic = retrospective(ranked, estimates)
    diagnostic["test_below_zero_raw_hull_means"] = sum(
        r["hull_mean_below_zero"] for r in rows
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "run"
        ranked_path = stage / cfg["outputs"]["ranked_candidates_csv"]
        table(ranked_path, rows[0], rows)
        designs_path = ranked_path.with_name("design_scope.csv")
        table(
            designs_path,
            ["formula", "source", "status", "reason"],
            [
                dict(
                    formula=f,
                    source="illustrative_design",
                    status="outside_parent_domain",
                    reason=reason,
                )
                for f, reason in DESIGNS
            ],
        )
        report = stage / cfg["outputs"]["ranking_report"]
        report.parent.mkdir(parents=True)
        lines = [
            "# Held-out parent-oxide triage",
            "",
            f"The graph ensemble estimated three targets for {len(rows)} held-out "
            f"Materials Project parents. {len(ranked)} passed the training-support, "
            "size-factor and periodic-network screens and received two ranks. "
            "The split already restricts the cohort to network-screen passes.",
            "",
            "| Triage group | Held-out parent IDs |",
            "| --- | ---: |",
            *(f"| {k} | {n} |" for k, n in group_counts.items()),
            "",
            "## Ranking policy",
            "",
            "Lower predicted hull distance is the sole utility. Negative estimates "
            "receive the same utility as zero. The table preserves the raw means. "
            "Divide the negated, zero-floored hull mean and ensemble spread by "
            "the population standard deviation of training hull labels. Higher scores "
            "rank first within the eligible group. Material ID breaks exact ties.",
            "",
            "Physics score averages two indicators. They are passing the network "
            "screen and meeting both size-factor ranges. The penalty is "
            "one minus this score. Conservative score subtracts weighted spread and "
            "physics penalty from utility. Exploration score adds weighted spread and "
            "subtracts the same physics penalty. The configured weights are "
            f"{cfg['ranking']['uncertainty_penalty_weight']} for disagreement, "
            f"{cfg['ranking']['physics_penalty_weight']} for physics and "
            f"{cfg['ranking']['exploration_bonus_weight']} for exploration. "
            "These heuristic scores express review priorities.",
            "",
            "A or B elements unseen in that role, or size and volume values "
            "outside training bounds, trigger the support hold. New cation pairs "
            "are expected in this chemistry-group holdout. Marginal inclusion cannot "
            "establish joint-distribution support. All review rows keep scores for "
            "audit and have blank ranks. Radius and oxidation assumptions are "
            "visible in chemistry warnings and may affect eligible rows.",
            "",
            "Uncertainty spreads are ensemble disagreement. Intervals come from the "
            "calibration run. Formation energy and hull quantities use eV/atom, "
            "and band gap uses eV. The high hull-spread flag uses the configured "
            "z threshold against the mean and population SD of in-fit training "
            "spreads. This flag measures relative disagreement only. "
            "No test labels enter scoring. A low predicted hull distance is evidence "
            "about a database target and requires independent physical validation.",
            "",
            "## Nickelate case study",
            "",
            f"{sum(r['nickelate_B'] for r in rows)} test parents have an inferred Ni "
            f"B site. {sum(r['nickelate_B'] for r in ranked)} received ranks. Below "
            "are up to five eligible Ni B-site records by conservative rank.",
            "",
            "| Material ID | Formula | Conservative | Exploration | Hull (eV/atom) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for r in [r for r in ranked if r["nickelate_B"]][:5]:
            lines.append(
                f"| {r['material_id']} | {r['formula']} | {r['conservative_rank']} | "
                f"{r['exploration_rank']} | {r[HULL + '_predicted']:.4f} |"
            )
        nickelates = [r for r in ranked if r["nickelate_B"]]
        if len(nickelates) > 1 and all(r["hull_mean_below_zero"] for r in nickelates):
            width = (
                nickelates[0][HULL + "_upper"] - nickelates[0][HULL + "_lower"]
            ) / 2
            lines.extend(
                [
                    "",
                    "All ranked Ni B-site parents have negative raw hull means and "
                    "the same zero-floored utility. Their relative priority therefore "
                    "comes from ensemble spread. The calibrated hull interval has a "
                    f"half-width of {width:.3f} eV/atom, limiting fine discrimination.",
                ]
            )
        if ranked:
            correlation = diagnostic["rank_vs_observed_hull_spearman"]
            correlation_text = (
                "undefined" if correlation is None else f"{correlation:.3f}"
            )
            lines.extend(
                [
                    "",
                    "## Retrospective ordering check",
                    "",
                    "Held-out MP hull labels were joined after both ranks were frozen. "
                    "A positive correlation means that less-favored ranks tend to have "
                    "higher observed hull energy. Across eligible parents the Spearman "
                    f"correlation was {correlation_text}. At a fixed descriptive "
                    f"budget of 20, the first {diagnostic['reviewed']} had median "
                    f"hull {diagnostic['first_20_observed_hull_median']:.4f} eV/atom, "
                    f"versus {diagnostic['eligible_observed_hull_median']:.4f} eV/atom "
                    f"across all {len(ranked)} eligible parents. We found negative "
                    f"means in {diagnostic['eligible_below_zero_raw_hull_means']} "
                    f"eligible IDs and {diagnostic['test_below_zero_raw_hull_means']} "
                    "across the full test set. These summaries describe this split. "
                    "Evaluation did not change the order.",
                ]
            )
        lines += [
            "",
            "The companion design-scope CSV records the illustrative mixed-site "
            "and reduced nickelates. Both lack a supported strict parent input. "
            "No numeric predictions or ranks were generated for those designs.",
        ]
        report.write_text("\n".join(lines) + "\n", encoding="utf8")
        meta = dict(
            group_counts=group_counts,
            retrospective_ordering=diagnostic,
            test_rows=len(rows),
            units=UNITS,
            training_support=support,
            config=cfg,
            config_sha256=digest(cfg_file),
            code_sha256=digest(Path(__file__)),
            input_sha256=hashes,
            uncertainty_metadata_sha256=digest(
                uncertainty_run / "uncertainty_metadata.json"
            ),
            output_sha256={
                p.relative_to(stage).as_posix(): digest(p)
                for p in (ranked_path, designs_path, report)
            },
        )
        (stage / "triage_metadata.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf8"
        )
        stage.rename(destination)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for n in (
        "comp_run",
        "geom_run",
        "baseline_run",
        "graph_run",
        "uncertainty_run",
        "destination",
    ):
        parser.add_argument(n, type=Path)
    print(json.dumps(run(**vars(parser.parse_args()))["group_counts"], indent=2))


if __name__ == "__main__":
    main()
