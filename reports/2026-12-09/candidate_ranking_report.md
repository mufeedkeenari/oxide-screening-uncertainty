# Held-out parent-oxide triage

The graph ensemble estimated three targets for 204 held-out Materials Project parents. 194 passed the training-support, size-factor and periodic-network screens and received two ranks. The split already restricts the cohort to network-screen passes.

| Triage group | Held-out parent IDs |
| --- | ---: |
| eligible | 194 |
| outside_training_support | 10 |

## Ranking policy

Lower predicted hull distance is the sole utility. Negative estimates receive the same utility as zero. The table preserves the raw means. Divide the negated, zero-floored hull mean and ensemble spread by the population standard deviation of training hull labels. Higher scores rank first within the eligible group. Material ID breaks exact ties.

Physics score averages two indicators. They are passing the network screen and meeting both size-factor ranges. The penalty is one minus this score. Conservative score subtracts weighted spread and physics penalty from utility. Exploration score adds weighted spread and subtracts the same physics penalty. The configured weights are 1.0 for disagreement, 1.0 for physics and 0.25 for exploration. These heuristic scores express review priorities.

A or B elements unseen in that role, or size and volume values outside training bounds, trigger the support hold. New cation pairs are expected in this chemistry-group holdout. Marginal inclusion cannot establish joint-distribution support. All review rows keep scores for audit and have blank ranks. Radius and oxidation assumptions are visible in chemistry warnings and may affect eligible rows.

Uncertainty spreads are ensemble disagreement. Intervals come from the calibration run. Formation energy and hull quantities use eV/atom, and band gap uses eV. The high hull-spread flag uses the configured z threshold against the mean and population SD of in-fit training spreads. This flag measures relative disagreement only. No test labels enter scoring. A low predicted hull distance is evidence about a database target and requires independent physical validation.

## Nickelate case study

2 test parents have an inferred Ni B site. 2 received ranks. Below are up to five eligible Ni B-site records by conservative rank.

| Material ID | Formula | Conservative | Exploration | Hull (eV/atom) |
| --- | --- | ---: | ---: | ---: |
| mp-19265 | DyNiO3 | 9 | 36 | -0.0733 |
| mp-1183139 | AcNiO3 | 29 | 16 | -0.0211 |

All ranked Ni B-site parents have negative raw hull means and the same zero-floored utility. Their relative priority therefore comes from ensemble spread. The calibrated hull interval has a half-width of 0.264 eV/atom, limiting fine discrimination.

## Retrospective ordering check

Held-out MP hull labels were joined after both ranks were frozen. A positive correlation means that less-favored ranks tend to have higher observed hull energy. Across eligible parents the Spearman correlation was 0.827. At a fixed descriptive budget of 20, the first 20 had median hull 0.0026 eV/atom, versus 0.0661 eV/atom across all 194 eligible parents. We found negative means in 43 eligible IDs and 45 across the full test set. These summaries describe this split. Evaluation did not change the order.

The companion design-scope CSV records the illustrative mixed-site and reduced nickelates. Both lack a supported strict parent input. No numeric predictions or ranks were generated for those designs.
