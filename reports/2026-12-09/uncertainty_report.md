# Held-out ensemble uncertainty

Each target uses one score per validation cation pair, the largest absolute residual among its polymorphs. The half-width is the order statistic at ceil(0.90 × (number of calibration groups + 1)). Every test material gets the ensemble mean ± that half-width. Each target is calibrated separately.

| Target | Units | Half-width | Test groups covered | Materials covered | MAE | Mean ensemble SD | Spread–error Spearman ρ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| band_gap | eV | 1.8192 | 120/127 | 197/204 | 0.5818 | 0.1243 | 0.202 |
| energy_above_hull | eV/atom | 0.2636 | 117/127 | 194/204 | 0.0828 | 0.0307 | 0.365 |
| formation_energy_per_atom | eV/atom | 0.2746 | 108/127 | 183/204 | 0.1173 | 0.0415 | 0.057 |

The test set has 2 materials with an inferred Ni B site across 2 cation pairs. The subgroup counts and coverages in `diagnostics.csv` use the common calibration groups.

Spread is the population standard deviation of member predictions. The validation median separates the lower and higher spread bins. The test MAE and counts for each bin are in `diagnostics.csv`. Empty bins and undefined correlations are blank.

The nominal 90% concerns all observed polymorphs of a new exchangeable group for one target. It requires a predictor fitted independently of calibration and test. These intervals target Materials Project labels on the structurally screened cohort. Transfer to doped, reduced, or otherwise shifted chemistries requires new evidence. Wide intervals can cover most materials and still offer little resolution for ranking.
