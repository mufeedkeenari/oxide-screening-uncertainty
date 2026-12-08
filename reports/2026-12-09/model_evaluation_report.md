# Parent-oxide baseline evaluation

The cohort has 954 complete parent structures passing the periodic network screen. 565 other retained rows appear in `excluded.csv`. Each split holds out entire unordered cation pairs.

| Split | Cation pairs | Materials |
| --- | ---: | ---: |
| test | 127 | 204 |
| train | 381 | 563 |
| validation | 127 | 187 |

Both feature sets use the same materials for every target. The augmented set includes volume per atom and local geometry. MAE and RMSE weight each material equally. Ridge standardization uses training rows. Tree models use the training features directly. The dummy predicts the training mean.

## Validation-selected models evaluated on the test split

For each feature set and target, the model with the lowest validation MAE is selected, with model name breaking ties. All held-out predictions and both splits’ metrics are saved in the metrics directory.

| Target | Features | Model | MAE | RMSE | R² | Error units |
| --- | --- | --- | ---: | ---: | ---: | --- |
| formation_energy_per_atom | composition | gradient_boosting | 0.3782 | 0.5139 | 0.6293 | eV/atom |
| energy_above_hull | composition | random_forest | 0.1445 | 0.2224 | 0.3908 | eV/atom |
| band_gap | composition | random_forest | 0.7964 | 1.0529 | 0.4463 | eV |
| formation_energy_per_atom | composition_geometry | gradient_boosting | 0.4058 | 0.5199 | 0.6206 | eV/atom |
| energy_above_hull | composition_geometry | random_forest | 0.0782 | 0.1354 | 0.7740 | eV/atom |
| band_gap | composition_geometry | random_forest | 0.6854 | 0.9703 | 0.5297 | eV |

These scores estimate database-label error on held-out cation pairs within the measured screening cohort. Coverage is conditional on the chemistry and geometry screens. A single split gives no estimate of variation across alternative splits.
