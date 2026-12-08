# Parent-oxide screening results, 9 December 2026

On a retrospective test of 204 known Materials Project parents, the 20 highest conservative priorities had a median recorded energy above hull of **0.00264 eV/atom**. The median for the entire eligible set of 194 was **0.06606 eV/atom**. Conservative rank and observed hull energy had a Spearman correlation of **0.827**. The ranking used predictions and training references. The evaluation joined the observed test labels after the order was fixed. [Ranked table](ranked_candidates.csv) · [Triage policy and nickelate case study](candidate_ranking_report.md)

## What entered the benchmark

The Materials Project summary query requested oxygen and three distinct elements on database release `2026.09.28`. It returned 24,020 records. All 2,563 accepted material IDs had recoverable structures, matching compositions and finite values for formation energy per atom, energy above hull and band gap. The other 21,457 records failed the local stoichiometry rule. Earlier handoff counts of 10,561 and 1,001 refer to a historical query whose exact inputs and record IDs were unavailable. [Query metadata](query_metadata.json) · [Ingestion audit](ingestion_audit.json) · [Materials Project API documentation](https://docs.materialsproject.org/downloading-data/using-the-api/querying-data)

| Stage | Material IDs | Distinct ABO₃ compositions |
| --- | ---: | ---: |
| Strict ternary 1:1:3 | 2,563 | 1,319 |
| Formal descriptors assigned | 1,818 | 828 |
| Passed B-element exclusion | 1,519 | 721 |
| Passed periodic network screen | 954 | 635 |

The descriptor stage held 379 records with tied neutral oxidation assignments, 273 with no supported neutral pair, 65 with ambiguous A/B roles and 28 with a nonpositive or nonfinite radius. The configured B-element exclusion removed 299 described records. The geometry audit placed another 565 in review. It required six oxygen neighbors per B site, two B neighbors per oxygen and a connected, singly corner-sharing B network spanning the crystal. The shell used a 3.0 Å cap and a factor of 1.22 relative to each B site's closest oxygen. These choices define benchmark eligibility. [Descriptor audit](descriptor_audit.json) · [Radius methods](descriptor_validation_report.md) · [Geometry manifest](geometry_metadata.json)

## Model comparison

All polymorphs of a cation pair stayed together. Training used 563 materials from 381 pairs. Validation used 187 from 127 other pairs. The common test set contained 204 materials from another 127 pairs. Each entry below is mean absolute error on that test set. For the tabular column, model and feature set were selected by validation MAE across both feature sets. The graph and identity-only control used the same three seeds, architecture and training schedule. The control zeroed the neighbor channels. [Fixed splits](splits.csv) · [Baseline metrics](baseline_metrics.csv) · [Graph metrics](graph_metrics.csv) · [Identity control](identity_control_metrics.csv)

| Target | Selected tabular baseline | Identity-only network | Periodic graph ensemble |
| --- | ---: | ---: | ---: |
| Formation energy (eV/atom) | 0.4058 | 0.1923 | 0.1173 |
| Energy above hull (eV/atom) | 0.0782 | 0.1457 | 0.0828 |
| Band gap (eV) | 0.6854 | 0.9404 | 0.5818 |

Including periodic neighbor information reduced error for all three targets against the matched identity control. The tabular comparison also changes the available elemental representation. The models estimate database quantities on this selected population. The Materials Project hull label measures the calculated energy above the competing-phase hull. [Materials Project phase-diagram methodology](https://docs.materialsproject.org/methodology/materials-methodology/thermodynamic-stability/phase-diagrams-pds)

## Uncertainty and scope

Calibration used the maximum absolute residual within each validation cation pair. Each target's nominal 90% interval seeks simultaneous coverage of the available polymorphs in a new exchangeable pair. Test coverage by pair was **108/127** for formation energy, **117/127** for energy above hull and **120/127** for band gap. Formation energy fell below the nominal level. The hull half-width of **0.264 eV/atom** limits fine comparisons between nearby ranks. Ensemble spread and absolute formation-energy error had a Spearman correlation of only 0.057. [Coverage and interval widths](uncertainty_report.md) · [Diagnostics](diagnostics.csv)

The strict-parent snapshot contained 96 Ni-bearing records. Of 56 assigned a Ni B site, 50 passed the network screen. Only two appeared in the test set, DyNiO₃ and AcNiO₃. Their raw predicted hull energies were below zero and received identical zero-floored utility, so ensemble spread determined their relative priority. Ten test parents were held outside the training-support screen. The illustrative doped and reduced compositions lack supported parent inputs. [Ni-containing cohort](nickelates.csv) · [Design scope](design_scope.csv)

## Reproduction

The [package README](../../README.md) gives the commands for a new query and for all downstream stages. The [prediction archive](prediction_artifacts.zip) contains held-out predictions, group scores, calibrated intervals and the three portable NumPy graph checkpoints. The full frozen raw snapshot and fitted tabular models are in the local run bundle. The [replay manifest](replay.json) records the exact-file checks performed in the recorded Windows environment. The analysis uses a single chemistry-group split. Experimental validation and independent-release evaluation remain open.

The dataset is attributed to Jain et al., *The Materials Project: A materials genome approach to accelerating materials innovation*, APL Materials 1, 011002 (2013). [Publication](https://doi.org/10.1063/1.4812323) · [Materials Project citation guidance](https://docs.materialsproject.org/frequently-asked-questions)
