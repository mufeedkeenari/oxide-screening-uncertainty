# Physics-Audited Uncertainty Ranking for Perovskite Oxide Screening

A nickelate-inspired case study in reliable materials-informatics workflows.

## Verified run

The December 2026 run used Materials Project release `2026.09.28`. Of 24,020 oxygen-containing ternary records, 2,563 had strict ABO₃ stoichiometry. The chemistry and periodic connectivity screens retained 954 structures spanning 635 compositions for grouped model evaluation. Counts, model comparisons, calibration results and material IDs are in the [run report](reports/2026-12-09/README.md).

## Project goal

This project builds a physics-audited machine-learning pipeline for screening perovskite-like oxide materials.

The goal is to predict database-level stability and electronic trends, estimate uncertainty, and rank candidates using physics-based warning flags.

This is a candidate-triage system, not a final discovery oracle.

## What this project does

- Fetches oxide material data from Materials Project.
- Filters strict parent ABO3 candidates.
- Computes physically meaningful descriptors.
- Validates chemical and structural plausibility.
- Trains baseline and graph-based ML models.
- Estimates uncertainty.
- Produces ranked candidate reports with warning flags.

## What this project does not claim

This project does not predict:

- superconductivity,
- Tc,
- exact thin-film synthesis success,
- topotactic reduction kinetics,
- air or moisture stability,
- exact experimental properties.

## Case study

Rare-earth nickelates are used as a case study because their electronic behavior is strongly connected to octahedral distortion and Ni-O-Ni bond geometry.

## Current roadmap

1. Data fetching
2. Composition descriptors
3. Descriptor validation
4. Formula and chemistry filtering
5. Structural descriptors
6. Baseline ML models
7. Graph neural network
8. Uncertainty estimation
9. Candidate ranking

## Parent-oxide ingestion

Run from this directory in PowerShell. The example uses the existing project
virtual environment and reads its API credential in the process.

```powershell
$project = "$env:USERPROFILE/MaterialsProjects/oxide-screening-uncertainty"
$python = "$project/.venv/Scripts/python.exe"
$env:PYTHONPATH = (Resolve-Path src).Path
& $python -m pytest -q
& $python -m oxide_screening.data.ingest runs/pilot-2 --env-file "$project/.env" --material-id mp-5229
```

Supply a new output directory for each run. Omit the material-ID option to
fetch all matches for the configured oxygen-containing ternary query.
The command prints accepted and fetched counts after publishing the run.

Each run contains three files under `data/raw/`. The candidate CSV uses the
MP material ID as its key, preserves the source formula and elemental amounts,
and stores normalized elemental amounts and a pymatgen Structure JSON document.
Decode the structure with `Structure.from_str(value, fmt="json")`. Equal
nonoxygen amounts and the configured oxygen ratio establish only a composition
match. The elemental keys carry no A-site or B-site assignment. Blank labels
mean unavailable. Formation energy and energy above hull are in eV/atom and
band gap is in eV. Equal formulas with distinct IDs remain separate.

The rejection CSV records each rejected occurrence. The metadata JSON records
the query, source release, UTC completion time, counts, rejection categories,
client versions, effective configuration and SHA-256 hashes. An offline fixture
checks eight synthetic records, including two valid IDs with the same composition,
two duplicate-ID occurrences, a missing ID, incorrect stoichiometry, a missing
structure and a mismatched structure.

## Reproduce the full workflow

Use an editable installation from the repository root so the package can find
its YAML configuration. The original run used Python 3.14.6 on Windows.
The constraints file records the scientific packages used for that run.
Supply the Materials Project credential through the environment, or add
`--env-file PATH` to the ingestion command. Each stage writes a fresh directory.

```powershell
python -m pip install -c reports/2026-12-09/constraints.txt -e ".[dev]"
python -m pytest -q
python -m oxide_screening.data.ingest runs/raw
python -m oxide_screening.data.audit runs/raw --output runs/raw/ingestion_audit.json
python -m oxide_screening.descriptors.composition runs/raw runs/composition
python -m oxide_screening.descriptors.geometry runs/raw runs/composition runs/geometry
python -m oxide_screening.scripts.audit_descriptors runs/raw runs/composition runs/geometry runs/descriptor-audit
python -m oxide_screening.models.baselines runs/composition runs/geometry runs/baseline
python -m oxide_screening.models.graph runs/raw runs/geometry runs/baseline runs/graph
python -m oxide_screening.models.identity_control runs/raw runs/geometry runs/baseline runs/graph runs/identity-control
python -m oxide_screening.uncertainty.conformal runs/composition runs/baseline runs/graph runs/uncertainty
python -m oxide_screening.ranking.triage runs/composition runs/geometry runs/baseline runs/graph runs/uncertainty runs/triage
```

A fresh query reads the available release. To repeat the analysis on previously
fetched records, start at the audit step with the saved raw run. The public
reports contain the release, hashes and split assignments for the December run.
Structures, fitted models and full per-material outputs live under `runs/` locally.

To verify the frozen local bundle in the recorded environment, run `python -m oxide_screening.scripts.replay runs 20261209`. The verifier rebuilds downstream stages in a temporary directory and compares their outputs with the saved run files.

## License

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

The [previous revision](https://github.com/mufeedkeenari/oxide-screening-uncertainty/tree/04f9f0023011622084c7e08fb0ca7cfa1e6e3a5d) declared MIT in its [package metadata](https://github.com/mufeedkeenari/oxide-screening-uncertainty/blob/04f9f0023011622084c7e08fb0ca7cfa1e6e3a5d/pyproject.toml#L14). That grant continues to apply to copies distributed under it.

Materials Project records and third-party dependencies retain their source terms. [Data attribution](reports/2026-12-09/README.md)
