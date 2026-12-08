# Physics-Audited Uncertainty Ranking for Perovskite Oxide Screening

A nickelate-inspired case study in reliable materials-informatics workflows.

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
