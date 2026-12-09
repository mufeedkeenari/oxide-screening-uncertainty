# Screening ABO₃ perovskites with uncertainty estimates

Which oxide structures would I examine first if all I had were database calculations? I started with rare-earth nickelates, where the Ni–O–Ni geometry matters. An ABO₃ formula alone tells me little about how the octahedra connect, so I checked the oxygen network in each structure before fitting a model.

From 24,020 oxygen-containing ternary records in Materials Project release `2026.09.28`, 954 structures spanning 635 compositions passed the stoichiometry, chemistry and connectivity checks. I kept every polymorph of a cation pair in the same split. That lets me test the ranking on cation combinations the models have never seen. [Selection counts and model comparison](reports/2026-12-09/README.md)

## What rose to the top

Of 204 held-out structures, 194 fell within the training set’s chemical support. The first 20 in the ranking had a median recorded energy above hull of **0.00264 eV/atom**, compared with **0.06606 eV/atom** across all 194. The hull prediction interval had a half-width of **0.264 eV/atom**. That is wide enough to make close calls between individual structures difficult. [Ranked structures](reports/2026-12-09/ranked_candidates.csv) · [Interval coverage](reports/2026-12-09/uncertainty_report.md)

Only two held-out structures had nickel on the B site, DyNiO₃ and AcNiO₃. Both had negative predicted hull energies, which the ranking rule floors at zero. Their order came down to ensemble spread. The quantity being tested is calculated bulk stability. Predicting whether either film will grow or become superconducting would require experimental evidence. [Nickelate comparison and ranking rule](reports/2026-12-09/candidate_ranking_report.md)

## Fetch a parent oxide

After the editable installation shown below, this command fetches one Materials Project record. Set `MP_API_KEY` or pass `--env-file PATH` to read the credential from a local file.

```powershell
python -m oxide_screening.data.ingest runs/pilot-2 --material-id mp-5229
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
