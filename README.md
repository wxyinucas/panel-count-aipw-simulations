# Individual or pairwise weighting for clustered panel counts

Data-free simulation code for *Individual or Pairwise Weighting for Clustered
Panel Counts with Missing Visits: Robustness and Efficiency*. The three
studies separate the effect of requiring a partner from that of adding a
conditional prediction to inverse probability weighting (IPW).

This repository contains the simulation component of a methodological study of
fixed-grid clustered panel-count estimators. It is intentionally separated from
all empirical analyses and their data.

## What is included

- Data-generating mechanisms for clustered panel-count outcomes and observation
  processes.
- AIPW estimators, comparator estimators, and structural validation checks.
- A Wang benchmark implementation and paired same-data comparison workflow.
- Staged Monte Carlo runners for preflight, smoke, calibration, and production
  studies.
- Renderers that turn newly generated summaries into publication tables.
- Public design templates, fixed seeds, acceptance rules, and synthetic tests.

## What is not included

No empirical data or precomputed simulation output is distributed here. The
repository contains no raw or processed study data, result records, reports,
summaries, generated tables or figures, or frozen evidence from earlier runs.

The committed JSON files contain design parameters, seeds, method roles, and
acceptance rules only. Run-time configurations, evidence, and outputs are
created locally during a fresh reproduction and remain under the ignored
`results/` directory.

## Quick start

The project requires Python 3.14 and
[`uv`](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/wxyinucas/panel-count-aipw-simulations.git
cd panel-count-aipw-simulations
uv sync --frozen
```

To check theory and scheduling without random sampling:

```bash
scripts/reproduce_publication.sh --dry-run
uv run --frozen python -m panel_count_sim.simulation.comparison.production.runner --plan
uv run --frozen python -m unittest tests.unit.test_comparison_g0 tests.unit.test_public_comparison
```

The full test suite also runs synthetic simulations:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run python -m unittest discover -s tests
```

Preview the built-in scenarios and run one in-memory synthetic smoke check:

```bash
uv run panel-count-sim --list
uv run panel-count-sim \
  --scenario s1_fixed_common \
  --master-seed 2026 \
  --replication 0 \
  --fit configured
```

The smoke command writes its JSON summary to standard output and does not use
external data. It checks installation and execution; it is not publication
evidence.

## Reproduce the publication simulations

Inspect the complete plan without creating an environment or output:

```bash
scripts/reproduce_publication.sh --dry-run
```

Run the full sequence with a bounded number of workers:

```bash
scripts/reproduce_publication.sh --workers 4
```

The entry point reconstructs all prerequisites within the new run and executes
five workflows in sequence:

1. the repeated-visit Model-II anchor (Study 1A, 200 centers);
2. its extension (including Study 1A, 100 centers);
3. the Model-I, variance, and frailty companion study;
4. the paired Wang-method comparison;
5. the shared single-follow-up designs for Studies 1B, 2 and 3, followed by
   rendering from these and the Study 1A summaries.

Each workflow progresses through its configured validation and Monte Carlo
stages. A full run includes production stages with 1,000 or 4,000 replications and is
computationally substantial. One legacy anchor calibration is a prespecified
expected failure: the runner verifies that failure as regression evidence and
then continues. Any unexpected failure stops the run.

By default, artifacts are written to a new timestamped directory below
`results/reproduction/publication_v1/`. This includes logs, run-local
configuration, publication summaries, and a final reproduction manifest. The
script refuses to overwrite an existing run.

The `exhibits/` subdirectory includes Tables 1–3, four additional
single-follow-up tables (LaTeX), Figures 1 and S1 (PDF and PNG), a
coefficient-level CSV and source checksums. Other repeated-visit and Wang
summaries remain in `publication_summaries/`. To **render without refitting
or resampling**, replace RUN_ID with your completed release and use a new output:

```bash
uv run --frozen python -m panel_count_sim.reporting.comparison_paper \
  --release results/reproduction/publication_v1/RUN_ID --output output/rerender
```

Earlier four-workflow releases lack the new results. See the
[comparison design](config/active/comparison_v1_1/README.md) for study reuse,
paired uncertainty and the standalone comparison command.

Fixed seeds support statistical reproduction, not a claim of byte-identical
results across operating systems, processor architectures, or linear-algebra
libraries.

## Configuration model

The files under `config/publication_v1/` are public design and stage templates.
They do not point to earlier outputs. During reproduction, the runner copies
these templates into the ignored run directory and adds references to
prerequisites generated earlier in that same run. The committed templates are
never modified.

See [`config/publication_v1/README.md`](config/publication_v1/README.md) for the
configuration contract.

## Repository layout

```text
config/active/comparison_v1_1/  single-follow-up design and reproduction budget
config/publication_v1/
  anchor/                 Model-II anchor design and stages
  extension/              external-design extension templates
  companion/              Model-I, variance, and frailty templates
  wang/                   Wang comparison templates
scripts/                  reproduction and public-release audit commands
src/panel_count_sim/
  comparison/             finite-support theory, scores and fitted systems
  estimators/             AIPW and comparator estimators
  simulation/             Monte Carlo protocols and runners
  validation/             structural and provenance checks
  benchmarks/             Wang benchmark implementation
  reporting/              summary, table and figure renderers
tests/                    synthetic, data-independent tests
```

Reporting modules accept summaries generated by this repository; no input
summary or generated table or figure is committed.

## Data and output policy

Keep empirical datasets and generated artifacts outside Git. The supplied
`.gitignore` blocks common data formats together with data, results, output,
reports, logs, caches, archives, PDFs, and images.

Before publishing a change, run:

```bash
scripts/audit_public_release.sh
```

The audit checks tracked paths and the complete Git history for prohibited
content, personal absolute paths, result fingerprints, and common credential
patterns. `.gitignore` is not the security boundary: a passing audit still
requires human review of README, configuration, and test changes.

## License

Released under the [MIT License](LICENSE).
