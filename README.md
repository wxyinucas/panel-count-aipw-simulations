# Panel-count simulation code

This repository contains the simulation code used to study fixed-grid clustered
panel-count estimators.  It includes data-generating mechanisms, AIPW estimators,
the Wang comparison implementation, structural checks, Monte Carlo runners, and
code that turns newly generated summaries into tables.

No empirical data or precomputed simulation output is distributed here.  In
particular, this repository contains no raw or processed study data, result
records, reports, summaries, tables, figures, or frozen evidence from earlier
runs.  The committed JSON files contain only design parameters, fixed seeds,
method roles, and acceptance rules.  Run-time evidence and authorizations are
created locally during a fresh reproduction and remain under the ignored
`results/` directory.

## Layout

```text
config/publication_v1/   public design and stage templates
scripts/                 reproduction and release-audit commands
src/panel_count_sim/     simulation, estimation, validation, and reporting code
tests/                   synthetic, data-independent tests
```

The reporting modules accept summaries produced by this repository.  They do not
ship any input summary or generated table/figure.

## Environment

Python 3.14 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync --frozen
```

The lockfile fixes the public simulation environment.  Numerical results can
still differ slightly across operating systems, processor architectures, or
linear-algebra libraries; fixed seeds support statistical reproduction, not a
cross-platform byte-identity claim.

## Tests

The public tests use synthetic inputs only:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run python -m unittest discover -s tests
```

## Reproduce the publication simulations

Inspect the complete plan without creating an environment or output:

```bash
scripts/reproduce_publication.sh --dry-run
```

Run the full sequence with a bounded number of workers:

```bash
scripts/reproduce_publication.sh --workers 4
```

The command reconstructs all prerequisite checks before running the four
publication-facing simulation bundles.  It writes to a new directory below
`results/`, refuses to overwrite an existing run, records run-local provenance,
and stops on the first failed prerequisite.  A full run is computationally
substantial.

## Data and output policy

Keep empirical datasets and generated artifacts outside Git.  The supplied `.gitignore`
blocks common data formats together with `data/`, `results/`, `output/`, reports,
logs, caches, archives, PDFs, and images.  Before publishing a change, run:

```bash
scripts/audit_public_release.sh
```

The audit checks both tracked paths and Git history for prohibited content,
personal absolute paths, result fingerprints, and common secret patterns.  A
passing automated audit does not replace a final human review of README, config,
and test changes.

## License

The code is available under the MIT License.  See `LICENSE`.
