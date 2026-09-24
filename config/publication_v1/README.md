# Public reproduction configuration

This directory contains design and stage templates only.  It intentionally has
no report, summary, result ledger, artifact fingerprint, or path to a prior run.

- `anchor/design.json` is directly loadable and defines the common simulation
  design.
- `*.template.json` files freeze DGM extensions, seeds, method roles, and
  acceptance rules.  They omit evidence paths and hashes.
- `scripts/reproduce_publication.sh` copies the templates into its new ignored
  run directory and injects hashes of prerequisites generated earlier in that
  same run.  The committed templates are never modified.

This separation makes a clean checkout self-contained without publishing any
previous simulation or empirical-data artifact.
