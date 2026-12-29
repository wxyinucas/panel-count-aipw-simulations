# Studies 1B, 2 and 3: single-follow-up comparison

Study 1A uses the repeated-visit anchor and extension in
[`publication_v1`](../../publication_v1/README.md). The remaining studies
share data, but not all of them have the same replication budget.

| Question | Study | Fits | Output |
|---|---|---|---|
| When do marginal probabilities suffice? | 1B | I, IA, P, J | Table 2 and the balance supplement |
| What does augmentation add after fitting the propensity? | 2 | P, J | Table 3 and an inference supplement |
| When does pairing help? | 3 | I, P, J | Figures 1 and S1, inference and reversal supplements |

I uses individual IPW with full-risk-set centering. IA is the diagnostic
individual augmentation. P is pair IPW and J is pair AIPW. All methods
share the same simulated counts and, within an observation law, attendance.
The alternative masks are coupled, not independent samples. Some fit keys
are aliases: for example the D33 draw is shared across the three studies.
A fit can be reused only within a draw, never across independent replications.

## Execution

Use the repository's main shell command to obtain all studies and the
combined exhibits. From the repository root after `uv sync --frozen`, inspect
the comparison budget without generating data:

```sh
uv run --frozen python -m panel_count_sim.simulation.comparison.production.runner --plan
```

Only if you intend to run the **full single-follow-up comparison** separately
(on a POSIX system, in a new directory), use:

```sh
uv run --frozen python -m panel_count_sim.simulation.comparison.production.runner \
  --workers 4 --run results/standalone_comparison
```

This standalone run does not include the Study 1A inputs needed by the paper
renderer. The runner checks exact population moments before any random
draws and reserves at least 2 GiB of free space. The production task budget is:

| Segment | Replication IDs | Datasets | Masks | Row references | Distinct fits |
|---|---|---:|---:|---:|---:|
| 200 centers | 0–999 | 5,000 | 7,000 | 40,000 | 32,000 |
| 800 centers | 0–999 | 5,000 | 7,000 | 52,000 | 38,000 |
| 800 centers, Study 3 only | 1000–3999 | 9,000 | 9,000 | 54,000 | 54,000 |

## Interpretation and provenance

- `design.json` is the unchanged scientific specification. Its G0 label
  identifies the original deterministic design check. `reproduction.json`
  supplies the public replay budget and scoring, failure and bootstrap rules.
  The code checks both input digests. The public replay is not an attempt
  to reconstruct earlier development approvals or their local files.
- Simulation uses PCG64 (seed 20271213). Streams depend on stage, design,
  center count, replication ID and component, not worker scheduling.
- Paired uncertainty uses 2,000 draws (seed 20271215). Resample attempted
  IDs jointly within design and center count. For the longer Study 3 runs
  resample the first 1,000 and last 3,000 separately and pool the selected
  observations. Never treat shared rows as independent replications.
- The local index identifies a checksummed run directory. Reconstruction
  checks its inventory, failures and summary pages. Failed fits are recorded,
  not replaced. Technical errors stop execution; claim restrictions are
  recorded. The renderer refuses to print the paper's all-success statements
  if their denominators no longer hold. Never rerun to select favorable results.
