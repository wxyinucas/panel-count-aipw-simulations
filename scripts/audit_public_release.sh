#!/usr/bin/env bash
# Audit the independent public repository before a remote is added or pushed.

set -Eeuo pipefail
unset CDPATH

command -v git >/dev/null 2>&1 || {
  echo "git is required" >&2
  exit 2
}
command -v rg >/dev/null 2>&1 || {
  echo "ripgrep (rg) is required" >&2
  exit 2
}

git_root=$(git rev-parse --show-toplevel 2>/dev/null) || {
  echo "Run this audit inside the independent public Git repository." >&2
  exit 2
}
cd "$git_root"

failures=0

check_stream() {
  local label=$1
  local pattern=$2
  shift 2
  local matches
  matches=$("$@" | rg -n -i "$pattern" || true)
  if [[ -n "$matches" ]]; then
    echo "FAIL: $label" >&2
    printf '%s\n' "$matches" >&2
    failures=$((failures + 1))
  else
    echo "PASS: $label"
  fi
}

forbidden_path='(^|/)(real_data_application|real_data|data|datasets?|results?|output|outputs?|reports?|logs?)(/|$)|\.(csv|tsv|jsonl|parquet|feather|arrow|xlsx?|sav|sas7bdat|xpt|dta|rds|rdata|sqlite3?|db|npy|npz|pkl|pickle|joblib|zip|7z|tar|tar\.gz|tgz|pdf|png|jpe?g|gif|svg)$'

check_stream \
  "tracked paths exclude data, output, reports, archives, and media" \
  "$forbidden_path" \
  git ls-files

if git rev-parse --verify HEAD >/dev/null 2>&1; then
  check_stream \
    "all Git history objects exclude forbidden paths" \
    "$forbidden_path" \
    sh -c "git rev-list --objects --all | sed 's/^[^ ]* //'"
else
  echo "FAIL: repository has no commit to audit" >&2
  failures=$((failures + 1))
fi

forbidden_reference='CHNS|NLSY|real_data_application|panel_count_sim\.real_data|candidate_panel|\.sas7bdat|\.parquet'
reference_matches=$(git grep -nI -i -E "$forbidden_reference" -- . \
  ':!.gitignore' ':!scripts/audit_public_release.sh' || true)
if [[ -n "$reference_matches" ]]; then
  echo "FAIL: real-data references remain" >&2
  printf '%s\n' "$reference_matches" >&2
  failures=$((failures + 1))
else
  echo "PASS: no real-data references"
fi

absolute_path_pattern='(/Users/[^/]+/|/home/[^/]+/|/Volumes/|[A-Za-z]:\\Users\\|file://)'
absolute_matches=$(git grep -nI -E "$absolute_path_pattern" -- . \
  ':!scripts/audit_public_release.sh' || true)
if [[ -n "$absolute_matches" ]]; then
  echo "FAIL: personal or absolute filesystem path found" >&2
  printf '%s\n' "$absolute_matches" >&2
  failures=$((failures + 1))
else
  echo "PASS: no personal absolute paths"
fi

# The three anchored fields pin an input design, its specification and its
# budget. Do not exempt entire files, any run receipt or any result digest.
fingerprints=$({ git grep -nI -E '[0-9a-fA-F]{64}' -- . ':!uv.lock' || true
                 git grep --cached -nI -E '[0-9a-fA-F]{64}' -- . ':!uv.lock' || true; } |
  rg -v '^config/active/comparison_v1_1/design\.json:[0-9]+:  "contract_sha256": "[0-9a-f]{64}",$' |
  rg -v '^src/panel_count_sim/comparison/registry\.py:[0-9]+:DESIGN_SHA256 = "[0-9a-f]{64}"$' |
  rg -v '^src/panel_count_sim/simulation/comparison/production/protocol\.py:[0-9]+:BUDGET_SHA256 = "[0-9a-f]{64}"$' || true)
if [[ -n "$fingerprints" ]]; then
  echo "FAIL: unrecognized 64-hex fingerprint outside uv.lock" >&2
  printf '%s\n' "$fingerprints" >&2
  failures=$((failures + 1))
else
  echo "PASS: no result fingerprints outside dependency lockfile"
fi

secret_pattern='(-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----|AKIA[0-9A-Z]{16}|ASIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,}|glpat-[A-Za-z0-9_-]{20,}|sk-(proj-)?[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})'
secret_matches=$(git grep -nI -E "$secret_pattern" -- . \
  ':!scripts/audit_public_release.sh' || true)
if [[ -n "$secret_matches" ]]; then
  echo "FAIL: credential-like material found" >&2
  printf '%s\n' "$secret_matches" >&2
  failures=$((failures + 1))
else
  echo "PASS: no common credential signatures"
fi

if ((failures)); then
  echo "Public release audit failed with $failures issue(s)." >&2
  exit 1
fi

echo "Public release audit passed. Complete the documented human review before push."
