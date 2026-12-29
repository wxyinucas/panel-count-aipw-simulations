#!/usr/bin/env bash
#
# Reproduce every simulation bundle used by the paper from a clean checkout.
#
# This is a computational reproduction entry point, not a new scientific
# authorization. It creates every prerequisite within the new run, writes only
# below an ignored output directory, and never requires unpublished evidence.

set -Eeuo pipefail

usage() {
  printf '%s\n' \
    "Usage: scripts/reproduce_publication.sh [--dry-run] [--output DIR] [--workers N]" \
    "" \
    "Options:" \
    "  --dry-run     Print the complete execution plan without running simulations." \
    "  --output DIR  New output directory. Defaults to a UTC timestamp under" \
    "                results/reproduction/publication_v1/." \
    "  --workers N   Maximum worker count before the 80% logical-CPU cap." \
    "  -h, --help    Show this help."
}

dry_run=0
requested_output=""
requested_workers=""

while (($#)); do
  case "$1" in
    --dry-run)
      dry_run=1
      shift
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "--output requires a value" >&2; exit 2; }
      requested_output=$2
      shift 2
      ;;
    --workers)
      [[ $# -ge 2 ]] || { echo "--workers requires a value" >&2; exit 2; }
      requested_workers=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

script_dir=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_root=$(CDPATH='' cd -- "$script_dir/.." && pwd)
cd "$project_root"

timestamp=$(date -u +%Y%m%dT%H%M%SZ)
release_root=${requested_output:-"results/reproduction/publication_v1/$timestamp"}

if [[ -e "$release_root" ]]; then
  echo "Refusing to reuse an existing output path: $release_root" >&2
  exit 2
fi

logical_cpus=$(
  getconf _NPROCESSORS_ONLN 2>/dev/null ||
  sysctl -n hw.logicalcpu 2>/dev/null ||
  printf '1\n'
)
cpu_cap=$((logical_cpus * 8 / 10))
((cpu_cap >= 1)) || cpu_cap=1

if [[ -n "$requested_workers" ]]; then
  [[ "$requested_workers" =~ ^[1-9][0-9]*$ ]] || {
    echo "--workers must be a positive integer" >&2
    exit 2
  }
  worker_cap=$requested_workers
else
  worker_cap=$cpu_cap
fi
((worker_cap <= cpu_cap)) || worker_cap=$cpu_cap
workers_8=$worker_cap
((workers_8 <= 8)) || workers_8=8
workers_6=$worker_cap
((workers_6 <= 6)) || workers_6=6

export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export UV_CACHE_DIR=${UV_CACHE_DIR:-"${TMPDIR:-/tmp}/panel-count-uv-cache"}

log_dir="$release_root/logs"
runtime_config_dir="$release_root/runtime_config"

run_step() {
  local label=$1
  shift
  if ((dry_run)); then
    printf '[dry-run] %-28s' "$label"
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  printf '\n[%s] %s\n' "$(date -u +%FT%TZ)" "$label"
  "$@" 2>&1 | tee "$log_dir/$label.log"
}

run_expected_failure() {
  local label=$1
  local report_path=$2
  shift 2
  if ((dry_run)); then
    printf '[dry-run] %-28s' "$label"
    printf ' %q' "$@"
    printf '  # expected frozen gate failure\n'
    return 0
  fi
  printf '\n[%s] %s (expected frozen gate failure)\n' \
    "$(date -u +%FT%TZ)" "$label"
  set +e
  "$@" 2>&1 | tee "$log_dir/$label.log"
  local command_status=${PIPESTATUS[0]}
  set -e
  if ((command_status != 3)); then
    echo "Expected exit status 3 from $label; observed $command_status" >&2
    exit 1
  fi
  .venv/bin/python - "$report_path" <<'PY'
import json
import sys
from pathlib import Path

report = Path(sys.argv[1])
document = json.loads(report.read_text(encoding="utf-8"))
if document.get("status") != "failed":
    raise SystemExit(f"expected failed report status: {report}")
PY
}

wang_stage_output() {
  local root=$1
  local stage=$2
  if ((dry_run)); then
    printf '%s/%s/wang_2024_same_data_v1/<utc-timestamp>\n' "$root" "$stage"
    return 0
  fi
  local output
  output=$(find "$root/$stage/wang_2024_same_data_v1" \
    -mindepth 1 -maxdepth 1 -type d -print | sort | tail -n 1)
  [[ -n "$output" ]] || {
    echo "Unable to locate Wang $stage output" >&2
    return 1
  }
  printf '%s\n' "$output"
}

prepare_authorization() {
  local kind=$1
  local source=$2
  local destination=$3
  shift 3
  if ((dry_run)); then
    printf '[dry-run] prepare %-20s %s\n' "$kind" "$destination"
    return 0
  fi
  PYTHONPATH=src .venv/bin/python - "$kind" "$project_root" "$source" \
    "$destination" "$@" <<'PY'
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

kind, root_text, source_text, destination_text, *items = sys.argv[1:]
root = Path(root_text).resolve()
source = Path(source_text).resolve()
destination = Path(destination_text).resolve()
document = json.loads(source.read_text(encoding="utf-8"))


def reference(path_text: str) -> tuple[str, str]:
    path = Path(path_text).resolve()
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def evidence(path_text: str) -> dict[str, str]:
    path, digest = reference(path_text)
    return {"path": path, "sha256": digest}


if kind == "anchor_smoke":
    protocol, = items
    current = document["current_required"]
    current["status"] = "authorized_not_run"
    current["protocol"], current["protocol_sha256"] = reference(protocol)

elif kind == "anchor_calibration_v11":
    protocol, preflight, smoke = items
    document["status"] = "authorized_not_run"
    document["simulation_authorized"] = True
    current = document["current_required"]
    current["status"] = "authorized_not_run"
    current["protocol"], current["protocol_sha256"] = reference(protocol)
    current["preflight_report"], current["preflight_report_sha256"] = reference(preflight)
    current["smoke_manifest"], current["smoke_manifest_sha256"] = reference(smoke)

elif kind == "anchor_calibration_v12":
    protocol, preflight, smoke, failed_calibration = items
    document["status"] = "authorized_not_run"
    document["simulation_authorized"] = True
    current = document["current_required"]
    current["status"] = "authorized_not_run"
    current["protocol"], current["protocol_sha256"] = reference(protocol)
    current["preflight_report"], current["preflight_report_sha256"] = reference(preflight)
    current["smoke_manifest"], current["smoke_manifest_sha256"] = reference(smoke)
    (
        current["v11_failed_calibration_report"],
        current["v11_failed_calibration_report_sha256"],
    ) = reference(failed_calibration)

elif kind == "anchor_production":
    protocol, preflight, smoke, failed_calibration, passed_calibration = items
    document["status"] = "authorized_not_run"
    document["simulation_authorized"] = True
    current = document["current_required"]
    current["status"] = "authorized_not_run"
    current["protocol"], current["protocol_sha256"] = reference(protocol)
    current["preflight_report"], current["preflight_report_sha256"] = reference(preflight)
    current["smoke_manifest"], current["smoke_manifest_sha256"] = reference(smoke)
    (
        current["v11_failed_calibration_report"],
        current["v11_failed_calibration_report_sha256"],
    ) = reference(failed_calibration)
    (
        current["v12_calibration_report"],
        current["v12_calibration_report_sha256"],
    ) = reference(passed_calibration)
elif kind == "extension_protocol":
    base_protocol, anchor_preflight = items
    base_path, base_hash = reference(base_protocol)
    report_path, report_hash = reference(anchor_preflight)
    document["base_protocol"] = {"path": base_path, "sha256": base_hash}
    document["preflight"]["reuse_v11_report"] = report_path
    document["preflight"]["reuse_v11_report_sha256"] = report_hash

elif kind == "extension_stage":
    from panel_count_sim.simulation.aipw_extension_run import (
        _statistical_core_implementation_hash,
    )

    protocol, workers, *stage_evidence = items
    document["status"] = "authorized_not_run"
    document["simulation_authorized"] = True
    document["protocol"], document["protocol_sha256"] = reference(protocol)
    document["workers"] = int(workers)
    if document["stage"] == "production":
        if len(stage_evidence) != 3:
            raise ValueError("extension production requires three evidence files")
        document["expected_statistical_core_implementation_hash"] = (
            _statistical_core_implementation_hash()
        )
        names = ("preflight", "smoke_R2", "calibration_R200")
        document["required_evidence"] = [
            {"name": name, **evidence(path)}
            for name, path in zip(names, stage_evidence, strict=True)
        ]

elif kind == "v2_protocol":
    (
        base_protocol,
        extension_protocol,
        anchor_report,
        anchor_summary,
        extension_report,
        extension_summary,
        extension_preflight,
    ) = items
    base_path, base_hash = reference(base_protocol)
    extension_path, extension_hash = reference(extension_protocol)
    document["base_protocol"] = {"path": base_path, "sha256": base_hash}
    document["extension_protocol"] = {
        "path": extension_path,
        "sha256": extension_hash,
    }
    inherited = (
        ("model_ii_anchor_report", anchor_report),
        ("model_ii_anchor_summary", anchor_summary),
        ("external_extension_report", extension_report),
        ("external_extension_summary", extension_summary),
    )
    document["inherited_evidence"] = [
        {"role": role, **evidence(path)} for role, path in inherited
    ]
    document["preflight"]["reused_variance_evidence"] = evidence(
        extension_preflight
    )

elif kind == "v2_stage":
    from panel_count_sim.simulation.aipw_v2_run import (
        _statistical_core_implementation_hash,
    )

    protocol, workers, *stage_evidence = items
    document["status"] = "authorized_not_run"
    document["simulation_authorized"] = True
    document["protocol_path"], document["protocol_sha256"] = reference(protocol)
    document["workers"] = int(workers)
    document["expected_statistical_core_implementation_hash"] = (
        _statistical_core_implementation_hash()
    )
    document["required_evidence"] = [evidence(item) for item in stage_evidence]

elif kind == "wang_preflight":
    from panel_count_sim.validation.provenance import (
        aipw_comparison_implementation_hash,
        wang_2024_implementation_hash,
    )

    document["preflight_authorized"] = True
    document["wang_implementation_sha256"] = wang_2024_implementation_hash()
    document["aipw_implementation_sha256"] = (
        aipw_comparison_implementation_hash()
    )

elif kind == "wang_protocol":
    from panel_count_sim.validation.provenance import (
        aipw_comparison_implementation_hash,
        wang_2024_implementation_hash,
    )

    document["wang_implementation_sha256"] = wang_2024_implementation_hash()
    document["aipw_implementation_sha256"] = (
        aipw_comparison_implementation_hash()
    )

elif kind == "wang_production_protocol":
    from panel_count_sim.benchmarks.wang_2024 import same_data_study

    base_protocol, = items
    document["runner_sha256"] = hashlib.sha256(
        Path(same_data_study.__file__).read_bytes()
    ).hexdigest()
    document["base_protocol_path"], document["base_protocol_sha256"] = (
        reference(base_protocol)
    )

elif kind == "wang_stage":
    protocol, workers, *stage_evidence = items
    document["simulation_authorized"] = True
    document["protocol_path"], document["protocol_sha256"] = reference(protocol)
    document["workers"] = int(workers)
    labels = {
        "smoke": ("same-data structural preflight",),
        "calibration": (
            "same-data structural preflight",
            "paired same-data R=2 smoke",
        ),
        "production": (
            "same-data structural preflight",
            "paired same-data R=2 smoke",
            "paired same-data R=200 calibration",
        ),
    }[document["stage"]]
    if len(labels) != len(stage_evidence):
        raise ValueError("Wang stage evidence count mismatch")
    document["prerequisites"] = [
        {"label": label, **evidence(path)}
        for label, path in zip(labels, stage_evidence, strict=True)
    ]

else:
    raise ValueError(f"unknown reproduction authorization kind: {kind}")

destination.parent.mkdir(parents=True, exist_ok=True)
with destination.open("x", encoding="utf-8") as stream:
    json.dump(document, stream, indent=2, sort_keys=True)
    stream.write("\n")
PY
}

if ((dry_run)); then
  echo "Publication simulation reproduction plan"
  echo "  project:      $project_root"
  echo "  output:       $release_root"
  echo "  logical CPUs: $logical_cpus"
  echo "  workers:      anchor/extension/Wang=$workers_8, companion=$workers_6"
else
  mkdir -p "$(dirname -- "$release_root")"
  mkdir "$release_root"
  mkdir "$log_dir" "$runtime_config_dir"
  {
    echo "started_utc=$timestamp"
    echo "logical_cpus=$logical_cpus"
    echo "cpu_fraction_cap=$cpu_cap"
    echo "workers_anchor_extension_wang=$workers_8"
    echo "workers_companion=$workers_6"
  } > "$release_root/run_environment.txt"
fi

run_step uv_sync uv sync --frozen

public_config_root="config/publication_v1"

# ---------------------------------------------------------------------------
# 1. Model-II anchor study (v13 design and production seed)
# ---------------------------------------------------------------------------
anchor_root="$release_root/anchor_v13"
anchor_preflight="$anchor_root/preflight"
anchor_smoke="$anchor_root/smoke_R2"
anchor_calibration_v11="$anchor_root/calibration_R200_v11_expected_failure"
anchor_calibration="$anchor_root/calibration_R200_v12"
anchor_production="$anchor_root/production_R1000"
anchor_protocol="$public_config_root/anchor/design.json"

run_step anchor_preflight \
  .venv/bin/aipw-preflight \
  --protocol "$anchor_protocol" \
  --output "$anchor_preflight" --workers "$workers_8"

anchor_smoke_auth="$runtime_config_dir/anchor_smoke.json"
prepare_authorization anchor_smoke \
  "$public_config_root/anchor/smoke_R2.template.json" "$anchor_smoke_auth" \
  "$anchor_protocol"
run_step anchor_smoke_R2 \
  .venv/bin/aipw-production-smoke \
  --protocol "$anchor_protocol" \
  --authorization "$anchor_smoke_auth" --output "$anchor_smoke"

anchor_calibration_v11_auth="$runtime_config_dir/anchor_calibration_v11.json"
prepare_authorization anchor_calibration_v11 \
  "$public_config_root/anchor/calibration_R200_legacy.template.json" \
  "$anchor_calibration_v11_auth" \
  "$anchor_protocol" \
  "$anchor_preflight/preflight_report.json" \
  "$anchor_smoke/smoke_manifest.json"
run_expected_failure anchor_calibration_R200_v11 \
  "$anchor_calibration_v11/calibration_report.json" \
  .venv/bin/aipw-calibration \
  --protocol "$anchor_protocol" \
  --authorization "$anchor_calibration_v11_auth" \
  --output "$anchor_calibration_v11" --workers "$workers_8"

anchor_calibration_auth="$runtime_config_dir/anchor_calibration_v12.json"
prepare_authorization anchor_calibration_v12 \
  "$public_config_root/anchor/calibration_R200.template.json" \
  "$anchor_calibration_auth" \
  "$anchor_protocol" \
  "$anchor_preflight/preflight_report.json" \
  "$anchor_smoke/smoke_manifest.json" \
  "$anchor_calibration_v11/calibration_report.json"
run_step anchor_calibration_R200_v12 \
  .venv/bin/aipw-calibration \
  --protocol "$anchor_protocol" \
  --authorization "$anchor_calibration_auth" \
  --output "$anchor_calibration" --workers "$workers_8"

anchor_production_auth="$runtime_config_dir/anchor_production.json"
prepare_authorization anchor_production \
  "$public_config_root/anchor/production_R1000.template.json" \
  "$anchor_production_auth" \
  "$anchor_protocol" \
  "$anchor_preflight/preflight_report.json" \
  "$anchor_smoke/smoke_manifest.json" \
  "$anchor_calibration_v11/calibration_report.json" \
  "$anchor_calibration/calibration_report.json"
run_step anchor_production_R1000 \
  .venv/bin/aipw-calibration \
  --protocol "$anchor_protocol" \
  --authorization "$anchor_production_auth" \
  --output "$anchor_production" --workers "$workers_8"

# ---------------------------------------------------------------------------
# 2. External-design extension
# ---------------------------------------------------------------------------
extension_root="$release_root/extension_v1"
extension_preflight="$extension_root/preflight"
extension_smoke="$extension_root/smoke_R2"
extension_calibration="$extension_root/calibration_R200"
extension_production="$extension_root/production_R1000"
extension_protocol="$runtime_config_dir/extension_design.json"

prepare_authorization extension_protocol \
  "$public_config_root/extension/design.template.json" \
  "$extension_protocol" \
  "$anchor_protocol" \
  "$anchor_preflight/preflight_report.json"

run_step extension_preflight \
  .venv/bin/aipw-extension-preflight \
  --protocol "$extension_protocol" \
  --output "$extension_preflight" --workers "$workers_8"

extension_smoke_auth="$runtime_config_dir/extension_smoke.json"
prepare_authorization extension_stage \
  "$public_config_root/extension/smoke_R2.template.json" \
  "$extension_smoke_auth" "$extension_protocol" "$workers_8"
run_step extension_smoke_R2 \
  .venv/bin/aipw-extension-run \
  --protocol "$extension_protocol" \
  --authorization "$extension_smoke_auth" \
  --output "$extension_smoke" --workers "$workers_8"

extension_calibration_auth="$runtime_config_dir/extension_calibration.json"
prepare_authorization extension_stage \
  "$public_config_root/extension/calibration_R200.template.json" \
  "$extension_calibration_auth" "$extension_protocol" "$workers_8"
run_step extension_calibration_R200 \
  .venv/bin/aipw-extension-run \
  --protocol "$extension_protocol" \
  --authorization "$extension_calibration_auth" \
  --output "$extension_calibration" --workers "$workers_8"

extension_production_auth="$runtime_config_dir/extension_production.json"
prepare_authorization extension_stage \
  "$public_config_root/extension/production_R1000.template.json" \
  "$extension_production_auth" \
  "$extension_protocol" "$workers_8" \
  "$extension_preflight/preflight_report.json" \
  "$extension_smoke/run_report.json" \
  "$extension_calibration/run_report.json"
run_step extension_production_R1000 \
  .venv/bin/aipw-extension-run \
  --protocol "$extension_protocol" \
  --authorization "$extension_production_auth" \
  --output "$extension_production" --workers "$workers_8"

# ---------------------------------------------------------------------------
# 3. Model-I/variance/frailty companion study
# ---------------------------------------------------------------------------
companion_root="$release_root/aipw_v2_companion"
companion_preflight="$companion_root/preflight"
companion_smoke="$companion_root/smoke_R2"
companion_calibration="$companion_root/calibration_R200"
companion_production="$companion_root/production_R1000"
companion_protocol="$runtime_config_dir/companion_design.json"

prepare_authorization v2_protocol \
  "$public_config_root/companion/design.template.json" \
  "$companion_protocol" \
  "$anchor_protocol" \
  "$extension_protocol" \
  "$anchor_production/production_report.json" \
  "$anchor_production/summary.csv" \
  "$extension_production/run_report.json" \
  "$extension_production/summary.csv" \
  "$extension_preflight/preflight_report.json"

run_step companion_preflight \
  .venv/bin/aipw-v2-preflight \
  --protocol "$companion_protocol" \
  --output "$companion_preflight" --workers "$workers_6"

companion_smoke_auth="$runtime_config_dir/companion_smoke.json"
prepare_authorization v2_stage \
  "$public_config_root/companion/smoke_R2.template.json" \
  "$companion_smoke_auth" "$companion_protocol" "$workers_6" \
  "$companion_preflight/preflight_report.json"
run_step companion_smoke_R2 \
  .venv/bin/aipw-v2-run \
  --protocol "$companion_protocol" \
  --authorization "$companion_smoke_auth" \
  --output "$companion_smoke" --workers "$workers_6"

companion_calibration_auth="$runtime_config_dir/companion_calibration.json"
prepare_authorization v2_stage \
  "$public_config_root/companion/calibration_R200.template.json" \
  "$companion_calibration_auth" "$companion_protocol" "$workers_6" \
  "$companion_preflight/preflight_report.json" \
  "$companion_smoke/run_report.json"
run_step companion_calibration_R200 \
  .venv/bin/aipw-v2-run \
  --protocol "$companion_protocol" \
  --authorization "$companion_calibration_auth" \
  --output "$companion_calibration" --workers "$workers_6"

companion_production_auth="$runtime_config_dir/companion_production.json"
prepare_authorization v2_stage \
  "$public_config_root/companion/production_R1000.template.json" \
  "$companion_production_auth" "$companion_protocol" "$workers_6" \
  "$companion_preflight/preflight_report.json" \
  "$companion_calibration/run_report.json"
run_step companion_production_R1000 \
  .venv/bin/aipw-v2-run \
  --protocol "$companion_protocol" \
  --authorization "$companion_production_auth" \
  --output "$companion_production" --workers "$workers_6"

# ---------------------------------------------------------------------------
# 4. Paired Wang-II comparison
# ---------------------------------------------------------------------------
wang_root="$release_root/wang_2024_comparison"
wang_preflight_config="$runtime_config_dir/wang_preflight.json"
prepare_authorization wang_preflight \
  "$public_config_root/wang/preflight.template.json" \
  "$wang_preflight_config"
run_step wang_preflight \
  .venv/bin/wang-2024-study preflight \
  --config "$wang_preflight_config" --results-root "$wang_root"
wang_preflight_output=$(wang_stage_output "$wang_root" preflight)

wang_protocol="$runtime_config_dir/wang_protocol.json"
prepare_authorization wang_protocol \
  "$public_config_root/wang/protocol.template.json" "$wang_protocol"

wang_smoke_auth="$runtime_config_dir/wang_smoke.json"
prepare_authorization wang_stage \
  "$public_config_root/wang/smoke_R2.template.json" "$wang_smoke_auth" \
  "$wang_protocol" "$workers_8" \
  "$wang_preflight_output/preflight_report.json"
run_step wang_smoke_R2 \
  .venv/bin/wang-2024-same-data \
  --stage-config "$wang_smoke_auth" --results-root "$wang_root"
wang_smoke_output=$(wang_stage_output "$wang_root" smoke)

wang_calibration_auth="$runtime_config_dir/wang_calibration.json"
prepare_authorization wang_stage \
  "$public_config_root/wang/calibration_R200.template.json" \
  "$wang_calibration_auth" "$wang_protocol" "$workers_8" \
  "$wang_preflight_output/preflight_report.json" \
  "$wang_smoke_output/report.json"
run_step wang_calibration_R200 \
  .venv/bin/wang-2024-same-data \
  --stage-config "$wang_calibration_auth" --results-root "$wang_root"
wang_calibration_output=$(wang_stage_output "$wang_root" calibration)

wang_production_protocol="$runtime_config_dir/wang_production_protocol.json"
prepare_authorization wang_production_protocol \
  "$public_config_root/wang/production_protocol.template.json" \
  "$wang_production_protocol" "$wang_protocol"
wang_auth="$runtime_config_dir/wang_production.json"
prepare_authorization wang_stage \
  "$public_config_root/wang/production_R1000.template.json" "$wang_auth" \
  "$wang_production_protocol" "$workers_8" \
  "$wang_preflight_output/preflight_report.json" \
  "$wang_smoke_output/report.json" \
  "$wang_calibration_output/report.json"
run_step wang_production_R1000 \
  .venv/bin/wang-2024-same-data \
  --stage-config "$wang_auth" --results-root "$wang_root"
wang_output=$(wang_stage_output "$wang_root" production)

comparison_root="$release_root/comparison_v1_1"
run_step studies_1B_2_3 \
  .venv/bin/python -m panel_count_sim.simulation.comparison.production.runner \
  --workers "$workers_8" --run "$comparison_root"

render_studies() {
  run_step render_studies .venv/bin/python -m panel_count_sim.reporting.comparison_paper \
    --release "$release_root" --output "$release_root/exhibits"
}

if ((dry_run)); then
  render_studies
  echo
  echo "Dry run complete. No environment, simulation, or result file was created."
  exit 0
fi

PYTHONPATH=src .venv/bin/python - "$project_root" "$release_root" \
  "$anchor_production" "$extension_production" "$companion_production" \
  "$wang_output" "$comparison_root" <<'PY'
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy
import scipy

project_root, release_root, anchor, extension, companion, wang, comparison = map(
    Path, sys.argv[1:]
)
project_root = project_root.resolve()
release_root = release_root.resolve()
summary_dir = release_root / "publication_summaries"
summary_dir.mkdir()

studies = {
    "anchor_v13": {
        "root": anchor,
        "report": anchor / "production_report.json",
        "summary": anchor / "summary.csv",
    },
    "extension_v1": {
        "root": extension,
        "report": extension / "run_report.json",
        "summary": extension / "summary.csv",
    },
    "aipw_v2_companion": {
        "root": companion,
        "report": companion / "run_report.json",
        "summary": companion / "summary.csv",
        "baseline_summary": companion / "baseline_summary.csv",
    },
    "wang_2024_comparison": {
        "root": wang,
        "report": wang / "report.json",
        "summary": wang / "summary.csv",
    },
    "comparison_v1_1": {
        "root": comparison,
        "index": comparison / "index.json",
        "preflight": comparison / "preflight.json",
    },
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


for name, files in studies.items():
    for key, path in tuple(files.items()):
        path = path.resolve()
        if key != "root" and not path.is_file():
            raise FileNotFoundError(path)
        files[key] = path
        if key in {"summary", "baseline_summary"}:
            target = summary_dir / f"{name}_{path.name}"
            shutil.copy2(path, target)

try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
except (OSError, subprocess.CalledProcessError):
    git_commit = None

manifest = {
    "schema_version": "panel-count-publication-reproduction-2",
    "status": "completed",
    "claim": (
        "Fixed seeds and frozen configurations support statistical reproduction; "
        "cross-platform byte identity is not guaranteed."
    ),
    "git_commit": git_commit,
    "environment": {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "matplotlib": version("matplotlib"),
    },
    "studies": {},
}
for name, files in studies.items():
    entry = {}
    for key, value in files.items():
        path = Path(value)
        entry[key] = str(path.relative_to(release_root))
        if key != "root":
            entry[f"{key}_sha256"] = digest(path)
    manifest["studies"][name] = entry

(release_root / "reproduction_manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

render_studies

{
  echo "completed_utc=$(date -u +%Y%m%dT%H%M%SZ)"
  echo "manifest=reproduction_manifest.json"
} >> "$release_root/run_environment.txt"

echo
echo "Publication simulation reproduction completed."
echo "Output:   $release_root"
echo "Manifest: $release_root/reproduction_manifest.json"
echo "Summaries: $release_root/publication_summaries"
echo "Tables and figures: $release_root/exhibits"
