"""Command-line preview for configured data-generating scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .estimators.benchmark import EstimationResult, FitOptions, fit_panel_count_model
from .dgm import simulate_replication
from .validation.identification import (
    IdentificationPreflightControls,
    run_identification_preflight,
)
from .config import ModelKind, load_scenario_file, preset_scenarios


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="optional JSON scenario file; code presets are used when omitted",
    )
    parser.add_argument("--scenario", help="scenario_id to generate")
    parser.add_argument("--master-seed", type=int, default=20260720)
    parser.add_argument("--replication", type=int, default=0)
    parser.add_argument(
        "--fit",
        nargs="?",
        const="configured",
        choices=("configured", "common", "cluster-specific", "both"),
        help=(
            "fit the configured model when supplied without a value, or select "
            "common, cluster-specific, or both"
        ),
    )
    parser.add_argument("--initial-beta", type=float, default=0.0)
    parser.add_argument("--initial-gamma", type=float, default=0.0)
    parser.add_argument("--fixed-beta", type=float)
    parser.add_argument("--fixed-gamma", type=float)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="run the independent DGM-level population-identification preflight",
    )
    parser.add_argument("--preflight-seed", type=int, default=910247)
    parser.add_argument("--preflight-clusters-per-batch", type=int, default=2_000)
    parser.add_argument("--preflight-batches", type=int, default=4)
    parser.add_argument("--preflight-grid-points", type=int, default=5)
    parser.add_argument(
        "--list",
        action="store_true",
        help="list configured scenario identifiers and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scenarios = preset_scenarios() if args.config is None else load_scenario_file(args.config)
    if args.list:
        for scenario_id in scenarios:
            print(scenario_id)
        return 0
    if args.scenario is None:
        raise SystemExit("--scenario is required unless --list is used")
    if args.scenario not in scenarios:
        choices = ", ".join(scenarios)
        raise SystemExit(
            f"unknown scenario {args.scenario!r}; choose one of: {choices}"
        )

    config = scenarios[args.scenario]
    dataset = simulate_replication(
        config,
        master_seed=args.master_seed,
        replication_id=args.replication,
    )
    observed = dataset.observed
    visits_per_subject = np.diff(observed.visit_offsets)
    has_visit = visits_per_subject > 0
    last_positions = observed.visit_offsets[1:][has_visit] - 1
    last_counts = observed.panel_count[last_positions]
    summary = {
        "scenario_id": config.scenario_id,
        "replication_id": args.replication,
        "n_clusters": config.n_clusters,
        "n_subjects": observed.n_subjects,
        "n_observations": observed.n_observations,
        "mean_visits_per_subject": float(visits_per_subject.mean()),
        "subjects_without_visits": int((~has_visit).sum()),
        "mean_last_observed_count": (
            float(last_counts.mean()) if last_counts.size else None
        ),
        "observation_scheme": config.observation_scheme.value,
        "administrative_survival_probability": (
            config.administrative_survival_probability
        ),
        "fixed_grid_attendance_probability": (
            config.fixed_grid_attendance_probability
        ),
    }
    exit_code = 0
    options = FitOptions(
        initial_beta=args.initial_beta,
        initial_gamma=args.initial_gamma,
        fixed_beta=args.fixed_beta,
        fixed_gamma=args.fixed_gamma,
    )
    selected_models = _selected_models(args.fit or "configured", config.model)
    preflight_results = {}
    if args.preflight:
        preflight_controls = IdentificationPreflightControls(
            clusters_per_batch=args.preflight_clusters_per_batch,
            n_batches=args.preflight_batches,
            grid_points_per_parameter=args.preflight_grid_points,
        )
        compatible_models = tuple(
            model
            for model in selected_models
            if not (
                model is ModelKind.COMMON_BASELINE
                and config.model is ModelKind.CLUSTER_SPECIFIC_BASELINE
            )
        )
        skipped_models = tuple(
            model for model in selected_models if model not in compatible_models
        )
        preflight_results = {
            model: run_identification_preflight(
                config,
                model,
                fit_options=options,
                controls=preflight_controls,
                master_seed=args.preflight_seed,
            )
            for model in compatible_models
        }
        summary["population_identification_preflight"] = {
            model.value: result.to_dict()
            for model, result in preflight_results.items()
        }
        if skipped_models:
            summary["population_identification_preflight_skipped"] = {
                model.value: (
                    "the fitted baseline structure is deliberately misspecified "
                    "for this DGM"
                )
                for model in skipped_models
            }
        if not all(
            result.status.value == "numerically_supported"
            for result in preflight_results.values()
        ):
            exit_code = 3
    if args.fit is not None:
        fits = {
            model.value: fit_panel_count_model(
                observed,
                model,
                options=options,
                identification_preflight=preflight_results.get(model),
            )
            for model in selected_models
        }
        summary["fits"] = {
            model_name: _fit_summary(result)
            for model_name, result in fits.items()
        }
        if not all(result.diagnostics.success for result in fits.values()):
            exit_code = max(exit_code, 2)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return exit_code


def _selected_models(selection: str, configured: ModelKind) -> tuple[ModelKind, ...]:
    if selection == "configured":
        return (configured,)
    if selection == "common":
        return (ModelKind.COMMON_BASELINE,)
    if selection == "cluster-specific":
        return (ModelKind.CLUSTER_SPECIFIC_BASELINE,)
    return (ModelKind.COMMON_BASELINE, ModelKind.CLUSTER_SPECIFIC_BASELINE)


def _fit_summary(result: EstimationResult) -> dict[str, object]:
    baseline_summary: dict[str, object] | None = None
    if result.baseline is not None:
        baseline_summary = {
            "n_grid_points": int(result.baseline.times.size),
            "last_time": float(result.baseline.times[-1]),
            "last_raw_value": float(result.baseline.raw_values[-1]),
            "last_monotone_value": float(result.baseline.monotone_values[-1]),
            "zero_denominators": result.diagnostics.zero_baseline_denominators,
        }
    return {
        "success": result.diagnostics.success,
        "theory_scope": _theory_scope_summary(result),
        "estimate": {
            name: float(value)
            for name, value in zip(
                result.parameter_names, result.estimate, strict=True
            )
        },
        "standard_error": {
            name: _finite_or_none(value)
            for name, value in zip(
                result.parameter_names, result.standard_error, strict=True
            )
        },
        "omit_observation_correction_standard_error": {
            name: _finite_or_none(value)
            for name, value in zip(
                result.parameter_names,
                result.omit_observation_correction_standard_error,
                strict=True,
            )
        },
        "naive_standard_error": {
            name: _finite_or_none(value)
            for name, value in zip(
                result.parameter_names, result.naive_standard_error, strict=True
            )
        },
        "score_infinity_norm": result.diagnostics.score_infinity_norm,
        "sensitivity_condition_number": _finite_or_none(
            result.diagnostics.sensitivity_condition_number
        ),
        "mean_validity_violations": result.diagnostics.mean_validity_violations,
        "minimum_fitted_mean_increment": _finite_or_none(
            result.diagnostics.minimum_fitted_mean_increment
        ),
        "baseline": baseline_summary,
        "message": result.diagnostics.message,
    }


def _finite_or_none(value: float | None) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None


def _theory_scope_summary(result: EstimationResult) -> dict[str, object]:
    scope = result.diagnostics.theory_scope
    return {
        "baseline_structure_compatible": scope.baseline_structure_compatible,
        "parameter_restriction_compatible": (
            scope.parameter_restriction_compatible
        ),
        "model_specification_compatible": scope.model_specification_compatible,
        "bounded_covariate_condition": scope.bounded_covariate_condition,
        "strict_mean_validity_condition": scope.strict_mean_validity_condition,
        "fixed_grid_condition": scope.fixed_grid_condition,
        "step_baseline_condition": scope.step_baseline_condition,
        "population_identification_status": (
            scope.population_identification_status.value
        ),
        "regression_asymptotics_within_scope": (
            scope.regression_asymptotics_within_scope
        ),
        "baseline_gridpoint_consistency_within_scope": (
            scope.baseline_gridpoint_consistency_within_scope
        ),
        "baseline_uniform_curve_consistency_within_scope": (
            scope.baseline_uniform_curve_consistency_within_scope
        ),
        "sandwich_consistency_within_scope": (
            scope.sandwich_consistency_within_scope
        ),
        "notes": list(scope.notes),
    }


if __name__ == "__main__":
    raise SystemExit(main())
