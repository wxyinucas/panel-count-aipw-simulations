"""Truth-root, Jacobian, and projected-centering preflight for AIPW."""

from __future__ import annotations

import json
import multiprocessing
import os
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite, log
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.special import expit

from ..config import AIPWCorrectness, ModelKind
from ..estimators.aipw import (
    AIPWOptions,
    _cluster_stack,
    _initial_stack,
    _model_ii_pair_arrays,
    _model_ii_theta_by_visit,
    _prepare_aipw_data,
    fit_aipw,
)
from ..simulation.aipw_dgm import (
    AIPWDesign,
    generate_aipw_dataset,
    history_dependent_sensitivity_design,
    structural_aipw_designs,
)
from ..simulation.aipw_protocol import (
    AIPWProductionProtocol,
    load_aipw_production_protocol,
)
from .provenance import aipw_preflight_implementation_hash


FloatArray = NDArray[np.float64]
SCHEMA_VERSION = "aipw-truth-root-preflight-6"


@dataclass(frozen=True, slots=True)
class AIPWPreflightControls:
    """Gates frozen before inspecting a truth-root preflight."""

    clusters_per_batch: int = 200
    n_batches: int = 8
    master_seed: int = 20261123
    finite_difference_relative_step: float = 2e-5
    minimum_nuisance_singular_value: float = 1e-3
    minimum_profiled_singular_value: float = 1e-3
    maximum_nuisance_condition_number: float = 1e8
    maximum_profiled_condition_number: float = 1e6
    truth_score_standardized_limit: float = 3.0
    negative_control_standardized_minimum: float = 2.0
    unconstrained_theta_standardized_limit: float = 3.0
    maximum_nuisance_score_infinity_norm: float = 1e-7
    minimum_working_probability: float = 0.02
    maximum_singular_value_mcse_ratio: float = 0.5
    projected_centering_standardized_limit: float = 3.0
    maximum_correct_pair_propensity_structural_rmse: float = 1e-10
    minimum_wrong_pair_propensity_structural_rmse: float = 0.02
    maximum_correct_conditional_regression_structural_l2: float = 1e-10
    minimum_wrong_conditional_regression_structural_l2: float = 0.02
    minimum_wrong_conditional_regression_relative_l2: float = 0.25
    minimum_wrong_conditional_signal_l2: float = 0.03
    batch_assignment: str = "contiguous"

    @property
    def total_clusters(self) -> int:
        return self.clusters_per_batch * self.n_batches

    def validate(self) -> None:
        if self.clusters_per_batch <= 0 or self.n_batches < 2:
            raise ValueError("preflight requires positive batches and two batches")
        if self.master_seed < 0:
            raise ValueError("master_seed cannot be negative")
        values = tuple(
            value
            for name, value in asdict(self).items()
            if name
            not in {
                "clusters_per_batch",
                "n_batches",
                "master_seed",
                "batch_assignment",
            }
        )
        if not all(isfinite(value) and value > 0 for value in values):
            raise ValueError("all AIPW preflight thresholds must be positive")
        if self.minimum_working_probability >= 0.5:
            raise ValueError("minimum_working_probability must be below 0.5")
        if self.batch_assignment not in {"contiguous", "round_robin"}:
            raise ValueError("unsupported preflight batch_assignment")


@dataclass(frozen=True, slots=True)
class AIPWBranchPreflightResult:
    model: ModelKind
    correctness: AIPWCorrectness
    expected_truth_root: bool
    passed: bool
    blocking: bool
    design: AIPWDesign
    truth: FloatArray
    constrained_stack: FloatArray
    unconstrained_estimate: FloatArray
    unconstrained_standard_error: FloatArray
    unconstrained_theta_z: FloatArray
    truth_score: FloatArray
    truth_score_mcse: FloatArray
    truth_score_z: FloatArray
    nuisance_score_infinity_norm: float
    minimum_working_probability: float
    maximum_working_probability: float
    raw_jacobian: FloatArray
    nuisance_block: FloatArray
    profiled_theta_jacobian: FloatArray
    nuisance_singular_values: FloatArray
    profiled_singular_values: FloatArray
    nuisance_condition_number: float
    profiled_condition_number: float
    batch_nuisance_minimum_singular_values: FloatArray
    batch_profiled_minimum_singular_values: FloatArray
    nuisance_minimum_singular_value_mcse: float
    profiled_minimum_singular_value_mcse: float
    gates: dict[str, bool]
    nuisance_misspecification: dict[str, Any]
    truth_score_by_visit: tuple[dict[str, Any], ...]
    notes: tuple[str, ...]
    elapsed_seconds: float = 0.0

    @property
    def branch(self) -> AIPWCorrectness:
        return self.correctness

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["model"] = self.model.value
        values["correctness"] = self.correctness.value
        values["design"] = _jsonable(values["design"])
        return _jsonable(values)


@dataclass(frozen=True, slots=True)
class AIPWPreflightReport:
    schema_version: str
    design_version: str
    implementation_hash: str
    design_hash: str
    protocol_config_hash: str | None
    estimator_options: AIPWOptions
    controls: AIPWPreflightControls
    passed: bool
    results: tuple[AIPWBranchPreflightResult, ...]
    projected_centering: dict[str, Any]
    timing_seconds: dict[str, Any]
    parallelism: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "design_version": self.design_version,
            "implementation_hash": self.implementation_hash,
            "design_hash": self.design_hash,
            "protocol_config_hash": self.protocol_config_hash,
            "estimator_options": asdict(self.estimator_options),
            "controls": asdict(self.controls),
            "passed": self.passed,
            "results": [result.to_dict() for result in self.results],
            "projected_centering": _jsonable(self.projected_centering),
            "timing_seconds": _jsonable(self.timing_seconds),
            "parallelism": _jsonable(self.parallelism),
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


def run_aipw_preflight(
    controls: AIPWPreflightControls | None = None,
) -> AIPWPreflightReport:
    """Run six structural cells and an independent non-iid centering check."""

    frozen = AIPWPreflightControls() if controls is None else controls
    frozen.validate()
    designs = structural_aipw_designs(n_clusters=frozen.total_clusters) + (
        history_dependent_sensitivity_design(n_clusters=frozen.total_clusters),
    )
    options = AIPWOptions(
        initial_beta=designs[0].beta,
        initial_gamma=designs[0].gamma,
        minimum_working_probability=frozen.minimum_working_probability,
        jacobian_condition_limit=max(
            frozen.maximum_nuisance_condition_number,
            frozen.maximum_profiled_condition_number,
        ),
    )
    projected_design = AIPWDesign(
        design_version="aipw_projected_centering_v1",
        model=ModelKind.COMMON_BASELINE,
        correctness=AIPWCorrectness.BOTH_CORRECT,
        n_clusters=frozen.total_clusters,
        center_covariate_logit_slope=log(3.0),
        n_center_strata=3,
    )
    return _run_preflight_suite(
        frozen,
        designs,
        projected_design,
        options,
        protocol_config_hash=None,
        design_version=designs[0].design_version,
    )


def run_protocol_matched_preflight(
    protocol: AIPWProductionProtocol,
    *,
    max_workers: int = 1,
) -> AIPWPreflightReport:
    """Run the exact six-point design and controls frozen in a protocol file."""

    controls, designs, projected_design, options = protocol_matched_preflight_plan(
        protocol
    )
    return _run_preflight_suite(
        controls,
        designs,
        projected_design,
        options,
        protocol_config_hash=protocol.source_sha256,
        design_version=protocol.protocol_version,
        max_workers=max_workers,
        blocking_result_count=len(protocol.core_designs()),
    )


def protocol_matched_preflight_plan(
    protocol: AIPWProductionProtocol,
) -> tuple[
    AIPWPreflightControls,
    tuple[AIPWDesign, ...],
    AIPWDesign,
    AIPWOptions,
]:
    """Resolve the exact preflight plan without generating any random data."""

    specification = protocol.preflight_spec
    controls = AIPWPreflightControls(
        clusters_per_batch=int(specification["clusters_per_batch"]),
        n_batches=int(specification["n_batches"]),
        master_seed=int(specification["master_seed"]),
        finite_difference_relative_step=float(
            specification["finite_difference_relative_step"]
        ),
        minimum_nuisance_singular_value=float(
            specification["minimum_nuisance_singular_value"]
        ),
        minimum_profiled_singular_value=float(
            specification["minimum_profiled_singular_value"]
        ),
        maximum_nuisance_condition_number=float(
            specification["maximum_nuisance_condition_number"]
        ),
        maximum_profiled_condition_number=float(
            specification["maximum_profiled_condition_number"]
        ),
        truth_score_standardized_limit=float(
            specification["truth_score_standardized_limit"]
        ),
        negative_control_standardized_minimum=float(
            specification["negative_control_standardized_minimum"]
        ),
        unconstrained_theta_standardized_limit=float(
            specification["unconstrained_theta_standardized_limit"]
        ),
        maximum_nuisance_score_infinity_norm=float(
            specification["maximum_nuisance_score_infinity_norm"]
        ),
        minimum_working_probability=float(
            specification["minimum_working_probability"]
        ),
        maximum_singular_value_mcse_ratio=float(
            specification["maximum_singular_value_mcse_ratio"]
        ),
        projected_centering_standardized_limit=float(
            specification["projected_centering_standardized_limit"]
        ),
        maximum_correct_pair_propensity_structural_rmse=float(
            specification["maximum_correct_pair_propensity_structural_rmse"]
        ),
        minimum_wrong_pair_propensity_structural_rmse=float(
            specification["minimum_wrong_pair_propensity_structural_rmse"]
        ),
        maximum_correct_conditional_regression_structural_l2=float(
            specification["maximum_correct_conditional_regression_structural_l2"]
        ),
        minimum_wrong_conditional_regression_structural_l2=float(
            specification["minimum_wrong_conditional_regression_structural_l2"]
        ),
        minimum_wrong_conditional_regression_relative_l2=float(
            specification["minimum_wrong_conditional_regression_relative_l2"]
        ),
        minimum_wrong_conditional_signal_l2=float(
            specification["minimum_wrong_conditional_signal_l2"]
        ),
        batch_assignment=str(specification["batch_assignment"]),
    )
    controls.validate()
    designs = protocol.core_designs(n_clusters=controls.total_clusters) + (
        protocol.history_sensitivity_design(n_clusters=controls.total_clusters),
    )
    return (
        controls,
        designs,
        protocol.projected_centering_design(n_clusters=controls.total_clusters),
        protocol.estimator_options,
    )


def _run_preflight_suite(
    frozen: AIPWPreflightControls,
    designs: tuple[AIPWDesign, ...],
    projected_design: AIPWDesign,
    options: AIPWOptions,
    *,
    protocol_config_hash: str | None,
    design_version: str,
    max_workers: int = 1,
    blocking_result_count: int | None = None,
) -> AIPWPreflightReport:
    """Shared runner; callers must supply every design and numerical option."""

    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    started = perf_counter()
    children = np.random.SeedSequence(frozen.master_seed).spawn(len(designs) + 1)
    task_count = len(designs) + 1
    active_workers = min(max_workers, task_count)
    completed: list[AIPWBranchPreflightResult | None] = [None] * len(designs)
    completion_count = 0
    if active_workers == 1:
        for index, (design, seed) in enumerate(
            zip(designs, children[:-1], strict=True)
        ):
            result = _timed_branch_preflight(design, frozen, seed, options)
            completed[index] = result
            completion_count += 1
            _print_branch_progress(completion_count, task_count, result)
        projected_centering = _timed_projected_preflight(
            frozen, children[-1], projected_design, options
        )
        completion_count += 1
        _print_projected_progress(
            completion_count, task_count, projected_centering
        )
    else:
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=active_workers, mp_context=context
        ) as executor:
            branch_futures = {
                executor.submit(
                    _timed_branch_preflight,
                    design,
                    frozen,
                    seed,
                    options,
                ): index
                for index, (design, seed) in enumerate(
                    zip(designs, children[:-1], strict=True)
                )
            }
            projected_future = executor.submit(
                _timed_projected_preflight,
                frozen,
                children[-1],
                projected_design,
                options,
            )
            all_futures = [*branch_futures, projected_future]
            projected_centering = {}
            for future in as_completed(all_futures):
                completion_count += 1
                if future is projected_future:
                    projected_centering = future.result()
                    _print_projected_progress(
                        completion_count, task_count, projected_centering
                    )
                else:
                    result = future.result()
                    completed[branch_futures[future]] = result
                    _print_branch_progress(
                        completion_count, task_count, result
                    )
    if any(result is None for result in completed):
        raise RuntimeError("a branch preflight result is missing")
    raw_results = tuple(result for result in completed if result is not None)
    blocking_count = (
        len(raw_results)
        if blocking_result_count is None
        else blocking_result_count
    )
    if not 0 <= blocking_count <= len(raw_results):
        raise ValueError("blocking_result_count is outside the result range")
    results = tuple(
        replace(result, blocking=index < blocking_count)
        for index, result in enumerate(raw_results)
    )
    design_payload = {
        "designs": [_jsonable(asdict(design)) for design in designs],
        "projected_centering_design": _jsonable(asdict(projected_design)),
        "estimator_options": asdict(options),
    }
    design_hash = sha256(
        json.dumps(design_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return AIPWPreflightReport(
        schema_version=SCHEMA_VERSION,
        design_version=design_version,
        implementation_hash=aipw_preflight_implementation_hash(),
        design_hash=design_hash,
        protocol_config_hash=protocol_config_hash,
        estimator_options=options,
        controls=frozen,
        passed=(
            all(result.passed for result in results if result.blocking)
            and bool(projected_centering["passed"])
        ),
        results=results,
        projected_centering=projected_centering,
        timing_seconds={
            "wall": perf_counter() - started,
            "branch": {
                f"{result.design.design_version}/{result.model.value}/"
                f"{result.correctness.value}": (
                    result.elapsed_seconds
                )
                for result in results
            },
            "projected_centering": projected_centering["elapsed_seconds"],
        },
        parallelism={
            "logical_cpu_count": os.cpu_count(),
            "requested_workers": max_workers,
            "active_worker_cap": active_workers,
            "independent_tasks": task_count,
            "numeric_threads_per_worker": 1,
        },
    )


def _timed_branch_preflight(
    design: AIPWDesign,
    controls: AIPWPreflightControls,
    seed: np.random.SeedSequence,
    options: AIPWOptions,
) -> AIPWBranchPreflightResult:
    started = perf_counter()
    result = _run_branch_preflight(
        design, controls, np.random.default_rng(seed), options
    )
    return replace(result, elapsed_seconds=perf_counter() - started)


def _timed_projected_preflight(
    controls: AIPWPreflightControls,
    seed: np.random.SeedSequence,
    design: AIPWDesign,
    options: AIPWOptions,
) -> dict[str, Any]:
    started = perf_counter()
    result = _run_projected_centering_preflight(
        controls,
        np.random.default_rng(seed),
        design=design,
        options=options,
    )
    return {**result, "elapsed_seconds": perf_counter() - started}


def _print_branch_progress(
    completed: int,
    total: int,
    result: AIPWBranchPreflightResult,
) -> None:
    print(
        f"[{completed:02d}/{total:02d}] {result.design.design_version}/"
        f"{result.model.value}/{result.correctness.value}: "
        f"passed={result.passed} elapsed={result.elapsed_seconds:.3f}s",
        flush=True,
    )


def _print_projected_progress(
    completed: int,
    total: int,
    result: dict[str, Any],
) -> None:
    print(
        f"[{completed:02d}/{total:02d}] non-iid projected centering: "
        f"passed={result['passed']} elapsed={result['elapsed_seconds']:.3f}s",
        flush=True,
    )


def _run_branch_preflight(
    design: AIPWDesign,
    controls: AIPWPreflightControls,
    rng: np.random.Generator,
    options: AIPWOptions,
) -> AIPWBranchPreflightResult:
    generated = generate_aipw_dataset(design, rng)
    data = _prepare_aipw_data(generated.observed, options)
    truth = np.array([design.beta, design.gamma], dtype=np.float64)
    constrained_stack = _solve_nuisance_at_truth(data, design.model, truth, options)
    cluster_stack, minimum_probability, maximum_probability = _cluster_stack(
        data, constrained_stack, design.model
    )
    nuisance_score_norm = float(
        np.linalg.norm(cluster_stack[:, 2:].mean(axis=0), ord=np.inf)
    )
    truth_score = cluster_stack[:, :2].mean(axis=0)
    batch_truth_scores = _batch_means(cluster_stack[:, :2], controls)
    truth_score_mcse = batch_truth_scores.std(axis=0, ddof=1) / np.sqrt(
        controls.n_batches
    )
    truth_score_z = np.abs(truth_score) / np.maximum(truth_score_mcse, 1e-12)

    derivatives = _cluster_derivative_tensor(
        data,
        constrained_stack,
        design.model,
        controls.finite_difference_relative_step,
    )
    raw_jacobian = derivatives.mean(axis=0)
    nuisance, profiled = _partition_jacobian(raw_jacobian)
    nuisance_sv = np.linalg.svd(nuisance, compute_uv=False)
    profiled_sv = np.linalg.svd(profiled, compute_uv=False)
    batch_nuisance, batch_profiled = _batch_rank_diagnostics(
        derivatives, controls
    )
    nuisance_mcse = float(
        batch_nuisance.std(ddof=1) / np.sqrt(controls.n_batches)
    )
    profiled_mcse = float(
        batch_profiled.std(ddof=1) / np.sqrt(controls.n_batches)
    )
    nuisance_minimum = float(nuisance_sv[-1])
    profiled_minimum = float(profiled_sv[-1])
    nuisance_condition = float(np.linalg.cond(nuisance))
    profiled_condition = float(np.linalg.cond(profiled))

    unconstrained = fit_aipw(generated.observed, design.model, options=options)
    unconstrained_z = np.abs(unconstrained.estimate - truth) / np.maximum(
        unconstrained.standard_error, 1e-12
    )
    expected_truth_root = design.correctness is not AIPWCorrectness.BOTH_WRONG
    if expected_truth_root:
        truth_behavior = bool(
            np.max(truth_score_z) <= controls.truth_score_standardized_limit
            and np.max(unconstrained_z)
            <= controls.unconstrained_theta_standardized_limit
        )
    else:
        truth_behavior = bool(
            np.max(truth_score_z)
            >= controls.negative_control_standardized_minimum
            and np.max(unconstrained_z)
            >= controls.negative_control_standardized_minimum
        )

    visit_diagnostics = _truth_score_visit_diagnostics(
        data, constrained_stack, design.model, controls
    )
    misspecification = _nuisance_misspecification_diagnostics(
        generated, data, constrained_stack, design
    )
    propensity_rmse = float(
        misspecification["pair_propensity_structural_rmse"]
    )
    regression_l2 = float(
        misspecification["conditional_regression_structural_l2"]
    )
    regression_relative_l2 = float(
        misspecification["conditional_regression_relative_l2"]
    )
    conditional_signal_l2 = float(
        misspecification["conditional_signal_l2"]
    )
    gates = {
        "nuisance_root": (
            nuisance_score_norm <= controls.maximum_nuisance_score_infinity_norm
        ),
        "unconstrained_solver": bool(unconstrained.diagnostics.success),
        "truth_behavior": truth_behavior,
        "working_positivity": (
            minimum_probability >= controls.minimum_working_probability
            and maximum_probability <= 1 - controls.minimum_working_probability
        ),
        "nuisance_rank": (
            nuisance_minimum >= controls.minimum_nuisance_singular_value
            and nuisance_condition <= controls.maximum_nuisance_condition_number
        ),
        "profiled_theta_rank": (
            profiled_minimum >= controls.minimum_profiled_singular_value
            and profiled_condition <= controls.maximum_profiled_condition_number
        ),
        "nuisance_mc_precision": (
            nuisance_mcse
            <= controls.maximum_singular_value_mcse_ratio * nuisance_minimum
        ),
        "profiled_mc_precision": (
            profiled_mcse
            <= controls.maximum_singular_value_mcse_ratio * profiled_minimum
        ),
        "propensity_strength": (
            propensity_rmse
            <= controls.maximum_correct_pair_propensity_structural_rmse
            if design.correctness.propensity_correct
            else propensity_rmse
            >= controls.minimum_wrong_pair_propensity_structural_rmse
        ),
        "outcome_strength": (
            regression_l2
            <= controls.maximum_correct_conditional_regression_structural_l2
            if design.correctness.outcome_correct
            else (
                regression_l2
                >= controls.minimum_wrong_conditional_regression_structural_l2
                and regression_relative_l2
                >= controls.minimum_wrong_conditional_regression_relative_l2
                and conditional_signal_l2
                >= controls.minimum_wrong_conditional_signal_l2
            )
        ),
    }
    return AIPWBranchPreflightResult(
        model=design.model,
        correctness=design.correctness,
        expected_truth_root=expected_truth_root,
        passed=all(gates.values()),
        blocking=True,
        design=design,
        truth=truth,
        constrained_stack=constrained_stack,
        unconstrained_estimate=unconstrained.estimate,
        unconstrained_standard_error=unconstrained.standard_error,
        unconstrained_theta_z=unconstrained_z,
        truth_score=truth_score,
        truth_score_mcse=truth_score_mcse,
        truth_score_z=truth_score_z,
        nuisance_score_infinity_norm=nuisance_score_norm,
        minimum_working_probability=minimum_probability,
        maximum_working_probability=maximum_probability,
        raw_jacobian=raw_jacobian,
        nuisance_block=nuisance,
        profiled_theta_jacobian=profiled,
        nuisance_singular_values=nuisance_sv,
        profiled_singular_values=profiled_sv,
        nuisance_condition_number=nuisance_condition,
        profiled_condition_number=profiled_condition,
        batch_nuisance_minimum_singular_values=batch_nuisance,
        batch_profiled_minimum_singular_values=batch_profiled,
        nuisance_minimum_singular_value_mcse=nuisance_mcse,
        profiled_minimum_singular_value_mcse=profiled_mcse,
        gates=gates,
        nuisance_misspecification=misspecification,
        notes=(
            "theta was fixed at truth while the nuisance pseudo-root was solved",
            "truth-score MCSE uses independent cluster batches",
            "BW passes only when truth is detectably not a root",
            "rank support is local numerical evidence, not global identification",
            (
                "balanced batches for deterministic non-iid centers"
                if controls.batch_assignment == "round_robin"
                else "legacy contiguous batch assignment"
            ),
        ),
        truth_score_by_visit=visit_diagnostics,
    )


def _solve_nuisance_at_truth(
    data: Any,
    model: ModelKind,
    truth: FloatArray,
    options: AIPWOptions,
) -> FloatArray:
    initial, lower, upper = _initial_stack(data, model, options)

    def nuisance_objective(eta: FloatArray) -> FloatArray:
        parameters = np.concatenate((truth, eta))
        stack, _, _ = _cluster_stack(data, parameters, model)
        return stack[:, 2:].mean(axis=0)

    solution = least_squares(
        nuisance_objective,
        initial[2:],
        bounds=(lower[2:], upper[2:]),
        jac=options.optimizer_jacobian_scheme,
        xtol=options.optimizer_x_tolerance,
        ftol=options.optimizer_f_tolerance,
        gtol=options.optimizer_g_tolerance,
        max_nfev=options.max_function_evaluations,
        x_scale=options.optimizer_parameter_scaling,
    )
    constrained = np.concatenate((truth, solution.x))
    score_norm = float(np.linalg.norm(nuisance_objective(solution.x), ord=np.inf))
    if not solution.success or score_norm > options.score_tolerance:
        raise RuntimeError(
            f"nuisance pseudo-root failed: {solution.message}; score={score_norm:.3g}"
        )
    return constrained


def _run_projected_centering_preflight(
    controls: AIPWPreflightControls,
    rng: np.random.Generator,
    *,
    design: AIPWDesign,
    options: AIPWOptions,
) -> dict[str, Any]:
    generated = generate_aipw_dataset(design, rng)
    data = _prepare_aipw_data(generated.observed, options)
    truth = np.array([design.beta, design.gamma])
    root = _solve_nuisance_at_truth(data, design.model, truth, options)
    stack, _, _ = _cluster_stack(data, root, design.model)
    derivatives = _cluster_derivative_tensor(
        data, root, design.model, controls.finite_difference_relative_step
    )
    jacobian = derivatives.mean(axis=0)
    projection = np.linalg.inv(jacobian)[:2, :]
    projected = -stack @ projection.T
    stratum = generated.center_stratum
    summaries: list[dict[str, Any]] = []
    maximum_z = 0.0
    for value in range(design.n_center_strata):
        contributions = projected[stratum == value]
        mean = contributions.mean(axis=0)
        se = contributions.std(axis=0, ddof=1) / np.sqrt(contributions.shape[0])
        z = np.abs(mean) / np.maximum(se, 1e-12)
        maximum_z = max(maximum_z, float(np.max(z)))
        summaries.append(
            {
                "stratum": value,
                "n_clusters": contributions.shape[0],
                "projected_mean": mean.tolist(),
                "projected_mean_mcse": se.tolist(),
                "standardized_absolute_mean": z.tolist(),
            }
        )
    return {
        "passed": maximum_z <= controls.projected_centering_standardized_limit,
        "maximum_standardized_absolute_mean": maximum_z,
        "limit": controls.projected_centering_standardized_limit,
        "center_covariate_odds_ratio": 3.0,
        "n_center_strata": design.n_center_strata,
        "summaries": summaries,
        "interpretation": (
            "numerical check of projected centerwise centering under non-iid "
            "center covariate prevalence"
        ),
    }


def _cluster_derivative_tensor(
    data: Any,
    root: FloatArray,
    model: ModelKind,
    relative_step: float,
) -> FloatArray:
    dimension = root.size
    derivatives = np.empty((data.n_clusters, dimension, dimension))
    for parameter in range(dimension):
        step = relative_step * max(1.0, abs(float(root[parameter])))
        upper = root.copy()
        lower = root.copy()
        upper[parameter] += step
        lower[parameter] -= step
        upper_stack, _, _ = _cluster_stack(data, upper, model)
        lower_stack, _, _ = _cluster_stack(data, lower, model)
        derivatives[:, :, parameter] = (upper_stack - lower_stack) / (2 * step)
    return derivatives


def _partition_jacobian(jacobian: FloatArray) -> tuple[FloatArray, FloatArray]:
    a_theta = jacobian[:2, :2]
    a_eta = jacobian[:2, 2:]
    k_theta = jacobian[2:, :2]
    k_eta = jacobian[2:, 2:]
    return k_eta, a_theta - a_eta @ np.linalg.solve(k_eta, k_theta)


def _batch_means(
    values: FloatArray, controls: AIPWPreflightControls
) -> FloatArray:
    expected = controls.clusters_per_batch * controls.n_batches
    if values.shape[0] != expected:
        raise ValueError("preflight values do not match the frozen batch dimensions")
    if controls.batch_assignment == "contiguous":
        groups = [
            values[
                batch * controls.clusters_per_batch :
                (batch + 1) * controls.clusters_per_batch
            ]
            for batch in range(controls.n_batches)
        ]
    else:
        groups = [
            values[batch :: controls.n_batches]
            for batch in range(controls.n_batches)
        ]
    if any(group.shape[0] != controls.clusters_per_batch for group in groups):
        raise RuntimeError("preflight batch assignment is unbalanced")
    return np.stack([group.mean(axis=0) for group in groups])


def _batch_rank_diagnostics(
    derivatives: FloatArray,
    controls: AIPWPreflightControls,
) -> tuple[FloatArray, FloatArray]:
    nuisance_values: list[float] = []
    profiled_values: list[float] = []
    for jacobian in _batch_means(derivatives, controls):
        nuisance, profiled = _partition_jacobian(jacobian)
        nuisance_values.append(float(np.linalg.svd(nuisance, compute_uv=False)[-1]))
        profiled_values.append(float(np.linalg.svd(profiled, compute_uv=False)[-1]))
    return np.asarray(nuisance_values), np.asarray(profiled_values)


def _truth_score_visit_diagnostics(
    data: Any,
    constrained_stack: FloatArray,
    model: ModelKind,
    controls: AIPWPreflightControls,
) -> tuple[dict[str, Any], ...]:
    if model is not ModelKind.CLUSTER_SPECIFIC_BASELINE:
        return ()
    contributions = _model_ii_theta_by_visit(data, constrained_stack)
    diagnostics: list[dict[str, Any]] = []
    for visit in range(data.n_later_visits):
        values = contributions[:, visit, :]
        mean = values.mean(axis=0)
        batch_values = _batch_means(values, controls)
        mcse = batch_values.std(axis=0, ddof=1) / np.sqrt(controls.n_batches)
        diagnostics.append(
            {
                "visit_index": visit + 2,
                "visit_time": float(data.grid[visit + 1]),
                "theta_score": mean.tolist(),
                "theta_score_mcse": mcse.tolist(),
                "theta_score_z": (
                    np.abs(mean) / np.maximum(mcse, 1e-12)
                ).tolist(),
            }
        )
    return tuple(diagnostics)


def _nuisance_misspecification_diagnostics(
    generated: Any,
    data: Any,
    constrained_stack: FloatArray,
    design: AIPWDesign,
) -> dict[str, Any]:
    """Measure nuisance approximation errors under the known simulation law."""

    if design.model is ModelKind.COMMON_BASELINE:
        return _model_i_nuisance_misspecification_diagnostics(
            generated, data, constrained_stack
        )
    n_visits = data.n_later_visits
    alpha_stop = 2 + 2 * n_visits
    beta, gamma = constrained_stack[:2]
    alpha = constrained_stack[2:alpha_stop].reshape(n_visits, 2)
    zeta = constrained_stack[alpha_stop:]
    a_pair, anchor_contrast, _, _ = _model_ii_pair_arrays(
        data, float(beta), float(gamma)
    )

    fitted_pair_probability = expit(
        zeta[data.pair_propensity_feature_index]
    )
    true_individual_probability = generated.individual_attendance_probability
    true_pair_probability = (
        true_individual_probability[data.pair_left]
        * true_individual_probability[data.pair_right]
    )
    fitted_propensity_error = fitted_pair_probability - true_pair_probability
    structural_pair_probability = np.empty_like(true_pair_probability)
    for cell in range(3 * n_visits):
        selected = data.pair_propensity_feature_index == cell
        if not np.any(selected):
            raise RuntimeError("a structural propensity cell is empty")
        structural_pair_probability[selected] = np.mean(
            true_pair_probability[selected]
        )
    structural_propensity_error = (
        structural_pair_probability - true_pair_probability
    )

    h = np.exp(float(gamma) * data.multiplicative_covariate)
    conditional_scaled_residual = (
        generated.conditional_increment_mean
        - float(beta)
        * data.additive_covariate[:, None]
        * data.time_deltas[None, :]
    ) / h[:, None]
    true_contrast = (
        conditional_scaled_residual[data.pair_left]
        - conditional_scaled_residual[data.pair_right]
    )
    true_conditional_phi = a_pair[:, None, :] * true_contrast[:, :, None]
    fitted_regression_scalar = (
        alpha[None, :, 0]
        + anchor_contrast[:, None] * alpha[None, :, 1]
    )
    fitted_conditional_phi = (
        a_pair[:, None, :] * fitted_regression_scalar[:, :, None]
    )
    fitted_outcome_error = fitted_conditional_phi - true_conditional_phi

    working_basis = np.column_stack(
        (np.ones(anchor_contrast.size), anchor_contrast)
    )
    pair_weight = np.sum(np.square(a_pair), axis=1)
    structural_conditional_phi = np.empty_like(true_conditional_phi)
    structural_alpha = np.empty((n_visits, 2), dtype=np.float64)
    for visit in range(n_visits):
        weighted_basis = working_basis * pair_weight[:, None]
        normal_matrix = working_basis.T @ weighted_basis
        normal_vector = working_basis.T @ (
            pair_weight * true_contrast[:, visit]
        )
        structural_alpha[visit] = np.linalg.solve(normal_matrix, normal_vector)
        projected_scalar = working_basis @ structural_alpha[visit]
        structural_conditional_phi[:, visit, :] = (
            a_pair * projected_scalar[:, None]
        )
    structural_outcome_error = (
        structural_conditional_phi - true_conditional_phi
    )
    conditional_signal_l2 = float(
        np.sqrt(np.mean(np.sum(np.square(true_conditional_phi), axis=2)))
    )
    structural_regression_l2 = float(
        np.sqrt(np.mean(np.sum(np.square(structural_outcome_error), axis=2)))
    )
    structural_relative_l2 = (
        0.0
        if conditional_signal_l2 <= 1e-12
        else structural_regression_l2 / conditional_signal_l2
    )

    by_visit: list[dict[str, Any]] = []
    for visit in range(n_visits):
        visit_structural_propensity = structural_propensity_error[:, visit]
        visit_fitted_propensity = fitted_propensity_error[:, visit]
        visit_structural_outcome = structural_outcome_error[:, visit, :]
        visit_fitted_outcome = fitted_outcome_error[:, visit, :]
        visit_signal = true_conditional_phi[:, visit, :]
        by_visit.append(
            {
                "visit_index": visit + 2,
                "visit_time": float(data.grid[visit + 1]),
                "pair_propensity_structural_rmse": float(
                    np.sqrt(np.mean(np.square(visit_structural_propensity)))
                ),
                "pair_propensity_fitted_rmse": float(
                    np.sqrt(np.mean(np.square(visit_fitted_propensity)))
                ),
                "conditional_regression_structural_l2": float(
                    np.sqrt(
                        np.mean(
                            np.sum(np.square(visit_structural_outcome), axis=1)
                        )
                    )
                ),
                "conditional_regression_fitted_l2": float(
                    np.sqrt(
                        np.mean(np.sum(np.square(visit_fitted_outcome), axis=1))
                    )
                ),
                "conditional_signal_l2": float(
                    np.sqrt(np.mean(np.sum(np.square(visit_signal), axis=1)))
                ),
            }
        )
    return {
        "available": True,
        "pair_propensity_structural_rmse": float(
            np.sqrt(np.mean(np.square(structural_propensity_error)))
        ),
        "pair_propensity_structural_mean_absolute_error": float(
            np.mean(np.abs(structural_propensity_error))
        ),
        "pair_propensity_structural_maximum_absolute_error": float(
            np.max(np.abs(structural_propensity_error))
        ),
        "pair_propensity_fitted_rmse": float(
            np.sqrt(np.mean(np.square(fitted_propensity_error)))
        ),
        "conditional_signal_l2": conditional_signal_l2,
        "conditional_regression_structural_l2": structural_regression_l2,
        "conditional_regression_relative_l2": structural_relative_l2,
        "conditional_regression_fitted_l2": float(
            np.sqrt(np.mean(np.sum(np.square(fitted_outcome_error), axis=2)))
        ),
        "structural_projection_alpha": structural_alpha.tolist(),
        "by_visit": by_visit,
        "definitions": {
            "pair_propensity_structural_error": (
                "known pair probability minus its cellwise population projection "
                "onto the saturated working propensity space"
            ),
            "conditional_regression_structural_l2": (
                "root mean squared Euclidean residual after projecting the known "
                "conditional pair-score mean onto the working regression space"
            ),
            "fitted_errors": "reported for estimation diagnostics but never gated",
        },
    }


def _model_i_nuisance_misspecification_diagnostics(
    generated: Any,
    data: Any,
    constrained_stack: FloatArray,
) -> dict[str, Any]:
    """Return individual-propensity and conditional-mean projection errors."""

    n_visits = data.n_later_visits
    center_stop = 2 + 2 * n_visits
    alpha_stop = center_stop + 2 * n_visits
    beta, gamma = constrained_stack[:2]
    alpha = constrained_stack[center_stop:alpha_stop].reshape(n_visits, 2)
    zeta = constrained_stack[alpha_stop:]
    fitted_probability = expit(data.individual_propensity_features @ zeta)
    true_probability = generated.individual_attendance_probability
    structural_probability = np.empty_like(true_probability)
    feature_index = np.argmax(data.individual_propensity_features, axis=2)
    for cell in range(2 * n_visits):
        selected = feature_index == cell
        if not np.any(selected):
            raise RuntimeError("an individual propensity cell is empty")
        structural_probability[selected] = np.mean(true_probability[selected])
    structural_propensity_error = structural_probability - true_probability
    fitted_propensity_error = fitted_probability - true_probability

    h = np.exp(float(gamma) * data.multiplicative_covariate)
    basis = np.column_stack((np.ones(data.anchor_scaled.size), data.anchor_scaled))
    structural_alpha = np.empty((n_visits, 2), dtype=np.float64)
    structural_outcome_error = np.empty_like(generated.conditional_increment_mean)
    fitted_outcome_error = np.empty_like(generated.conditional_increment_mean)
    true_baseline_component = (
        generated.conditional_increment_mean
        - float(beta) * data.additive_covariate[:, None] * data.time_deltas[None, :]
    )
    for visit in range(n_visits):
        target = true_baseline_component[:, visit] / h
        weights = true_probability[:, visit] * np.square(h)
        normal = basis.T @ (weights[:, None] * basis)
        right = basis.T @ (weights * target)
        structural_alpha[visit] = np.linalg.solve(normal, right)
        structural_q = (
            float(beta) * data.additive_covariate * data.time_deltas[visit]
            + h * (basis @ structural_alpha[visit])
        )
        fitted_q = (
            float(beta) * data.additive_covariate * data.time_deltas[visit]
            + h * (basis @ alpha[visit])
        )
        truth = generated.conditional_increment_mean[:, visit]
        structural_outcome_error[:, visit] = structural_q - truth
        fitted_outcome_error[:, visit] = fitted_q - truth

    signal_l2 = float(np.sqrt(np.mean(np.square(true_baseline_component))))
    structural_l2 = float(np.sqrt(np.mean(np.square(structural_outcome_error))))
    relative_l2 = 0.0 if signal_l2 <= 1e-12 else structural_l2 / signal_l2
    by_visit = []
    for visit in range(n_visits):
        by_visit.append(
            {
                "visit_index": visit + 2,
                "visit_time": float(data.grid[visit + 1]),
                "individual_propensity_structural_rmse": float(
                    np.sqrt(np.mean(np.square(structural_propensity_error[:, visit])))
                ),
                "individual_propensity_fitted_rmse": float(
                    np.sqrt(np.mean(np.square(fitted_propensity_error[:, visit])))
                ),
                "conditional_regression_structural_l2": float(
                    np.sqrt(np.mean(np.square(structural_outcome_error[:, visit])))
                ),
                "conditional_regression_fitted_l2": float(
                    np.sqrt(np.mean(np.square(fitted_outcome_error[:, visit])))
                ),
            }
        )
    return {
        "available": True,
        "propensity_unit": "individual",
        "pair_propensity_structural_rmse": float(
            np.sqrt(np.mean(np.square(structural_propensity_error)))
        ),
        "pair_propensity_structural_mean_absolute_error": float(
            np.mean(np.abs(structural_propensity_error))
        ),
        "pair_propensity_structural_maximum_absolute_error": float(
            np.max(np.abs(structural_propensity_error))
        ),
        "pair_propensity_fitted_rmse": float(
            np.sqrt(np.mean(np.square(fitted_propensity_error)))
        ),
        "conditional_signal_l2": signal_l2,
        "conditional_regression_structural_l2": structural_l2,
        "conditional_regression_relative_l2": relative_l2,
        "conditional_regression_fitted_l2": float(
            np.sqrt(np.mean(np.square(fitted_outcome_error)))
        ),
        "structural_projection_alpha": structural_alpha.tolist(),
        "by_visit": by_visit,
        "definitions": {
            "propensity_structural_error": (
                "known individual attendance probability minus its cellwise "
                "projection onto the saturated working propensity space"
            ),
            "conditional_regression_structural_l2": (
                "root mean squared residual after weighted projection of the "
                "known individual conditional mean onto the working q model"
            ),
            "fitted_errors": "reported for estimation diagnostics but never gated",
        },
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, (ModelKind, AIPWCorrectness)):
        return value.value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clusters-per-batch", type=int, default=200)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--master-seed", type=int, default=20261123)
    parser.add_argument(
        "--protocol",
        type=Path,
        help="run the exact resolved production protocol; other control flags are ignored",
    )
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.protocol is None:
        report = run_aipw_preflight(
            AIPWPreflightControls(
                clusters_per_batch=arguments.clusters_per_batch,
                n_batches=arguments.batches,
                master_seed=arguments.master_seed,
            )
        )
    else:
        report = run_protocol_matched_preflight(
            load_aipw_production_protocol(arguments.protocol),
            max_workers=arguments.workers,
        )
    report.write_json(arguments.output)
    print(
        json.dumps(
            {
                "passed": report.passed,
                "report": str(arguments.output),
                "implementation_hash": report.implementation_hash,
                "design_hash": report.design_hash,
                "projected_centering_passed": report.projected_centering["passed"],
                "cells": [
                    {
                        "model": result.model.value,
                        "correctness": result.correctness.value,
                        "passed": result.passed,
                        "truth_score_z_max": float(np.max(result.truth_score_z)),
                        "theta_z_max": float(np.max(result.unconstrained_theta_z)),
                        "nuisance_sigma_min": float(result.nuisance_singular_values[-1]),
                        "profiled_sigma_min": float(result.profiled_singular_values[-1]),
                    }
                    for result in report.results
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report.passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
