"""Simulation tools for clustered panel-count regression."""

from .config import (
    AIPWCorrectness,
    AIPWScenarioConfig,
    ModelKind,
    PopulationIdentificationStatus,
    ScenarioConfig,
    load_scenario_file,
    preset_scenarios,
)
from .dgm import PanelCountSample, SimulatedDataset, simulate_replication
from .estimators.benchmark import (
    BaselineEstimate,
    EstimationResult,
    FitDiagnostics,
    FitOptions,
    TheoryScope,
    fit_panel_count_model,
)
from .estimators.aipw import AIPWDiagnostics, AIPWOptions, AIPWResult, fit_aipw
from .estimators.aipw_comparators import (
    ModelIIComparisonMethod,
    ModelIIComparisonResult,
    fit_model_ii_comparator,
)
from .validation.identification import (
    IdentificationPreflightControls,
    IdentificationPreflightResult,
    run_identification_preflight,
)
from .benchmarks.wang_2024 import (
    WangBaselineModel,
    WangFitResult,
    WangPanelCountData,
    fit_wang_2024,
    fit_wang_2024_project_sample,
)

__version__ = "0.2.0"

__all__ = [
    "BaselineEstimate",
    "AIPWDiagnostics",
    "AIPWCorrectness",
    "AIPWOptions",
    "AIPWResult",
    "AIPWScenarioConfig",
    "EstimationResult",
    "FitDiagnostics",
    "FitOptions",
    "IdentificationPreflightControls",
    "IdentificationPreflightResult",
    "ModelKind",
    "ModelIIComparisonMethod",
    "ModelIIComparisonResult",
    "PanelCountSample",
    "PopulationIdentificationStatus",
    "ScenarioConfig",
    "SimulatedDataset",
    "TheoryScope",
    "WangBaselineModel",
    "WangFitResult",
    "WangPanelCountData",
    "fit_wang_2024",
    "fit_wang_2024_project_sample",
    "fit_panel_count_model",
    "fit_aipw",
    "fit_model_ii_comparator",
    "load_scenario_file",
    "preset_scenarios",
    "run_identification_preflight",
    "simulate_replication",
]
