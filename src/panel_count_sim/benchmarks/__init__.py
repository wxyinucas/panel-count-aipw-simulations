"""External published-method benchmarks.

Benchmark implementations live outside ``estimators`` so that a proposed-method
refactor cannot silently alter the comparison method.
"""

from .wang_2024 import (
    WangBaselineEstimate,
    WangBaselineModel,
    WangBaselineShape,
    WangCovariateDesign,
    WangFitResult,
    WangPanelCountData,
    WangSimulationDesign,
    WangSimulatedDataset,
    fit_wang_2024,
    fit_wang_2024_project_sample,
    generate_wang_2024_dataset,
    simulate_wang_2024_replication,
)

__all__ = [
    "WangBaselineEstimate",
    "WangBaselineModel",
    "WangBaselineShape",
    "WangCovariateDesign",
    "WangFitResult",
    "WangPanelCountData",
    "WangSimulationDesign",
    "WangSimulatedDataset",
    "fit_wang_2024",
    "fit_wang_2024_project_sample",
    "generate_wang_2024_dataset",
    "simulate_wang_2024_replication",
]
