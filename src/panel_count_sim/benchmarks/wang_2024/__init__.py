"""Independent implementation of Wang et al. (2024).

Reference
---------
Wang, W., Cui, Z., Chen, R., Wang, Y., and Zhao, X. (2024).
Regression analysis of clustered panel count data with additive mean models.
Statistical Papers 65, 2915--2936.
"""

from .dgm import (
    WangSimulatedDataset,
    generate_wang_2024_dataset,
    simulate_wang_2024_replication,
)
from .estimator import (
    WangBaselineEstimate,
    WangFitDiagnostics,
    WangFitResult,
    fit_wang_2024,
    fit_wang_2024_project_sample,
)
from .model import (
    WangBaselineModel,
    WangBaselineShape,
    WangCovariateDesign,
    WangPanelCountData,
    WangSimulationDesign,
)

__all__ = [
    "WangBaselineEstimate",
    "WangBaselineModel",
    "WangBaselineShape",
    "WangCovariateDesign",
    "WangFitDiagnostics",
    "WangFitResult",
    "WangPanelCountData",
    "WangSimulationDesign",
    "WangSimulatedDataset",
    "fit_wang_2024",
    "fit_wang_2024_project_sample",
    "generate_wang_2024_dataset",
    "simulate_wang_2024_replication",
]
