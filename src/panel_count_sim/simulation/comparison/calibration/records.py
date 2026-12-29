"""Validate the selected solution, not just the status flag."""

import numpy as np


def validate_success(item, solver):
    """A stored estimate requires one distinct acceptable root, not four successes."""
    nu = np.asarray(item["solution"], float)
    lo, hi = item["probability_range"]
    if (
        not np.isfinite(nu).all()
        or not np.array_equal(nu[:2], item["estimates"])
        or not 0 <= item["residual"] <= solver.sample_residual_tol
        or not item["sigma_min"] > solver.rank_tol
        or not item["profile_sigma_min"] > 0
        or not np.isfinite(item["condition"])
        or min(lo, 1 - hi) <= solver.min_working_probability
        or np.any(nu[:2] <= np.array(solver.theta_bounds[0]) + solver.boundary_tol)
        or np.any(nu[:2] >= np.array(solver.theta_bounds[1]) - solver.boundary_tol)
        or [a["start"] for a in item["attempts"]] != solver.theta_starts
    ):
        raise ValueError("inconsistent successful-fit evidence")
    roots = [a for a in item["attempts"] if a["status"] == "interior"]
    if (
        not roots
        or not np.array_equal(roots[0]["solution"], nu)
        or any(
            not a["residual"] <= solver.sample_residual_tol
            or not np.max(abs(np.asarray(a["solution"]) - nu)) <= solver.dedup_tol
            for a in roots
        )
    ):
        raise ValueError("stored root selection contradicts attempts")
