"""
SciPy optimizer wrapper.

Uses scipy.optimize.minimize with the *Powell* method (gradient-free,
Brent line-searches along conjugate directions).  Each call draws a fresh
random starting point uniformly inside the search space.
"""
import numpy as np
from scipy.optimize import minimize

from config import SCIPY_METHOD, SCIPY_MAX_ITER, SCIPY_MAX_FEV, BOUNDS


def optimize_scipy(func, dim: int, seed: int | None = None) -> float:
    """
    Minimise *func* (CEC-2017 callable) via Powell's method.

    Parameters
    ----------
    func : callable
        Objective function  f: R^dim → R.
    dim  : int
        Problem dimension.
    seed : int | None
        Random seed for reproducibility of the starting point.

    Returns
    -------
    float
        Best function value found (f_min), or np.nan on failure.
    """
    rng = np.random.default_rng(seed)
    lo, hi = BOUNDS
    x0 = rng.uniform(lo, hi, dim)

    try:
        result = minimize(
            func, x0,
            method=SCIPY_METHOD,
            options={
                'maxiter': SCIPY_MAX_ITER,
                'maxfev':  SCIPY_MAX_FEV,
                'xtol':    1e-8,
                'ftol':    1e-8,
            },
        )
        val = float(result.fun)
        return val if np.isfinite(val) else np.nan
    except Exception:
        return np.nan
