"""
Particle Swarm Optimisation wrapper using PySwarms.

Hyper-parameters c1, c2, w are randomised per run exactly as specified
in the task description:
    c1 = round(0.5 * U(0,1) + 0.25, 2)   → in [0.25, 0.75]
    c2 = round(0.5 * U(0,1) + 0.25, 2)   → in [0.25, 0.75]
    w  = round(0.4 * U(0,1) + 0.40, 2)   → in [0.40, 0.80]
"""
import logging
import warnings
import numpy as np

from config import PSO_N_PARTICLES, PSO_ITERS, BOUNDS

# Silence PySwarms' internal progress / info logs
logging.getLogger('pyswarms').setLevel(logging.CRITICAL)


def optimize_pso(func, dim: int, seed: int | None = None) -> float:
    """
    Minimise *func* with Global-Best PSO.

    Parameters
    ----------
    func : callable  — f: R^dim → R
    dim  : int
    seed : int | None — numpy RNG seed (sets starting swarm positions)

    Returns
    -------
    float — best cost found, or np.nan on failure.
    """
    if seed is not None:
        np.random.seed(seed)            # PySwarms uses numpy RNG internally

    import pyswarms as ps

    lo, hi = BOUNDS
    bounds = (np.full(dim, lo), np.full(dim, hi))

    # Randomised PSO coefficients as per task specification
    options = {
        'c1': np.round(0.5 * np.random.random() + 0.25, 2),
        'c2': np.round(0.5 * np.random.random() + 0.25, 2),
        'w':  np.round(0.4 * np.random.random() + 0.40, 2),
    }

    def _objective(X: np.ndarray) -> np.ndarray:
        """Vectorised wrapper: X shape (n_particles, dim) → (n_particles,)."""
        out = np.empty(X.shape[0])
        for i, xi in enumerate(X):
            try:
                v = func(xi)
                out[i] = v if np.isfinite(v) else 1e15
            except Exception:
                out[i] = 1e15
        return out

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            optimizer = ps.single.GlobalBestPSO(
                n_particles=PSO_N_PARTICLES,
                dimensions=dim,
                options=options,
                bounds=bounds,
            )
            cost, _ = optimizer.optimize(_objective, iters=PSO_ITERS, verbose=False)
        return float(cost) if np.isfinite(cost) else np.nan
    except Exception:
        return np.nan
