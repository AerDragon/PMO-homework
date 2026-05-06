"""
3-D surface visualisation for CEC-2017 functions (f1 … f10).

Strategy: vary x1 and x2 over [-100, 100]; all other dimensions are fixed
at 0.  Extreme values are clipped to the [2 %, 98 %] percentile range so
the landscape shape is visible even for functions with very large peaks.
"""
import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3-D projection)

from .benchmark import get_cec_function


# ── helpers ──────────────────────────────────────────────────────────────────

def _evaluate_grid(func, dim: int, n_grid: int) -> tuple:
    """Evaluate *func* on an (n_grid × n_grid) mesh over [-100, 100]²."""
    t = np.linspace(-100, 100, n_grid)
    X, Y = np.meshgrid(t, t)
    Z = np.full_like(X, np.nan, dtype=float)
    base = np.zeros(dim)

    for i in range(n_grid):
        for j in range(n_grid):
            pt = base.copy()
            pt[0] = X[i, j]
            pt[1] = Y[i, j]
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    Z[i, j] = func(pt)
            except Exception:
                pass

    return X, Y, Z


def _clip_for_vis(Z: np.ndarray) -> np.ndarray:
    lo = np.nanpercentile(Z, 2)
    hi = np.nanpercentile(Z, 98)
    return np.clip(Z, lo, hi)


# ── public API ────────────────────────────────────────────────────────────────

def plot_3d_single(func_id: int, dim: int = 10,
                   n_grid: int = 60, save_dir: str = 'results/plots_3d') -> None:
    """
    Save a standalone 3-D surface plot for one CEC-2017 function.
    Uses the 'plasma' colormap (visually distinct from reference's 'viridis').
    """
    func = get_cec_function(func_id)
    X, Y, Z = _evaluate_grid(func, dim, n_grid)
    Z_vis = _clip_for_vis(Z)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(X, Y, Z_vis, cmap=cm.plasma,
                           linewidth=0, antialiased=True, alpha=0.88)

    ax.set_xlabel(r'$x_1$', labelpad=10, fontsize=13)
    ax.set_ylabel(r'$x_2$', labelpad=10, fontsize=13)
    ax.set_zlabel(r'$f(x)$', labelpad=10, fontsize=13)
    ax.set_title(
        f'CEC-2017  $f_{{{func_id}}}$   (dim = {dim})\n'
        r'$x_3 = \ldots = x_{10} = 0$',
        fontsize=14, pad=18
    )

    fig.colorbar(surf, ax=ax, shrink=0.45, aspect=14, pad=0.12)
    plt.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f'f{func_id:02d}_3d.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'    saved → {path}')


def plot_3d_grid(func_ids: list, dim: int = 10,
                 n_grid: int = 40, save_dir: str = 'results/plots_3d') -> None:
    """
    Save a single figure containing a 2×5 grid of 3-D surface subplots
    for *func_ids* (typically f1 … f10).
    """
    n = len(func_ids)
    ncols = 5
    nrows = (n + ncols - 1) // ncols

    fig = plt.figure(figsize=(ncols * 4.5, nrows * 3.8))
    fig.suptitle(
        f'CEC-2017 Benchmark Landscape  (dim = {dim})\n'
        r'$x_1,\,x_2$ varied;  $x_3,\ldots,x_{10} = 0$',
        fontsize=15, y=1.01
    )

    colormaps = [cm.plasma, cm.viridis, cm.inferno, cm.magma, cm.cividis,
                 cm.turbo, cm.cool, cm.spring, cm.summer, cm.autumn]

    for k, fid in enumerate(func_ids):
        func = get_cec_function(fid)
        X, Y, Z = _evaluate_grid(func, dim, n_grid)
        Z_vis = _clip_for_vis(Z)
        cmap = colormaps[k % len(colormaps)]

        ax = fig.add_subplot(nrows, ncols, k + 1, projection='3d')
        ax.plot_surface(X, Y, Z_vis, cmap=cmap,
                        linewidth=0, antialiased=True, alpha=0.9)
        ax.set_title(f'$f_{{{fid}}}$', fontsize=12, pad=4)
        ax.set_xlabel(r'$x_1$', fontsize=8, labelpad=2)
        ax.set_ylabel(r'$x_2$', fontsize=8, labelpad=2)
        ax.tick_params(labelsize=6)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, 'f01_f10_grid.png')
    fig.savefig(path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f'    saved grid → {path}')
