"""
Experiment runner: evaluates all three optimisers over all CEC-2017 functions.

Output: three DataFrames  (n_runs × n_functions)  with f_min values.
"""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from .benchmark   import get_cec_function
from .scipy_opt   import optimize_scipy
from .pso_opt     import optimize_pso
from .ga_opt      import optimize_ga


def run_experiments(func_ids: list,
                    n_runs:   int,
                    dim:      int,
                    save_dir: str = 'results/tables') -> tuple:
    """
    Run SciPy, PSO, and GA on every function in *func_ids* for *n_runs* runs.

    Seeds are deterministic:  seed = func_id * 1000 + run_index
    so results are fully reproducible.

    Returns
    -------
    (df_scipy, df_pso, df_ga) — each DataFrame has shape (n_runs, n_funcs).
      Index   : run number (0 … n_runs-1)
      Columns : 'f1', 'f2', …
    """
    os.makedirs(save_dir, exist_ok=True)

    cols     = [f'f{fid}' for fid in func_ids]
    records  = {
        'scipy': {c: [] for c in cols},
        'pso':   {c: [] for c in cols},
        'ga':    {c: [] for c in cols},
    }

    for fid in tqdm(func_ids, desc='Functions', ncols=70, colour='cyan'):
        col  = f'f{fid}'
        func = _safe_func(fid)

        s_vals, p_vals, g_vals = [], [], []

        for run in range(n_runs):
            seed = fid * 1000 + run

            s_vals.append(optimize_scipy(func, dim=dim, seed=seed))
            p_vals.append(optimize_pso  (func, dim=dim, seed=seed))
            g_vals.append(optimize_ga   (func, dim=dim, seed=seed))

        records['scipy'][col] = s_vals
        records['pso'][col]   = p_vals
        records['ga'][col]    = g_vals

    df_scipy = pd.DataFrame(records['scipy'])
    df_pso   = pd.DataFrame(records['pso'])
    df_ga    = pd.DataFrame(records['ga'])

    for df in (df_scipy, df_pso, df_ga):
        df.index      = range(1, n_runs + 1)
        df.index.name = 'run'

    # Persist
    df_scipy.to_csv(os.path.join(save_dir, 'table_scipy.csv'))
    df_pso  .to_csv(os.path.join(save_dir, 'table_pso.csv'))
    df_ga   .to_csv(os.path.join(save_dir, 'table_ga.csv'))
    print(f'\n  Tables saved to {save_dir}/')

    return df_scipy, df_pso, df_ga


def _safe_func(func_id: int):
    """Return a function that returns np.nan instead of raising."""
    raw = get_cec_function(func_id)

    def _f(x: np.ndarray) -> float:
        try:
            v = raw(x)
            return v if np.isfinite(v) else np.nan
        except Exception:
            return np.nan

    return _f
