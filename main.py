"""
CEC-2017 Optimisation Benchmark  —  main entry point
=====================================================

Steps
-----
1. 3-D surface plots for f1 … f10
2. Scipy (Powell) optimisation  →  Table 2  (10 runs × 28 functions)
3a. PSO (PySwarms)              →  Table 3a
3b. GA  (PyGAD)                 →  Table 3b
4. Friedman + Nemenyi statistical tests on Tables 2, 3a, 3b
"""
import sys
import os
import warnings
import numpy as np
import pandas as pd

# Make modules importable regardless of working directory
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings('ignore')

from config import (
    DIM, N_RUNS, FUNC_IDS,
    DIR_3D, DIR_ANALYSIS, DIR_TABLES, DIR_STATS,
)
from modules.visualize  import plot_3d_single, plot_3d_grid
from modules.runner     import run_experiments
from modules.statistical import run_statistical_tests


# ── pretty printing ───────────────────────────────────────────────────────────

def _banner(text: str) -> None:
    line = '─' * 62
    print(f'\n{line}')
    print(f'  {text}')
    print(line)


def _print_table(df: pd.DataFrame, title: str) -> None:
    print(f'\n{title}')
    with pd.option_context('display.max_columns', None,
                           'display.width',       200,
                           'display.float_format', '{:.4e}'.format):
        print(df.to_string())


# ── Step 1: 3-D plots ─────────────────────────────────────────────────────────

def step1_3d_plots() -> None:
    _banner('STEP 1 · 3-D landscape plots  (f1 … f10)')
    plot_ids = list(range(1, 11))

    print('  → Generating individual plots …')
    for fid in plot_ids:
        print(f'    f{fid} …', end=' ', flush=True)
        plot_3d_single(fid, dim=DIM, n_grid=55, save_dir=DIR_3D)

    print('\n  → Generating combined grid …')
    plot_3d_grid(plot_ids, dim=DIM, n_grid=35, save_dir=DIR_3D)


# ── Step 2: SciPy experiments ────────────────────────────────────────────────

def step2_scipy(df_scipy: pd.DataFrame) -> None:
    _banner('STEP 2 · SciPy-Powell results  (Table 2)')
    _print_table(df_scipy, 'Table 2 — SciPy-Powell  f_min  (10 runs × 28 functions)')
    print(f'\n  Mean per function:\n{df_scipy.mean().to_string()}')


# ── Step 3a: PSO experiments ─────────────────────────────────────────────────

def step3a_pso(df_pso: pd.DataFrame) -> None:
    _banner('STEP 3a · PSO (PySwarms) results  (Table 3a)')
    _print_table(df_pso, 'Table 3a — PSO  f_min  (10 runs × 28 functions)')
    print(f'\n  Mean per function:\n{df_pso.mean().to_string()}')


# ── Step 3b: GA experiments ──────────────────────────────────────────────────

def step3b_ga(df_ga: pd.DataFrame) -> None:
    _banner('STEP 3b · GA (PyGAD) results  (Table 3b)')
    _print_table(df_ga, 'Table 3b — GA-PyGAD  f_min  (10 runs × 28 functions)')
    print(f'\n  Mean per function:\n{df_ga.mean().to_string()}')


# ── Step 4: Statistical analysis ──────────────────────────────────────────────

def step4_stats(df_scipy: pd.DataFrame,
                df_pso:   pd.DataFrame,
                df_ga:    pd.DataFrame) -> None:
    _banner('STEP 4 · Friedman + Nemenyi statistical tests')
    results = run_statistical_tests(df_scipy, df_pso, df_ga, save_dir=DIR_STATS)

    avg_ranks = results['ranks'].mean(axis=0).sort_values()
    print('\n  Average Friedman ranks (lower = better):')
    for alg, r in avg_ranks.items():
        print(f'    {alg:<18}  {r:.4f}')

    if results['nemenyi'] is not None:
        nem = results['nemenyi']
        print('\n  Statistically significant differences (p < 0.05):')
        for a in nem.columns:
            for b in nem.columns:
                if a < b and nem.loc[a, b] < 0.05:
                    print(f'    {a}  vs  {b}  →  p = {nem.loc[a, b]:.4f}')


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print('\n' + '=' * 62)
    print('  CEC-2017 Optimisation Benchmark')
    print(f'  dim={DIM}, runs={N_RUNS}, functions={len(FUNC_IDS)} (f1–f28)')
    print('=' * 62)

    # ── 1. 3-D plots
    step1_3d_plots()

    # ── 2–3. Run all three optimisers
    _banner('RUNNING EXPERIMENTS (this may take several minutes …)')
    df_scipy, df_pso, df_ga = run_experiments(
        func_ids=FUNC_IDS,
        n_runs=N_RUNS,
        dim=DIM,
        save_dir=DIR_TABLES,
    )

    # ── display tables
    step2_scipy(df_scipy)
    step3a_pso(df_pso)
    step3b_ga(df_ga)

    # ── 4. Statistics
    step4_stats(df_scipy, df_pso, df_ga)

    _banner('DONE')
    print(f'  Results saved in:')
    print(f'    3-D plots   → {DIR_3D}/')
    print(f'    CSV tables  → {DIR_TABLES}/')
    print(f'    Statistics  → {DIR_STATS}/')
    print()


if __name__ == '__main__':
    main()
