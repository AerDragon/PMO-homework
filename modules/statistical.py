"""
Statistical comparison of optimiser results.

Pipeline:
  1. Aggregate each table (10 runs × 28 functions) → per-function means.
  2. Build a comparison matrix:  rows = functions, cols = algorithms.
  3. Friedman test  →  overall null hypothesis (all algorithms equivalent).
  4. Nemenyi post-hoc test (if Friedman p ≤ 0.05) → pairwise p-values.
  5. Visualise: p-value heatmap + average-rank bar chart.

Reference: https://www.geeksforgeeks.org/how-to-perform-the-nemenyi-test-in-python/
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import friedmanchisquare
import scikit_posthocs as sp


# ── helpers ──────────────────────────────────────────────────────────────────

def _build_comparison(df_scipy: pd.DataFrame,
                       df_pso:   pd.DataFrame,
                       df_ga:    pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate 10-run tables to per-function means and stack them as columns.
    Rows = functions, columns = ['SciPy-Powell', 'PSO', 'GA-PyGAD'].
    """
    return pd.DataFrame({
        'SciPy-Powell': df_scipy.mean(axis=0).values,
        'PSO':          df_pso.mean(axis=0).values,
        'GA-PyGAD':     df_ga.mean(axis=0).values,
    }, index=df_scipy.columns)


def _compute_ranks(cmp: pd.DataFrame) -> pd.DataFrame:
    """Rank algorithms per function (lower value → lower rank = better)."""
    return cmp.rank(axis=1)


# ── public API ────────────────────────────────────────────────────────────────

def run_statistical_tests(df_scipy: pd.DataFrame,
                          df_pso:   pd.DataFrame,
                          df_ga:    pd.DataFrame,
                          save_dir: str = 'results/stats') -> dict:
    """
    Run Friedman + Nemenyi tests and save visualisations.

    Parameters
    ----------
    df_scipy, df_pso, df_ga : DataFrames with shape (n_runs × n_functions).
    save_dir : directory where PNG files are written.

    Returns
    -------
    dict with keys:
        'comparison'  → per-function mean DataFrame
        'ranks'       → per-function rank DataFrame
        'friedman_p'  → Friedman p-value
        'nemenyi'     → Nemenyi p-value matrix (or None)
    """
    os.makedirs(save_dir, exist_ok=True)

    cmp = _build_comparison(df_scipy, df_pso, df_ga)
    ranks = _compute_ranks(cmp)

    # ── Friedman test ─────────────────────────────────────────────────────
    stat, p_friedman = friedmanchisquare(
        cmp['SciPy-Powell'].values,
        cmp['PSO'].values,
        cmp['GA-PyGAD'].values,
    )

    print('\n' + '=' * 60)
    print('  Friedman test')
    print(f'    χ²  = {stat:.4f}')
    print(f'    p   = {p_friedman:.6f}')
    print(f'    {"→ differences are SIGNIFICANT (p ≤ 0.05)" if p_friedman <= 0.05 else "→ NOT significant at 0.05 level"}')
    print('=' * 60)

    # ── Nemenyi post-hoc ──────────────────────────────────────────────────
    nemenyi = None
    if p_friedman <= 0.05:
        nemenyi = sp.posthoc_nemenyi_friedman(cmp.values)
        nemenyi = pd.DataFrame(
            nemenyi.values,
            index=cmp.columns,
            columns=cmp.columns,
        )

        print('\n  Nemenyi pairwise p-values:')
        print(nemenyi.to_string())

        _plot_nemenyi_heatmap(nemenyi, save_dir)
    else:
        print('\n  Nemenyi test skipped (Friedman not significant).')

    _plot_rank_bars(ranks, save_dir)
    _plot_mean_comparison(cmp, save_dir)
    _plot_boxplot_comparison(df_scipy, df_pso, df_ga, save_dir)

    # ── Summary table ─────────────────────────────────────────────────────
    summary = pd.DataFrame({
        'mean_rank_SciPy': ranks['SciPy-Powell'],
        'mean_rank_PSO':   ranks['PSO'],
        'mean_rank_GA':    ranks['GA-PyGAD'],
    })
    summary.to_csv(os.path.join(save_dir, 'rank_summary.csv'))

    return {
        'comparison':  cmp,
        'ranks':       ranks,
        'friedman_p':  p_friedman,
        'nemenyi':     nemenyi,
    }


# ── visualisations ────────────────────────────────────────────────────────────

def _plot_nemenyi_heatmap(nemenyi: pd.DataFrame, save_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(
        nemenyi, annot=True, fmt='.4f',
        cmap='RdYlGn', vmin=0, vmax=1, center=0.05,
        linewidths=0.5, ax=ax, square=True,
    )
    ax.set_title('Nemenyi Post-hoc Test\np-value Matrix', fontsize=13)
    plt.tight_layout()
    path = os.path.join(save_dir, 'nemenyi_pvalue_heatmap.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'\n    Nemenyi heatmap → {path}')


def _plot_rank_bars(ranks: pd.DataFrame, save_dir: str) -> None:
    avg_ranks = ranks.mean(axis=0).sort_values()

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ['#2196F3', '#FF5722', '#4CAF50']
    bars = ax.bar(avg_ranks.index, avg_ranks.values,
                  color=colors[:len(avg_ranks)], width=0.5, edgecolor='black')
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=11)
    ax.set_ylabel('Average rank  (lower = better)', fontsize=12)
    ax.set_title('Average Friedman Rank per Algorithm\n(across 28 CEC-2017 functions)', fontsize=13)
    ax.set_ylim(0, len(avg_ranks) + 0.6)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'average_ranks.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'    Rank bar chart  → {path}')


def _plot_mean_comparison(cmp: pd.DataFrame, save_dir: str) -> None:
    """Log-scale comparison of per-function mean f_min values."""
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(cmp))
    w = 0.26
    colors = {'SciPy-Powell': '#2196F3', 'PSO': '#FF5722', 'GA-PyGAD': '#4CAF50'}

    for k, col in enumerate(cmp.columns):
        vals = cmp[col].abs().replace(0, 1e-300)   # avoid log(0)
        ax.bar(x + (k - 1) * w, np.log10(vals), width=w,
               label=col, color=colors[col], alpha=0.85, edgecolor='black', lw=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(cmp.index, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('log₁₀ |mean f_min|', fontsize=12)
    ax.set_title('Per-function mean f_min (log scale) — all three optimisers', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'mean_fmin_comparison.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'    Mean-f_min plot  → {path}')


def _plot_boxplot_comparison(df_scipy: pd.DataFrame,
                              df_pso:   pd.DataFrame,
                              df_ga:    pd.DataFrame,
                              save_dir: str) -> None:
    """
    One combined boxplot:  x-axis = algorithm, y-axis = f_min across all
    functions and runs (log scale).
    """
    records = []
    for label, df in [('SciPy-Powell', df_scipy),
                       ('PSO',          df_pso),
                       ('GA-PyGAD',     df_ga)]:
        vals = df.values.ravel()
        records.extend([(label, v) for v in vals if np.isfinite(v)])

    combined = pd.DataFrame(records, columns=['Algorithm', 'f_min'])
    combined['log_fmin'] = np.log10(combined['f_min'].abs().clip(lower=1e-300))

    fig, ax = plt.subplots(figsize=(8, 5))
    palette = {'SciPy-Powell': '#2196F3', 'PSO': '#FF5722', 'GA-PyGAD': '#4CAF50'}
    sns.boxplot(data=combined, x='Algorithm', y='log_fmin', hue='Algorithm',
                palette=palette, width=0.45, fliersize=3, legend=False, ax=ax)
    ax.set_ylabel('log₁₀ |f_min|', fontsize=12)
    ax.set_title('Distribution of f_min values (log scale)\nacross all 28 functions × 10 runs', fontsize=13)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, 'boxplot_all_algorithms.png')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f'    Boxplot          → {path}')
