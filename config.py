"""
Configuration for CEC-2017 optimization experiments.
"""

# ── Problem settings ─────────────────────────────────────────────────────────
DIM      = 10                   
N_RUNS   = 10                  
BOUNDS   = (-100.0, 100.0)         
FUNC_IDS = list(range(1, 29))       # CEC-2017 functions  f1 … f28

# ── SciPy optimizer ──────────────────────────────────────────────────────────
# Powell is gradient-free; works better than L-BFGS-B on noisy CEC landscapes
SCIPY_METHOD   = 'Powell'
SCIPY_MAX_ITER = 10_000
SCIPY_MAX_FEV  = 50_000

# ── PSO (PySwarms) ───────────────────────────────────────────────────────────
PSO_N_PARTICLES = 30
PSO_ITERS       = 100

# ── Genetic Algorithm (PyGAD) ────────────────────────────────────────────────
GA_N_GENERATIONS   = 100
GA_POP_SIZE        = 30
GA_N_PARENTS_MATE  = 10
GA_MUTATION_PROB   = 0.1

# ── Output paths ─────────────────────────────────────────────────────────────
DIR_3D       = 'results/plots_3d'
DIR_ANALYSIS = 'results/plots_analysis'
DIR_TABLES   = 'results/tables'
DIR_STATS    = 'results/stats'
