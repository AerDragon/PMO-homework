"""
Genetic Algorithm optimiser using PyGAD.

Alternative to DEAP (as permitted by the task description).
PyGAD *maximises* fitness, so the CEC objective is negated.

GA configuration:
  - population size : 30
  - generations     : 100
  - crossover       : two-point
  - mutation        : random, p = 0.1
  - selection       : tournament
  - elitism         : keep top-2 parents
"""
import warnings
import numpy as np

from config import GA_N_GENERATIONS, GA_POP_SIZE, GA_N_PARENTS_MATE, \
    GA_MUTATION_PROB, BOUNDS


def optimize_ga(func, dim: int, seed: int | None = None) -> float:
    """
    Minimise *func* with a real-valued Genetic Algorithm (PyGAD).

    Parameters
    ----------
    func : callable  — f: R^dim → R
    dim  : int
    seed : int | None — passed to PyGAD's `random_seed`

    Returns
    -------
    float — best objective value found, or np.nan on failure.
    """
    import pygad

    # PyGAD maximises → negate the objective
    def _fitness(ga_instance, solution: np.ndarray, sol_idx: int) -> float:
        try:
            v = float(func(solution))
            return -v if np.isfinite(v) else -1e15
        except Exception:
            return -1e15

    lo, hi = BOUNDS
    gene_space = [{'low': lo, 'high': hi}] * dim

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ga = pygad.GA(
                num_generations=GA_N_GENERATIONS,
                num_parents_mating=GA_N_PARENTS_MATE,
                fitness_func=_fitness,
                sol_per_pop=GA_POP_SIZE,
                num_genes=dim,
                gene_space=gene_space,
                crossover_type='two_points',
                mutation_type='random',
                mutation_probability=GA_MUTATION_PROB,
                parent_selection_type='tournament',
                keep_parents=2,
                random_seed=seed,
            )
            ga.run()

        solution, neg_best, _ = ga.best_solution()
        return float(-neg_best)
    except Exception:
        return np.nan
