"""Genetic algorithm: elitism, tournament selection, uniform crossover, Gaussian mutation (section 10)."""
import numpy as np

from config import (ELITE, ENDGAME_SURVIVAL, MUT_PROB, MUT_PROB_END, MUT_SIGMA_END,
                    MUT_SIGMA_START, PARENT_FRAC, SIGMA_DECAY, TOURNAMENT_K)


def sigma(gen):
    return max(MUT_SIGMA_END, MUT_SIGMA_START * SIGMA_DECAY ** gen)


def mutation_params(gen, survival):
    """End-game rule: once survival is high, mutate as little as possible to minimise deaths."""
    if survival >= ENDGAME_SURVIVAL:
        return MUT_SIGMA_END, MUT_PROB_END
    return sigma(gen), MUT_PROB


def tournament(fitness, n, rng):
    """n winners, each the fittest of TOURNAMENT_K random picks. Returns indices into fitness."""
    picks = rng.integers(0, len(fitness), (n, TOURNAMENT_K))
    return picks[np.arange(n), fitness[picks].argmax(axis=1)]


def next_generation(genomes, fitness, gen, rng, survival=0.0):
    P = len(genomes)
    order = np.argsort(-fitness)
    elite = genomes[order[:ELITE]]
    top = order[:max(int(PARENT_FRAC * P), ELITE)]
    pool, pool_fit = genomes[top], fitness[top]
    n_kids = P - ELITE
    a = pool[tournament(pool_fit, n_kids, rng)]
    b = pool[tournament(pool_fit, n_kids, rng)]
    kids = np.where(rng.random(a.shape) < 0.5, a, b)
    s, p = mutation_params(gen, survival)
    kids = kids + (rng.random(kids.shape) < p) * rng.normal(0, s, kids.shape)
    return np.vstack([elite, kids])
