"""Run one generation on one cave, or on several caves in parallel."""
import numpy as np

import brain
from config import MAX_STEPS
from population import Population


def run_generation(genomes, cave, renderer=None, hud=None, *, pump=None):
    """Returns (fitness (P,), reached_exit (P,), population)."""
    pop = Population(len(genomes), cave)
    for t in range(MAX_STEPS):
        if pump is not None and t % 8 == 0:
            pump()
        idx = np.flatnonzero(pop.active)
        if idx.size == 0:
            break
        actions = brain.forward(genomes[idx], pop.sense(idx))
        pop.step(idx, actions, t)
        if renderer is not None and not renderer.draw(cave, pop, hud):
            renderer = None        # window closed: finish this generation headless
    pop.alive &= ~pop.active       # timeout: anyone still moving stops and does not count
    return pop.fitness(), pop.reached_exit, pop


def _run(job):
    fit, exited, pop = run_generation(*job)
    return fit, exited, pop.best_progress


def run_many(genomes, caves, pool=None):
    """Every genome on every cave. Returns fitness, reached_exit, best_progress, each (K caves, P)."""
    jobs = [(genomes, c) for c in caves]
    results = pool.map(_run, jobs) if pool is not None else map(_run, jobs)
    return [np.array(x) for x in zip(*results)]
