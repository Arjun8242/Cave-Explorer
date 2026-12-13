"""Score a saved brain and population on the fixed cave sets (design doc section 15.3)."""
from pathlib import Path

import numpy as np

from cave import Cave, make_cave_set
from config import (HARD_CAVES, HARD_KNOBS, HARD_SEED_START, TEST_CAVES, TEST_SEED_START,
                    VAL_CAVES, VAL_SEED_START)
from simulation import run_many

ROOT = Path(__file__).resolve().parent


def cave_sets():
    sets = {
        "validation": make_cave_set(VAL_SEED_START, VAL_CAVES),
        "test": make_cave_set(TEST_SEED_START, TEST_CAVES),
        "hard": make_cave_set(HARD_SEED_START, HARD_CAVES, **HARD_KNOBS),
    }
    hand = [Cave.from_json(p) for p in sorted((ROOT / "caves" / "hand").glob("*.json"))]
    if hand:
        sets["hand-drawn"] = hand
    return sets


def evaluate(champion, population, caves, pool=None):
    _, c_exit, c_prog = run_many(champion[None], caves, pool)
    _, p_exit, p_prog = run_many(population, caves, pool)
    solve = c_exit.mean()
    return {"caves": len(caves),
            "champion_solve": solve,
            "champion_se": np.sqrt(solve * (1 - solve) / len(caves)),   # standard error, section 15.4
            "champion_progress": c_prog.mean(),
            "population_survival": p_exit.mean(),
            "population_progress": p_prog.mean()}


def training_survival(csv_path, last=10):
    """Mean survival on training caves over the last generations of a run."""
    with open(csv_path) as f:
        rows = [ln for ln in f if not ln.startswith("#")]
    d = np.atleast_1d(np.genfromtxt(rows, delimiter=",", names=True))
    return float(d["survival"][-last:].mean())


def report(results, train_surv):
    lines = ["| Set | Caves | Champion solve rate | Champion mean progress | Population survival | "
             "Population mean progress | Train - set gap (population) |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        gap = "" if train_surv is None else f"{100 * (train_surv - r['population_survival']):+.1f} pts"
        lines.append(f"| {name} | {r['caves']} | {100 * r['champion_solve']:.1f}% ± {100 * r['champion_se']:.1f} | "
                     f"{r['champion_progress']:.3f} | {100 * r['population_survival']:.1f}% | "
                     f"{r['population_progress']:.3f} | {gap} |")
    if train_surv is not None:
        lines.append(f"\nTraining survival (mean of last 10 generations): {100 * train_surv:.1f}%")
    return "\n".join(lines)
