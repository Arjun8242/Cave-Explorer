"""Command-line entry point.

    python main.py train --phase 1 --seed 200 [--render-every 10] [--run-seed 0]
    python main.py train --phase 1 --cave caves/hand/reference_01.json
    python main.py train --phase 2 [--generations 200] [--run-seed 0]
    python main.py watch --brain saved/population_phase1.npy --seed 200
    python main.py test --brain saved/best_brain.npy --population saved/population_phase2.npy
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from brain import random_genomes
from cave import Cave, make_cave, make_cave_set
from config import (CAVES_PER_GEN, CHECKPOINT_EVERY, ELITE, MAX_GENERATIONS, MAX_SEED_TRIES,
                    POP_SIZE, STOP_PATIENCE, TARGET_SURVIVAL, TRAIN_SEED_LIMIT, VAL_CAVES,
                    VAL_SEED_START, VALIDATE_EVERY, WORKERS)
from evolution import mutation_params, next_generation
from simulation import run_generation, run_many
from stats import log_generation, plot_run, start_log

ROOT = Path(__file__).resolve().parent
SAVED, LOGS = ROOT / "saved", ROOT / "logs"


def load_cave(args):
    return Cave.from_json(args.cave) if args.cave else make_cave(args.seed)


def make_renderer():
    from render import Renderer      # pygame is only imported when drawing
    return Renderer()


def log_and_print(csv, gen, fit, survival, best_progress, sig, t0, val=float("nan")):
    deaths = int(round(POP_SIZE * (1 - survival)))
    log_generation(csv, {"gen": gen, "survival": survival, "deaths": deaths,
                         "best_fitness": float(fit.max()), "mean_fitness": float(fit.mean()),
                         "best_progress": best_progress, "sigma": float(sig),
                         "seconds": time.time() - t0, "val_score": val})
    print(f"Gen {gen:3d} | exited {100 * survival:5.1f}% | deaths {deaths:3d} | best {fit.max():.3f} | "
          f"mean {fit.mean():.3f} | {time.time() - t0:.1f}s" + ("" if np.isnan(val) else f" | val {val:.3f}"),
          flush=True)
    return deaths


def train_phase1(args):
    rng = np.random.default_rng(args.run_seed)
    cave = load_cave(args)
    tag = Path(args.cave).stem if args.cave else f"seed{cave.seed}"
    csv = LOGS / f"stats_phase1_{tag}_run{args.run_seed}.csv"
    start_log(csv, phase=1, cave=cave.name, requested_seed=args.seed, run_seed=args.run_seed)
    print(f"Training on cave {cave.name} (length {cave.total_length:.0f} px). Log: {csv}")

    genomes = random_genomes(POP_SIZE, rng)
    renderer, streak, survival, min_deaths = None, 0, 0.0, POP_SIZE
    for gen in range(args.generations):
        sig = mutation_params(gen - 1, survival)[0] if gen else 0.0
        draw = args.render_every and gen % args.render_every == 0
        if draw and renderer is None:
            renderer = make_renderer()
        if renderer is not None and not draw:
            renderer.status(f"Training generation {gen} | Next live generation {(gen // args.render_every + 1) * args.render_every}")
        t0 = time.time()
        fit, exited, pop = run_generation(genomes, cave, renderer if draw else None,
                                          {"gen": gen, "sigma": sig},
                                          pump=renderer.pump if renderer and not draw else None)
        if renderer is not None and renderer.closed:
            renderer.close()
            renderer, args.render_every = None, 0     # window closed: carry on headless

        survival = float(exited.mean())
        min_deaths = min(min_deaths, log_and_print(csv, gen, fit, survival, float(pop.best_progress.max()), sig, t0))
        np.save(SAVED / "best_brain_phase1.npy", genomes[fit.argmax()])
        np.save(SAVED / "population_phase1.npy", genomes)

        streak = streak + 1 if survival >= TARGET_SURVIVAL else 0
        if streak >= STOP_PATIENCE:
            reason = f"Target reached for {STOP_PATIENCE} consecutive generations"
            print(reason)
            break
        genomes = next_generation(genomes, fit, gen, rng, survival)
    else:
        reason = "Generation limit reached"
        print(reason)

    if renderer is not None:
        renderer.status(f"{reason} | Gen {gen} | Exited {survival:.0%} | Esc to close")
        while not renderer.closed:
            renderer.pump()
            renderer.clock.tick(30)
        renderer.close()
    plot_run(csv, csv.with_suffix(".png"))
    print(f"Fewest deaths in one generation: {min_deaths}. Graph: {csv.with_suffix('.png')}")


def train_phase2(args):
    """New random caves every generation; champion picked on fixed validation caves (section 14.3)."""
    rng = np.random.default_rng(args.run_seed)
    csv = LOGS / f"stats_phase2_run{args.run_seed}.csv"
    start_log(csv, phase=2, run_seed=args.run_seed)
    (SAVED / "checkpoints").mkdir(exist_ok=True)
    val_caves = make_cave_set(VAL_SEED_START, VAL_CAVES)
    print(f"Phase 2: {CAVES_PER_GEN} random caves per generation, {len(val_caves)} validation caves. Log: {csv}",
          flush=True)

    genomes = random_genomes(POP_SIZE, rng)
    streak, survival, best_val = 0, 0.0, -np.inf
    with Pool(WORKERS) as pool:
        for gen in range(args.generations):
            t0 = time.time()
            sig = mutation_params(gen - 1, survival)[0] if gen else 0.0
            # max seed keeps make_cave's search (seed, seed+1, ...) below the validation range
            seeds = rng.integers(0, TRAIN_SEED_LIMIT - MAX_SEED_TRIES, CAVES_PER_GEN).tolist()
            caves = pool.map(make_cave, seeds)
            assert all(c.seed < TRAIN_SEED_LIMIT for c in caves)
            fit_k, exit_k, prog_k = run_many(genomes, caves, pool)
            fit, survival = fit_k.mean(axis=0), float(exit_k.mean())   # fitness averaged over the caves

            streak = streak + 1 if survival >= TARGET_SURVIVAL else 0
            stop = streak >= STOP_PATIENCE or gen == args.generations - 1
            val = float("nan")
            if gen % VALIDATE_EVERY == 0 or stop:
                top = genomes[np.argsort(-fit)[:ELITE]]
                val_fit = run_many(top, val_caves, pool)[0].mean(axis=0)
                val = float(val_fit.max())
                if val > best_val:
                    best_val = val
                    np.save(SAVED / "best_brain.npy", top[val_fit.argmax()])
            if gen % CHECKPOINT_EVERY == 0:
                np.save(SAVED / "checkpoints" / f"gen_{gen:04d}.npy", genomes)
            np.save(SAVED / "population_phase2.npy", genomes)
            log_and_print(csv, gen, fit, survival, float(prog_k.mean(axis=0).max()), sig, t0, val)
            if stop:
                break
            genomes = next_generation(genomes, fit, gen, rng, survival)

    plot_run(csv, csv.with_suffix(".png"))
    print(f"Best validation fitness {best_val:.3f} -> saved/best_brain.npy. Graph: {csv.with_suffix('.png')}")


def train(args):
    SAVED.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    (train_phase1 if args.phase == 1 else train_phase2)(args)


def watch(args):
    genomes = np.load(args.brain)
    genomes = genomes[None] if genomes.ndim == 1 else genomes
    cave = load_cave(args)
    renderer = make_renderer()
    run = 0
    while not renderer.closed:
        _, exited, _ = run_generation(genomes, cave, renderer, {"gen": f"watch {run}", "sigma": 0.0})
        print(f"Run {run}: {100 * exited.mean():.0f}% reached the exit")
        run += 1
    renderer.close()


def test(args):
    """Run once at the end. Never tune on these numbers (section 15.5)."""
    from evaluate import cave_sets, evaluate, report, training_survival
    champion, population = np.load(args.brain), np.load(args.population)
    csv = LOGS / f"stats_phase2_run{args.run_seed}.csv"
    train_surv = training_survival(csv) if csv.exists() else None
    print("Building cave sets...", flush=True)
    sets = cave_sets()
    results = {}
    with Pool(WORKERS) as pool:
        for name, caves in sets.items():
            t0 = time.time()
            results[name] = evaluate(champion, population, caves, pool)
            print(f"{name}: {len(caves)} caves, {time.time() - t0:.0f}s", flush=True)
    table = report(results, train_surv)
    out = LOGS / "test_results.md"
    out.write_text(table + "\n")
    print("\n" + table + f"\n\nSaved to {out}")


def main():
    p = argparse.ArgumentParser(description="Cave Explorer: creatures that learn to cross a dark cave.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "watch"):
        s = sub.add_parser(name)
        s.add_argument("--seed", type=int, default=200, help="cave seed (first valid seed from here is used)")
        s.add_argument("--cave", help="hand-drawn cave JSON instead of a generated one")
    t = sub.choices["train"]
    t.add_argument("--phase", type=int, choices=(1, 2), default=1)
    t.add_argument("--run-seed", type=int, default=0, help="seeds genomes, mutations and training caves")
    t.add_argument("--generations", type=int, default=MAX_GENERATIONS, help="generation limit")
    t.add_argument("--render-every", type=int, default=0, help="phase 1: draw every Nth generation (0 = headless)")
    sub.choices["watch"].add_argument("--brain", default=str(SAVED / "population_phase1.npy"))
    e = sub.add_parser("test")
    e.add_argument("--brain", default=str(SAVED / "best_brain.npy"), help="champion genome")
    e.add_argument("--population", default=str(SAVED / "population_phase2.npy"))
    e.add_argument("--run-seed", type=int, default=0, help="which phase 2 run's log gives training survival")
    args = p.parse_args()
    {"train": train, "watch": watch, "test": test}[args.cmd](args)


if __name__ == "__main__":
    main()
