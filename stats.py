"""Per-generation CSV log and the survival / fitness graph."""
import subprocess

import numpy as np

import config

COLUMNS = ["gen", "survival", "deaths", "best_fitness", "mean_fitness", "best_progress", "sigma", "seconds", "val_score"]


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "none"


def start_log(path, **meta):
    """Header: git commit, run info and every config value, as '# key=value' lines."""
    values = {k: v for k, v in vars(config).items() if k.isupper()}
    with open(path, "w") as f:
        f.write(f"# git_commit={_git_commit()}\n")
        for k, v in {**meta, **values}.items():
            f.write(f"# {k}={np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v}\n")
        f.write(",".join(COLUMNS) + "\n")


def log_generation(path, row):
    with open(path, "a") as f:
        f.write(",".join(f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]) for c in COLUMNS) + "\n")


def plot_run(csv_path, png_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    d = np.atleast_1d(np.genfromtxt(lines, delimiter=",", names=True))
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(d["gen"], 100 * d["survival"], color="#2e9e5b", label="Survival %")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Survival % (reached exit)")
    ax1.set_ylim(0, 105)
    ax2 = ax1.twinx()
    ax2.plot(d["gen"], d["best_fitness"], color="#3b6fb6", label="Best fitness")
    ax2.set_ylabel("Best fitness")
    ax2.set_ylim(0, 2.4)
    fig.legend(loc="center right", bbox_to_anchor=(0.88, 0.5))
    ax1.set_title("Cave Explorer training")
    fig.tight_layout()
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
