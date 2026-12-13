"""Export a fresh Phase 1 training replay without changing saved populations."""
import argparse
import os
from pathlib import Path
import subprocess

import numpy as np
from brain import random_genomes
from cave import make_cave
from config import POP_SIZE, SCREEN_W, SCREEN_H, STOP_PATIENCE, TARGET_SURVIVAL
from evolution import next_generation
from simulation import run_generation


def record(args):
    os.environ["SDL_VIDEODRIVER"] = os.environ["SDL_AUDIODRIVER"] = "dummy"
    from render import Renderer, pygame
    cave = make_cave(args.seed)
    rng = np.random.default_rng(args.run_seed)
    genomes = random_genomes(POP_SIZE, rng)
    path = args.output or Path(f"cave-{cave.seed}.mp4")
    if path.exists():
        raise FileExistsError(f"{path} exists. Use --output with a new filename.")
    command = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SCREEN_W}x{SCREEN_H}", "-r", "30", "-i", "pipe:0", "-c:v", "libx264",
               "-preset", "veryfast", "-threads", "3", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(path)]
    streak = 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        renderer = Renderer(video=encoder.stdin)
        renderer.steps_per_frame = args.stride
        try:
            for gen in range(args.generations):
                fit, exited, pop = run_generation(genomes, cave, renderer, {"gen": gen})
                survival = float(exited.mean())
                print(f"Generation {gen}  |  {survival:.0%} exited", flush=True)
                streak = streak + 1 if survival >= TARGET_SURVIVAL else 0
                done = streak >= STOP_PATIENCE or gen+1 == args.generations
                renderer.draw(cave, pop, {"gen": gen})
                frame = pygame.image.tobytes(renderer.screen, "RGB")
                for _ in range(60 if done else 20):
                    encoder.stdin.write(frame)
                if done:
                    break
                genomes = next_generation(genomes, fit, gen, rng, survival)
        finally:
            renderer.close()
    if encoder.returncode:
        raise RuntimeError("FFmpeg failed to finish the video")
    print(path.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--stride", type=int, default=6, help="Simulation steps per video frame")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.generations, args.stride) < 1:
        parser.error("generations and stride must be positive")
    record(args)
