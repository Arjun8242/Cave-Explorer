# Cave Explorer

A hundred creatures enter a dark cave. Each has seven distance sensors, a tiny neural network, and one chance to reach the exit. When a generation ends, the most successful brains pass their weights to the next one.

[![Generation zero spreading out and crashing at the first bend. Open the full video.](docs/preview.gif)](cave-2001.mp4)

**[Watch the full training run · MP4 · 2 min 51 sec](cave-2001.mp4)**

On cave 2001, just one creature escaped in generation 0. By generation 12, all 100 made it out. The video shows the original run before the minimap and fog update. If your browser shows a file page, download the MP4 to play it locally.

## Watch them learn

From the project folder in Windows PowerShell, use Python 3.13 to set up the environment and start a fresh run.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py train --seed 2001 --run-seed 0 --render-every 1
```

On macOS or Linux, create the environment with `python3.13 -m venv .venv` and activate it with `source .venv/bin/activate`. The remaining Python commands are the same.

![Live training with fog, crash markers and a minimap showing the camera and the group](docs/live.png)

**Read the map.** White dots show active creatures. Gold marks the leader, mint marks the exit, and the rectangle tracks the camera. Red crosses in the main view show crashes. The map moves out of the leader's way.

**Follow the light.** Fog hides terrain beyond the active creatures' 120-pixel light circles. A stretch of cave goes dark again when the group leaves. Each brain still receives only its own seven ray distances and speed.

| Key | Action |
| --- | --- |
| Space | Pause or resume |
| M | Toggle the minimap |
| G | Toggle fog of war |
| R | Show the leader's sensor rays |
| Arrow keys / F | Pan / return to the leader |
| + / - | Change simulation speed |
| Esc | Close the display. Training continues in the terminal if unfinished |

## Run another experiment

### Train on one cave

```sh
python main.py train --seed 200 --render-every 1
python main.py watch --seed 200 --brain saved/population_phase1.npy
```

Training starts with random brains. Watch mode repeats a saved population without evolving it. Run training first on a fresh checkout. The generator advances to the next valid seed when a layout fails its checks, so the default seed 200 builds cave 208.

Omit `--render-every` to train without a window. Use `--render-every 5` to draw generations 0, 5, 10 and so on. Training stops after five consecutive generations at or above 95% survival, or at the generation limit. Close the final results screen to finish writing the graph.

### Train across caves and evaluate

```sh
python main.py train --phase 2 --run-seed 0 --generations 200
python main.py test --run-seed 0
python main.py watch --brain saved/best_brain.npy --seed 20000
```

Phase 2 runs without a window. Each generation tries four randomly selected caves. Every ten generations and at the end, the top five brains compete on 20 fixed validation caves. The best validation score determines which brain is saved as `saved/best_brain.npy`. Checkpoints are written every 25 generations, starting at generation 0.

The test command writes `logs/test_results.md`. Training writes CSV logs and PNG graphs under `logs/`. New runs replace the saved population for that phase. Copy any models you want to keep before retraining.

### Record a new video

Install FFmpeg with H.264 support and make sure `ffmpeg` is on your PATH.

```sh
python record.py --seed 2001 --run-seed 0 --output cave-2001-fog.mp4
```

This runs a new simulation with the minimap and fog enabled. It exports a 1280 × 800 MP4 at 30 fps without changing saved brains. The default is six simulation steps per frame. Use `--stride 2` for slower playback. Choose a new filename for each export.

## How the creatures learn

1. **Sense.** Seven rays scan a 180° arc. Each stops at a wall or the light radius.
2. **Move.** An 8 → 10 → 2 network uses the distances and speed to choose steering and acceleration. The simulation checks the path from the old position to the new one for wall crossings.
3. **Score.** Progress follows the tunnel's centerline, so a creature earns credit even when a hairpin takes it left. Reaching the exit earns a bonus, with extra credit for speed.
4. **Evolve.** The best five brains survive unchanged. Tournament selection, crossover and Gaussian mutation produce the rest. Mutation decreases as survival improves. The network and genetic algorithm run in NumPy without backpropagation.

## Results on unseen caves

The Phase 2 run with run seed 0 reached the stopping criterion at generation 14. The green curve shows the percentage of successful crossings. The blue curve shows the best fitness in each generation.

![Phase 2 survival rises from 2.75% to 100% over 15 generations](docs/training.png)

| Evaluation set | Distinct caves | Champion solved | Final population survival |
| --- | ---: | ---: | ---: |
| Validation | 20 | 20/20 | 100% |
| Unseen test | 100 | 100/100 | 100% |
| Hard | 20 | 8/20 | 52.5% |

These results cover one training run. The hard set uses narrower passages and tighter bends. The final population lost 47.5 percentage points there compared with the standard test set. Training survival averaged 89.3% over the last ten generations, including earlier, less successful populations. The test scores measure the final saved population.

## Development

```sh
python -m pytest -q
```

The recording test also needs `ffprobe`. See [config.py](config.py) for tunable parameters, [cave.py](cave.py) for generation, [population.py](population.py) for sensing and movement, [evolution.py](evolution.py) for selection, and [render.py](render.py) and [dashboard.py](dashboard.py) for the display.
