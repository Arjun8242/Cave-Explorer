# Cave Explorer: Self-Learning Creatures (Project Design Doc)

Nov 29, 2026 · @arjun

## 1. Overview and vision

We are building a 2D simulation where a population of small light-carrying creatures learns, by evolution alone, to travel through a dark, winding cave and come out of the exit without touching a wall. Nobody programs the route. Each creature has a tiny neural network brain, and a genetic algorithm improves those brains generation by generation.

**The story the demo tells:**

- Generation 0: every creature moves randomly and dies within seconds by hitting a wall.
- Generations 10 to 50: some creatures learn to follow the tunnel and get past the first curves.
- Final generations: almost the whole population (95% or more) reaches the exit, and deaths keep shrinking towards zero. The population size never changes between generations; only the survival rate rises.

**What makes it hard and interesting:**

- The cave is dark. A creature only sees as far as its own light reaches (its *light radius*). It never sees the whole map.
- The cave is very curvy, including near-180° hairpin turns where the path doubles back.
- Touching a wall means instant death. There is no second chance inside a generation.
- The creatures get no examples, no labels and no teacher. They only get a score (fitness) at the end of each generation.

**What success looks like:**

1. **Phase 1 (fixed cave):** on one fixed cave, at least 95% of the population reaches the exit for 5 generations in a row, with deaths minimised (100% is a stretch goal).
2. **Phase 2 (generalization, later):** a brain trained on random caves survives caves it has never seen. We report the survival rate on 100 held-out test caves.
3. A watchable visual: dark cave, glowing creatures, and a live counter of generation number and survival percentage.

**Why build it:** it is a portfolio project that shows real ML understanding (search, optimization, overfitting, train/test split) built from scratch, not a library call. Every line can be explained in an interview.

## 2. Glossary

| Term | Meaning in this project |
| --- | --- |
| Creature / agent | One moving explorer inside the cave. Has a position, heading, speed and a brain. |
| Population | All creatures in one generation (default 100). |
| Generation | One full round: all creatures start, run until they die, exit or time out, then get scored. |
| Brain | A small neural network that turns sensor readings into steering and acceleration. |
| Genome / DNA | All weights of one brain flattened into a single array of numbers (112 numbers). |
| Light radius | How far a creature can see. Walls beyond it are invisible. |
| Ray / sensor | A line cast from the creature in a fixed direction. It reports the distance to the nearest wall, capped at the light radius. |
| Centerline | The invisible middle line of the cave tunnel. Walls are built from it, and progress is measured along it. |
| Cave width | Distance from the centerline to each wall. Both walls use the same width, so the tunnel is symmetrical. |
| Hairpin | A turn of roughly 180° where the tunnel doubles back. |
| Progress | How far along the centerline a creature got, from 0 (start) to 1 (exit). |
| Fitness | The score used to rank creatures at the end of a generation. Built mainly from progress. |
| Survival rate | Share of the population that reaches the exit in a generation. The headline metric. |
| Elitism | Copying the best few genomes unchanged into the next generation. |
| Crossover | Mixing two parent genomes to make a child genome. |
| Mutation | Adding small random noise to some genes of a child. |
| Sigma (σ) | Size of the mutation noise. Starts large, shrinks over time (annealing). |
| Seed | An integer that fully determines a random cave. Same seed, same cave. |
| Headless | Running the simulation without drawing anything, for speed. |
| Train / validation / test caves | Caves used to evolve, to pick the champion, and to report the final result. They never overlap. |

## 3. Scope and phases

The project ships in three phases. Phase 3 is optional and only starts once Phase 2 is done.

| Phase | Goal | Cave(s) | Done when |
| --- | --- | --- | --- |
| 1. Fixed cave | Prove the system learns at all | One generated cave (seed 200), plus one hand-drawn cave | ≥ 95% survival for 5 generations in a row |
| 2. Generalization (later) | Learn a general skill, not one route | New random caves every generation | Survival rate on 100 unseen test caves is reported, and the train/test gap is explained |
| 3. Branching caves (optional) | Handle junctions and dead ends | Generated caves with branches | Brain with memory beats the Phase 2 brain on branching caves |

**In scope (Phases 1–2):**

- 2D, top-down view. The start is always on the left and the exit always on the right. Long caves scroll with a camera.
- Single-path caves: one tunnel from start to exit, no branches, no dead ends.
- Tunnel of constant width (symmetrical walls), curvy, with hairpin turns.
- Creatures act independently. They never collide with each other, and do not communicate or share a map.
- Light only limits vision. It is not a fuel that runs out.
- Collision with a wall kills the creature instantly.
- Neural network and genetic algorithm written from scratch in NumPy.
- A hand-drawing editor to create custom caves for demos and extra testing.

**Out of scope (for now):**

- 3D caves.
- Branches, junctions, loops and dead ends (Phase 3 only).
- Cooperation between creatures, such as shared maps or light trails.
- Gradient-based reinforcement learning (PPO, DQN) and ML libraries (PyTorch, TensorFlow, neat-python).
- A browser or web version. It can be added after Phase 2 as a replay viewer.

**Honest limit to state in the README:** the trained brain works on single-path curvy caves similar to the ones it trained on. It is not expected to solve mazes or caves far outside the training range (much narrower tunnels, turns tighter than the creature can physically make).

## 4. Tech stack

Python with NumPy does all the learning; pygame draws it. No ML framework is used, on purpose.

| Tool | Used for | Why this one |
| --- | --- | --- |
| Python 3.11+ | Everything | Fast to write, NumPy ecosystem |
| NumPy | Neural network, genetic algorithm, raycasting and collision math | Lets us update all 100 creatures at once with array operations instead of slow Python loops |
| pygame-ce | Window, drawing the cave and creatures, light effect, mouse input for the editor | Simple 2D drawing, good enough for 60 FPS |
| SciPy (`splprep`, `splev`) | Smoothing a rough line of points into a clean curve (spline) | Standard, reliable spline fitting |
| Shapely 2.x | Building the two walls from the centerline (`offset_curve`) | Polyline offsetting is easy to get wrong by hand |
| Matplotlib | Graphs: survival % and fitness per generation | Standard plotting |
| pytest | Unit tests for the geometry functions | Geometry bugs are silent; tests catch them |
| JSON / `.npy` files | Saving hand-drawn caves (JSON) and trained brains (`.npy`) | No database needed |

**Setup:**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy pygame-ce scipy shapely matplotlib pytest
pip freeze > requirements.txt
```

**Why not PyTorch or a NEAT library:** the network is tiny (112 weights) and we never compute gradients. Writing the network and the genetic algorithm by hand is about 200 lines, keeps the project fully explainable, and is the main learning value of the project.

## 5. Core algorithm: neuroevolution

We use **neuroevolution**: each creature's behaviour comes from a small neural network, and a genetic algorithm improves the networks' weights over generations. There is no backpropagation, no gradient and no training data.

&#91;embedded content: generation loop · 4 steps, 1 decision\]

One pass around this loop is one generation. The loop only ends when the survival target holds for 5 generations in a row (or the generation limit is hit).

**Why it works:** a brain that turns a little better than the others travels a little further, so it scores higher and its weights are copied into the next generation. Hundreds of small improvements add up to a brain that clears the whole cave.

**Why this and not reinforcement learning (PPO, DQN):**

- The project is generation-based by design, which is exactly how a genetic algorithm works.
- No gradients means the whole learning system is about 200 lines of NumPy that can be explained line by line.
- Learning is visible: you can watch each generation get further.
- The search space is small (112 weights per brain), where evolution works well.

**What happens inside "Run generation", every frame:**

1. **Sense:** each creature casts 7 light rays and measures the distance to the nearest wall on each (section 7.2).
2. **Think:** its brain turns those 7 distances plus its speed into `steer` and `accel` (section 8).
3. **Move:** physics updates speed, heading and position (section 7.3).
4. **Check:** a creature touching a wall, stuck, going backwards or at the exit stops (section 7.4); progress along the centerline is updated (section 7.5).

The generation ends when no creature is still moving or after `MAX_STEPS` frames. Fitness (section 9) and evolution (section 10) then run once.

## 6. Cave design and generation

Every cave is built the same way: make a centerline, smooth it, then place both walls at the same distance on each side. Generated caves and hand-drawn caves differ only in where the centerline comes from.

### 6.1 Pipeline

1. **Get raw centerline points.** From the random generator (6.2) or from the mouse editor (section 13).
2. **Smooth.** Fit a spline with SciPy `splprep` and sample it. This removes zig-zags and hand shake.
3. **Resample evenly.** One point every \~8 px along the curve. Even spacing makes progress measurement and wall indexing simple.
4. **Validate.** Reject the cave if the tunnel overlaps itself, leaves the world bounds, or has a turn tighter than `MIN_TURN_RADIUS`.
5. **Build walls.** `LineString(center).offset_curve(+CAVE_WIDTH)` for the left wall and `offset_curve(-CAVE_WIDTH)` for the right wall.
6. **Convert walls to segments.** Each wall becomes a list of short line segments `(A, B)`, used by collision and raycasting.
7. **Precompute** the cumulative length along the centerline (`cum_length[i]`), the start point, start heading and the exit zone.

### 6.2 Random generator: curvature random walk

Imagine a pen that moves forward a fixed step and slowly changes how hard it is turning.

```python
def generate_centerline(seed, step=10, min_radius=45):
    rng = np.random.default_rng(seed)
    x = WORLD_MARGIN                                   # start: always on the left
    y = rng.uniform(0.3, 0.7) * WORLD_H
    heading, turn_rate = 0.0, 0.0                      # facing right
    max_turn = step / min_radius                       # tightest allowed turn per step
    points, hairpin_left = [(x, y)], 0

    while x < WORLD_W - WORLD_MARGIN:                  # done once we reach the right side
        if len(points) > MAX_CAVE_POINTS:
            return None                                # wandered too long, reject
        if hairpin_left > 0:                           # forced U-turn in progress
            turn_rate = hairpin_dir * max_turn
            hairpin_left -= 1
        else:
            turn_rate += rng.normal(0, 0.02)                     # smooth drift
            turn_rate += RIGHT_PULL * wrap_angle(0.0 - heading)  # steer back towards +x
            turn_rate = np.clip(turn_rate, -max_turn, max_turn)
            if rng.random() < HAIRPIN_PROB:                      # start a hairpin
                hairpin_dir = rng.choice([-1, 1])
                hairpin_left = int(np.pi / max_turn)             # steps to turn ~180 deg
        heading += turn_rate
        x += step * np.cos(heading)
        y += step * np.sin(heading)
        if out_of_world(x, y) or too_close_to_old_path(x, y, points):
            return None                                # reject this seed
        points.append((x, y))
    return points
```

**Left to right, always:** the walk starts at the left edge facing right and ends only when it reaches the right edge. `RIGHT_PULL` gently turns the heading back towards the right after every hairpin, which gives the N- and Z-shaped doubling-back seen in the reference sketch while still finishing on the right. The world can be wider than the window (`WORLD_W` up to about 3 screens); the camera scrolls (section 12.6).

- **Smooth curves:** noise is added to the *turn rate*, not the heading, so direction changes gradually.
- **Hairpins:** with a small probability the pen locks to maximum turn until it has turned \~180°. This produces the doubled-back shapes from the reference sketch.
- **Physically possible turns:** `min_radius` caps how tight any turn is. It must be larger than the creature's own turning radius (section 7), or no brain can survive.
- **No overlap:** each new point must be at least `2 × CAVE_WIDTH + WALL_MARGIN` away from every older point, ignoring the last \~10 points. Otherwise two tunnels would merge into a shortcut or branch.
- **Changes found while building (30 Nov 2026):**
  - After a hairpin the turn rate resets to 0. Otherwise the leftover turn carries on into a full loop and every hairpin cave is rejected. The heading is kept unwrapped, so `RIGHT_PULL` always turns back the opposite way (S/Z shape).
  - The turn rate is damped each step (`TURN_DAMPING = 0.9`) so the pull back to the right does not oscillate.
  - "Ignore the last \~10 points" became "ignore points closer than `π × (CAVE_WIDTH + WALL_MARGIN / 2)` along the path" (19 points). A fixed 10 points rejected every straight line and every hairpin.
  - Generated points are interpolated exactly (`splprep(s=0)`). Smoothing an already-smooth line made turns tighter, from radius 70 down to \~54. Hand-drawn caves still use smoothing.
  - The turn-radius check measures over 3 segments (24 px), so one noisy point does not reject a cave.
  - Shapely does the final overlap check: both walls must be simple lines that do not touch each other.
- **Rejection is normal:** many seeds fail (about 1 in 10 pass). `make_cave(seed)` tries `seed, seed+1, ...` until one passes and records the seed actually used. Same seed always gives the same cave.

### 6.3 Difficulty knobs (in `config.py`)

| Knob | Effect | Easy | Hard |
| --- | --- | --- | --- |
| `CAVE_WIDTH` | Half-width of the tunnel, px | 60 | 35 |
| `MIN_TURN_RADIUS` | Tightest turn, px | 80 | 45 |
| `HAIRPIN_PROB` | Chance per step of starting a hairpin | 0 | 0.03 |
| `WORLD_W` | World width the cave must cross, left to right (px) | 1280 (one screen) | 3840 (three screens) |

These values are starting points, not tested numbers. Tune them by looking at rendered caves.

### 6.4 Start and exit

- Start = the first centerline point, always on the left side of the world. Creatures spawn there facing along the centerline.
- Exit = the last \~3% of the centerline, always on the right side of the world. A creature whose progress reaches 0.97 or more is marked `reached_exit` and stops moving.
- Both ends of the tunnel are open in the drawing but closed in the simulation (a short cap wall behind the start), so creatures cannot escape backwards.

### 6.5 The `Cave` object

```python
class Cave:
    centerline: np.ndarray    # (N, 2) evenly spaced points
    cum_length: np.ndarray    # (N,) distance from start to point i
    total_length: float
    left_wall: np.ndarray     # (N-1, 2, 2) segments
    right_wall: np.ndarray    # (N-1, 2, 2) segments
    start: np.ndarray         # (2,)
    start_heading: float
    seed: int | None          # None for hand-drawn caves
```

**Speed trick:** wall segment `i` sits right beside centerline segment `i`. A creature near centerline index `k` only needs to check wall segments `k-20 ... k+20` for collisions and rays, not all of them. On hairpins, also include the neighbouring tunnel's segments that fall within the light radius (simplest: check all segments whose midpoint is within `LIGHT_RADIUS + CAVE_WIDTH` of the creature).

## 7. Creature model: sensors, physics, death rules

A creature is a small circle that senses walls with light rays, asks its brain what to do, moves, and dies on any wall contact. All creatures are stored as NumPy arrays (one row per creature), never as one Python object each.

### 7.1 State (arrays of length `POP_SIZE`)

| Array | Meaning |
| --- | --- |
| `x, y` | Position, px |
| `heading` | Direction of travel, radians |
| `speed` | px per frame, between `V_MIN` and `V_MAX` |
| `alive` | False after a collision, stagnation or timeout |
| `reached_exit` | True once progress ≥ 0.97 |
| `seg_index` | Nearest centerline index (used for fast lookups) |
| `progress` | Current progress, 0..1 |
| `best_progress` | Highest progress reached so far |
| `last_improve_step` | Frame when `best_progress` last increased |
| `steps_alive` | Frames survived |

### 7.2 Light sensors (raycasting)

- `NUM_RAYS = 7` rays, evenly spread from −90° to +90° relative to the heading (−90, −60, −30, 0, +30, +60, +90).
- Each ray has length `LIGHT_RADIUS`. It returns the distance to the first wall it hits, or `LIGHT_RADIUS` if it hits nothing.
- The brain receives `distance / LIGHT_RADIUS`, so 0 = wall touching, 1 = nothing visible.
- Side rays at ±90° matter most on hairpins, where the wall ahead appears late.

**Ray–segment intersection math** (ray `P + t·d`, segment `A + u·e` with `e = B − A`):

```latex
\mathrm{cross}(v, w) = v_x w_y - v_y w_x \qquad t = \frac{\mathrm{cross}(A - P,\, e)}{\mathrm{cross}(d,\, e)} \qquad u = \frac{\mathrm{cross}(A - P,\, d)}{\mathrm{cross}(d,\, e)}
```

A hit exists when the denominator is not 0, `0 ≤ t ≤ LIGHT_RADIUS` and `0 ≤ u ≤ 1`. The distance is `t` (with `d` a unit vector). Compute it for all creatures × rays × nearby segments in one NumPy expression and take the minimum `t` per ray.

### 7.3 Physics (one frame)

The brain outputs `steer` and `accel`, both in −1..1.

```python
speed   = np.clip(speed + accel * ACCEL_MAX, V_MIN, V_MAX)
heading = heading + steer * TURN_MAX
x      += speed * np.cos(heading)
y      += speed * np.sin(heading)
```

- The creature's tightest turning radius at speed `v` is `v / TURN_MAX`. At `V_MAX = 5` and `TURN_MAX = 0.12` that is \~42 px. This is why `MIN_TURN_RADIUS` in the cave must stay above it, and why the brain must learn to slow down before hairpins.
- `V_MIN > 0` on purpose. If creatures could stop, they would learn to stand still and never die.

### 7.4 Death and end rules

Creatures never collide with each other; they pass through one another and only walls kill. A creature stops being active when any of these happens:

1. **Wall collision:** checked on the whole move, not just the new position. The movement segment (old position → new position) is tested against every nearby wall segment: it dies if the two segments intersect, or if the new position is closer than `CREATURE_RADIUS` (4 px) to a wall. This stops a creature moving 5 px per frame from jumping through a wall. The intersection test reuses the cross-product math from 7.2 (`0 ≤ t ≤ step length`, `0 ≤ u ≤ 1`).
2. **Stagnation:** `best_progress` has not increased for `STAGNATION_STEPS` (150) frames. It dies. This kills creatures that spin in circles.
3. **Going backwards:** progress falls more than 0.02 below `best_progress`. It dies.
4. **Reached the exit:** it stops moving and counts as a survivor.
5. **Timeout:** the generation hits `MAX_STEPS` (3000) frames. Everyone still moving stops. They do not count as survivors.

### 7.5 Progress measurement

Project the creature's position onto the centerline:

```text
for each centerline segment i near seg_index:
    t = dot(P - A_i, B_i - A_i) / |B_i - A_i|^2, clamped to 0..1
    candidate = A_i + t * (B_i - A_i)
keep the closest candidate
progress = (cum_length[i] + t * segment_length[i]) / total_length
```

**Hairpin trap:** at a hairpin, the neighbouring tunnel is just behind the wall. A global "nearest point" search would jump progress into that tunnel. Always search only a window around the last `seg_index` (for example −10 to +20 segments). A creature moves at most 5 px per frame and points are 8 px apart, so the true index never moves more than one or two segments per frame.

## 8. Brain: neural network

Each brain is a fixed-shape feed-forward network, 8 inputs → 10 hidden → 2 outputs, with 112 weights in total. Only the weights evolve; the shape never changes.

| Layer | Size | Contents | Activation |
| --- | --- | --- | --- |
| Input | 8 | 7 ray distances (0..1) + `speed / V_MAX` | none |
| Hidden | 10 | `W1` (8×10) + `b1` (10) | tanh |
| Output | 2 | `W2` (10×2) + `b2` (2) → `[steer, accel]` | tanh (keeps outputs in −1..1) |

Genome size = 8×10 + 10 + 10×2 + 2 = **112** floats.

**Batched forward pass for the whole population:**

```python
# genomes: (P, 112)   X: (P, 8)
def unpack(genomes):
    P = genomes.shape[0]
    i = 0
    W1 = genomes[:, i:i+80].reshape(P, 8, 10); i += 80
    b1 = genomes[:, i:i+10];                   i += 10
    W2 = genomes[:, i:i+20].reshape(P, 10, 2); i += 20
    b2 = genomes[:, i:i+2]
    return W1, b1, W2, b2

def forward(genomes, X):
    W1, b1, W2, b2 = unpack(genomes)
    h = np.tanh(np.einsum('pi,pih->ph', X, W1) + b1)
    return np.tanh(np.einsum('ph,pho->po', h, W2) + b2)   # (P, 2)
```

**Initialisation:** Gen 0 genomes are drawn from `Normal(0, 0.5)`.

**Why this size:** small enough that evolution can search it quickly, big enough to learn rules like "wall close on the left and ahead, so turn right and slow down". If the population plateaus at hairpins for a long time, try `HIDDEN = 16` before anything more complex.

**No memory:** the brain only sees the current frame. That is enough for single-path caves. Branching caves (Phase 3) need memory, for example feeding the previous hidden state back in as extra inputs (a simple recurrent network).

## 9. Fitness function

Fitness rewards how far a creature got along the centerline, plus a bonus for reaching the exit and a smaller bonus for reaching it quickly. It is computed once per creature per cave, then averaged over the caves of that generation.

```latex
f_{\text{cave}} = p_{\text{best}} + 1.0 \cdot \mathbb{1}[\text{exit}] + 0.3 \cdot \mathbb{1}[\text{exit}] \cdot \left(1 - \frac{\text{steps used}}{\text{MAX\_STEPS}}\right)
```

```latex
f = \frac{1}{K} \sum_{k=1}^{K} f_{\text{cave}_k} \qquad K = \text{CAVES\_PER\_GEN}
```

- `p_best` is `best_progress`, between 0 and 1.
- So fitness ranges from 0 (died at the start) to 2.3 (reached the exit instantly). A creature that exits always beats one that does not.

**Why progress along the centerline and not distance to the exit:** in a curvy cave the tunnel often moves away from the exit before turning back (the reference sketch does this several times). Straight-line distance would reward creatures for pressing against the wall nearest the exit. Progress along the centerline rewards following the tunnel, which is what we want.

**Why `best_progress` and not final progress:** a creature that went far then slid back a little still learned something. Combined with the "going backwards" death rule, this keeps scores honest.

**Things fitness must not reward:**

- Time alive on its own (creatures would learn to spin).
- Distance travelled (creatures would zig-zag).
- Getting close to the exit in a straight line (see above).

## 10. Evolution: genetic algorithm

Each generation keeps the 5 best genomes unchanged, then builds the other 95 by mixing and mutating genomes from the top 20%. Mutation shrinks over time so the population settles down and deaths shrink towards zero.

### 10.1 Steps to build the next generation

1. **Sort** genomes by fitness, best first.
2. **Elitism:** copy the top `ELITE = 5` genomes unchanged. What has been learned is never lost.
3. **Parent pool:** the top `PARENT_FRAC = 20%` (20 genomes).
4. **For each of the remaining 95 children:**
   1. Pick parent A and parent B by **tournament selection**: draw 3 random genomes from the pool and keep the fittest. Repeat for B.
   2. **Uniform crossover:** each of the 112 genes comes from A or B with 50% chance.
   3. **Mutation:** each gene, with probability `MUT_PROB = 0.1`, gets `+ Normal(0, sigma)` added.
5. **Anneal sigma** for the next generation (10.2).

```python
def next_generation(genomes, fitness, gen, rng):
    order = np.argsort(-fitness)
    elite = genomes[order[:ELITE]]
    pool = genomes[order[:int(PARENT_FRAC * POP_SIZE)]]
    pool_fit = fitness[order[:len(pool)]]
    n_kids = POP_SIZE - ELITE
    a = pool[tournament(pool_fit, n_kids, rng)]
    b = pool[tournament(pool_fit, n_kids, rng)]
    mask = rng.random(a.shape) < 0.5
    kids = np.where(mask, a, b)
    mutate = rng.random(kids.shape) < MUT_PROB
    kids = kids + mutate * rng.normal(0, sigma(gen), kids.shape)
    return np.vstack([elite, kids])
```

### 10.2 Mutation annealing

```latex
\sigma(g) = \max\left(\sigma_{\text{end}},\; \sigma_{\text{start}} \cdot 0.98^{\,g}\right) \qquad \sigma_{\text{start}} = 0.3,\; \sigma_{\text{end}} = 0.05
```

- Early: large changes explore very different behaviours.
- Late: small changes fine-tune good brains without breaking them.
- **Optional adaptive rule:** if best fitness has not improved for 20 generations, multiply sigma by 2 for one generation to escape the plateau.
- **End-game rule (always on):** once survival reaches 90%, drop sigma straight to `MUT_SIGMA_END` and the mutation probability to `MUT_PROB_END` (0.05), so fewer failing children appear. This is the main tool for minimising deaths.

### 10.3 Why deaths shrink towards zero

Mutation always creates some children that are worse, and those may die. Deaths shrink because:

- The 5 elites are copied unchanged, so they always survive once they can.
- As sigma shrinks, children are tiny variations of proven parents and behave almost the same.
- The parent pool fills up with near-identical good genomes (convergence).

The Phase 1 target is to minimise deaths, not to force 100%: survival ≥ 95% for 5 generations in a row counts as done. With mutation still running, a few children per generation will usually be slightly worse, so exactly 100% every generation is a stretch goal, not a requirement. In Phase 2 (random unseen caves, later) the result is reported as a percentage.

### 10.4 Stop condition

Stop training when survival rate ≥ `TARGET_SURVIVAL` (0.95) for `STOP_PATIENCE = 5` generations in a row, or when `MAX_GENERATIONS` (500) is reached. Always save the best genome before stopping, and log the lowest death count seen so the result shows how close it got to zero.

## 11. Project structure and file responsibilities

The code is 12 Python modules plus a test file, about 1,100–1,300 lines in total. Each file has one job; the table says what it must contain.

```text
cave-explorer/
├── config.py
├── geometry.py
├── cave.py
├── editor.py
├── brain.py
├── population.py
├── simulation.py
├── evolution.py
├── render.py
├── stats.py
├── evaluate.py
├── main.py
├── tests/test_geometry.py
├── caves/hand/          # hand-drawn caves, *.json
├── saved/               # best_brain.npy, checkpoints/gen_XXXX.npy
├── logs/                # stats_<run>.csv, graphs
├── requirements.txt
└── README.md
```

| File | Responsibility | Key functions / classes | Approx. lines |
| --- | --- | --- | --- |
| `config.py` | Every tunable number. Nothing is hardcoded elsewhere. | constants (section 17) | 50 |
| `geometry.py` | Pure math, no pygame. | `ray_segment_hits()`, `point_segment_dist()`, `project_on_polyline()` | 100 |
| `cave.py` | Build and load caves. | `generate_centerline()`, `too_close_to_old_path()`, `smooth_and_resample()`, `build_walls()`, `make_cave(seed)`, `Cave.from_json()` | 180 |
| `editor.py` | Draw a cave with the mouse and save it. | `run_editor()` | 120 |
| `brain.py` | Batched neural network. | `random_genomes()`, `unpack()`, `forward()` | 60 |
| `population.py` | All creature state as arrays. | `Population.sense()`, `step()`, `check_collision()`, `update_progress()`, `fitness()` | 150 |
| `simulation.py` | Run one generation on one cave. | `run_generation(genomes, cave, renderer=None)` | 100 |
| `evolution.py` | Genetic algorithm. | `tournament()`, `next_generation()`, `sigma()` | 130 |
| `render.py` | Pygame drawing only. | `Renderer.draw(cave, pop, hud)` | 130 |
| `stats.py` | Log and plot. | `log_generation()`, `plot_run()` | 60 |
| `evaluate.py` | Score a saved brain on fixed cave sets. | `evaluate(brain, seeds)` | 70 |
| `main.py` | Command-line entry point. | `train`, `watch`, `edit`, `test` commands | 80 |
| `tests/test_geometry.py` | Unit tests for geometry. | 5–8 tests | 60 |

**Dependency rule:** `geometry.py` and `brain.py` import nothing from the project. `render.py` is the only file that imports pygame (plus `editor.py`). This keeps training headless and testable.

**One-generation data flow (`simulation.py`):**

```python
def run_generation(genomes, cave, renderer=None):
    pop = Population(genomes, cave)
    for step in range(MAX_STEPS):
        X = pop.sense(cave)                  # (P, 8)
        actions = brain.forward(genomes, X)  # (P, 2)
        pop.step(actions)
        pop.check_collision(cave)
        pop.update_progress(cave, step)
        if renderer: renderer.draw(cave, pop)
        if not pop.any_active(): break
    return pop.fitness(), pop.reached_exit
```

**Commands (`main.py`):**

```bash
python main.py train --phase 1 --seed 200          # fixed cave
python main.py train --phase 1 --cave caves/hand/my_cave_01.json
python main.py train --phase 2                     # random caves
python main.py watch --brain saved/best_brain.npy --seed 200
python main.py edit                                # draw a cave
python main.py test --brain saved/best_brain.npy   # 100 test caves
```

## 12. Graphics and rendering

The look is minimal: a near-black screen, thin grey walls, and soft yellow glows that move through the dark. Rendering is optional and never slows training down.

### 12.1 Window

- Window 1280 × 800 px. The cave lives in a world of WORLD\_W × WORLD\_H px. A short cave fits one screen; a long cave scrolls with a camera (12.6).
- 60 FPS in `watch` mode. No window at all in headless training.

### 12.2 Draw order (each frame)

1. **Background:** fill `#0b0d12`.
2. **Walls:** `pygame.draw.lines` for left and right wall, colour `#4a5060`, 2 px.
3. **Exit zone:** a faint green glow (`#2ecc71` at low alpha) over the last 3% of the tunnel.
4. **Light:** one radial-gradient surface made once at startup (yellow centre, transparent edge, radius = `LIGHT_RADIUS`). Blit it at every active creature with `special_flags=pygame.BLEND_ADD`, so overlapping lights get brighter.
5. **Creatures:** small triangles (pointing along the heading), 4 px, colour `#ffd166`.
6. **Death markers:** where a creature died, a 2 px faded red dot stays for the rest of the generation. Clusters of red dots show exactly which turn kills the population.
7. **Best creature:** highlighted in cyan. Its 7 rays are drawn as thin lines when `R` is toggled on.
8. **HUD (top-left text):** `Gen 37 | Alive 64/100 | Exited 41% | Best 0.93 | Sigma 0.12 | Cave seed 200`.

### 12.3 Optional fog of war (after Phase 1)

Draw a full-screen black layer on top, then cut the light circles out of it. Walls are only visible where some creature's light reaches. This sells the "dark cave" idea in the demo but costs extra drawing time.

### 12.4 Watching training without slowing it

- Training runs headless by default.
- `--render-every 10` draws every 10th generation; all others run at full speed.
- In watch mode, keys: `V` render on/off, `R` show rays, `Space` pause, `+`/`−` simulation speed, `Esc` quit.
- `stats.py` saves a graph of survival % and best fitness per generation at the end of each run.

### 12.5 Demo assets for the portfolio

- A GIF of generation 0, a middle generation and the final generation on the same cave.
- The survival % graph.
- One still of the trained brain on a hand-drawn cave.

### 12.6 Camera for long caves

The camera follows the creature that is furthest along the tunnel, so the action always stays on screen.

- **Two coordinate systems:** the whole simulation uses world coordinates. Only `render.py` converts them: `screen = world - camera`.
- **Target:** the alive creature with the highest progress (the leader). When the leader dies, the next-best alive creature takes over.
- **Smooth movement:** each frame `camera += (target - camera) * CAMERA_SMOOTH` (0.1), so the view glides instead of jumping when the leader changes.
- **Clamp** the camera to the world edges so nothing outside the world is shown.
- **Keys:** `F` follow the leader (default), arrow keys pan freely, `M` toggle a minimap.
- **Minimap (optional):** a small overview of the whole cave in a corner, with a dot per alive creature and a rectangle showing the current view.
- Headless training ignores the camera entirely; it costs nothing when not rendering.

## 13. Hand-drawn cave editor

The user draws only the middle line of the tunnel with the mouse; the code smooths it and builds both walls at equal distance. A shaky hand still gives a clean, symmetrical cave.

**When to use it:** only for 5–10 caves for demos and extra (out-of-distribution) testing. All training caves are generated, because training needs hundreds of caves.

### 13.1 Flow

1. Run `python main.py edit`. An empty dark window opens.
2. Hold the left mouse button and drag from where the start should be to where the exit should be. Every mouse movement adds a point.
3. On release, the editor:
   1. Drops points closer than 4 px to the previous one.
   2. Smooths the line with the same spline step as `cave.py`.
   3. Shows both walls live using the current `CAVE_WIDTH`.
   4. Paints in red any part where the tunnel overlaps itself or a turn is tighter than `MIN_TURN_RADIUS`.
4. The end of the line further to the left becomes the start and the end further to the right becomes the exit. If you draw right to left, the editor reverses the points automatically. Long caves: the editor shows the whole world scaled down to fit the window, so a long cave can be drawn in one stroke; points are stored in world coordinates.
5. Save only when nothing is red.

### 13.2 Keys

| Key | Action |
| --- | --- |
| `+` / `−` | Increase / decrease cave width by 5 px |
| `Z` | Undo last stroke |
| `C` | Clear |
| `S` | Save to `caves/hand/<name>.json` (asks for a name in the terminal) |
| `T` | Test: run the current best brain on this cave right away |
| `Esc` | Quit |

### 13.3 File format

```json
{
  "name": "my_cave_01",
  "width": 50,
  "centerline": [[2210, 830], [2205, 900], [2190, 980]]
}
```

Only the raw centerline and width are stored. Walls are rebuilt every time the file is loaded, so changing the wall-building code never makes old files invalid.

**Reference sketch:** the project owner's sketch (a long single tunnel with several hairpins, an N-shaped middle section and a Z-shaped right section) should be the first hand-drawn cave (start at its bottom-left opening, exit at its bottom-right opening), `caves/hand/reference_01.json`.

## 14. Training plan

There is no dataset. A training "sample" is a cave, and creatures create their own experience by running through it. Phase 1 trains on one fixed cave; Phase 2 trains on 4 fresh random caves every generation.

### 14.1 Cave sets and seed ranges

| Set | Source | Count | Seeds | Used for |
| --- | --- | --- | --- | --- |
| Phase 1 train | Generated | 1 | 200 (builds seed 208) | Prove learning works |
| Phase 2 train | Generated, new every generation | 4 per generation (\~800 over 200 generations) | Random start seed in 0–7999, so the cave actually built stays below 10000 | Evolution |
| Validation | Generated, fixed | 20 | first 20 valid caves from seed 10000 | Choosing the champion brain |
| Test | Generated, fixed | 100 | first 100 valid caves from seed 20000 | Final reported result, run once |
| Hard / out-of-distribution | Generated with hard knobs | 20 | first 20 valid caves from seed 30000, with `CAVE_WIDTH` 35, `MIN_TURN_RADIUS` 45, `HAIRPIN_PROB` 0.03 | Stress test |
| Hand-drawn | `editor.py` | 5–10 | none (JSON) | Demo and extra test |

**Why "first N valid caves":** only about 1 seed in 10 passes, and `make_cave(seed)` moves on to the next valid seed, so seeds 20000–20099 would collapse into only \~10 distinct caves. `make_cave_set(start, n)` keeps going until it has n different caves.

**Rule:** training seeds must never reach 10000 (checked with an assert). Generated caves are not saved to disk; the seed is enough to rebuild them exactly.

### 14.2 Phase 1 run

1. `python main.py train --phase 1 --seed 200`
2. Gen 0: 100 random genomes.
3. Each generation: run all 100 on cave 42, score, build the next generation.
4. Stop when survival is ≥ 95% for 5 generations in a row.
5. Save `saved/best_brain_phase1.npy` and the stats CSV.
6. Then repeat on `caves/hand/reference_01.json`.

### 14.3 Phase 2 run (later)

1. `python main.py train --phase 2`
2. Each generation draws 4 new random seeds. **All creatures in the generation run on the same 4 caves**, so their scores are comparable.
3. Fitness = average over the 4 caves (section 9).
4. Every 10 generations: run the top 5 genomes on the 20 validation caves. Keep the genome with the best validation score as `saved/best_brain.npy`.
5. Checkpoint the whole population every 25 generations to `saved/checkpoints/` so a crash does not lose the run.
6. Stop at the stop condition or `MAX_GENERATIONS`.

**Why pick the champion on validation, not training:** training scores depend on which 4 caves happened to be drawn that generation. Validation caves are fixed, so the comparison is fair.

### 14.4 Curriculum (only if needed)

If the population stays stuck at the first hairpin for 50+ generations, train in stages: first easy caves (no hairpins, wide), then medium, then hard. Move to the next stage when survival ≥ 80% on the current one.

### 14.5 Reproducibility

- One master `--run-seed` sets the NumPy generator for genomes, mutations and training cave seeds.
- The CSV header records the git commit and all config values used.

### 14.6 Compute estimate (measured: \~10–20 s per Phase 2 generation, caves run in parallel on `WORKERS = 8` processes)

Phase 2 is 100 creatures × 4 caves = 400 runs per generation, each up to 3000 frames. With all creatures vectorized and only nearby wall segments checked, one generation should take seconds, not minutes. This is an estimate; measure it after build step 5 and adjust `CAVES_PER_GEN` or `POP_SIZE` if it is too slow.

## 15. Testing and evaluation plan

Testing has two layers: unit tests that prove the code is correct, and evaluation runs that prove the creatures learned a general skill. The headline number is survival on 100 unseen test caves.

### 15.1 Code tests (pytest)

| Test | What it checks |
| --- | --- |
| Ray straight at a wall | A ray from (0, 0) pointing +x at a vertical segment at x = 50 returns 50 |
| Ray parallel to a wall | Returns no hit (the denominator is 0) |
| Ray too short | Wall at x = 200 with radius 120 returns 120 (nothing seen) |
| Point–segment distance | Point beside, beyond the ends, and on the segment |
| Move through a wall | A move from (0, 0) to (5, 0) across a vertical wall at x = 2.5 counts as a collision, even though both end points are more than 2 px away from it |
| Projection on a straight line | Progress is 0 at the start, 0.5 halfway, 1 at the end |
| Projection near a hairpin | A point in the first leg of a U-shaped centerline does not jump to the second leg when searched with the index window |
| Same seed, same cave | `make_cave(7)` twice gives identical centerlines |
| Walls are symmetrical | Every centerline point is `CAVE_WIDTH` (±1 px) from both walls |
| Brain output range | `forward()` returns shape (P, 2), all values in −1..1 |

### 15.2 Sanity checks by eye (manual)

- Drive one creature with the arrow keys (build step 3). Rays stop at walls, collision kills it, progress rises steadily along the tunnel.
- Render 20 random seeds side by side. No overlaps, no impossible turns, hairpins present.

### 15.3 Evaluation of the trained brain (`python main.py test`)

Run the champion brain, and separately the final population, on each fixed set. Report:

| Metric | Definition |
| --- | --- |
| Champion solve rate | % of caves where the single best brain reaches the exit |
| Population survival | Average % of the final population that reaches the exit, per cave |
| Mean progress | Average best progress, including failures (shows how close failures got) |
| Train–test gap | Training survival minus test survival |

Report these for validation, test, hard and hand-drawn sets separately.

### 15.4 How to read the results

- **Error margin:** with 100 test caves and a 90% result, the standard error is about ±3 percentage points. With only 20 caves it would be about ±7, too wide to claim much.

```latex
\mathrm{SE} = \sqrt{\frac{p\,(1 - p)}{n}}
```

- **Large gap** (for example 98% train, 60% test): overfitting. Add variety to training caves or raise `CAVES_PER_GEN`.
- **Low on hard set, fine on test:** expected; the brain generalizes inside its training range, not far outside it. Say so in the README.
- **Deaths cluster at one kind of turn:** look at the red death markers in `watch` mode on a failing cave.

### 15.5 Rules that keep the result honest

- The test set is run **once**, at the end. Never tune hyperparameters by looking at test results; use validation for that.
- Seeds are fixed and written in the README, so anyone can reproduce the number.

## 16. Step-by-step build roadmap

Build in 10 steps, in this order. Each step ends with something you can run and check, so a bug is caught in the step that caused it. Estimated total: Phase 1 in 4–6 days, Phase 2 in 3–5 more days (estimates, not measured).

- [x] **Step 0. Setup.** Create the repo, virtual env, `requirements.txt`, folder structure and an empty `README.md`. Check: `python -c "import numpy, pygame, scipy, shapely"` runs without errors.
- [x] **Step 1. `config.py` + `geometry.py` + tests.** Write the three geometry functions and the tests from 15.1 that need no cave. Check: `pytest` passes.
- [x] **Step 2. `cave.py` + basic `render.py`.** Generate seed 200, smooth it, build walls, draw it. Check: a symmetrical curvy cave on screen; 20 random seeds look valid; cave tests pass.
- [ ] **Step 3. `population.py` with one keyboard creature.** Arrow keys steer and accelerate one creature. Draw its rays and light. Check: rays stop exactly at walls, touching a wall kills it, progress in the HUD rises along the tunnel and does not jump at hairpins.
- [x] **Step 4. `brain.py`, 100 random creatures.** Replace the keyboard with `forward()`. Check: 100 creatures move in odd ways and almost all die quickly. That is expected.
- [x] **Step 5. `simulation.py` + `evolution.py`.** (Measured: 2–10 s per generation.) The generation loop on seed 200. Check: best fitness goes up over the first 30–50 generations. Measure seconds per generation here.
- [x] **Step 6. `stats.py` + stop condition.** Log every generation, plot at the end, stop at the target. Check: **Phase 1 done** — ≥ 95% survival on seed 200 for 5 generations in a row.
- [ ] **Step 7. `editor.py`.** Draw the reference sketch cave, save it, train and watch on it. Check: the hand-drawn cave loads with symmetrical walls; Phase 1 target reached on it too.
- [x] **Step 8. Phase 2 training + `evaluate.py`.** (`main.py test` writes `logs/test_results.md`.) Random caves per generation, validation, checkpoints, test command. Check: **Phase 2 done** — test-set metrics from 15.3 reported, train–test gap explained.
- [ ] **Step 9. Portfolio polish.** README with the results table, survival graph, GIFs, known limits and how to reproduce. Check: someone else can clone the repo and run `train` and `test` from the README alone.

**Where most time goes:** steps 5–6 (tuning). Expect the population to stall at the first hairpin for a while; section 18 lists what to try.

## 17. Configuration and hyperparameters

All values live in `config.py`. They are suggested starting points, not tested values; expect to tune the ones marked "tune first" during step 5.

| Name | Default | Unit | Notes |
| --- | --- | --- | --- |
| `SCREEN_W`, `SCREEN_H` | 1280, 800 | px | Window size only; the cave lives in the world below |
| `CAVE_WIDTH` | 50 | px | Centerline to each wall |
| `MIN_TURN_RADIUS` | 70 | px | Must exceed the creature's turning radius (\~42) **and** be at least `CAVE_WIDTH + WALL_MARGIN / 2` (60), or the two legs of a hairpin overlap |
| `HAIRPIN_PROB` | 0.02 | per step | 0 for easy caves |
| `WORLD_W`, `STEP` | 1280–3840, 10 | —, px | World width the cave crosses left to right, and walk step; wider than 1280 scrolls |
| `WALL_MARGIN` | 20 | px | Extra gap between neighbouring tunnels |
| `RESAMPLE_SPACING` | 8 | px | Centerline point spacing |
| `POP_SIZE` | 100 | creatures | Tune first if stuck |
| `NUM_RAYS` | 7 | rays | −90° to +90° |
| `LIGHT_RADIUS` | 120 | px | Vision distance |
| `CREATURE_RADIUS` | 4 | px | Collision size |
| `V_MIN`, `V_MAX` | 1.0, 5.0 | px/frame | `V_MIN > 0` always |
| `ACCEL_MAX` | 0.3 | px/frame² |  |
| `TURN_MAX` | 0.12 | rad/frame | Tune first |
| `MAX_STEPS` | 3000 | frames | Long enough for a good creature to finish; raise it for long caves |
| `STAGNATION_STEPS` | 150 | frames | Kills spinners |
| `BACKTRACK_TOLERANCE` | 0.02 | progress | Kills creatures going backwards |
| `EXIT_PROGRESS` | 0.97 | progress | Counts as reached the exit |
| `HIDDEN` | 10 | neurons | Try 16 if stuck |
| `INIT_STD` | 0.5 | — | Gen 0 weights |
| `ELITE` | 5 | genomes |  |
| `PARENT_FRAC` | 0.2 | share |  |
| `TOURNAMENT_K` | 3 | genomes |  |
| `MUT_PROB` | 0.1 | per gene | Tune first |
| `MUT_PROB_END` | 0.05 | per gene | Used by the end-game rule (10.2) |
| `MUT_SIGMA_START`, `MUT_SIGMA_END` | 0.3, 0.05 | — |  |
| `SIGMA_DECAY` | 0.98 | per generation |  |
| `CAVES_PER_GEN` | 4 | caves | Phase 2 only |
| `WORKERS` | 8 | processes | Caves run in parallel in Phase 2 and `test` |
| `TARGET_SURVIVAL` | 0.95 | share | Minimise deaths; 1.0 is a stretch goal |
| `STOP_PATIENCE` | 5 | generations |  |
| `MAX_GENERATIONS` | 500 | generations |  |
| `VALIDATE_EVERY` | 10 | generations |  |
| `CHECKPOINT_EVERY` | 25 | generations |  |

Also add: `WORLD_H = 800` px, `WORLD_MARGIN = 40` px (start and exit distance from the world edge), `RIGHT_PULL = 0.01` (how strongly the generator steers back to the right), `MAX_CAVE_POINTS = 1500` (reject caves that wander too long) and `CAMERA_SMOOTH = 0.1`.

## 18. Risks and troubleshooting

The most likely failure is the population stalling at the first hairpin; every other row below is a known way for this kind of project to go wrong, with its fix.

| Symptom | Likely cause | What to try, in order |
| --- | --- | --- |
| Everyone dies at the first hairpin for 50+ generations | Brain has not learned to slow down before tight turns | Check side rays reach ±90°; lower `V_MAX` or raise `TURN_MAX`; raise `MIN_TURN_RADIUS`; curriculum (14.4) |
| Creatures spin in circles | Something rewards staying alive | Confirm stagnation kill works; confirm fitness has no time-alive term |
| Creatures stand still | `V_MIN` is 0 | Set `V_MIN > 0` |
| Progress jumps suddenly at a hairpin | Projection snaps to the neighbouring tunnel | Use the index-window search (7.5) and its unit test |
| Creatures pass through thin walls | Moves more than the wall-check distance in one frame | Should not happen: collision already checks the old-to-new movement segment (7.4). If it does, test that check with a unit test |
| Best fitness stops improving early | Population collapsed to near-identical genomes | Raise sigma temporarily (10.2 adaptive rule); raise `POP_SIZE` to 150 |
| Survival stuck around 80–90% in Phase 1 | Mutation still too strong late in the run | Lower `MUT_SIGMA_END` or `MUT_PROB`; check elitism copies genomes unchanged |
| High training, low test survival | Overfitting to training caves | More `CAVES_PER_GEN`; more variety in width and hairpins |
| One generation takes minutes | Raycasting every wall segment for every creature | Vectorize; only check nearby segments (6.5) |
| Generator rejects almost every seed | Overlap rule too strict for the world size | Smaller `HAIRPIN_PROB`, stronger `RIGHT_PULL`, larger `WORLD_H`, or higher `MAX_CAVE_POINTS` |
| Rays see through walls at hairpins | Only the creature's own index window is checked for rays | Also include segments within `LIGHT_RADIUS` of the creature (6.5) |

**Note on the "walls pass through" row:** with `V_MAX = 5` and `CREATURE_RADIUS = 4`, a creature can move 5 px in one frame, more than its own radius. Decided (30 Nov 2026): collision checks the movement segment (old position to new position) against walls, as described in 7.4.

## 19. Decisions and open questions

The project owner answered both rounds of questions on 30 Nov 2026; the doc above already reflects these answers. No questions are open.

| # | Question | Decision |
| --- | --- | --- |
| Q1 | Where are start and exit? | Start is always on the left, exit always on the right. In the reference sketch: start at the bottom-left opening, exit at the bottom-right opening. |
| Q2 | Phase 1 survival target | Not strictly 100%. The goal is to minimise deaths: survival ≥ 95% for 5 generations in a row counts as done; 100% is a stretch goal |
| Q3 | What "all survive" means | Every generation has the same number of creatures; over generations they adapt and the survival rate rises as close to 100% as possible |
| Q4 | Is Phase 2 required? | Yes, but later, after Phase 1 is done |
| Q5 | Do creatures collide with each other? | No, they pass through each other; only walls kill |
| Q6 | Long caves | The camera scrolls, following the leading creature (12.6) |
| Q7 | Platform | Python + pygame is enough for now |
| Q8 | Deadline | None |
| Q9 | Shared light: can a creature see walls lit by another creature? | No. Each creature senses only with its own light. Other creatures' light is drawn on screen but never fed to a brain |
| Q10 | Fast creatures passing through walls | Collision checks the old-to-new movement segment against walls every frame (7.4) |

## 20. Definition of done

The project is done when every box below is ticked.

- [ ] All geometry and cave unit tests pass.
- [ ] Phase 1: ≥ 95% survival for 5 generations in a row on seed 200.
- [ ] Phase 1: same target reached on the hand-drawn reference cave.
- [ ] Phase 2: champion solve rate, population survival and mean progress reported on the 100 test caves, plus the train–test gap.
- [ ] Hard and hand-drawn set results reported, with failures explained.
- [ ] `watch` mode shows the trained population clearing a cave with the light effect and HUD.
- [ ] README contains: what it is, how it works (short), results table, survival graph, GIF, known limits, exact commands and seeds to reproduce.
- [ ] A new developer can clone the repo and run `train` and `test` using only the README.
