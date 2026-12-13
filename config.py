"""Every tunable number lives here (design doc section 17)."""
import numpy as np

# Window and world
SCREEN_W, SCREEN_H = 1280, 800
WORLD_W, WORLD_H = 2560, 800
WORLD_MARGIN = 40
FPS = 60

# Cave
CAVE_WIDTH = 50            # centerline to each wall
WALL_MARGIN = 20           # extra gap between neighbouring tunnels
MIN_TURN_RADIUS = 70       # must be >= CAVE_WIDTH + WALL_MARGIN / 2, or hairpin legs overlap
HAIRPIN_PROB = 0.02
STEP = 10                  # generator walk step
RIGHT_PULL = 0.01
TURN_DAMPING = 0.9         # keeps the pull back to the right from oscillating
MAX_CAVE_POINTS = 1500
RESAMPLE_SPACING = 8
MAX_SEED_TRIES = 2000

# Creature
POP_SIZE = 100
NUM_RAYS = 7
RAY_ANGLES = np.radians(np.linspace(-90, 90, NUM_RAYS))
LIGHT_RADIUS = 120
CREATURE_RADIUS = 4
V_MIN, V_MAX, V_START = 1.0, 5.0, 2.0
ACCEL_MAX = 0.3
TURN_MAX = 0.12
SPAWN_INDEX = 3            # spawn a few points in, away from the start cap

# Generation
MAX_STEPS = 3000
STAGNATION_STEPS = 150
BACKTRACK_TOLERANCE = 0.02
EXIT_PROGRESS = 0.97

# Brain
N_INPUTS = NUM_RAYS + 1
HIDDEN = 10
N_OUTPUTS = 2
GENOME_SIZE = N_INPUTS * HIDDEN + HIDDEN + HIDDEN * N_OUTPUTS + N_OUTPUTS
INIT_STD = 0.5

# Evolution
ELITE = 5
PARENT_FRAC = 0.2
TOURNAMENT_K = 3
MUT_PROB = 0.1
MUT_PROB_END = 0.05
MUT_SIGMA_START, MUT_SIGMA_END = 0.3, 0.05
SIGMA_DECAY = 0.98
ENDGAME_SURVIVAL = 0.9     # end-game rule kicks in at this survival rate
TARGET_SURVIVAL = 0.95
STOP_PATIENCE = 5
MAX_GENERATIONS = 500

# Phase 2: cave sets. Seed ranges never overlap; a set is the first N valid caves from its start seed.
CAVES_PER_GEN = 4
TRAIN_SEED_LIMIT = 10000   # training caves always come from seeds below this
VAL_SEED_START, VAL_CAVES = 10000, 20
TEST_SEED_START, TEST_CAVES = 20000, 100
HARD_SEED_START, HARD_CAVES = 30000, 20
HARD_KNOBS = {"width": 35, "min_radius": 45, "hairpin_prob": 0.03}
VALIDATE_EVERY = 10
CHECKPOINT_EVERY = 25
WORKERS = 8                # processes running caves in parallel

# Rendering
CAMERA_SMOOTH = 0.1
