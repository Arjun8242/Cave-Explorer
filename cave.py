"""Build caves: centerline -> smooth -> resample -> validate -> walls (design doc section 6)."""
import json

import numpy as np
from scipy.interpolate import splev, splprep
from shapely.geometry import LineString

from config import (CAVE_WIDTH, HAIRPIN_PROB, LIGHT_RADIUS, MAX_CAVE_POINTS, MAX_SEED_TRIES,
                    MIN_TURN_RADIUS, RESAMPLE_SPACING, RIGHT_PULL, STEP, TURN_DAMPING,
                    WALL_MARGIN, WORLD_H, WORLD_MARGIN, WORLD_W)
from geometry import point_segment_dist

FAR = 1e7   # padding segment that nothing can hit


def _min_gap(width):
    return 2 * width + WALL_MARGIN


def _ignore_recent(width, step):
    # Points closer than this along the path are the same tunnel, even round the tightest legal hairpin.
    return int(np.ceil(np.pi * (width + WALL_MARGIN / 2) / step))


def too_close_to_old_path(p, points, width=CAVE_WIDTH, step=STEP):
    old = np.asarray(points[:-_ignore_recent(width, step)])
    return len(old) > 0 and np.min(np.hypot(*(old - p).T)) < _min_gap(width)


def generate_centerline(seed, step=STEP, min_radius=MIN_TURN_RADIUS, width=CAVE_WIDTH, hairpin_prob=HAIRPIN_PROB):
    """Curvature random walk from the left edge to the right edge. None if the seed is rejected."""
    rng = np.random.default_rng(seed)
    x, y = WORLD_MARGIN, rng.uniform(0.3, 0.7) * WORLD_H
    heading, turn_rate = 0.0, 0.0      # heading is unwrapped, so the pull always undoes a hairpin
    max_turn = step / min_radius
    points, hairpin_left, hairpin_dir = [(x, y)], 0, 1
    y_lo, y_hi = WORLD_MARGIN + width, WORLD_H - WORLD_MARGIN - width

    while x < WORLD_W - WORLD_MARGIN:
        if len(points) > MAX_CAVE_POINTS:
            return None
        if hairpin_left > 0:
            hairpin_left -= 1
            # on the last hairpin step drop the turn rate, so the pull turns the other way (S shape, not a loop)
            turn_rate = hairpin_dir * max_turn if hairpin_left > 0 else 0.0
        else:
            turn_rate = TURN_DAMPING * turn_rate + rng.normal(0, 0.02) + RIGHT_PULL * (0.0 - heading)
            turn_rate = np.clip(turn_rate, -max_turn, max_turn)
            # hairpins only from a roughly rightward heading, and not right at the start
            if len(points) > 10 and abs(heading) < 0.3 and rng.random() < hairpin_prob:
                hairpin_dir = rng.choice([-1, 1])
                hairpin_left = int(np.pi / max_turn)
        heading += turn_rate
        x += step * np.cos(heading)
        y += step * np.sin(heading)
        if x < WORLD_MARGIN or not (y_lo <= y <= y_hi) or too_close_to_old_path((x, y), points, width, step):
            return None
        points.append((x, y))
    return np.array(points)


def smooth_and_resample(points, smooth=1.0, spacing=RESAMPLE_SPACING):
    pts = np.asarray(points, float)
    tck, _ = splprep(pts.T, s=smooth * len(pts))
    dense = np.array(splev(np.linspace(0, 1, 20 * len(pts)), tck)).T
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(dense, axis=0).T))])
    s = np.append(np.arange(0, cum[-1], spacing), cum[-1])
    if s[-1] - s[-2] < spacing / 2:          # avoid a tiny last segment
        s = np.delete(s, -2)
    return np.column_stack([np.interp(s, cum, dense[:, 0]), np.interp(s, cum, dense[:, 1])])


def _segments(coords):
    c = np.asarray(coords)
    return np.stack([c[:-1], c[1:]], axis=1)


def _cap(center, i, j, width):
    """Wall segment across the tunnel at centerline point i, perpendicular to the i->j direction."""
    t = center[j] - center[i]
    n = np.array([-t[1], t[0]]) / np.hypot(*t)
    return np.array([center[i] + (width + 2) * n, center[i] - (width + 2) * n])


def min_turn_radius(center, window=3):
    """Tightest turn, measured over `window` segments so one noisy point does not dominate."""
    d = np.diff(center, axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs(a[window:] - a[:-window]).max()
    return np.inf if turn == 0 else window * np.hypot(*d.T).mean() / turn


class Cave:
    def __init__(self, center, width=CAVE_WIDTH, seed=None, name=None):
        self.centerline = center
        self.width = width
        self.seed = seed
        self.name = name or f"seed {seed}"
        seg_len = np.hypot(*np.diff(center, axis=0).T)
        self.cum_length = np.concatenate([[0], np.cumsum(seg_len)])
        self.total_length = self.cum_length[-1]
        line = LineString(center)
        left, right = line.offset_curve(width), line.offset_curve(-width)
        if left.geom_type != "LineString" or right.geom_type != "LineString" \
                or not (left.is_simple and right.is_simple) or left.intersects(right):
            raise ValueError("walls overlap: tunnel crosses itself or a turn is too tight")
        self.left_wall = np.asarray(left.coords)
        self.right_wall = np.asarray(right.coords)
        self.caps = np.array([_cap(center, 0, 1, width), _cap(center, -1, -2, width)])
        self.walls = np.concatenate([_segments(self.left_wall), _segments(self.right_wall), self.caps,
                                     [[[FAR, FAR], [FAR, FAR]]]])     # last row = padding
        self.start = center[0]
        d = center[1] - center[0]
        self.start_heading = float(np.arctan2(d[1], d[0]))
        self.near = self._near_table()

    def _near_table(self):
        """For each centerline point, the wall segments a creature near it could see or touch."""
        reach = LIGHT_RADIUS + self.width + RESAMPLE_SPACING
        A, B = self.walls[None, :-1, 0], self.walls[None, :-1, 1]
        rows = []
        for i in range(0, len(self.centerline), 256):
            d = point_segment_dist(self.centerline[i:i + 256], A, B)
            rows += [np.flatnonzero(r <= reach) for r in d]
        pad = len(self.walls) - 1
        table = np.full((len(rows), max(map(len, rows))), pad)
        for i, r in enumerate(rows):
            table[i, :len(r)] = r
        return table

    def near_segments(self, idx):
        s = self.near[idx]
        return self.walls[s, 0], self.walls[s, 1]

    def heading_at(self, i):
        d = self.centerline[i + 1] - self.centerline[i]
        return float(np.arctan2(d[1], d[0]))

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            data = json.load(f)
        pts = np.array(data["centerline"], float)
        if pts[0, 0] > pts[-1, 0]:          # start is always the left end
            pts = pts[::-1]
        return cls(smooth_and_resample(pts, smooth=4.0), data["width"], None, data.get("name"))


def build_cave(raw, seed, width=CAVE_WIDTH, min_radius=MIN_TURN_RADIUS):
    """Smooth, validate and build. Returns None if the cave is invalid."""
    center = smooth_and_resample(raw, smooth=0)    # generated points are already smooth; s>0 tightens turns
    if min_turn_radius(center) < 0.9 * min_radius:
        return None
    if center.min() < 0 or center[:, 0].max() > WORLD_W or center[:, 1].max() > WORLD_H:
        return None
    try:
        return Cave(center, width, seed)
    except ValueError:
        return None


def make_cave(seed, width=CAVE_WIDTH, min_radius=MIN_TURN_RADIUS, hairpin_prob=HAIRPIN_PROB):
    """Try seed, seed+1, ... until one gives a valid cave. cave.seed records the seed used."""
    for s in range(seed, seed + MAX_SEED_TRIES):
        raw = generate_centerline(s, STEP, min_radius, width, hairpin_prob)
        if raw is not None and (cave := build_cave(raw, s, width, min_radius)) is not None:
            return cave
    raise RuntimeError(f"no valid cave in seeds {seed}..{seed + MAX_SEED_TRIES - 1}")


def make_cave_set(start, n, **knobs):
    """The first n valid caves from seed `start` on, all different (make_cave alone maps many seeds to one cave)."""
    caves, s = [], start
    while len(caves) < n:
        caves.append(make_cave(s, **knobs))
        s = caves[-1].seed + 1
    return caves
