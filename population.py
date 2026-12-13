"""All creature state as arrays, one row per creature (design doc section 7)."""
import numpy as np

from config import (ACCEL_MAX, BACKTRACK_TOLERANCE, CREATURE_RADIUS, EXIT_PROGRESS, LIGHT_RADIUS,
                    MAX_STEPS, NUM_RAYS, RAY_ANGLES, SPAWN_INDEX, STAGNATION_STEPS, TURN_MAX,
                    V_MAX, V_MIN, V_START)
from geometry import move_hits_wall, point_segment_dist, project_on_polyline, ray_segment_hits


class Population:
    def __init__(self, n, cave):
        self.cave = cave
        x0, y0 = cave.centerline[SPAWN_INDEX]
        self.x, self.y = np.full(n, x0), np.full(n, y0)
        self.heading = np.full(n, cave.heading_at(SPAWN_INDEX))
        self.speed = np.full(n, V_START)
        self.alive = np.ones(n, bool)
        self.reached_exit = np.zeros(n, bool)
        self.seg_index = np.full(n, SPAWN_INDEX)
        self.progress = np.full(n, cave.cum_length[SPAWN_INDEX] / cave.total_length)
        self.best_progress = self.progress.copy()
        self.last_improve_step = np.zeros(n, int)
        self.steps_alive = np.zeros(n, int)
        self.exit_step = np.full(n, MAX_STEPS)
        self.death_xy = np.full((n, 2), np.nan)
        self.ray_dist = np.full((n, NUM_RAYS), float(LIGHT_RADIUS))

    @property
    def active(self):
        return self.alive & ~self.reached_exit

    def sense(self, idx):
        """Brain inputs for creatures idx: 7 ray distances / LIGHT_RADIUS + speed / V_MAX. (n, 8)"""
        A, B = self.cave.near_segments(self.seg_index[idx])
        pos = np.column_stack([self.x[idx], self.y[idx]])
        d = ray_segment_hits(pos, self.heading[idx][:, None] + RAY_ANGLES, A, B, LIGHT_RADIUS)
        self.ray_dist[idx] = d
        return np.column_stack([d / LIGHT_RADIUS, self.speed[idx] / V_MAX])

    def step(self, idx, actions, t):
        """Move creatures idx, then apply the death and exit rules (section 7.4)."""
        c = self.cave
        steer, accel = actions[:, 0], actions[:, 1]
        speed = np.clip(self.speed[idx] + accel * ACCEL_MAX, V_MIN, V_MAX)
        heading = self.heading[idx] + steer * TURN_MAX
        old = np.column_stack([self.x[idx], self.y[idx]])
        new = old + speed[:, None] * np.column_stack([np.cos(heading), np.sin(heading)])

        # collision checks the whole move, so a 5 px step cannot jump through a wall
        A, B = c.near_segments(self.seg_index[idx])
        hit = move_hits_wall(old, new, A, B) | (point_segment_dist(new, A, B).min(axis=1) < CREATURE_RADIUS)

        self.speed[idx], self.heading[idx] = speed, heading
        self.x[idx], self.y[idx] = new[:, 0], new[:, 1]
        self.steps_alive[idx] += 1

        seg, arc = project_on_polyline(new, c.centerline, c.cum_length, self.seg_index[idx])
        self.seg_index[idx] = seg
        prog = arc / c.total_length
        self.progress[idx] = prog
        improved = prog > self.best_progress[idx]
        self.best_progress[idx] = np.maximum(prog, self.best_progress[idx])
        self.last_improve_step[idx] = np.where(improved, t, self.last_improve_step[idx])

        stuck = t - self.last_improve_step[idx] > STAGNATION_STEPS
        backwards = prog < self.best_progress[idx] - BACKTRACK_TOLERANCE
        dies = hit | stuck | backwards
        exits = ~dies & (prog >= EXIT_PROGRESS)
        self.alive[idx[dies]] = False
        self.death_xy[idx[dies]] = new[dies]
        self.reached_exit[idx[exits]] = True
        self.exit_step[idx[exits]] = t + 1

    def fitness(self):
        """best progress + 1 for exiting + up to 0.3 for exiting fast (section 9)."""
        e = self.reached_exit
        return self.best_progress + e + 0.3 * e * (1 - self.exit_step / MAX_STEPS)
