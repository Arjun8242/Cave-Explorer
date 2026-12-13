import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from brain import forward, random_genomes  # noqa: E402
from cave import make_cave  # noqa: E402
from config import CAVE_WIDTH  # noqa: E402
from geometry import (move_hits_wall, point_segment_dist, project_on_polyline,  # noqa: E402
                      ray_segment_hits)

WALL_A = np.array([[[50.0, -10.0]]])
WALL_B = np.array([[[50.0, 10.0]]])
ORIGIN = np.array([[0.0, 0.0]])


def test_ray_straight_at_wall():
    assert ray_segment_hits(ORIGIN, np.array([[0.0]]), WALL_A, WALL_B, 120)[0, 0] == 50


def test_ray_parallel_to_wall():
    a, b = np.array([[[0.0, 5.0]]]), np.array([[[100.0, 5.0]]])
    assert ray_segment_hits(ORIGIN, np.array([[0.0]]), a, b, 120)[0, 0] == 120


def test_ray_too_short():
    assert ray_segment_hits(ORIGIN, np.array([[0.0]]), WALL_A + [150, 0], WALL_B + [150, 0], 120)[0, 0] == 120


def test_point_segment_distance():
    a, b = np.array([[[0.0, 0.0]]]), np.array([[[10.0, 0.0]]])
    pts = np.array([[5.0, 3.0], [13.0, 4.0], [4.0, 0.0]])        # beside, beyond the end, on it
    d = point_segment_dist(pts, np.repeat(a, 3, 0), np.repeat(b, 3, 0))[:, 0]
    assert np.allclose(d, [3, 5, 0])


def test_move_through_wall():
    a, b = np.array([[[2.5, -10.0]]]), np.array([[[2.5, 10.0]]])
    p0, p1 = np.array([[0.0, 0.0]]), np.array([[5.0, 0.0]])
    assert move_hits_wall(p0, p1, a, b)[0]
    assert not move_hits_wall(p0, np.array([[2.0, 0.0]]), a, b)[0]


def test_projection_on_straight_line():
    pts = np.array([[0.0, 0], [50, 0], [100, 0]])
    cum = np.array([0.0, 50, 100])
    _, arc = project_on_polyline(np.array([[0.0, 5], [50, -5], [100, 3]]), pts, cum, np.zeros(3, int))
    assert np.allclose(arc / 100, [0, 0.5, 1])


def test_projection_near_hairpin():
    # leg 1 along y=0 to x=400, semicircle of radius 60, leg 2 back along y=120
    leg1 = np.column_stack([np.arange(0, 401, 8.0), np.zeros(51)])
    th = np.linspace(-np.pi / 2, np.pi / 2, 24)[1:-1]
    arc = np.column_stack([400 + 60 * np.cos(th), 60 + 60 * np.sin(th)])
    leg2 = np.column_stack([np.arange(400, -1, -8.0), np.full(51, 120.0)])
    pts = np.vstack([leg1, arc, leg2])
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    p = np.array([[200.0, 70.0]])                       # nearer to leg 2, but we came along leg 1
    seg, _ = project_on_polyline(p, pts, cum, np.array([25]))
    assert seg[0] < 51                                  # stays on leg 1
    seg_global, _ = project_on_polyline(p, pts, cum, np.array([25]), back=25, ahead=len(pts))
    assert seg_global[0] > 51                           # a global search would have jumped


def test_same_seed_same_cave():
    assert np.array_equal(make_cave(7).centerline, make_cave(7).centerline)


def test_walls_symmetrical():
    cave = make_cave(200)
    left, right = LineString(cave.left_wall), LineString(cave.right_wall)
    for p in cave.centerline[::5]:
        assert abs(left.distance(Point(p)) - CAVE_WIDTH) <= 1
        assert abs(right.distance(Point(p)) - CAVE_WIDTH) <= 1


def test_brain_output_range():
    rng = np.random.default_rng(0)
    out = forward(random_genomes(30, rng) * 10, rng.normal(size=(30, 8)) * 10)
    assert out.shape == (30, 2) and np.all(np.abs(out) <= 1)
