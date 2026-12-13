"""Pure vector math, no project imports. All functions are batched with NumPy.

Shapes: P is (n, 2) points; A, B are (n, M, 2) segment ends (or (1, M, 2) to share).
"""
import numpy as np


def _cross(v, w):
    return v[..., 0] * w[..., 1] - v[..., 1] * w[..., 0]


def _hit_params(P, d, A, B):
    """Solve P + t*d = A + u*(B - A). Parallel lines give t = u = nan."""
    e = B - A
    denom = _cross(d, e)
    AP = A - P
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(AP, e) / denom
        u = _cross(AP, d) / denom
    return t, u


def ray_segment_hits(P, angles, A, B, max_len):
    """Distance along each ray to the nearest wall, capped at max_len. angles: (n, R) -> (n, R)."""
    d = np.stack([np.cos(angles), np.sin(angles)], axis=-1)[:, :, None, :]   # (n, R, 1, 2)
    t, u = _hit_params(P[:, None, None, :], d, A[:, None], B[:, None])       # (n, R, M)
    hit = (t >= 0) & (t <= max_len) & (u >= 0) & (u <= 1)
    return np.where(hit, t, max_len).min(axis=-1)


def move_hits_wall(P0, P1, A, B):
    """True where the move P0 -> P1 crosses any segment. (n,) bool."""
    t, u = _hit_params(P0[:, None, :], (P1 - P0)[:, None, :], A, B)
    return ((t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).any(axis=-1)


def point_segment_dist(P, A, B):
    """Distance from each point to each of its segments. (n, M)."""
    e = B - A
    t = np.clip(((P[..., None, :] - A) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-12), 0, 1)
    Q = A + t[..., None] * e
    return np.linalg.norm(P[..., None, :] - Q, axis=-1)


def project_on_polyline(P, pts, cum, idx, back=10, ahead=20):
    """Project points onto the polyline, searching only segments idx-back .. idx+ahead.

    The window stops a point near a hairpin from snapping to the neighbouring tunnel.
    Returns (segment index (n,), arc length from the start (n,)).
    """
    k = np.clip(idx[:, None] + np.arange(-back, ahead + 1), 0, len(pts) - 2)   # (n, W)
    A, B = pts[k], pts[k + 1]
    e = B - A
    seg_len2 = (e * e).sum(-1)
    t = np.clip(((P[:, None, :] - A) * e).sum(-1) / np.maximum(seg_len2, 1e-12), 0, 1)
    d2 = ((P[:, None, :] - (A + t[..., None] * e)) ** 2).sum(-1)
    j = d2.argmin(axis=1)
    rows = np.arange(len(P))
    seg = k[rows, j]
    return seg, cum[seg] + t[rows, j] * np.sqrt(seg_len2[rows, j])
