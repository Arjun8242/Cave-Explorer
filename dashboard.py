"""Game artwork and telemetry. Coordinates in this module are display-only."""
from pathlib import Path
import numpy as np
import pygame as pg
from config import SCREEN_W as W, SCREEN_H as H, WORLD_W, WORLD_H, EXIT_PROGRESS

INK = (9, 15, 27)
PANEL = (17, 27, 44)
EDGE = (44, 62, 83)
WHITE = (237, 246, 248)
DIM = (154, 177, 201)
MINT = (76, 241, 190)
GOLD = (255, 188, 93)
RED = (255, 101, 118)


def dog():
    custom = Path(__file__).with_name("assets") / "cheems.png"
    if custom.is_file():
        return pg.image.load(custom).convert_alpha()
    s = pg.Surface((128, 128), pg.SRCALPHA)
    fur, cream, dark = "#f4a342", "#fff1ce", "#381f20"
    for x in (0, 1):
        def ear(points, color):
            pg.draw.polygon(s, color, [(128-a if x else a, b) for a, b in points])
        ear([(9, 70), (15, 6), (58, 39)], dark)
        ear([(14, 64), (19, 14), (53, 42)], fur)
        ear([(21, 52), (23, 26), (41, 43)], "#ba5844")
    pg.draw.ellipse(s, dark, (5, 24, 118, 99))
    pg.draw.ellipse(s, fur, (9, 27, 110, 92))
    for x in (38, 90):
        pg.draw.ellipse(s, cream, (x-9, 48, 15, 8))
        pg.draw.ellipse(s, dark, (x-6, 60, 12, 16))
        pg.draw.circle(s, "white", (x+2, 64), 2)
        pg.draw.ellipse(s, cream, (x-23, 79, 46, 31))
    pg.draw.ellipse(s, cream, (30, 72, 68, 46))
    pg.draw.ellipse(s, dark, (52, 76, 24, 15))
    pg.draw.lines(s, dark, False, [(49, 94), (55, 98), (64, 93), (73, 98), (79, 94)], 4)
    return s


def terrain(c):
    s = pg.Surface((WORLD_W, WORLD_H))
    s.fill(INK)
    rng = np.random.default_rng(18)
    for x, y in rng.integers((0, 0), (WORLD_W, WORLD_H), (2200, 2)):
        pg.draw.circle(s, (26, 39, 56), (x, y), 1)
    for radius, color in [(54, (13, 23, 38)), (34, (19, 33, 51)), (18, (26, 47, 67)), (8, (39, 72, 91))]:
        for wall in (c.left_wall, c.right_wall):
            for a, b in zip(wall, wall[1:]):
                for point in np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(b-a)/4))), endpoint=False):
                    pg.draw.circle(s, color, point, radius)
    pg.draw.polygon(s, (10, 27, 39), np.vstack((c.left_wall, c.right_wall[::-1])))
    for wall in (c.left_wall, c.right_wall):
        pg.draw.lines(s, (74, 138, 159), False, wall, 3)
        pg.draw.aalines(s, (135, 205, 213), False, wall)
    for a, b in c.caps:
        pg.draw.line(s, DIM, a, b, 3)
    for p in c.centerline[::4]:
        pg.draw.circle(s, (45, 73, 89), p, 2)
    k = np.searchsorted(c.cum_length, EXIT_PROGRESS*c.total_length)
    for i in range(k, len(c.centerline), 2):
        a, b = c.centerline[i-1:i+1]
        normal = (b-a)[::-1] * [-1, 1] * (c.width-2) / np.linalg.norm(b-a)
        pg.draw.line(s, MINT if i == k else (32, 106, 93), b-normal, b+normal, 4)
    return s


class Dashboard:
    def __init__(self):
        source = dog()
        self.small, self.big = [pg.transform.smoothscale(source, (n, n)) for n in (23, 38)]
        self.fonts = {n: pg.font.SysFont("segoeui", n, bold=True) for n in (13, 16, 23, 28)}

    def label(self, s, text, pos, color=WHITE, size=13):
        s.blit(self.fonts[size].render(str(text), True, color), pos)

    def draw(self, s, cave, pop, hud, leader, speed, rays):
        pg.draw.rect(s, INK, (0, 0, W, 86))
        pg.draw.line(s, EDGE, (0, 85), (W, 85))
        s.blit(self.big, (24, 23))
        self.label(s, "Cave Explorer", (74, 13), WHITE, 23)
        self.label(s, f"CAVE  {cave.name}   /   {cave.total_length:,.0f} PX".upper(), (76, 48), DIM)
        active, exits = pop.active.sum(), pop.reached_exit.sum()
        for i, (name, value, color) in enumerate([
            ("GENERATION", hud.get("gen", "-"), WHITE), ("ALIVE", active, GOLD),
            ("LOST", len(pop.x)-active-exits, RED), ("EXITED", exits, MINT)]):
            x = 305 + 142*i
            pg.draw.line(s, EDGE, (x-21, 21), (x-21, 65))
            self.label(s, name, (x, 13), DIM)
            self.label(s, value, (x, 31), color, 28)
        progress = min(1., pop.best_progress.max()/EXIT_PROGRESS)
        self.label(s, "FURTHEST DISTANCE", (900, 18), DIM)
        self.label(s, f"{progress:4.0%}", (1200, 15), MINT, 16)
        pg.draw.rect(s, EDGE, (900, 49, 350, 8), border_radius=4)
        pg.draw.rect(s, MINT, (900, 49, int(progress*350), 8), border_radius=4)
        pg.draw.rect(s, PANEL, (0, H-65, W, 65))
        pg.draw.line(s, EDGE, (0, H-65), (W, H-65))
        self.label(s, "ROUTE", (24, H-43), DIM)
        route = cave.centerline * .069 + (96, H-60)
        pg.draw.aalines(s, DIM, False, route)
        pg.draw.circle(s, MINT, route[-1], 4)
        if leader is not None:
            pg.draw.circle(s, GOLD, route[pop.seg_index[leader]], 5)
        self.label(s, "Leader", (330, H-43), GOLD)
        self.label(s, "×  Crash", (410, H-43), RED)
        if speed:
            self.label(s, f"Space   Pause       R   Rays {'on' if rays else 'off'}       F   Follow       +/-   Speed {speed}×       Esc   Close", (620, H-45), DIM, 16)
        else:
            self.label(s, "EVOLUTION REPLAY", (1095, H-43), DIM)
