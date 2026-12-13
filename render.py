"""Pygame drawing only. The simulation uses world coordinates; screen = world - camera."""
import numpy as np
import pygame
from dashboard import Dashboard, GOLD, RED, terrain

from config import (CAMERA_SMOOTH, FPS, LIGHT_RADIUS, RAY_ANGLES, SCREEN_H,
                    SCREEN_W, WORLD_H, WORLD_W)

BG = (11, 13, 18)
CREATURE = (255, 209, 102)
BEST = (80, 220, 255)
TEXT = (200, 205, 215)
PAN_SPEED = 15


def _make_light():
    """Yellow radial gradient, drawn with additive blending so overlapping lights add up."""
    r = LIGHT_RADIUS
    yy, xx = np.mgrid[-r:r, -r:r]
    fall = np.clip(1 - np.hypot(xx, yy) / r, 0, 1) ** 2 * 0.15
    rgb = (fall[..., None] * np.array(CREATURE)).astype(np.uint8)
    return pygame.surfarray.make_surface(rgb.transpose(1, 0, 2))


def _fog_brush():
    """Feather the outer quarter of the light circle, reaching full fog at its rim."""
    r = LIGHT_RADIUS
    x, y = np.mgrid[-r:r, -r:r]
    brush = pygame.Surface((2*r, 2*r), pygame.SRCALPHA)
    brush.fill((*BG, 255))
    pygame.surfarray.pixels_alpha(brush)[:] = 255 * np.clip((np.hypot(x, y)/r - .75)*4, 0, 1)
    return brush


class Renderer:
    """Keys: Space pause, R rays, F follow leader, arrows pan, +/- sim speed, Esc / close stops drawing."""

    def __init__(self, video=None):
        self.video = video
        self.dashboard_cave = None
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("Cave Explorer")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.light = _make_light()
        self.fog = pygame.Surface(self.screen.get_size(), pygame.SRCALPHA)
        self.brush = _fog_brush()
        self.show_map = self.show_fog = True
        self.ui = Dashboard()
        self.cam = None
        self.follow, self.show_rays, self.paused, self.closed = True, False, False, False
        self.steps_per_frame, self.frame = 1, 0

    def _events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                self.closed = True
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif e.key == pygame.K_r:
                    self.show_rays = not self.show_rays
                elif e.key == pygame.K_m:
                    self.show_map = not self.show_map
                elif e.key == pygame.K_g:
                    self.show_fog = not self.show_fog
                elif e.key == pygame.K_f:
                    self.follow = True
                elif e.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.steps_per_frame = min(self.steps_per_frame * 2, 64)
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.steps_per_frame = max(self.steps_per_frame // 2, 1)

    def pump(self):
        """Keep the window responsive during generations that are not drawn."""
        if not self.closed:
            self._events()
        while self.paused and not self.closed:
            self.clock.tick(30)
            self._events()

    def status(self, message):
        self.screen.fill(BG, (0, 0, SCREEN_W, 85))
        self.screen.blit(self.font.render(message, True, TEXT), (10, 10))
        pygame.display.flip()

    def close(self):
        pygame.quit()

    def _update_camera(self, target):
        keys = pygame.key.get_pressed()
        pan = np.array([keys[pygame.K_RIGHT] - keys[pygame.K_LEFT], keys[pygame.K_DOWN] - keys[pygame.K_UP]])
        if pan.any():
            self.follow = False
            self.cam = (np.zeros(2) if self.cam is None else self.cam) + PAN_SPEED * pan
        elif self.follow and target is not None:
            goal = target - (SCREEN_W / 2, SCREEN_H / 2)
            self.cam = goal if self.cam is None else self.cam + (goal - self.cam) * CAMERA_SMOOTH
        if self.cam is None:
            self.cam = np.zeros(2)
        self.cam = np.clip(self.cam, 0, [max(WORLD_W - SCREEN_W, 0), max(WORLD_H - SCREEN_H, 0)])

    def draw(self, cave, pop, hud=None):
        """Draw one frame. Returns False once the window is closed."""
        self.pump()
        if self.closed:
            return False
        if getattr(self, 'generation', None) != (hud or {}).get('gen'):
            self.generation = hud['gen']
            if self.follow:
                self.cam = None
            self.frame = 0
        self.frame += 1
        if (self.frame - 1) % self.steps_per_frame and pop.active.any():
            return True

        active = pop.active
        leader = np.flatnonzero(active)[np.argmax(pop.progress[active])] if active.any() else None
        self._update_camera(None if leader is None else np.array([pop.x[leader], pop.y[leader]]))
        cam = self.cam
        s = self.screen
        if self.dashboard_cave is not cave:
            self.dashboard_cave = cave
            self.background = terrain(cave)
        s.blit(self.background, (-cam[0], -cam[1]))

        sx, sy = pop.x - cam[0], pop.y - cam[1]
        on_screen = (sx > -LIGHT_RADIUS) & (sx < SCREEN_W + LIGHT_RADIUS) & (sy > -LIGHT_RADIUS) & (sy < SCREEN_H + LIGHT_RADIUS)
        lit = set()
        if self.show_fog:
            self.fog.fill((*BG, 255))
        for i in np.flatnonzero(active & on_screen):
            origin = round(sx[i])-LIGHT_RADIUS, round(sy[i])-LIGHT_RADIUS
            if self.show_fog:
                self.fog.blit(self.brush, origin, special_flags=pygame.BLEND_RGBA_MIN)
            cell = int(sx[i]//36), int(sy[i]//36)
            if cell not in lit:
                s.blit(self.light, origin, special_flags=pygame.BLEND_ADD)
                lit.add(cell)
        if self.show_fog:
            s.blit(self.fog, (0, 0))

        for x, y in pop.death_xy[~np.isnan(pop.death_xy[:, 0])] - cam:
            pygame.draw.line(s, RED, (x-3, y-3), (x+3, y+3), 2)
            pygame.draw.line(s, RED, (x-3, y+3), (x+3, y-3), 2)

        if self.show_rays and leader is not None:
            for ang, d in zip(pop.heading[leader] + RAY_ANGLES, pop.ray_dist[leader]):
                end = (sx[leader] + d * np.cos(ang), sy[leader] + d * np.sin(ang))
                pygame.draw.line(s, BEST, (sx[leader], sy[leader]), end, 1)

        for i in np.flatnonzero(active & on_screen):
            if i != leader:
                s.blit(self.ui.small, self.ui.small.get_rect(center=(sx[i], sy[i])))
        if leader is not None:
            pos = sx[leader], sy[leader]
            pygame.draw.circle(s, GOLD, pos, 22, 2)
            s.blit(self.ui.big, self.ui.big.get_rect(center=pos))
        if self.show_map:
            self.ui.minimap(s, cave, pop, leader, cam)
        self.ui.draw(s, cave, pop, hud or {}, leader, 0 if self.video else self.steps_per_frame,
                     self.show_rays, self.show_fog, self.show_map)
        if self.video:
            self.video.write(pygame.image.tobytes(s, "RGB"))
        else:
            pygame.display.flip()
            self.clock.tick(FPS)
        return True
