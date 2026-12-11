"""Draws the game."""

import math
import random

import numpy as np
import pygame

# Everything is drawn at double size and shrunk, which smooths the edges.
SS = 2
CELL, MARGIN, HUD, SIDE = 48, 32, 104, 360  # SIDE is the training panel's width

BACKDROP, PANEL = (13, 17, 28), (21, 27, 43)
TILE_A, TILE_B = (27, 35, 54), (31, 40, 61)
TEXT, MUTED = (236, 241, 250), (125, 138, 165)
HEAD, TAIL = (110, 245, 170), (38, 120, 200)
APPLE, LEAF, GOLD = (255, 82, 96), (110, 220, 120), (255, 205, 96)
OUTLINE, SHADOW = (10, 30, 45), (17, 23, 37)

SAMPLES = 6      # points drawn per cell of snake
GULP_SPEED = 9   # how fast a swallowed apple travels, in cells per second


def mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


class View:
    def __init__(self, size, label, panel=False):
        self.size, self.label = size, label
        board = size * CELL
        self.window_size = (board + 2 * MARGIN + (SIDE + MARGIN if panel else 0), board + HUD + MARGIN)
        self.window = pygame.display.set_mode(self.window_size)
        pygame.display.set_caption("Snake")
        self.canvas = pygame.Surface([d * SS for d in self.window_size])
        font = lambda px, bold=False: pygame.font.SysFont("segoeui,arial", px * SS, bold=bold)
        self.small, self.medium, self.big = font(14), font(26, True), font(46, True)
        self.panel = panel
        self.cell, self.left, self.top = CELL * SS, MARGIN * SS, HUD * SS
        self.board = pygame.Rect(self.left, self.top, board * SS, board * SS)
        self.background = self._draw_background()
        self.glow = self._make_glow(int(self.cell * 1.15), APPLE)
        self.particles = []
        self.clock = 0.0
        self.wave = 0.0    # drives the wiggle; stops when the snake dies
        self.gulps = []    # when each recent apple was swallowed

    def _draw_background(self):
        surface = pygame.Surface(self.canvas.get_size())
        surface.fill(BACKDROP)
        frame = self.board.inflate(16 * SS, 16 * SS)
        pygame.draw.rect(surface, PANEL, frame, border_radius=18 * SS)
        tiles = pygame.Surface(self.board.size, pygame.SRCALPHA)
        for r in range(self.size):
            for c in range(self.size):
                tiles.fill(TILE_A if (r + c) % 2 else TILE_B,
                           (c * self.cell, r * self.cell, self.cell, self.cell))
        rounded = pygame.Surface(self.board.size, pygame.SRCALPHA)
        pygame.draw.rect(rounded, (255, 255, 255), rounded.get_rect(), border_radius=12 * SS)
        tiles.blit(rounded, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        surface.blit(tiles, self.board)
        return surface

    def _make_glow(self, radius, color):
        surface = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
        for r in range(radius, 0, -2):
            alpha = int(95 * (1 - r / radius) ** 2)
            pygame.draw.circle(surface, (*color, alpha), (radius, radius), r)
        return surface

    def centre(self, cell):
        row, col = divmod(cell, self.size)
        return pygame.Vector2(self.left + (col + 0.5) * self.cell, self.top + (row + 0.5) * self.cell)

    def burst(self, cell):
        self.gulps.append(self.clock)
        for _ in range(26):
            angle, speed = random.uniform(0, math.tau), random.uniform(1.0, 5.5) * self.cell
            self.particles.append([self.centre(cell), pygame.Vector2(speed, 0).rotate_rad(angle),
                                   random.uniform(0.3, 0.65), random.choice((APPLE, GOLD, HEAD))])

    def _text(self, font, text, color, **anchor):
        image = font.render(text, True, color)
        self.canvas.blit(image, image.get_rect(**anchor))

    def _draw_hud(self, score, best, moves_per_second):
        left, right, middle = self.board.left, self.board.right, 44 * SS
        self._text(self.medium, "SNAKE", TEXT, midleft=(left, middle - 12 * SS))
        self._text(self.small, f"{self.label}  ·  {moves_per_second:g} moves/s", MUTED,
                   midleft=(left, middle + 16 * SS))
        for x, name, value, color in ((right, "BEST", best, GOLD), (right - 100 * SS, "APPLES", score, HEAD)):
            self._text(self.small, name, MUTED, midright=(x, middle - 18 * SS))
            self._text(self.medium, str(value), color, midright=(x, middle + 10 * SS))
        bar = pygame.Rect(left, 82 * SS, right - left, 4 * SS)
        pygame.draw.rect(self.canvas, PANEL, bar, border_radius=2 * SS)
        bar.width = int(bar.width * (score + 3) / self.size ** 2)
        pygame.draw.rect(self.canvas, HEAD, bar, border_radius=2 * SS)

    def _draw_apple(self, cell):
        beat = math.sin(self.clock * 4)
        at = self.centre(cell)
        self.canvas.blit(self.glow, self.glow.get_rect(center=at))
        r = self.cell * (0.31 + 0.015 * beat)
        pygame.draw.circle(self.canvas, mix(APPLE, (90, 0, 30), 0.35), at + (0, r * 0.1), r)
        pygame.draw.circle(self.canvas, APPLE, at, r * 0.96)
        pygame.draw.circle(self.canvas, mix(APPLE, (255, 255, 255), 0.6), at + (-r * 0.35, -r * 0.35), r * 0.2)
        pygame.draw.line(self.canvas, (140, 95, 70), at + (0, -r * 0.8), at + (r * 0.12, -r * 1.3), 3 * SS)
        leaf = pygame.Rect(0, 0, r * 0.75, r * 0.4)
        leaf.midleft = at + (r * 0.12, -r * 1.15)
        pygame.draw.ellipse(self.canvas, LEAF, leaf)

    def _snake_path(self, before, now, t):
        """Centre line of the snake from head to tail, part-way between two moves."""
        if before[0] == now[0]:
            return [self.centre(c) for c in now]
        head = self.centre(before[0]).lerp(self.centre(now[0]), t)
        if len(now) > len(before):
            return [head] + [self.centre(c) for c in before]
        tail = self.centre(before[-1]).lerp(self.centre(before[-2]), t)
        return [head] + [self.centre(c) for c in before[:-1]] + [tail]

    def _snake_shape(self, game, before, t):
        """The snake's curvy outline, as arrays running from head to tail:
        points, sideways directions, distance from head and thickness (in cells)."""
        path = np.array([tuple(p) for p in self._snake_path(before, list(game.body), t)])

        # Evenly spaced points along the path
        steps = np.hypot(*np.diff(path, axis=0).T)
        along = np.concatenate(([0.0], np.cumsum(steps)))
        at = np.linspace(0, along[-1], max(8, int(along[-1] / self.cell * SAMPLES) + 1))
        points = np.stack([np.interp(at, along, path[:, k]) for k in (0, 1)], axis=1)
        distance = at / self.cell
        length = distance[-1]

        # Round the corners by averaging each point with its neighbours
        n = len(points)
        index = np.arange(n)
        reach = np.minimum(np.minimum(index, n - 1 - index), int(SAMPLES * 0.6))
        total = np.concatenate((np.zeros((1, 2)), np.cumsum(points, axis=0)))
        points = (total[index + reach + 1] - total[index - reach]) / (2 * reach + 1)[:, None]

        direction = np.gradient(points, axis=0)
        direction /= np.maximum(np.hypot(*direction.T), 1e-6)[:, None]
        sideways = np.stack([-direction[:, 1], direction[:, 0]], axis=1)

        # Slither: the body follows the curve the head made, plus a gentle live wiggle
        still = before[0] == game.body[0]
        travelled = game.moves if still else game.moves - 1 + t
        size = np.minimum(0.035 + distance * 0.06, 0.14)
        wiggle = size * np.sin((travelled - distance) * 2.6 + self.wave * 3.0)
        points = points + sideways * (wiggle * self.cell)[:, None]

        # Slim neck, fuller body, pointed tail
        taper = np.clip((length - distance) / min(4.0, length * 0.6), 0, 1)
        thickness = (0.27 + 0.06 * np.clip(distance / 1.5, 0, 1)) * (0.12 + 0.88 * np.sin(taper * math.pi / 2))
        if game.moves == 0:
            self.gulps = []
        self.gulps = [g for g in self.gulps if (self.clock - g) * GULP_SPEED < length + 2]
        bulge = np.zeros(n)
        for g in self.gulps:
            bulge = np.maximum(bulge, np.exp(-((distance - (self.clock - g) * GULP_SPEED) / 0.45) ** 2))
        thickness += 0.1 * bulge * taper
        return points, sideways, distance, thickness

    def _draw_snake(self, game, before, t, facing):
        dead = game.over and game.outcome != "won"
        points, sideways, distance, thickness = self._snake_shape(game, before, t)
        head_color, tail_color = HEAD, TAIL
        if dead:
            head_color, tail_color = mix(HEAD, (150, 150, 165), 0.75), mix(TAIL, (90, 90, 105), 0.75)

        n = len(points)
        radii = thickness * self.cell
        colors = [mix(head_color, tail_color, i / (n - 1)) for i in range(n)]
        dark = [mix(c, OUTLINE, 0.62) for c in colors]
        light = [mix(c, (255, 255, 255), 0.22) for c in colors]
        self._draw_tube(points + (0, self.cell * 0.1), sideways, radii + 2 * SS, [SHADOW] * n)
        self._draw_tube(points, sideways, radii + 2 * SS, dark)
        self._draw_tube(points, sideways, radii, colors)

        # Shine on the upper left, then diamond markings down the back
        shine = points - (radii * 0.3)[:, None]
        for i in range(n - 1, 0, -1):
            if radii[i] > 0.24 * self.cell:
                pygame.draw.circle(self.canvas, light[i], shine[i], radii[i] * 0.36)
        for k in range(1, int(distance[-1] / 0.8) + 1):
            i = int(np.searchsorted(distance, k * 0.8))
            if i >= n or radii[i] < 0.1 * self.cell:
                continue
            side = sideways[i]
            ahead = np.array([side[1], -side[0]])
            r = radii[i]
            for scale, color in ((1.0, mix(colors[i], OUTLINE, 0.42)), (0.45, mix(colors[i], GOLD, 0.6))):
                diamond = [points[i] + ahead * r * 0.75 * scale, points[i] + side * r * 0.62 * scale,
                           points[i] - ahead * r * 0.75 * scale, points[i] - side * r * 0.62 * scale]
                pygame.draw.polygon(self.canvas, color, diamond)

        # Point the head along the neck, so it swings smoothly through turns
        neck = min(n - 1, int(SAMPLES * 0.5))
        ahead = pygame.Vector2(*(points[neck] - points[0])) * -1
        if ahead.length() < 1:
            ahead = pygame.Vector2(((0, -1), (1, 0), (0, 1), (-1, 0))[facing])
        self._draw_head(pygame.Vector2(*points[0]), ahead.normalize(), head_color,
                        self.centre(game.apple), dead)

    def _draw_tube(self, points, sideways, radii, colors):
        """Circles from tail to head, with the gaps filled in where the tail is thin."""
        for i in range(len(points) - 1, -1, -1):
            if i and radii[i] < 0.25 * self.cell:
                a, b = sideways[i] * radii[i], sideways[i - 1] * radii[i - 1]
                pygame.draw.polygon(self.canvas, colors[i], [
                    points[i] + a, points[i - 1] + b, points[i - 1] - b, points[i] - a])
            pygame.draw.circle(self.canvas, colors[i], points[i], radii[i])

    def _draw_head(self, head, ahead, color, apple, dead):
        unit = self.cell
        side = pygame.Vector2(-ahead.y, ahead.x)

        if not dead and self.clock % 1.5 < 0.35:  # flickering tongue
            reach = math.sin(self.clock % 1.5 / 0.35 * math.pi) * 0.24
            sway = side * math.sin(self.clock * 34) * 0.05 * unit
            mouth = head + ahead * unit * 0.4
            tip = mouth + ahead * unit * reach + sway
            pygame.draw.line(self.canvas, APPLE, mouth, tip, 3 * SS)
            for s in (-1, 1):
                pygame.draw.line(self.canvas, APPLE, tip, tip + (ahead + side * s * 0.8) * unit * 0.09, 2 * SS)

        # Wide cheeks narrowing to a rounded snout
        blobs = [(-0.1, 0.0, 0.31), (0.0, 0.1, 0.3), (0.0, -0.1, 0.3), (0.12, 0.0, 0.31), (0.23, 0.0, 0.24)]
        for grow, shade in ((2 * SS, mix(color, OUTLINE, 0.62)), (0, color)):
            for forward, across, r in blobs:
                pygame.draw.circle(self.canvas, shade, head + ahead * forward * unit + side * across * unit,
                                   r * unit + grow)
        pygame.draw.circle(self.canvas, mix(color, (255, 255, 255), 0.22), head + ahead * unit * 0.14, unit * 0.17)

        for s in (-1, 1):
            nostril = head + ahead * unit * 0.37 + side * s * unit * 0.08
            pygame.draw.circle(self.canvas, mix(color, OUTLINE, 0.7), nostril, unit * 0.025)
            eye = head + ahead * unit * 0.06 + side * s * unit * 0.23
            if dead:
                d = unit * 0.08
                pygame.draw.line(self.canvas, BACKDROP, eye - (d, d), eye + (d, d), 3 * SS)
                pygame.draw.line(self.canvas, BACKDROP, eye + (-d, d), eye + (d, -d), 3 * SS)
                continue
            pygame.draw.circle(self.canvas, mix(color, OUTLINE, 0.62), eye, unit * 0.165)
            if self.clock % 3.7 > 3.57:  # blink
                pygame.draw.circle(self.canvas, color, eye, unit * 0.135)
                pygame.draw.line(self.canvas, BACKDROP, eye - side * unit * 0.1, eye + side * unit * 0.1, 3 * SS)
                continue
            pygame.draw.circle(self.canvas, (255, 255, 255), eye, unit * 0.14)
            look = apple - eye  # eyes follow the apple
            pupil = eye + (look.normalize() * unit * 0.045 if look.length() > 1 else look)
            pygame.draw.circle(self.canvas, BACKDROP, pupil, unit * 0.085)
            pygame.draw.circle(self.canvas, (255, 255, 255), pupil + (-unit * 0.03, -unit * 0.03), unit * 0.028)

    def _draw_particles(self, dt):
        for p in self.particles:
            p[0] += p[1] * dt
            p[1] *= 0.94
            p[2] -= dt
            if p[2] > 0:
                pygame.draw.circle(self.canvas, p[3], p[0], self.cell * 0.14 * min(1, p[2] / 0.4))
        self.particles = [p for p in self.particles if p[2] > 0]

    def _draw_message(self, title, subtitle):
        shade = pygame.Surface(self.board.size, pygame.SRCALPHA)
        pygame.draw.rect(shade, (8, 11, 20, 175), shade.get_rect(), border_radius=12 * SS)
        self.canvas.blit(shade, self.board)
        x, y = self.board.center
        self._text(self.big, title, TEXT, center=(x, y - 22 * SS))
        self._text(self.small, subtitle, MUTED, center=(x, y + 24 * SS))

    def _draw_panel(self, stats):
        """Training progress, to the right of the board."""
        box = self.board.inflate(0, 16 * SS)
        box.left, box.width = self.board.right + MARGIN * SS, SIDE * SS
        pygame.draw.rect(self.canvas, PANEL, box, border_radius=18 * SS)
        inner = box.inflate(-48 * SS, -44 * SS)
        x, right, y = inner.left, inner.right, inner.top

        stats = stats or {"status": "starting", "iteration": 0, "iterations": 0, "moves": 0,
                          "target": 1, "best": 0, "seconds": 0, "history": []}
        history = stats["history"]
        self._text(self.small, f"Training: {stats['status']}", MUTED, topleft=(x, y))
        self._text(self.small, "Iteration", MUTED, topleft=(x, y + 34 * SS))
        self._text(self.medium, f"{stats['iteration']} / {stats['iterations']}", TEXT, topleft=(x, y + 52 * SS))

        bar = pygame.Rect(x, y + 98 * SS, right - x, 6 * SS)
        pygame.draw.rect(self.canvas, TILE_B, bar, border_radius=3 * SS)
        bar.width = int(bar.width * min(1, stats["moves"] / stats["target"]))
        pygame.draw.rect(self.canvas, HEAD, bar, border_radius=3 * SS)

        minutes, seconds = divmod(int(stats["seconds"]), 60)
        rows = [("Moves", f"{stats['moves']:,}"), ("Time", f"{minutes}:{seconds:02d}"),
                ("Best game", f"{stats['best']} apples"),
                ("Average apples", f"{history[-1][1]:.1f}" if history else "-")]
        for i, (name, value) in enumerate(rows):
            at = y + (126 + i * 30) * SS
            self._text(self.small, name, MUTED, midleft=(x, at))
            self._text(self.small, value, TEXT, midright=(right, at))

        top = y + 262 * SS
        self._text(self.small, "Average apples per game", TEXT, topleft=(x, top))
        self._draw_chart(pygame.Rect(x + 30 * SS, top + 36 * SS, right - x - 38 * SS,
                                     inner.bottom - top - 60 * SS), history, stats["target"])

    def _draw_chart(self, plot, history, target):
        highest = max([mean for _, mean in history], default=0)
        step = next(s for s in (2, 5, 10, 20, 50) if highest * 1.1 <= s * 4)
        for k in range(5):
            y = plot.bottom - plot.height * k / 4
            pygame.draw.line(self.canvas, mix(PANEL, MUTED, 0.2), (plot.left, y), (plot.right, y), SS)
            self._text(self.small, str(k * step), MUTED, midright=(plot.left - 10 * SS, y))
        self._text(self.small, "0", MUTED, midtop=(plot.left, plot.bottom + 4 * SS))
        self._text(self.small, f"{target / 1e6:g}M moves", MUTED, topright=(plot.right, plot.bottom + 4 * SS))
        if not history:
            return
        points = [(plot.left + plot.width * min(1, moves / target),
                   plot.bottom - plot.height * mean / (step * 4)) for moves, mean in history]
        if len(points) > 1:
            pygame.draw.lines(self.canvas, HEAD, False, points, 2 * SS)
        for radius, color in ((7, PANEL), (5, HEAD)):
            pygame.draw.circle(self.canvas, color, points[-1], radius * SS)

    def draw(self, game, before, t, facing, best, speed, dt, message=None, stats=None):
        self.clock += dt
        if not game.over:
            self.wave += dt
        self.canvas.blit(self.background, (0, 0))
        self._draw_hud(game.score, best, speed)
        if game.outcome != "won":
            self._draw_apple(game.apple)
        self._draw_snake(game, before, t, facing)
        self._draw_particles(dt)
        if message:
            self._draw_message(*message)
        if self.panel:
            self._draw_panel(stats)
        pygame.transform.smoothscale(self.canvas, self.window_size, self.window)
        pygame.display.flip()
