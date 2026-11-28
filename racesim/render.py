"""Wizualizacja w pygame: tor z siatki nawierzchni, auta, HUD, minimapa, ślady poślizgu."""
from __future__ import annotations

import math
import random
from typing import Optional, Sequence, Tuple

import numpy as np
import pygame

from . import surfaces as S
from .race import Entry, Race
from .track import Track


def _fmt_time(t: Optional[float]) -> str:
    if t is None:
        return "--:--.--"
    m, s = divmod(max(t, 0.0), 60.0)
    return f"{int(m):d}:{s:05.2f}"


class Renderer:
    def __init__(self, track: Track, size: Tuple[int, int] = (1280, 720), title: str = "race2d"):
        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        self.track = track
        self.base = self._make_base_image()
        self.mini = self._make_minimap(190)
        names = "consolas,dejavusansmono,menlo,couriernew,monospace"
        self.f_small = pygame.font.SysFont(names, 15)
        self.f_med = pygame.font.SysFont(names, 20, bold=True)
        self.f_big = pygame.font.SysFont(names, 44, bold=True)
        self.f_huge = pygame.font.SysFont(names, 120, bold=True)
        self.zoom = 7.0
        self.mode = "follow"       # "follow" | "overview"
        self.show_hud = True
        self.show_help = True
        self.sparks: list = []     # [x, y, vx, vy, życie] - iskry po zderzeniach
        self._rng = random.Random(1)

    # ------------------------------------------------------------------ obraz toru
    def _make_base_image(self) -> pygame.Surface:
        t = self.track
        rgb = t.luts.color[t.surf].astype(np.float32)
        rng = np.random.default_rng(1)
        rgb *= (1.0 + 0.035 * rng.standard_normal(t.surf.shape))[..., None]
        prog = t.nidx * t.ds
        lat = t.lat
        road = t.zone == S.ROAD_ZONE
        asphalt_like = road & np.isin(t.surf, [S.get("asphalt").id])
        edge = road & (np.abs(np.abs(lat) - t.half_width) < 0.30)
        rgb[edge] = (230, 230, 235)
        dash = asphalt_like & (np.abs(lat) < 0.30) & (np.floor(prog / 5.0) % 2 == 0)
        rgb[dash] = (200, 200, 120)
        line = road & (t.nidx < int(2.5 / t.ds))
        checker = (np.floor(lat / 1.0) + np.floor(prog / 1.25)) % 2 == 0
        rgb[line & checker] = (245, 245, 245)
        rgb[line & ~checker] = (25, 25, 25)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(rgb[:, ::-1, :])        # y w górę -> y w dół na ekranie
        return pygame.surfarray.make_surface(arr)

    def _make_minimap(self, width: int) -> pygame.Surface:
        w = width
        h = int(width * self.track.H / self.track.W)
        return pygame.transform.smoothscale(self.base, (w, h))

    # ------------------------------------------------------------------ transformacje
    def _camera(self, focus_xy: Tuple[float, float], size) -> Tuple[float, float, float]:
        if self.mode == "overview":
            t = self.track
            wx, wy = t.W * t.res, t.H * t.res
            z = min(size[0] / wx, size[1] / wy) * 0.98
            return t.x0 + wx / 2, t.y0 + wy / 2, z
        return focus_xy[0], focus_xy[1], self.zoom

    def _blit_world(self, cx: float, cy: float, z: float, size) -> None:
        t = self.track
        sw, sh = size
        x_min, x_max = cx - sw / (2 * z), cx + sw / (2 * z)
        y_min, y_max = cy - sh / (2 * z), cy + sh / (2 * z)
        i0 = max(0, int(math.floor((x_min - t.x0) / t.res)))
        i1 = min(t.W, int(math.ceil((x_max - t.x0) / t.res)))
        j0 = max(0, int(math.floor(t.H - (y_max - t.y0) / t.res)))
        j1 = min(t.H, int(math.ceil(t.H - (y_min - t.y0) / t.res)))
        if i1 <= i0 or j1 <= j0:
            return
        sub = self.base.subsurface(pygame.Rect(i0, j0, i1 - i0, j1 - j0))
        dx = (t.x0 + i0 * t.res - cx) * z + sw / 2
        dy = sh / 2 - ((t.y0 + (t.H - j0) * t.res) - cy) * z
        dw = max(1, int(math.ceil((i1 - i0) * t.res * z)))
        dh = max(1, int(math.ceil((j1 - j0) * t.res * z)))
        scaled = pygame.transform.smoothscale(sub, (dw, dh)) if z < 4 else pygame.transform.scale(sub, (dw, dh))
        self.screen.blit(scaled, (int(round(dx)), int(round(dy))))

    # --------------------------------------------------------------------- ślady
    def _skids(self, entries: Sequence[Entry]) -> None:
        t = self.track
        for e in entries:
            c = e.car
            if c.speed < 3.0 or abs(c.state.v_lat) < 2.2:
                continue
            pts = c.body_points()[2:4]                     # tylne koła
            for x, y in pts:
                i = int((x - t.x0) / t.res)
                j = int(t.H - (y - t.y0) / t.res)
                if 0 <= i < t.W and 0 <= j < t.H:
                    r, g, b, _ = self.base.get_at((i, j))
                    self.base.set_at((i, j), (int(r * 0.78), int(g * 0.78), int(b * 0.78)))

    # --------------------------------------------------------------------- iskry
    def _update_sparks(self, race: Race) -> None:
        for x, y, force in race.pop_contacts():
            n = int(min(14, 3 + force * 0.8))
            for _ in range(n):
                a = self._rng.uniform(0, 2 * math.pi)
                v = self._rng.uniform(2.0, 4.0 + force * 0.4)
                self.sparks.append([x, y, math.cos(a) * v, math.sin(a) * v, self._rng.uniform(0.2, 0.5)])
        alive = []
        for p in self.sparks:
            p[0] += p[2] / 60
            p[1] += p[3] / 60
            p[4] -= 1 / 60
            if p[4] > 0:
                alive.append(p)
        self.sparks = alive[-400:]

    def _draw_sparks(self, cx, cy, z, size) -> None:
        sw, sh = size
        for x, y, _, _, life in self.sparks:
            px, py = (x - cx) * z + sw / 2, sh / 2 - (y - cy) * z
            col = (255, 230, 120) if life > 0.25 else (255, 150, 40)
            pygame.draw.circle(self.screen, col, (int(px), int(py)), 2)

    # ----------------------------------------------------------------------- auta
    def _draw_car(self, e: Entry, cx, cy, z, size, focus: bool) -> None:
        st = e.car.state
        sw, sh = size

        def tr(p):
            return ((p[0] - cx) * z + sw / 2, sh / 2 - (p[1] - cy) * z)

        poly = [tr(p) for p in e.car.corners()]
        col = e.stats.color
        pygame.draw.polygon(self.screen, col, poly)
        pygame.draw.polygon(self.screen, (15, 15, 15), poly, 2 if z > 3 else 1)
        L, W = e.stats.length / 2, e.stats.width / 2
        c, s = math.cos(st.heading), math.sin(st.heading)
        glass = [(0.15 * L, W * 0.78), (0.15 * L, -W * 0.78), (0.6 * L, -W * 0.6), (0.6 * L, W * 0.6)]
        pygame.draw.polygon(self.screen, (30, 40, 55),
                            [tr((st.x + a * c - b * s, st.y + a * s + b * c)) for a, b in glass])
        if focus and self.mode == "follow":
            pygame.draw.circle(self.screen, (255, 255, 255), tr((st.x, st.y)), int(L * z * 1.25), 1)
        if e.label and (z > 3 or focus):
            img = self.f_small.render(e.label, True, (255, 255, 255))
            p = tr((st.x, st.y))
            self.screen.blit(img, (p[0] - img.get_width() / 2, p[1] - L * z - 18))

    # ------------------------------------------------------------------------ HUD
    def _text(self, txt, font, pos, color=(240, 240, 240), shadow=True):
        if shadow:
            self.screen.blit(font.render(txt, True, (0, 0, 0)), (pos[0] + 1, pos[1] + 1))
        self.screen.blit(font.render(txt, True, color), pos)

    def _hud(self, race: Race, focus: Entry, size) -> None:
        sw, sh = size
        car = focus.car
        surf_id = car.last_info.get("surface_id", 1)
        surf = S.by_id(surf_id)
        panel = pygame.Surface((300, 150), pygame.SRCALPHA)
        panel.fill((10, 10, 14, 170))
        self.screen.blit(panel, (12, 12))
        self._text(f"{car.speed * 3.6:5.0f} km/h", self.f_big, (24, 18))
        self._text(f"{focus.label or focus.stats.name}  lap {min(focus.laps + 1, race.laps)}/{race.laps}",
                   self.f_med, (24, 70))
        self._text(f"time {_fmt_time(max(race.time, 0.0) - focus.lap_start if focus.finish_time is None else focus.finish_time)}"
                   f"  best {_fmt_time(focus.best_lap)}", self.f_small, (24, 98))
        mu = car.last_info.get("grip", 1.0)
        self._text(f"surface: {surf.name}", self.f_small, (24, 120))
        bar = pygame.Rect(205, 124, 85, 10)
        pygame.draw.rect(self.screen, (50, 50, 60), bar)
        pygame.draw.rect(self.screen, (120, 220, 120) if mu > 0.7 else (230, 190, 70) if mu > 0.35 else (230, 90, 80),
                         (bar.x, bar.y, int(bar.w * min(mu / 1.3, 1.0)), bar.h))
        # ranking
        x0 = sw - 250
        n = len(race.entries)
        panel = pygame.Surface((238, 26 + 22 * n), pygame.SRCALPHA)
        panel.fill((10, 10, 14, 170))
        self.screen.blit(panel, (x0 - 6, 12))
        self._text("RANKING", self.f_small, (x0, 18), (180, 180, 190))
        leader = race.standings()[0]
        for k, e in enumerate(race.standings()):
            y = 40 + 22 * k
            pygame.draw.rect(self.screen, e.stats.color, (x0, y + 3, 10, 12))
            gap = ""
            if e is not leader:
                gap = f"+{(leader.s_total - e.s_total) / max(e.car.speed, 8.0):.1f}s" if e.finish_time is None else ""
            tag = ">" if e is focus else " "
            self._text(f"{tag}{k + 1}. {(e.label or e.stats.name)[:9]:<9} {e.laps}/{race.laps} {gap}",
                       self.f_small, (x0 + 16, y))
        # minimapa
        mm = self.mini
        mx, my = 12, sh - mm.get_height() - 12
        self.screen.blit(mm, (mx, my))
        pygame.draw.rect(self.screen, (255, 255, 255), (mx, my, mm.get_width(), mm.get_height()), 1)
        t = self.track
        for e in race.entries:
            px = mx + (e.car.state.x - t.x0) / (t.W * t.res) * mm.get_width()
            py = my + (1 - (e.car.state.y - t.y0) / (t.H * t.res)) * mm.get_height()
            pygame.draw.circle(self.screen, e.stats.color, (int(px), int(py)), 5 if e is focus else 3)
            pygame.draw.circle(self.screen, (0, 0, 0), (int(px), int(py)), 5 if e is focus else 3, 1)
        if self.show_help:
            lines = ["arrows/WASD: drive   TAB: next car   C: camera   +/-: zoom",
                     "R: restart   P: pause   H: hide HUD   F1: help   ESC: quit"]
            for i, l in enumerate(lines):
                self._text(l, self.f_small, (sw // 2 - 280, sh - 44 + i * 18), (200, 200, 210))
        if race.time < 0:
            txt = str(int(math.ceil(-race.time)))
            img = self.f_huge.render(txt, True, (255, 230, 90))
            self.screen.blit(img, (sw / 2 - img.get_width() / 2, sh / 2 - img.get_height() / 2 - 80))
        elif race.finished or focus.finish_time is not None:
            img = self.f_big.render("FINISH!  " + _fmt_time(focus.finish_time), True, (255, 230, 90))
            self.screen.blit(img, (sw / 2 - img.get_width() / 2, 100))

    # ------------------------------------------------------------------- klatka
    def draw(self, race: Race, focus_idx: int = 0) -> None:
        size = self.screen.get_size()
        focus = race.entries[focus_idx]
        self._skids(race.entries)
        self.screen.fill((14, 14, 18))
        cx, cy, z = self._camera((focus.car.state.x, focus.car.state.y), size)
        self._blit_world(cx, cy, z, size)
        for k, e in enumerate(race.entries):
            if k != focus_idx:
                self._draw_car(e, cx, cy, z, size, False)
        self._draw_car(focus, cx, cy, z, size, True)
        self._update_sparks(race)
        self._draw_sparks(cx, cy, z, size)
        if self.show_hud:
            self._hud(race, focus, size)
        pygame.display.flip()
