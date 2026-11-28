"""Kierowcy: interfejs ``act(car, race) -> (skręt, gaz)``.

``HeuristicDriver`` to klasyczny „pure pursuit” + planowanie prędkości z krzywizny toru i
przyczepności przed autem. Służy jako punkt odniesienia dla modeli uczonych, jako
przeciwnik w grze i jako źródło danych do uczenia przez imitację.
"""
from __future__ import annotations

import math
from typing import Optional, Protocol, Tuple

import numpy as np

from .car import Car, DEFAULT_PHYSICS


class Driver(Protocol):
    def act(self, car: Car, track, dt: float, others=None) -> Tuple[float, float]: ...
    def reset(self) -> None: ...


class HeuristicDriver:
    def __init__(self, skill: float = 0.85, line_offset: float = 0.0, noise: float = 0.0,
                 seed: Optional[int] = None):
        """skill: 0.5 (ostrożny) .. 1.0 (na granicy przyczepności); line_offset: -1..1 (ułamek pół-szerokości)."""
        self.skill, self.line_offset, self.noise = skill, line_offset, noise
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self._stuck_t = 0.0
        self._reverse_t = 0.0
        self._tick = 0
        self._v_target = 0.0
        self._avoid = 0.0          # chwilowe przesunięcie toru jazdy w bok [m] (omijanie)
        self._avoid_side = 0.0     # +1/-1: strona, na którą omijamy (trzymana, żeby nie „drgać”)

    def act(self, car: Car, track, dt: float, others=None) -> Tuple[float, float]:
        st, stats, ph = car.state, car.stats, car.phys
        s, lat, _ = track.locate(st.x, st.y)
        v = st.v_long

        # --- wyjeżdżanie ze ściany ------------------------------------------------------
        if self._reverse_t > 0:
            self._reverse_t -= dt
            return float(-np.sign(self._steer_to(car, track, s, 12.0))), -1.0
        if abs(v) < 1.0:
            self._stuck_t += dt
            if self._stuck_t > 1.5 and car.crashes > 0 and track.zone_at(st.x, st.y) != 1 or self._stuck_t > 3.0:
                self._stuck_t, self._reverse_t = 0.0, 1.2
        else:
            self._stuck_t = 0.0

        # --- ruch uliczny: omijanie aut przed nami ------------------------------------------
        v_cap = self._traffic(car, track, others, dt, lat)

        # --- kierowanie: pure pursuit ---------------------------------------------------
        look = 7.0 + 0.45 * max(v, 0.0)
        steer = self._steer_to(car, track, s, look)

        # --- prędkość docelowa z krzywizny i przyczepności (planowanie co 3 kroki) ------------
        if self._tick % 3 == 0:
            self._v_target = self._plan_speed(car, track, s)
        self._tick += 1
        v_target = min(self._v_target, v_cap)
        if self.noise:
            v_target *= 1.0 + self.rng.normal(0, self.noise)
            steer += self.rng.normal(0, self.noise)
        thr = max(-1.0, min(1.0, (v_target - v) * 0.6))
        return max(-1.0, min(1.0, steer)), thr

    def _offset_m(self, track) -> float:
        return self.line_offset * track.half_width + self._avoid

    def _traffic(self, car: Car, track, others, dt: float, my_lat: float) -> float:
        """Szuka wolniejszego auta przed nami; przesuwa tor jazdy w bok i ewentualnie ogranicza prędkość.

        Zwraca limit prędkości (m/s). Model uczony tego nie robi - to tylko heurystyka.
        """
        st = car.state
        target, v_cap = 0.0, float("inf")
        if others:
            c, sn = math.cos(st.heading), math.sin(st.heading)
            best = None
            for o in others:
                dx, dy = o.state.x - st.x, o.state.y - st.y
                fwd = dx * c + dy * sn
                side = -dx * sn + dy * c
                if 0.0 < fwd < 38.0 and abs(side) < 3.4 and (best is None or fwd < best[0]):
                    best = (fwd, side, o)
            if best is not None:
                fwd, side, o = best
                gap = fwd - 0.5 * (car.stats.length + o.stats.length)
                dv = st.v_long - o.state.v_long
                if dv > -2.0 and fwd < 30.0:                      # zbliżamy się albo jedziemy równo
                    if self._avoid_side == 0.0:
                        # w którą stronę jest więcej miejsca
                        o_lat = track.locate(o.state.x, o.state.y)[1]
                        room_l = track.half_width - 1.3 - o_lat
                        room_r = track.half_width - 1.3 + o_lat
                        self._avoid_side = 1.0 if (room_l > room_r) else -1.0
                    o_lat = track.locate(o.state.x, o.state.y)[1]
                    want = o_lat + self._avoid_side * (0.5 * (car.stats.width + o.stats.width) + 1.1)
                    lim = track.half_width - 1.3
                    target = max(-lim, min(lim, want)) - self.line_offset * track.half_width
                    if abs(side) < 2.2 and gap < 14.0:            # jeszcze za nami w tym samym pasie: zwolnij
                        v_cap = max(0.0, o.state.v_long + max(0.0, gap - 4.0) * 0.8)
            else:
                self._avoid_side = 0.0
        else:
            self._avoid_side = 0.0
        # wygładzenie (ok. 1.2 s), żeby nie szarpać kierownicą
        k = min(1.0, dt / 0.6)
        self._avoid += (target - self._avoid) * k
        return v_cap

    def _plan_speed(self, car: Car, track, s: float) -> float:
        stats, ph = car.stats, car.phys
        mu_here = max(0.05, car.last_info.get("grip", 1.0))
        probe = np.arange(0.0, 110.0, 5.0)
        pts = track.points_at(s + probe, self._offset_m(track))
        mu_path = np.maximum(np.minimum(mu_here, track.grip_at(pts) * stats.grip), 0.05)
        curv = np.abs(track.curvature_at(s + probe)) + 1e-4
        a_lat = self.skill * 0.8 * mu_path * ph.g_lat
        v_corner = np.sqrt(a_lat / curv)
        a_brake = self.skill * 0.7 * np.minimum(stats.braking, mu_path * ph.g_long)
        v_allow = np.sqrt(v_corner ** 2 + 2 * a_brake * probe)
        return min(stats.max_speed * 0.98, float(v_allow.min()))

    def _steer_to(self, car: Car, track, s: float, look: float) -> float:
        st = car.state
        tx, ty, _ = track.point_at(s + look, self._offset_m(track))
        ang = math.atan2(ty - st.y, tx - st.x)
        err = (ang - st.heading + math.pi) % (2 * math.pi) - math.pi
        # P + D (po obrocie) - tłumi kołysanie
        w_cap = max(0.3, car.stats.handling)
        return 2.0 * err - 0.35 * st.yaw_rate / w_cap


class ShortcutDriver(HeuristicDriver):
    """Nauczyciel: jedzie jak ``HeuristicDriver``, a skrót (jeśli ``take``) pokonuje cięciwą.

    Służy do kalibracji skrótów i jako źródło demonstracji (jak *przejechać* skrótem). Nie decyduje, *czy* warto -
    to ma robić sieć. ``take`` może być wartością True/False albo funkcją ``f(car, track, others, sc) -> bool``.
    """

    def __init__(self, take=True, approach: float = 90.0, entry_dist: float = 35.0, entry_speed: float = 28.0,
                 carrot_back: float = 8.0, carrot_look: float = 0.0, exit_speed_min: float = 14.0,
                 exit_brake: float = 14.0, **kw):
        super().__init__(**kw)
        self.take, self.approach = take, approach
        self.entry_dist, self.entry_speed, self.carrot_back = entry_dist, entry_speed, carrot_back
        self.carrot_look, self.exit_speed_min, self.exit_brake = carrot_look, exit_speed_min, exit_brake
        self._mode = "road"
        self._decided = {}

    def reset(self) -> None:
        super().reset()
        self._decided = {}

    def _geom(self, car, track, sc):
        st = car.state
        a, b = sc["a"], sc["b"]
        ab = b - a
        L = float(np.hypot(*ab))
        d = ab / L
        px, py = st.x - a[0], st.y - a[1]
        u = (px * d[0] + py * d[1]) / L
        side = d[0] * py - d[1] * px
        return a, b, d, L, u, side

    def act(self, car: Car, track, dt: float, others=None) -> Tuple[float, float]:
        st = car.state
        s = track.locate(st.x, st.y)[0]
        Ltr = track.length
        chosen = None
        for k, sc in enumerate(getattr(track, "shortcuts", [])):
            a, b, d, L, u, side = self._geom(car, track, sc)
            ds_a = (sc["s_a"] - s) % Ltr
            inside = 0.0 <= u <= 0.97 and abs(side) < 5.5 and ds_a > 0.5 * Ltr   # za wjazdem (s już za s_a)
            if inside or (ds_a < self.approach):
                if k not in self._decided:
                    t = self.take
                    self._decided[k] = bool(t(car, track, others, sc)) if callable(t) else bool(t)
                if self._decided[k]:
                    chosen = (k, sc, inside, ds_a)
                    break
            elif ds_a > 0.5 * Ltr and k in self._decided and u > 0.97:
                self._decided.pop(k, None)           # po przejechaniu: gotowy na kolejne okrążenie
        if chosen is None:
            self.line_offset *= 0.0
            return super().act(car, track, dt, others)
        k, sc, inside, ds_a = chosen
        a, b, d, L, u, side = self._geom(car, track, sc)
        v = st.v_long
        look = 7.0 + 0.45 * max(v, 0.0)
        if inside:
            # w korytarzu: celuj w punkt dalej na cięciwie, pełny gaz
            t_u = min(u + look / L, 1.0 + 12.0 / L)
            tx, ty = a[0] + d[0] * L * t_u, a[1] + d[1] * L * t_u
            ang = math.atan2(ty - st.y, tx - st.x)
            err = (ang - st.heading + math.pi) % (2 * math.pi) - math.pi
            steer = 2.0 * err - 0.35 * st.yaw_rate / max(0.3, car.stats.handling)
            # tempo: przed wyjazdem trzeba zwolnić tak, żeby zdążyć skręcić na jezdnię (kąt wyjazdu bywa duży)
            ib = int(round(sc["s_b"] / track.ds)) % track.n_cl
            ex_ang = abs((sc["heading"] - float(track.cl_heading[ib]) + math.pi) % (2 * math.pi) - math.pi)
            v_exit = 30.0 if ex_ang < math.radians(20) else max(self.exit_speed_min, 30.0 - math.degrees(ex_ang - math.radians(20)) * 0.45)
            dist_end = max((1.0 - u) * L - 4.0, 0.0)
            cap = math.sqrt(v_exit ** 2 + 2.0 * self.exit_brake * dist_end)
            return max(-1.0, min(1.0, steer)), max(-1.0, min(1.0, (cap - v) * 0.6))
        # dojazd: ustaw się z zewnątrz zakrętu (przeciwna strona niż cięciwa), potem „carrot” na cięciwie
        t = track.cl_tangent[int(round(sc["s_a"] / track.ds)) % track.n_cl]
        cross = t[0] * d[1] - t[1] * d[0]                     # >0: cięciwa skręca w lewo względem toru
        ramp = min(1.0, max(0.0, (self.approach - ds_a) / (self.approach * 0.5)))
        want = (-0.7 if cross > 0 else 0.7) * ramp
        self.line_offset += (want - self.line_offset) * min(1.0, dt / 0.5)
        steer, thr = super().act(car, track, dt, others)
        if ds_a < self.entry_dist:
            # carrot: punkt na prostej cięciwy, trochę przed wjazdem, żeby zbiegać do jej osi
            t_u = max(u, -self.carrot_back / L) + max(look, self.carrot_look) / L
            tx, ty = a[0] + d[0] * L * t_u, a[1] + d[1] * L * t_u
            ang = math.atan2(ty - st.y, tx - st.x)
            err = (ang - st.heading + math.pi) % (2 * math.pi) - math.pi
            steer = max(-1.0, min(1.0, 2.0 * err - 0.35 * st.yaw_rate / max(0.3, car.stats.handling)))
            thr = min(thr, max(-1.0, min(1.0, (self.entry_speed - v) * 0.6)))
        return steer, thr
