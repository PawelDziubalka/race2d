"""Auto: statystyki + fizyka arcade z poślizgiem.

Model (układ współrzędnych matematyczny: x w prawo, y w górę, kąt rośnie przeciwnie
do ruchu wskazówek zegara; w osi auta: +long = przód, +lat = lewa strona):

* Prędkość trzymamy w układzie auta: ``v_long`` (wzdłuż) i ``v_lat`` (boczna).
* Skręt obraca auto z prędkością kątową ``yaw_rate``. Prędkość świata nie obraca się
  razem z autem, więc obrót generuje prędkość boczną ``v_lat`` (poślizg).
* Opony zwalniają ``v_lat`` siłą ograniczoną przez przyczepność (``mu * G_LAT``).
  Gdy limit jest przekroczony (lód, zbyt duża prędkość), auto się ślizga.
* Przyczepność ``mu`` = przyczepność nawierzchni (uśredniona po 4 kołach) * ``stats.grip``.
  Dzięki uśrednianiu po kołach auto jadące jedną stroną po lodzie/żwirze zachowuje się
  naturalnie (częściowa utrata przyczepności).
* Napęd i hamowanie też są ograniczone przez ``mu`` ("koło tarcia": mocne
  przyspieszanie/hamowanie zmniejsza przyczepność boczną).
"""
from __future__ import annotations

import math
import dataclasses
from dataclasses import dataclass, field, asdict
from typing import Dict, Optional, Tuple

import numpy as np

from . import surfaces as S


@dataclass
class CarStats:
    """Statystyki pojazdu. Wszystkie wartości w jednostkach SI."""
    name: str = "balanced"
    max_speed: float = 55.0     # m/s (~200 km/h) - prędkość maksymalna na asfalcie
    acceleration: float = 14.0  # m/s^2 - przyspieszenie startowe
    braking: float = 30.0       # m/s^2 - maksymalne hamowanie (przy pełnej przyczepności)
    handling: float = 2.2       # rad/s - zwrotność: maks. prędkość kątowa przy średnich prędkościach
    grip: float = 1.0           # mnożnik przyczepności opon (0.7..1.3)
    offroad: float = 0.0        # 0..1 - jak dobrze auto radzi sobie na złych nawierzchniach
    length: float = 4.4
    width: float = 1.9
    mass: float = 1200.0        # kg - używana tylko w zderzeniach (cięższe auto spycha lżejsze)
    color: Tuple[int, int, int] = (220, 60, 50)

    # Stałe do normalizacji statystyk w obserwacjach modelu.
    _REFS = dict(max_speed=60.0, acceleration=20.0, braking=40.0,
                 handling=3.0, grip=1.3, offroad=1.0)

    def vector(self) -> np.ndarray:
        r = self._REFS
        return np.array([self.max_speed / r["max_speed"], self.acceleration / r["acceleration"],
                         self.braking / r["braking"], self.handling / r["handling"],
                         self.grip / r["grip"], self.offroad / r["offroad"]], np.float32)

    @staticmethod
    def from_dict(d: dict) -> "CarStats":
        d = dict(d)
        if "color" in d:
            d["color"] = tuple(d["color"])
        return CarStats(**d)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["color"] = list(self.color)
        return d


@dataclass
class PhysicsConfig:
    """Stałe fizyczne symulacji (jedno miejsce do strojenia „czucia” gry)."""
    g_long: float = 32.0        # m/s^2 - limit siły wzdłużnej przy mu = 1 (hamulec/napęd; ~3.3 g)
    g_lat: float = 34.0         # m/s^2 - limit siły bocznej przy mu = 1 (~3.5 g, „arcade”)
    k_lat: float = 8.0          # 1/s - „sztywność” opon (jak szybko znika poślizg)
    slip_allow: float = 1.1     # ile razy ponad limit przyczepności można skręcać (drift)
    steer_rate: float = 9.0     # 1/s - jak szybko kierownica dochodzi do zadanej wartości
    yaw_response: float = 18.0  # 1/s - bezwładność obrotu auta (większe = żwawsze)
    v_low: float = 5.0          # m/s - poniżej tej prędkości skręt słabnie (auto stoi = nie skręca)
    v_soft: float = 80.0        # m/s - skala spadku zwrotności przy dużych prędkościach
    over_speed_decel: float = 0.3   # 1/s - hamowanie przy prędkości > limitu nawierzchni (małe = trawa zabiera prędkość powoli)
    cornering_drag: float = 0.15    # utrata prędkości od sił bocznych
    reverse_factor: float = 0.25    # maks. prędkość wsteczna jako ułamek prędkości maks.
    wall_restitution: float = 0.15
    wall_tangent_keep: float = 0.85
    offroad_relief: float = 0.5     # maks. łagodzenie złych nawierzchni przez statystykę offroad
    car_restitution: float = 0.25   # sprężystość zderzeń aut (0 = nie odbijają się, 1 = idealnie sprężyste)
    car_friction: float = 0.25      # tarcie między stykającymi się autami
    spin_damping: float = 3.0       # 1/s - jak szybko wygasa obrót wywołany uderzeniem


DEFAULT_PHYSICS = PhysicsConfig()


def physics_from_overrides(pairs, base: PhysicsConfig = DEFAULT_PHYSICS) -> PhysicsConfig:
    """Kopia ``base`` z nadpisanymi polami, np. ``["g_lat=40", "steer_rate=12"]``."""
    names = {f.name for f in dataclasses.fields(PhysicsConfig)}
    kw = {}
    for p in pairs or []:
        k, sep, v = p.partition("=")
        if not sep or k.strip() not in names:
            raise ValueError(f"niepoprawne ustawienie '{p}'. Dozwolone pola: {', '.join(sorted(names))}")
        kw[k.strip()] = float(v)
    return dataclasses.replace(base, **kw)


@dataclass
class CarState:
    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    v_long: float = 0.0
    v_lat: float = 0.0
    yaw_rate: float = 0.0
    steer: float = 0.0   # faktyczne (wygładzone) wychylenie kierownicy -1..1
    spin: float = 0.0    # dodatkowy obrót wywołany zderzeniem [rad/s] (wygasa sam)


class Car:
    def __init__(self, stats: Optional[CarStats] = None, physics: PhysicsConfig = DEFAULT_PHYSICS):
        self.stats = stats or CarStats()
        self.phys = physics
        self.state = CarState()
        self.luts = S.build_luts()
        L, W = self.stats.length, self.stats.width
        # Punkty ciała w układzie auta (wzdłuż, bok): 4 rogi (koła) + 4 środki boków.
        self._body = np.array([
            [+0.4 * L, +0.5 * W], [+0.4 * L, -0.5 * W],
            [-0.4 * L, +0.5 * W], [-0.4 * L, -0.5 * W],
            [+0.5 * L, 0.0], [-0.5 * L, 0.0], [0.0, +0.5 * W], [0.0, -0.5 * W],
            [0.0, 0.0]], np.float64)   # ostatni punkt = środek auta
        self.last_info: Dict = {}
        self.crashes = 0                         # uderzenia w ściany
        self.bumps = 0                           # zderzenia z innymi autami
        self._ids: Optional[np.ndarray] = None   # cache id nawierzchni z końca poprzedniego kroku

    # ------------------------------------------------------------------ geometria
    def reset(self, x: float, y: float, heading: float, speed: float = 0.0) -> None:
        self.state = CarState(x=x, y=y, heading=heading, v_long=speed)
        self.last_info = {}
        self.crashes = 0
        self.bumps = 0
        self._ids = None

    @property
    def speed(self) -> float:
        return math.hypot(self.state.v_long, self.state.v_lat)

    def body_points(self) -> np.ndarray:
        s = self.state
        c, sn = math.cos(s.heading), math.sin(s.heading)
        return self._body @ np.array([[c, sn], [-sn, c]]) + np.array([s.x, s.y])

    def corners(self) -> np.ndarray:
        """Cztery rogi nadwozia (do rysowania): przód-lewo, przód-prawo, tył-prawo, tył-lewo."""
        s = self.state
        L, W = self.stats.length / 2, self.stats.width / 2
        local = np.array([[L, W], [L, -W], [-L, -W], [-L, W]])
        c, sn = math.cos(s.heading), math.sin(s.heading)
        return np.stack([s.x + local[:, 0] * c - local[:, 1] * sn,
                         s.y + local[:, 0] * sn + local[:, 1] * c], axis=1)

    def world_velocity(self) -> Tuple[float, float]:
        s = self.state
        c, sn = math.cos(s.heading), math.sin(s.heading)
        return s.v_long * c - s.v_lat * sn, s.v_long * sn + s.v_lat * c

    # --------------------------------------------------------------------- fizyka
    def surface_params(self, track, pts: Optional[np.ndarray] = None) -> Tuple[float, float, float, int]:
        """Uśrednione (grip, drag, speed_factor) pod czterema kołami + id pod środkiem."""
        if self._ids is None:
            pts = self.body_points() if pts is None else pts
            self._ids = track.surface_ids(pts)
        ids = self._ids
        w = ids[:4]
        lu = self.luts
        return (float(lu.grip[w].sum()) * 0.25, float(lu.drag[w].sum()) * 0.25,
                float(lu.speed[w].sum()) * 0.25, int(ids[8]))

    def update(self, steer_cmd: float, throttle_cmd: float, track, dt: float) -> Dict:
        """Jeden krok fizyki. ``throttle_cmd`` < 0: hamulec (a przy staniu - wsteczny)."""
        st, stats, ph = self.state, self.stats, self.phys
        steer_cmd = max(-1.0, min(1.0, float(steer_cmd)))
        thr = max(-1.0, min(1.0, float(throttle_cmd)))

        # --- nawierzchnia pod kołami (z korektą statystyki offroad) -------------------------
        g_s, drag_s, spd_s, center_id = self.surface_params(track)
        k = 1.0 - ph.offroad_relief * stats.offroad
        grip_eff = 1.0 - (1.0 - g_s) * k
        speed_eff = 1.0 - (1.0 - spd_s) * k
        drag_eff = drag_s * k
        mu = max(0.02, grip_eff * stats.grip)
        vmax = stats.max_speed * speed_eff

        # --- kierownica ---------------------------------------------------------------------
        max_d = ph.steer_rate * dt
        st.steer += max(-max_d, min(max_d, steer_cmd - st.steer))

        # --- napęd / hamowanie --------------------------------------------------------------
        v = st.v_long
        if thr > 0:
            if v >= -0.3:
                a_cmd = stats.acceleration * thr * max(0.0, 1.0 - (v / vmax) ** 2)
            else:
                a_cmd = stats.braking * thr            # toczy się do tyłu - hamuje
        elif thr < 0:
            if v > 0.3:
                a_cmd = -stats.braking * (-thr)         # hamulec
            else:
                rev_max = ph.reverse_factor * vmax
                a_cmd = -0.5 * stats.acceleration * (-thr) * max(0.0, 1.0 - (-v / rev_max) ** 2)
        else:
            a_cmd = 0.0
        a_cap = mu * ph.g_long
        a_cmd = max(-a_cap, min(a_cap, a_cmd))
        used = min(1.0, abs(a_cmd) / a_cap)

        a_long = a_cmd
        if abs(v) > 1e-6:                               # opór toczenia (nie przekracza zera)
            a_long -= math.copysign(min(drag_eff, abs(v) / dt), v)
        if abs(v) > vmax:                               # za szybko jak na tę nawierzchnię
            a_long -= math.copysign(ph.over_speed_decel * (abs(v) - vmax), v)

        # --- skręt --------------------------------------------------------------------------
        sp = math.hypot(st.v_long, st.v_lat)
        w_cap = stats.handling * min(abs(st.v_long) / ph.v_low, 1.0) / (1.0 + (abs(st.v_long) / ph.v_soft) ** 2)
        w_grip = ph.slip_allow * mu * ph.g_lat / max(sp, 1.0)
        direction = 1.0 if st.v_long >= 0 else -1.0
        yaw_target = st.steer * min(w_cap, w_grip) * direction
        st.yaw_rate += (yaw_target - st.yaw_rate) * (1.0 - math.exp(-ph.yaw_response * dt))

        # --- siła boczna opon (z kołem tarcia) ---------------------------------------------
        f_max = mu * ph.g_lat * math.sqrt(max(0.0, 1.0 - 0.5 * used * used))
        a_tire = -max(-f_max, min(f_max, ph.k_lat * st.v_lat))
        if abs(a_tire * dt) > abs(st.v_lat):            # nie przeskakuj przez zero
            a_tire = -st.v_lat / dt
        a_long -= math.copysign(ph.cornering_drag * abs(a_tire), v) if abs(v) > 1e-6 else 0.0

        # --- całkowanie (rama obracająca się) ----------------------------------------------
        w = st.yaw_rate + st.spin
        dv_long = (a_long + w * st.v_lat) * dt
        dv_lat = (a_tire - w * st.v_long) * dt
        st.v_long += dv_long
        st.v_lat += dv_lat
        st.heading += w * dt
        st.spin *= math.exp(-ph.spin_damping * dt)
        st.heading = (st.heading + math.pi) % (2 * math.pi) - math.pi
        c, sn = math.cos(st.heading), math.sin(st.heading)
        st.x += (st.v_long * c - st.v_lat * sn) * dt
        st.y += (st.v_long * sn + st.v_lat * c) * dt

        info = {"grip": mu, "surface_id": center_id, "crashed": False, "impact": 0.0,
                "slip": abs(st.v_lat)}
        self._resolve_walls(track, info)
        self.last_info = info
        return info

    # -------------------------------------------------------------------- kolizje
    def push_out_of_walls(self, track) -> Dict:
        """Wypycha auto ze ściany (np. po zepchnięciu przez inne auto), nie licząc tego jako uderzenia."""
        info = {"crashed": False, "impact": 0.0}
        self._resolve_walls(track, info, count=False)
        return info

    def _resolve_walls(self, track, info: Dict, count: bool = True) -> None:
        st, ph = self.state, self.phys
        pts = self.body_points()
        ids = track.surface_ids(pts)
        self._ids = ids
        if not (ids[:8] == S.WALL_ID).any():
            return
        info["crashed"] = True
        nx = ny = 0.0
        for _ in range(16):                              # wypychanie z ściany
            hit = pts[:8][ids[:8] == S.WALL_ID]
            if len(hit) == 0:
                break
            ns = np.array([track.inward_normal(p[0], p[1]) for p in hit])
            n = ns.mean(axis=0)
            nrm = float(np.hypot(*n)) or 1.0
            n = n / nrm
            nx, ny = float(n[0]), float(n[1])
            st.x += nx * 0.25
            st.y += ny * 0.25
            pts = self.body_points()
            ids = track.surface_ids(pts)
            self._ids = ids
        vx, vy = self.world_velocity()
        vn = vx * nx + vy * ny
        impact = 0.0
        if vn < 0:
            impact = -vn
            vx -= (1.0 + ph.wall_restitution) * vn * nx
            vy -= (1.0 + ph.wall_restitution) * vn * ny
            # tarcie o ścianę: tłumi składową styczną
            vn2 = vx * nx + vy * ny
            tx, ty = vx - vn2 * nx, vy - vn2 * ny
            vx = vn2 * nx + ph.wall_tangent_keep * tx
            vy = vn2 * ny + ph.wall_tangent_keep * ty
            st.yaw_rate *= 0.5
        c, sn = math.cos(st.heading), math.sin(st.heading)
        st.v_long = vx * c + vy * sn
        st.v_lat = -vx * sn + vy * c
        info["impact"] = impact
        if count:
            self.crashes += 1


def sample_stats(rng: np.random.Generator, presets: Optional[Dict[str, CarStats]] = None,
                 jitter: float = 0.15, mass_jitter: float = 0.1) -> CarStats:
    """Losowe auto: wybrany preset (albo domyślne) z szumem +-jitter na każdej statystyce.

    Używane do trenowania jednego modelu, który radzi sobie z różnymi autami.
    """
    base = rng.choice(list(presets.values())) if presets else CarStats()
    j = lambda: float(rng.uniform(1.0 - jitter, 1.0 + jitter))
    return CarStats(name=base.name, max_speed=base.max_speed * j(), acceleration=base.acceleration * j(),
                    braking=base.braking * j(), handling=base.handling * j(),
                    grip=float(np.clip(base.grip * j(), 0.65, 1.35)),
                    offroad=float(np.clip(base.offroad + rng.uniform(-0.1, 0.1), 0.0, 1.0)),
                    length=base.length, width=base.width, mass=base.mass * float(rng.uniform(1 - mass_jitter, 1 + mass_jitter)), color=base.color)
