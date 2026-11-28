"""Obserwacje „widziane” przez kierowcę - wspólne dla środowiska RL i dla gotowego modelu w grze.

Wektor (domyślnie 30 liczb, wszystkie w przybliżeniu w [-1, 1]):
  promienie do ściany (n_rays) · prędkość wzdłużna · boczna · obrót · kierownica ·
  sin/cos błędu kierunku względem toru · przesunięcie od osi toru · przyczepność pod autem ·
  przyczepność przed autem (3 odległości) · krzywizna toru z wyprzedzeniem (4 odległości) ·
  statystyki auta (6)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from .car import Car
from .track import Track


@dataclass
class SensorConfig:
    ray_angles_deg: Tuple[float, ...] = (-90, -60, -30, -12, 0, 12, 30, 60, 90)
    ray_range: float = 60.0
    ray_target: str = "wall"                       # "wall" albo "road"
    grip_lookahead: Tuple[float, ...] = (6.0, 15.0, 30.0)
    curv_lookahead: Tuple[float, ...] = (10.0, 25.0, 45.0, 70.0)
    include_stats: bool = True
    include_mass: bool = False                     # masa własnego auta (ważna przy zderzeniach)
    n_opponents: int = 0                           # ilu najbliższych przeciwników „widać” (0 = model z etapu 1)
    opp_range: float = 45.0                        # [m] dalej przeciwnicy są niewidoczni
    shortcut_sense: bool = False                   # „widzi” najbliższy wjazd w skrót (do 120 m przed sobą)
    shortcut_fields: int = 6                       # 6 = wersja podstawowa; 9 = + „jestem w skrócie”, ruch w objeździe

    OPP_FIELDS = 7                                 # obecny, wzdłuż, bok, v wzdłuż, v bok, sin(kąt), log(masa/moja)

    @property
    def size(self) -> int:
        return (len(self.ray_angles_deg) + 4 + 2 + 1 + 1 + len(self.grip_lookahead)
                + len(self.curv_lookahead) + (6 if self.include_stats else 0)
                + (1 if self.include_mass else 0) + 7 * self.n_opponents + (self.shortcut_fields if self.shortcut_sense else 0))


def observe(car: Car, track: Track, cfg: SensorConfig, others=None) -> np.ndarray:
    st = car.state
    rays = track.cast_rays(st.x, st.y, st.heading, np.deg2rad(cfg.ray_angles_deg),
                           cfg.ray_range, cfg.ray_target) / cfg.ray_range
    s, lat, _ = track.locate(st.x, st.y)
    err = st.heading - track.heading_at(s)
    grip_here = car.last_info.get("grip")
    if grip_here is None:
        grip_here = float(track.grip_at(np.array([[st.x, st.y]]))[0]) * car.stats.grip
    ahead = np.array([[st.x + math.cos(st.heading) * d, st.y + math.sin(st.heading) * d]
                      for d in cfg.grip_lookahead])
    grip_ahead = track.grip_at(ahead) * car.stats.grip
    curv = track.curvature_at(s + np.asarray(cfg.curv_lookahead)) * 60.0
    parts = [
        rays,
        [st.v_long / 60.0, st.v_lat / 20.0, st.yaw_rate / 3.0, st.steer,
         math.sin(err), math.cos(err),
         float(np.clip(lat / track.half_width, -3, 3)) / 3.0,
         grip_here],
        grip_ahead,
        np.clip(curv, -1.5, 1.5),
    ]
    if cfg.include_stats:
        parts.append(car.stats.vector())
    if cfg.include_mass:
        parts.append([car.stats.mass / 2000.0])
    if cfg.n_opponents:
        parts.append(_opponent_slots(car, others or (), cfg))
    if cfg.shortcut_sense:
        parts.append(_shortcut_slot(car, track, s, others, cfg.shortcut_fields))
    return np.concatenate([np.asarray(p, np.float32).ravel() for p in parts]).astype(np.float32)


def _opponent_slots(car: Car, others, cfg: SensorConfig) -> np.ndarray:
    """Najbliżsi przeciwnicy w układzie własnego auta: [obecny, wzdłuż/40, bok/8, v_wzdłuż/30, v_bok/15,
    sin(różnicy kursu), log(masa/moja)] - puste miejsca to zera."""
    n = cfg.n_opponents
    out = np.zeros((n, SensorConfig.OPP_FIELDS), np.float32)
    st = car.state
    c, sn = math.cos(st.heading), math.sin(st.heading)
    r2 = cfg.opp_range ** 2
    cand = []
    for o in others:
        dx, dy = o.state.x - st.x, o.state.y - st.y
        d2 = dx * dx + dy * dy
        if d2 < r2:
            cand.append((d2, dx, dy, o))
    cand.sort(key=lambda t: t[0])
    mvx, mvy = car.world_velocity()
    for k, (_, dx, dy, o) in enumerate(cand[:n]):
        ovx, ovy = o.world_velocity()
        rvx, rvy = ovx - mvx, ovy - mvy
        out[k] = (1.0,
                  (dx * c + dy * sn) / 40.0,
                  max(-2.0, min(2.0, (-dx * sn + dy * c) / 8.0)),
                  max(-2.0, min(2.0, (rvx * c + rvy * sn) / 30.0)),
                  max(-2.0, min(2.0, (-rvx * sn + rvy * c) / 15.0)),
                  math.sin(o.state.heading - st.heading),
                  math.log(o.stats.mass / car.stats.mass))
    return out.ravel()


def _shortcut_slot(car: Car, track: Track, s: float, others=None, fields: int = 6) -> np.ndarray:
    """Najbliższy wjazd w skrót z przodu (do 120 m, 10 m za nami): [jest, wzdłuż/60, bok/30, sin i cos kierunku
    korytarza względem auta, oszczędność/100 m]. Bez skrótu: zera.

    Przy ``fields`` = 9 dochodzą 3 liczby: [jestem w korytarzu, liczba aut na drodze objazdu/3, ich średnia prędkość/40]
    („korek” w objeździe zachęca do skrótu). Liczone dla skrótu przed nami albo tego, w którym jesteśmy.
    """
    out = np.zeros(fields, np.float32)
    shortcuts = getattr(track, "shortcuts", None)
    if not shortcuts:
        return out
    st = car.state
    L = track.length
    inside = fields >= 9 and track.in_shortcut(st.x, st.y)
    best = None
    for sc in shortcuts:
        d = (sc["s_a"] - s + L / 2) % L - L / 2
        if -10.0 <= d <= 120.0 and (best is None or d < best[0]):
            best = (d, sc)
    if inside:                                  # w korytarzu: skrót, który właśnie mijamy
        for sc in shortcuts:
            if (s - sc["s_a"]) % L < sc["arc"] + 5.0:
                best = (-10.0, sc)
                break
    if best is None:
        return out
    sc = best[1]
    c, sn = math.cos(st.heading), math.sin(st.heading)
    dx, dy = sc["a"][0] - st.x, sc["a"][1] - st.y
    dh = sc["heading"] - st.heading
    out[:6] = (1.0, max(-2.0, min(2.0, (dx * c + dy * sn) / 60.0)), max(-2.0, min(2.0, (-dx * sn + dy * c) / 30.0)),
               math.sin(dh), math.cos(dh), sc["saving"] / 100.0)
    if fields >= 9:
        n_t, v_t = 0, 0.0
        for o in others or ():
            so = track.locate(o.state.x, o.state.y)[0]
            if (so - sc["s_a"]) % L < sc["arc"] and not track.in_shortcut(o.state.x, o.state.y):
                n_t += 1
                v_t += o.state.v_long
        out[6] = 1.0 if inside else 0.0
        out[7] = min(n_t, 3) / 3.0
        out[8] = (v_t / n_t / 40.0) if n_t else 0.0
    return out
