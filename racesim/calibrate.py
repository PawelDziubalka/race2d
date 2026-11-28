"""Kalibracja skrótów: mierzy, ile czasu skrót daje względem jazdy drogą (dla kierowcy-nauczyciela).

Zysk = czas przejazdu odcinka drogą - czas skrótem, mierzony na pustym torze, od 120 m przed wjazdem do 5 m po
wyjeździe. Skrót ma się opłacać (zysk > 0), ale nie za bardzo - żeby decyzja zależała od sytuacji (ruch, prędkość).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .car import Car, CarStats, DEFAULT_PHYSICS
from .drivers import HeuristicDriver, ShortcutDriver

CACHE_VERSION = "v8"
GAIN_RANGE = (0.7, 1.7)        # [s] dopuszczalny zysk skrótu dla auta standardowego
_CARS = Path(__file__).resolve().parent.parent / "cars" / "cars.json"


def standard_stats() -> CarStats:
    with open(_CARS, "r", encoding="utf-8") as f:
        return CarStats.from_dict(json.load(f)["standard"])


def run_segment(track, sc: dict, stats: CarStats, drv, v0: float = 35.0, back: float = 120.0,
                dt: float = 1 / 60, tmax: float = 60.0, traffic=(), tail: float = 40.0) -> Tuple[float, int]:
    """Czas (s) i liczba uderzeń przy przejechaniu odcinka od ``back`` m przed wjazdem do 40 m za wyjazdem (liczy się też włączenie się z powrotem do ruchu).

    ``traffic``: lista (metry przed autem na starcie, odległość boczna [m], skill) - wolniejsze auta na drodze.
    """
    from . import collision
    L = track.length
    s0 = (sc["s_a"] - back) % L
    x, y, h = track.point_at(s0)
    car = Car(stats, DEFAULT_PHYSICS)
    car.reset(x, y, h)
    car.state.v_long = v0
    drv.reset()
    others = []                                       # (auto, kierowca)
    for ahead, lat, skill in traffic:
        ox, oy, oh = track.point_at((s0 + ahead) % L, lat)
        oc = Car(stats, DEFAULT_PHYSICS)
        oc.reset(ox, oy, oh)
        oc.state.v_long = min(v0 * 0.8, 14.0)
        od = HeuristicDriver(skill)
        od.reset()
        others.append((oc, od))
    s_prev = track.locate(x, y)[0]
    tot, t = 0.0, 0.0
    goal = back + ((sc["s_b"] - sc["s_a"]) % L) + tail
    while tot < goal and t < tmax:
        all_cars = [car] + [c for c, _ in others]
        st, th = drv.act(car, track, dt, all_cars[1:])
        car.update(st, th, track, dt)
        for k, (oc, od) in enumerate(others):
            ost, oth = od.act(oc, track, dt, [c for c in all_cars if c is not oc])
            oc.update(ost, oth, track, dt)
        for i in range(len(all_cars)):
            for j in range(i + 1, len(all_cars)):
                collision.resolve_pair(all_cars[i], all_cars[j], track)
        t += dt
        s = track.locate(car.state.x, car.state.y)[0]
        tot += (s - s_prev + L / 2) % L - L / 2
        s_prev = s
    return (t if tot >= goal else float("nan")), car.crashes


def shortcut_gain(track, sc: dict, stats: Optional[CarStats] = None, v0: float = 35.0,
                  traffic=()) -> Tuple[float, int]:
    """(zysk [s], uderzenia nauczyciela w skrócie). Zysk NaN, gdy któryś przejazd się nie udał."""
    stats = stats or standard_stats()
    road, _ = run_segment(track, sc, stats, HeuristicDriver(0.9), v0, traffic=traffic)
    cut, crashes = run_segment(track, sc, stats, ShortcutDriver(True, skill=0.9), v0, traffic=traffic)
    return road - cut, crashes


def cache_path(seed: int, tag: str) -> Path:
    d = Path(os.environ.get("RACE2D_SC_CACHE", Path(__file__).resolve().parent.parent / "tracks" / ".sc_cache"))
    return d / f"{CACHE_VERSION}_{seed}_{tag}.json"
