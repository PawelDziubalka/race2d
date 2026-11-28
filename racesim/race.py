"""Wyścig wielu aut (człowiek + AI) na jednym torze: start, okrążenia, ranking."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .car import Car, CarStats, PhysicsConfig, DEFAULT_PHYSICS
from . import collision
from .drivers import Driver
from .track import Track


@dataclass
class Entry:
    stats: CarStats
    driver: Optional[Driver] = None        # None = sterowanie z zewnątrz (człowiek)
    label: str = ""
    car: Car = field(default=None, repr=False)
    # stan wyścigu
    s_prev: float = 0.0
    s_total: float = 0.0
    laps: int = 0
    lap_start: float = 0.0
    last_lap: Optional[float] = None
    best_lap: Optional[float] = None
    finish_time: Optional[float] = None
    controls: Tuple[float, float] = (0.0, 0.0)


class Race:
    def __init__(self, track: Track, entries: Sequence[Entry], laps: int = 3, countdown: float = 3.0,
                 physics: PhysicsConfig = DEFAULT_PHYSICS, dt: float = 1 / 60,
                 collisions: bool = True):
        self.track, self.laps, self.dt = track, laps, dt
        self.collisions = collisions
        self.contacts: List[Tuple[float, float, float]] = []   # (x, y, siła) od ostatniego pop_contacts()
        self.countdown0 = countdown
        self.entries: List[Entry] = list(entries)
        self.physics = physics
        self.reset()

    def reset(self) -> None:
        self.time = -self.countdown0
        self.contacts = []
        for k, e in enumerate(self.entries):
            e.car = Car(e.stats, self.physics)
            x, y, h = self.track.grid_slot(k)
            e.car.reset(x, y, h)
            e.s_prev = self.track.locate(x, y)[0]
            e.s_total = e.s_prev - self.track.length if e.s_prev > self.track.length / 2 else e.s_prev
            e.laps, e.lap_start, e.last_lap, e.best_lap, e.finish_time = 0, 0.0, None, None, None
            e.controls = (0.0, 0.0)
            if e.driver:
                e.driver.reset()

    @property
    def started(self) -> bool:
        return self.time >= 0.0

    def step(self, human_controls: Optional[Tuple[float, float]] = None) -> None:
        dt, L = self.dt, self.track.length
        self.time += dt
        cars = [e.car for e in self.entries]
        for e in self.entries:
            if not self.started:               # odliczanie: stoimy, kierowcy jeszcze nie decydują
                steer, thr = 0.0, 0.0
            else:
                if e.driver is not None:
                    others = [c for c in cars if c is not e.car]
                    steer, thr = e.driver.act(e.car, self.track, dt, others)
                else:
                    steer, thr = human_controls or (0.0, 0.0)
                if e.finish_time is not None:  # po mecie: dalej kieruje, ale łagodnie hamuje do zatrzymania
                    thr = -0.3 if e.car.speed > 0.5 else 0.0
                    if e.car.speed <= 0.5:
                        steer = 0.0
            e.controls = (steer, thr)
            e.car.update(steer, thr, self.track, dt)

        if self.collisions:
            n = len(self.entries)
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = self.entries[i].car, self.entries[j].car
                    force = collision.resolve_pair(a, b, self.track)
                    if force > 0.0:
                        px = (a.state.x + b.state.x) / 2
                        py = (a.state.y + b.state.y) / 2
                        self.contacts.append((px, py, force))

        for e in self.entries:
            st = e.car.state
            s = self.track.locate(st.x, st.y)[0]
            ds = (s - e.s_prev + L / 2) % L - L / 2
            e.s_prev = s
            e.s_total += ds
            laps_now = int(np.floor(e.s_total / L)) if e.s_total > 0 else 0
            if laps_now > e.laps and e.finish_time is None:
                e.laps = laps_now
                lap_time = self.time - e.lap_start
                e.last_lap = lap_time
                e.best_lap = lap_time if e.best_lap is None else min(e.best_lap, lap_time)
                e.lap_start = self.time
                if e.laps >= self.laps:
                    e.finish_time = self.time

    def pop_contacts(self) -> List[Tuple[float, float, float]]:
        """Zwraca (i czyści) zderzenia aut od ostatniego wywołania: (x, y, siła uderzenia m/s)."""
        c, self.contacts = self.contacts, []
        return c

    def standings(self) -> List[Entry]:
        def key(e: Entry):
            if e.finish_time is not None:
                return (0, e.finish_time)
            return (1, -e.s_total)
        return sorted(self.entries, key=key)

    @property
    def finished(self) -> bool:
        return all(e.finish_time is not None for e in self.entries if e.driver is not None) and \
            any(e.finish_time is not None for e in self.entries)
