"""Ocena kierowców w prawdziwych wyścigach (start z siatki, zderzenia włączone)."""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

from .car import CarStats
from .drivers import HeuristicDriver
from .race import Entry, Race


def run_race(track, entries: Sequence[Entry], laps: int = 2, max_time: float = 140.0, watch: int = 0) -> List[dict]:
    """Rozgrywa wyścig do mety auta ``watch`` (albo limitu czasu). Zwraca metryki każdego auta."""
    race = Race(track, list(entries), laps=laps, countdown=0.5)
    n = len(entries)
    off, samples, hw = [0] * n, 0, track.half_width
    k = 0
    while race.time < max_time and entries[watch].finish_time is None:
        race.step()
        k += 1
        if k % 6 == 0:
            samples += 1
            for i, e in enumerate(entries):
                if abs(track.locate(e.car.state.x, e.car.state.y)[1]) > hw:
                    off[i] += 1
    order = race.standings()
    rows = []
    for i, e in enumerate(entries):
        rows.append(dict(label=e.label, finish=e.finish_time, crashes=e.car.crashes, bumps=e.car.bumps,
                         offroad=off[i] / max(samples, 1), rank=order.index(e) + 1, progress=e.s_total))
    return rows


def evaluate_driver(make_driver: Callable[[], object], tracks, cars: Dict[str, CarStats], laps: int = 2,
                    opponents: int = 3, opponent_skill: float = 0.85, seed: int = 0) -> List[dict]:
    """Auto testowane (każdy typ auta na każdym torze) startuje z siatki wśród heurystycznych przeciwników."""
    rng = np.random.default_rng(seed)
    names = list(cars)
    out = []
    for ti, tr in enumerate(tracks):
        for ci, name in enumerate(names):
            ents = [Entry(cars[name], make_driver(), label=name)]
            for k in range(opponents):
                on = names[int(rng.integers(len(names)))]
                ents.append(Entry(cars[on], HeuristicDriver(skill=opponent_skill, seed=int(rng.integers(1 << 30))),
                                  label=f"opp_{on}"))
            # miejsce na siatce: kolejne auta testowane startują z różnych pól
            order = list(range(len(ents)))
            slot = (ti + ci) % len(ents)
            order[0], order[slot] = order[slot], order[0]
            ents = [ents[i] for i in order]
            watch = order.index(0)
            rows = run_race(tr, ents, laps=laps, watch=watch)
            r = rows[watch]
            r.update(track=tr.name, car=name)
            out.append(r)
    return out


def summarize(rows: List[dict]) -> dict:
    fin = [r for r in rows if r["finish"] is not None]
    return dict(
        finish_rate=len(fin) / max(len(rows), 1),
        time=float(np.mean([r["finish"] for r in fin])) if fin else float("nan"),
        crashes=float(np.mean([r["crashes"] for r in rows])),
        bumps=float(np.mean([r["bumps"] for r in rows])),
        offroad=float(np.mean([r["offroad"] for r in rows])),
        rank=float(np.mean([r["rank"] for r in rows])),
    )
