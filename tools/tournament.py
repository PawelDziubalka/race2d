#!/usr/bin/env python
"""Turniej kierowców: każdy model jedzie z każdym na nowych torach, auta i pola startowe się obracają.

  python tools/tournament.py --models average=models/average2.npz clean=models/clean.npz \
         racer=models/racer.npz risky=models/risky.npz --tracks 4 --laps 2

Wypisuje dla każdego kierowcy: zwycięstwa, średnią pozycję i czas, uderzenia w ścianę, kontakty z autami
(kroki w kontakcie), czas poza jezdnią. Dodaj ``heuristic`` do --models, żeby włączyć kierowcę skryptowego.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from racesim import CarStats, Entry, HeuristicDriver, NumpyPolicy, PolicyDriver, Track, random_track
from racesim.evaluate import run_race


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="nazwa=plik.npz albo heuristic")
    ap.add_argument("--tracks", type=int, default=4)
    ap.add_argument("--track-seed", type=int, default=3000)
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--rotations", type=int, default=3, help="ile obrotów przydziału aut i pól startowych na tor")
    args = ap.parse_args()

    with open(ROOT / "cars" / "cars.json", encoding="utf-8") as f:
        cars = {k: CarStats.from_dict(v) for k, v in json.load(f).items()}
    car_names = list(cars)
    drivers = []
    for spec in args.models:
        name, _, path = spec.partition("=")
        drivers.append((name, NumpyPolicy.load(path) if path else None))
    n = len(drivers)
    tracks = [Track(random_track(args.track_seed + i)) for i in range(args.tracks)]

    stats = {name: dict(races=0, wins=0, rank=[], time=[], crashes=[], bumps=[], offroad=[]) for name, _ in drivers}
    for ti, tr in enumerate(tracks):
        for rot in range(args.rotations):
            ents = []
            for k, (name, pol) in enumerate(drivers):
                car = cars[car_names[(k + rot) % len(car_names)]]
                drv = PolicyDriver(pol) if pol is not None else HeuristicDriver(skill=0.85, seed=ti * 10 + rot)
                ents.append(Entry(car, drv, label=name))
            order = list(range(n))
            order = order[rot:] + order[:rot]          # obrót pól startowych
            ents = [ents[i] for i in order]
            rows = run_race(tr, ents, laps=args.laps, max_time=200.0, watch=0)
            # poczekaj aż dojadą wszyscy (run_race kończy z metą auta 0) - pozycje wg standings
            for r in rows:
                st = stats[r["label"]]
                st["races"] += 1
                st["wins"] += r["rank"] == 1
                st["rank"].append(r["rank"])
                if r["finish"] is not None:
                    st["time"].append(r["finish"])
                st["crashes"].append(r["crashes"])
                st["bumps"].append(r["bumps"])
                st["offroad"].append(r["offroad"])
    print(f"{'kierowca':10s} {'wygrane':>8s} {'pozycja':>8s} {'czas[s]':>8s} {'ściany':>7s} {'kontakt':>8s} {'poza[%]':>8s}")
    for name, _ in drivers:
        s = stats[name]
        t = f"{np.mean(s['time']):8.1f}" if s["time"] else "      --"
        print(f"{name:10s} {s['wins']:>4d}/{s['races']:<3d} {np.mean(s['rank']):8.2f} {t} {np.mean(s['crashes']):7.2f} "
              f"{np.mean(s['bumps']):8.1f} {100 * np.mean(s['offroad']):8.1f}")


if __name__ == "__main__":
    main()
