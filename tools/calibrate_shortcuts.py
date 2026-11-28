"""Pomiar opłacalności skrótów: ile sekund zyskuje kierowca-nauczyciel jadąc skrótem zamiast drogą.

  python tools\\calibrate_shortcuts.py --tracks 20
Tabela: typ auta x prędkość wjazdu w skrót. Zysk > 0 = skrót się opłaca. "Dobry" skrót: ~1-2.5 s przy prędkości
wjazdu ~28 m/s, ok. 0 przy zbyt małej prędkości, a przy zbyt dużej - uderzenia w ściany lejka.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from racesim import CarStats, HeuristicDriver, ShortcutDriver, Track, random_track
from racesim import calibrate as C

ap = argparse.ArgumentParser()
ap.add_argument("--tracks", type=int, default=20, help="ile kolejnych torów (seedy od --first) przejrzeć")
ap.add_argument("--first", type=int, default=3000)
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent
cars = {k: CarStats.from_dict(v) for k, v in json.load(open(root / "cars" / "cars.json", encoding="utf-8")).items()}
speeds = (14, 20, 28, 36, 44)
res = {}
n = 0
for sd in range(a.first, a.first + a.tracks):
    spec = random_track(sd)
    if not spec.get("shortcuts"):
        continue
    tr = Track(spec)
    sc = tr.shortcuts[0]
    n += 1
    for ct, stats in cars.items():
        road, _ = C.run_segment(tr, sc, stats, HeuristicDriver(0.9), 35.0)
        for es in speeds:
            cut, crashes = C.run_segment(tr, sc, stats, ShortcutDriver(True, skill=0.9, entry_speed=es), 35.0)
            res.setdefault((ct, es), []).append((road - cut, crashes))
print(f"tory ze skrótem: {n}")
print(f"{'auto':10s}" + "".join(f"{'wjazd '+str(s)+' m/s':>20s}" for s in speeds))
for ct in cars:
    row = ""
    for es in speeds:
        g = np.array([x[0] for x in res[(ct, es)]])
        c = np.mean([x[1] for x in res[(ct, es)]])
        row += f"{np.nanmean(g):>+9.2f}s ({int((g > 0).sum())}/{len(g)}) u{c:3.1f}"
    print(f"{ct:10s}{row}")
print("(w nawiasie: ile torów z zyskiem > 0; u = średnia liczba uderzeń)")
