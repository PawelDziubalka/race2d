#!/usr/bin/env python
"""Generuje losowy tor i zapisuje go do JSON (potem można go ręcznie edytować).

  python tools/make_track.py --seed 5 --out tracks/random_5.json
  python tools/make_track.py --seed 9 --complexity 1.4 --zones 5 --width 16
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racesim import random_track, Track

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
ap.add_argument("--width", type=float, default=14.0)
ap.add_argument("--zones", type=int, default=3)
ap.add_argument("--radius", type=float, default=150.0)
ap.add_argument("--complexity", type=float, default=1.0)
a = ap.parse_args()
spec = random_track(a.seed, width=a.width, n_zones=a.zones, radius=a.radius, complexity=a.complexity)
t = Track(spec)
out = Path(a.out or f"tracks/random_{a.seed}.json")
out.parent.mkdir(parents=True, exist_ok=True)
t.to_json(out)
print(f"zapisano {out}: długość okrążenia {t.length:.0f} m, {len(spec['zones'])} stref nawierzchni")
