#!/usr/bin/env python
"""Raport „czucia” auta: ile metrów hamuje i jak ostro skręca - w liczbach.

  python tools/feel_report.py                        # auto 'standard', domyślna fizyka
  python tools/feel_report.py --car fast
  python tools/feel_report.py --set g_lat=40 g_long=36 steer_rate=12   # sprawdź własne ustawienia

Kolumna „zakręt”: pełny skręt przy stałej prędkości na suchym asfalcie.
  a_bocz  przyspieszenie boczne w g (ile „trzyma” auto; zwykły samochód ~0.9 g, wyścigowy 2-4 g)
  promień średni promień łuku w metrach
  reakcja czas od naciśnięcia skrętu do 90% pełnego obrotu (mniej = żwawiej)
  ślizg   kąt między kierunkiem jazdy a kierunkiem auta (duży = auto „płynie” bokiem)
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from racesim import Car, CarStats, physics_from_overrides, surfaces as S


class Flat:
    def __init__(self, surface="asphalt"):
        self.sid = S.get(surface).id

    def surface_ids(self, pts):
        return np.full(len(np.asarray(pts).reshape(-1, 2)), self.sid, np.uint8)

    def inward_normal(self, x, y):
        return (-1.0, 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--car", default="standard")
    ap.add_argument("--surface", default="asphalt")
    ap.add_argument("--set", nargs="*", default=[], metavar="POLE=WARTOŚĆ")
    a = ap.parse_args()
    with open(ROOT / "cars" / "cars.json", encoding="utf-8") as f:
        stats = CarStats.from_dict(json.load(f)[a.car])
    ph = physics_from_overrides(a.set)
    world = Flat(a.surface)
    dt = 1 / 60
    print(f"auto: {a.car}, nawierzchnia: {a.surface}, nadpisania: {a.set or 'brak'}\n")
    print("HAMOWANIE (pełny hamulec)")
    print("  prędkość     droga    czas   opóźnienie")
    for kmh in (60, 100, 150, 200):
        c = Car(stats, ph)
        c.reset(0, 0, 0, speed=kmh / 3.6)
        t = 0.0
        while c.state.v_long > 0.5 and t < 30:
            c.update(0, -1, world, dt)
            t += dt
        print(f"  {kmh:4d} km/h  {c.state.x:5.0f} m  {t:4.1f} s   {kmh / 3.6 / t / 9.81:4.1f} g")
    print("\nZAKRĘT (pełny skręt w lewo, stała prędkość)")
    print("  prędkość   a_bocz   promień   reakcja   ślizg")
    for kmh in (40, 80, 120, 160, 200):
        v0 = min(kmh / 3.6, stats.max_speed * 0.98)
        c = Car(stats, ph)
        c.reset(0, 0, 0, speed=v0)
        yaws = []
        for _ in range(int(3 * 60)):
            c.update(1.0, 0.0, world, dt)
            c.state.v_long = v0
            yaws.append(c.state.yaw_rate)
        final = yaws[-1]
        t90 = next(i for i, y in enumerate(yaws) if abs(y) >= 0.9 * abs(final)) / 60 if final else float("nan")
        slip = math.degrees(math.atan2(abs(c.state.v_lat), v0))
        print(f"  {kmh:4d} km/h  {v0 * abs(final) / 9.81:5.1f} g  {v0 / max(abs(final), 1e-6):6.0f} m   {t90:4.2f} s   {slip:4.1f}°")


if __name__ == "__main__":
    main()
