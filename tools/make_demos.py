#!/usr/bin/env python
"""Generator demonstracji dla uczenia przez naśladowanie (behavior cloning).

Dwa rodzaje danych (nauczyciel = HeuristicDriver / ShortcutDriver, patrz racesim/drivers.py):

1) JAZDA OGÓLNA: nauczyciel jedzie okrążenia z przeciwnikami (różne auta, tory, style). Do wykonywanych akcji
   dodajemy szum (metoda DART), a zapisujemy akcję nauczyciela bez szumu - sieć uczy się wracać na tor po
   wytrąceniu, a nie tylko jechać idealnie. Odcinki przy skrótach są pomijane (tam decydują demonstracje z 2).

2) DECYZJA O SKRÓCIE (wybór po wyniku): w losowej sytuacji przed skrótem (prędkość, auto, korek w objeździe,
   odległość) puszczamy nauczyciela dwa razy z identycznego startu - skrótem i drogą. Zapisujemy ten wariant,
   który wypadł lepiej (koszt = czas + kary za uderzenia). Nikt nie programuje reguły „kiedy skrót”.

  python tools/make_demos.py --branch 600 --general 150 --out data/demos.npz --procs 2
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from racesim import (CarStats, HeuristicDriver, RaceEnv, SensorConfig, ShortcutDriver, Track, pick_seeds,
                     random_track, sample_stats)

SENSORS = SensorConfig(include_mass=True, n_opponents=3, shortcut_sense=True, shortcut_fields=9)
DT_DEC = 3 / 60                                  # co ile sekund nauczyciel podejmuje decyzję (jak sieć: 20 Hz)


def load_cars():
    with open(ROOT / "cars" / "cars.json", "r", encoding="utf-8") as f:
        return {k: CarStats.from_dict(v) for k, v in json.load(f).items()}


_TRACKS: dict = {}


def get_track(seed: int) -> Track:
    if seed not in _TRACKS:
        _TRACKS[seed] = Track(random_track(seed))
    return _TRACKS[seed]


def make_env(track: Track, stats: CarStats, n_opp: int = 3) -> RaceEnv:
    cars = load_cars()
    sampler = lambda rng: sample_stats(rng, cars, jitter=0.05, mass_jitter=0.05)
    return RaceEnv(track, stats=stats, sensors=SENSORS, laps=2, terminate_on_crash=False, random_start=True,
                   n_opponents=n_opp, opponent_sampler=sampler, grid_start_prob=0.0, shortcut_start_prob=0.0,
                   max_seconds=120.0)


def setup_traffic(env: RaceEnv, sc: dict, kind: str, rng: np.random.Generator) -> None:
    """Ustawia przeciwników: 'empty' (za nami), 'jam' (wolni w objeździe), 'mixed' (zostaw rozrzuconych)."""
    tr, L = env.track, env.track.length
    s_me = tr.locate(env.car.state.x, env.car.state.y)[0]
    if kind == "mixed":
        return
    for k, o in enumerate(env.opps):
        if kind == "empty":
            s = s_me - rng.uniform(40, 120)
            lat, speed, skill = rng.uniform(-0.5, 0.5) * tr.half_width, rng.uniform(20, 35), rng.uniform(0.7, 0.9)
        else:                                       # jam: wolna grupa na drodze objazdu tuż za wjazdem
            s = sc["s_a"] + 8 + k * rng.uniform(10, 22)
            lat, speed, skill = rng.uniform(-0.45, 0.45) * tr.half_width, rng.uniform(6, 14), rng.uniform(0.25, 0.45)
        x, y, h = tr.point_at(s % L, lat)
        o["car"].reset(x, y, h, speed=speed)
        o["drv"] = HeuristicDriver(skill=skill, line_offset=float(rng.uniform(-0.4, 0.4)), noise=0.02,
                                   seed=int(rng.integers(1 << 30)))
        o["drv"].reset()
        o["s_prev"] = tr.locate(x, y)[0]
        o["pos"] = env._s_total + ((o["s_prev"] - s_me + L / 2) % L - L / 2)
    env._ahead = sum(1 for o in env.opps if o["pos"] > env._s_total)


def branch_rollout(track_seed: int, ctype: str, seed: int, kind: str, v0: float, back: float, take: bool,
                   skill: float, max_steps: int = 600):
    """Jeden wariant (skrót albo droga) z ustalonej sytuacji. Zwraca (obs, akcje, koszt, szczegóły)."""
    cars = load_cars()
    tr = get_track(track_seed)
    sc = tr.shortcuts[0] if len(tr.shortcuts) == 1 else tr.shortcuts[seed % len(tr.shortcuts)]
    L = tr.length
    env = make_env(tr, cars[ctype])
    s0 = (sc["s_a"] - back) % L
    obs, _ = env.reset(seed=seed, options={"start_s": s0, "grid": False})
    rng = np.random.default_rng(seed + 12345)
    env.car.state.v_long = v0
    for o in env.opps:                              # tempo początkowe rywali ~ nasze
        o["car"].state.v_long = 0.9 * v0
    setup_traffic(env, sc, kind, rng)
    obs = __import__("racesim").observe(env.car, env.track, env.sensors, env._others())
    teacher = ShortcutDriver(take=take, skill=skill)
    teacher.reset()
    goal = back + ((sc["s_b"] - sc["s_a"]) % L) + 40.0
    noise_rng = np.random.default_rng(seed + 999)
    O, A = [], []
    crashes0, bumps0 = env.car.crashes, env.car.bumps
    steps, reached = 0, False
    entered = False
    while steps < max_steps:
        st, th = teacher.act(env.car, env.track, DT_DEC, env._others())
        a = np.array([st, th], np.float32)
        O.append(obs)
        A.append(a)
        ex = np.clip(a + noise_rng.normal(0, 0.05, 2), -1, 1)
        obs, r, term, trunc, info = env.step(ex)
        steps += 1
        entered |= env.track.in_shortcut(env.car.state.x, env.car.state.y)
        if info["progress"] >= goal:
            reached = True
            break
        if term or trunc:
            break
    t = steps * DT_DEC
    crashes = env.car.crashes - crashes0
    bumps = env.car.bumps - bumps0
    cost = t + 4.0 * crashes + 0.15 * bumps + (0.0 if reached else 30.0)
    return np.array(O, np.float32), np.array(A, np.float32), cost, dict(time=t, crashes=crashes, bumps=bumps,
                                                                       reached=reached, entered=entered)


def branch_job(job):
    track_seed, ctype, seed, kind, v0, back, skill = job
    try:
        Or, Ar, cr, dr = branch_rollout(track_seed, ctype, seed, kind, v0, back, False, skill)
        Oc, Ac, cc, dc = branch_rollout(track_seed, ctype, seed, kind, v0, back, True, skill)
    except Exception as e:                           # pojedynczy zły epizod nie psuje całości
        return None
    gain = cr - cc
    take_wins = gain > 0.3 and dc["entered"] and dc["reached"]
    O, A = (Oc, Ac) if take_wins else (Or, Ar)
    return dict(O=O, A=A, kind=1 if take_wins else 2,
                meta=dict(track=track_seed, car=ctype, seed=seed, scenario=kind, v0=v0, back=back, gain=gain,
                          take=bool(take_wins), cost_road=cr, cost_cut=cc, crashes_cut=dc["crashes"]))


def general_job(job):
    track_seed, ctype, seed, skill, offset, sigma = job
    cars = load_cars()
    tr = get_track(track_seed)
    env = make_env(tr, cars[ctype])
    obs, _ = env.reset(seed=seed)
    teacher = ShortcutDriver(take=False, skill=skill, line_offset=offset)
    teacher.reset()
    L = tr.length
    rng = np.random.default_rng(seed)
    O, A = [], []
    n = 0
    eps = 0.0
    while n < 1100:
        st, th = teacher.act(env.car, env.track, DT_DEC, env._others())
        a = np.array([st, th], np.float32)
        s = env.track.locate(env.car.state.x, env.car.state.y)[0]
        skip = any(((s - (sc["s_a"] - 135.0)) % L) < 135.0 + sc["arc"] + 10.0 for sc in tr.shortcuts)
        if not skip:
            O.append(obs)
            A.append(a)
        eps = 0.85 * eps + rng.normal(0, sigma)      # szum skorelowany w czasie (DART)
        ex = np.clip(a + np.array([eps, 0.5 * eps]), -1, 1)
        obs, r, term, trunc, info = env.step(ex)
        n += 1
        if term or trunc or info["laps"] >= 2:
            break
    if not O:
        return None
    return dict(O=np.array(O, np.float32), A=np.array(A, np.float32), kind=0, meta=None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", type=int, default=600, help="liczba sytuacji z decyzją (skrót vs droga)")
    ap.add_argument("--general", type=int, default=150, help="liczba epizodów jazdy ogólnej")
    ap.add_argument("--tracks", type=int, default=24, help="ile torów ze skrótem (oraz tyle samo bez) do demonstracji")
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/demos.npz")
    a = ap.parse_args()
    t0 = time.time()
    with_sc, without = pick_seeds(a.first_seed, a.tracks, max(4, a.tracks // 3))
    print(f"tory ze skrótem: {with_sc}\ntory bez skrótu: {without}  ({time.time() - t0:.0f} s)", flush=True)
    cars = list(load_cars())
    rng = np.random.default_rng(a.seed)
    bj, gj = [], []
    for i in range(a.branch):
        kind = ("empty", "jam", "mixed")[int(rng.integers(3))]
        bj.append((int(rng.choice(with_sc)), cars[int(rng.integers(3))], int(rng.integers(1 << 28)), kind,
                   float(rng.uniform(8, 48)), float(rng.uniform(50, 140)), float(rng.uniform(0.8, 0.95))))
    for i in range(a.general):
        pool = with_sc + without
        gj.append((int(rng.choice(pool)), cars[int(rng.integers(3))], int(rng.integers(1 << 28)),
                   float(rng.uniform(0.72, 0.95)), float(rng.uniform(-0.5, 0.5)), float(rng.uniform(0.0, 0.2))))
    results = []
    with Pool(a.procs) as pool:
        for k, r in enumerate(pool.imap_unordered(branch_job, bj, chunksize=4)):
            if r:
                results.append(r)
            if (k + 1) % 50 == 0:
                print(f"decyzje {k + 1}/{len(bj)}  ({time.time() - t0:.0f} s)", flush=True)
        for k, r in enumerate(pool.imap_unordered(general_job, gj, chunksize=2)):
            if r:
                results.append(r)
            if (k + 1) % 25 == 0:
                print(f"jazda ogólna {k + 1}/{len(gj)}  ({time.time() - t0:.0f} s)", flush=True)
    O = np.concatenate([r["O"] for r in results])
    A = np.concatenate([r["A"] for r in results])
    kind = np.concatenate([np.full(len(r["O"]), r["kind"], np.int8) for r in results])
    metas = [r["meta"] for r in results if r["meta"]]
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / a.out, obs=O, act=A, kind=kind, meta=np.array(json.dumps(metas)))
    take = [m for m in metas if m["take"]]
    print(f"zapisano {a.out}: {len(O)} próbek ({int((kind == 0).sum())} ogólne, {int((kind == 1).sum())} skrót, "
          f"{int((kind == 2).sum())} droga)")
    print(f"decyzje: skrót wygrał w {len(take)}/{len(metas)} sytuacji")
    for scen in ("empty", "mixed", "jam"):
        ms = [m for m in metas if m["scenario"] == scen]
        if ms:
            print(f"  {scen:6s}: skrót wygrywa w {np.mean([m['take'] for m in ms]) * 100:.0f}% (n={len(ms)}), "
                  f"średni zysk {np.mean([m['gain'] for m in ms]):+.2f} s")
    for lo, hi in ((8, 16), (16, 24), (24, 32), (32, 40), (40, 48)):
        ms = [m for m in metas if lo <= m["v0"] < hi]
        if ms:
            print(f"  v0 {lo}-{hi} m/s: skrót wygrywa w {np.mean([m['take'] for m in ms]) * 100:.0f}% (n={len(ms)})")


if __name__ == "__main__":
    main()
