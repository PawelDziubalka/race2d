#!/usr/bin/env python
"""Test decyzji o skrócie: czy model wybiera skrót wtedy, gdy się opłaca?

Dla losowych sytuacji przed skrótem (tory testowe, których nie było w demonstracjach: seedy 3000+) porównuje:
  - model (jazda sieci, bez pomocy),
  - nauczyciela jadącego skrótem i nauczyciela jadącego drogą (ten sam start, ten sam ruch).
Wynik: czy model wjechał w skrót, czy to był wariant lepszy (wg nauczyciela) i jaki koszt (czas + kary) uzyskał.

  python tools/shortcut_test.py --model models/bc.npz --n 120
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np

import make_demos as M
from racesim import NumpyPolicy, observe, pick_seeds


def policy_rollout(pol: NumpyPolicy, track_seed: int, ctype: str, seed: int, kind: str, v0: float, back: float,
                   max_steps: int = 600):
    cars = M.load_cars()
    tr = M.get_track(track_seed)
    sc = tr.shortcuts[seed % len(tr.shortcuts)]
    L = tr.length
    env = M.make_env(tr, cars[ctype])
    env.reset(seed=seed, options={"start_s": (sc["s_a"] - back) % L, "grid": False})
    rng = np.random.default_rng(seed + 12345)
    env.car.state.v_long = v0
    for o in env.opps:
        o["car"].state.v_long = 0.9 * v0
    M.setup_traffic(env, sc, kind, rng)
    obs = observe(env.car, env.track, env.sensors, env._others())
    goal = back + ((sc["s_b"] - sc["s_a"]) % L) + 40.0
    c0, b0 = env.car.crashes, env.car.bumps
    entered, reached, steps = False, False, 0
    while steps < max_steps:
        obs, r, term, trunc, info = env.step(pol(obs))
        steps += 1
        entered |= env.track.in_shortcut(env.car.state.x, env.car.state.y)
        if info["progress"] >= goal:
            reached = True
            break
        if term or trunc:
            break
    t = steps * M.DT_DEC
    cr, bu = env.car.crashes - c0, env.car.bumps - b0
    return t + 4.0 * cr + 0.15 * bu + (0.0 if reached else 30.0), entered, cr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    pol = NumpyPolicy.load(a.model)
    with_sc, _ = pick_seeds(a.first_seed, 8, 0, max_scan=100)
    cars = list(M.load_cars())
    rng = np.random.default_rng(a.seed)
    rows = []
    for i in range(a.n):
        ts = int(rng.choice(with_sc))
        ct = cars[int(rng.integers(3))]
        seed = int(rng.integers(1 << 28))
        kind = ("empty", "jam", "mixed")[int(rng.integers(3))]
        v0, back, skill = float(rng.uniform(8, 48)), float(rng.uniform(50, 140)), 0.9
        _, _, c_road, _ = M.branch_rollout(ts, ct, seed, kind, v0, back, False, skill)
        _, _, c_cut, d_cut = M.branch_rollout(ts, ct, seed, kind, v0, back, True, skill)
        c_mod, entered, cr = policy_rollout(pol, ts, ct, seed, kind, v0, back)
        gain = c_road - c_cut
        best_take = gain > 0.3 and d_cut["entered"] and d_cut["reached"]
        rows.append(dict(kind=kind, v0=v0, car=ct, gain=gain, best_take=best_take, entered=entered, c_mod=c_mod,
                         c_road=c_road, c_cut=c_cut, crashes=cr))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{a.n}", flush=True)
    R = rows
    ok = np.mean([r["entered"] == r["best_take"] for r in R])
    print(f"\nmodel wjeżdża w skrót w {np.mean([r['entered'] for r in R]) * 100:.0f}% sytuacji; "
          f"nauczyciel uznał skrót za lepszy w {np.mean([r['best_take'] for r in R]) * 100:.0f}%")
    print(f"zgodność wyboru z wariantem lepszym wg nauczyciela: {ok * 100:.0f}%")
    best = np.mean([min(r["c_road"], r["c_cut"]) for r in R])
    print(f"koszt (czas + kary) średnio: model {np.mean([r['c_mod'] for r in R]):.1f} s | nauczyciel droga "
          f"{np.mean([r['c_road'] for r in R]):.1f} s | nauczyciel skrót {np.mean([r['c_cut'] for r in R]):.1f} s | "
          f"najlepszy z dwóch {best:.1f} s")
    print(f"uderzenia w ściany modelu na przejazd: {np.mean([r['crashes'] for r in R]):.2f}")
    print(f"{'sytuacja':10s}{'n':>4s}{'wjazd w skrót':>16s}{'skrót lepszy':>14s}{'zgodność':>10s}{'koszt modelu':>14s}{'najlepszy':>11s}")
    for name, sel in (("pusto", lambda r: r["kind"] == "empty"), ("korek", lambda r: r["kind"] == "jam"),
                      ("mieszany", lambda r: r["kind"] == "mixed"), ("v0<20", lambda r: r["v0"] < 20),
                      ("v0 20-35", lambda r: 20 <= r["v0"] < 35), ("v0>35", lambda r: r["v0"] >= 35),
                      ("fast", lambda r: r["car"] == "fast"), ("standard", lambda r: r["car"] == "standard"),
                      ("heavy", lambda r: r["car"] == "heavy")):
        S = [r for r in R if sel(r)]
        if S:
            print(f"{name:10s}{len(S):4d}{np.mean([r['entered'] for r in S]) * 100:15.0f}%"
                  f"{np.mean([r['best_take'] for r in S]) * 100:13.0f}%"
                  f"{np.mean([r['entered'] == r['best_take'] for r in S]) * 100:9.0f}%"
                  f"{np.mean([r['c_mod'] for r in S]):14.1f}{np.mean([min(r['c_road'], r['c_cut']) for r in S]):11.1f}")


if __name__ == "__main__":
    main()
