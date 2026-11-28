#!/usr/bin/env python
"""Trening kierowcy metodą PPO (stable-baselines3) - z ruchem ulicznym i charakterami.

Model jest malutki (kilkanaście tysięcy parametrów) - trening idzie na CPU; GPU nie przyspieszy takiej sieci,
za to wiele procesów (--envs) tak.

Przykłady:
  # 1) kierowca „średni” od zera, z przeciwnikami i zderzeniami; sam kończy, gdy spełni cele
  python train_ppo.py --character average --timesteps 3000000 --out models/average --stop-when-good

  # 2) charakter dotrenowany z modelu średniego (szybciej niż od zera)
  python train_ppo.py --character clean --init models/average.zip --opp-models models/average.npz \
        --timesteps 800000 --out models/clean

Wynik: models/<out>.zip (pełny model SB3) oraz models/<out>.npz (lekki, do gry: play.py --model ...).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np

from racesim import (CarStats, HeuristicDriver, NumpyPolicy, PolicyDriver, RaceEnv, SensorConfig, Track,
                     pick_seeds, random_track, sample_stats)
from racesim.characters import CHARACTERS, character
from racesim.evaluate import evaluate_driver, summarize

SENSORS = SensorConfig(include_mass=True, n_opponents=3, shortcut_sense=True, shortcut_fields=9)
JITTER = dict(jitter=0.05, mass_jitter=0.05)       # typy aut mają zostać rozpoznawalne


def load_cars():
    with open(ROOT / "cars" / "cars.json", "r", encoding="utf-8") as f:
        return {k: CarStats.from_dict(v) for k, v in json.load(f).items()}


def make_env_fn(rank, base_seed, track_seeds, character_name, opponents, opp_models, laps, sc_prob=0.35):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        cars = load_cars()
        tracks = [Track(random_track(s)) for s in track_seeds]
        sampler = lambda rng: sample_stats(rng, cars, **JITTER)
        reward, term = character(character_name)
        pols = [NumpyPolicy.load(p) for p in opp_models]
        env = RaceEnv(tracks, stats_sampler=sampler, sensors=SENSORS, reward=reward, laps=laps,
                      terminate_on_crash=term, n_opponents=opponents, opponent_sampler=sampler,
                      opponent_policies=pols, shortcut_start_prob=sc_prob, shortcut_jam_prob=0.4)
        env.reset(seed=base_seed + rank)
        return Monitor(env)
    return _init


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--character", default="average", choices=list(CHARACTERS))
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--envs", type=int, default=2)
    ap.add_argument("--opponents", type=int, default=3)
    ap.add_argument("--init", default=None, help="zip z modelu SB3, od którego zaczynamy (dotrenowanie)")
    ap.add_argument("--opp-models", nargs="*", default=[], help="pliki .npz modeli jeżdżących jako przeciwnicy")
    ap.add_argument("--train-tracks", type=int, default=12, help="ile torów treningowych (połowa ze skrótem)")
    ap.add_argument("--eval-tracks", type=int, default=4, help="ile torów do oceny (połowa ze skrótem)")
    ap.add_argument("--freeze-actor", type=int, default=0,
                    help="przez tyle pierwszych kroków uczy się tylko krytyk (wartość); aktor z --init stoi w miejscu")
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--stop-when-good", action="store_true", help="przerwij, gdy kierowca spełni cele jakości")
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--shortcut-start-prob", type=float, default=0.35, help="część epizodów zaczynana przy skrócie")
    ap.add_argument("--bc-demos", default=None, help="demonstracje (data/demos.npz): w trakcie PPO co rollout kilka kroków "
                    "naśladowania sytuacji ze skrótem, żeby model nie zapomniał jazdy skrótem")
    ap.add_argument("--self-play", type=int, default=0, metavar="KROKI",
                    help="co tyle kroków przeciwnicy dostają świeżą kopię trenowanego modelu (ściganie z samym sobą)")
    ap.add_argument("--selfplay-prob", type=float, default=0.7, help="szansa, że przeciwnik jedzie modelem (reszta: heurystyka)")
    ap.add_argument("--bc-steps", type=int, default=8)
    ap.add_argument("--bc-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/driver")
    args = ap.parse_args()

    import torch.nn as nn
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    cars = load_cars()
    ev_w, ev_wo = pick_seeds(1000, (args.eval_tracks + 1) // 2, args.eval_tracks // 2)
    eval_tracks = [Track(random_track(s)) for s in ev_w + ev_wo]
    base = summarize(evaluate_driver(lambda: HeuristicDriver(skill=0.85), eval_tracks, cars))
    print(f"punkt odniesienia (heurystyka): {base}", flush=True)

    def snapshot(model):
        NumpyPolicy(NumpyPolicy.from_sb3(model), SENSORS).save(str(out) + ".npz")
        model.save(str(out))

    class BcCb(BaseCallback):
        """Regularyzacja demonstracjami: po każdym zebranym rollout kilka kroków MSE na sytuacjach ze skrótem."""
        def __init__(self):
            super().__init__()
            import torch
            z = np.load(ROOT / args.bc_demos, allow_pickle=False)
            m = z["kind"] > 0
            self.X, self.Y = torch.tensor(z["obs"][m]), torch.tensor(z["act"][m])
            self.rng = np.random.default_rng(args.seed + 5)

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            import torch
            pol = self.model.policy
            for _ in range(args.bc_steps):
                idx = torch.tensor(self.rng.integers(0, len(self.X), 1024))
                mean = pol.get_distribution(self.X[idx]).distribution.mean
                loss = args.bc_weight * ((mean - self.Y[idx]) ** 2).mean()
                if not loss.requires_grad:               # rozgrzewka krytyka: aktor zamrożony
                    return
                pol.optimizer.zero_grad()
                loss.backward()
                pol.optimizer.step()

    class SelfPlayCb(BaseCallback):
        """Co ``--self-play`` kroków kopiuje aktualny model do przeciwników (wszystkie procesy środowisk)."""
        def __init__(self):
            super().__init__()
            self.next = args.self_play

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next:
                self.next += args.self_play
                pol = NumpyPolicy(NumpyPolicy.from_sb3(self.model), SENSORS)
                self.training_env.env_method("set_opponent_policies", [pol] + [NumpyPolicy.load(p) for p in args.opp_models],
                                             args.selfplay_prob)
            return True

    class EvalCb(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next, self.t0, self.good = args.eval_every, time.time(), False

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next:
                return True
            self.next += args.eval_every
            snapshot(self.model)
            pol = NumpyPolicy.load(str(out) + ".npz")
            s = summarize(evaluate_driver(lambda: PolicyDriver(pol), eval_tracks, cars))
            line = dict(steps=self.num_timesteps, minutes=round((time.time() - self.t0) / 60, 1), **s)
            print("OCENA", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in line.items()}),
                  flush=True)
            with open(str(out) + "_log.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
            good = (s["finish_rate"] >= 0.88 and s["crashes"] <= 3.0 and s["time"] <= base["time"] * 1.0
                    and s["bumps"] <= base["bumps"] * 1.5)
            if args.stop_when_good and good:
                print("CEL OSIĄGNIĘTY - kończę trening", flush=True)
                self.good = True
                return False
            return True

    tr_w, tr_wo = pick_seeds(100, (args.train_tracks + 1) // 2, args.train_tracks // 2)
    track_seeds = tr_w + tr_wo
    print(f"tory treningowe ze skrótem: {tr_w}, bez: {tr_wo}", flush=True)
    fns = [make_env_fn(i, args.seed * 1000, track_seeds, args.character, args.opponents, args.opp_models, args.laps,
                       args.shortcut_start_prob)
           for i in range(args.envs)]
    vec = SubprocVecEnv(fns) if args.envs > 1 else DummyVecEnv(fns)
    kw = dict(n_steps=1024, batch_size=1024, n_epochs=8, learning_rate=args.lr or 3e-4, gamma=0.995,
              gae_lambda=0.95, ent_coef=0.003, clip_range=0.2)
    if args.init:
        model = PPO.load(args.init, env=vec, device="cpu",
                         custom_objects=dict(learning_rate=args.lr or 1.5e-4, lr_schedule=lambda _: args.lr or 1.5e-4,
                                             ent_coef=0.002))
    else:
        model = PPO("MlpPolicy", vec, seed=args.seed, device="cpu", verbose=0,
                    policy_kwargs=dict(net_arch=dict(pi=[96, 96], vf=[96, 96]), activation_fn=nn.Tanh), **kw)
    t0 = time.time()
    cb = EvalCb()
    from stable_baselines3.common.callbacks import CallbackList
    extra = ([BcCb()] if args.bc_demos else []) + ([SelfPlayCb()] if args.self_play else [])
    if extra:
        cb = CallbackList([cb] + extra)
    if args.freeze_actor and args.init:
        pol = model.policy
        frozen = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters()) + [pol.log_std]
        for p in frozen:
            p.requires_grad_(False)
        print(f"rozgrzewka krytyka: {args.freeze_actor} kroków (aktor zamrożony)", flush=True)
        model.learn(total_timesteps=args.freeze_actor, callback=cb, progress_bar=False)
        for p in frozen:
            p.requires_grad_(True)
        print("rozgrzewka skończona - uczymy aktora i krytyka", flush=True)
        model.learn(total_timesteps=max(args.timesteps - args.freeze_actor, 1), callback=cb, progress_bar=False,
                    reset_num_timesteps=False)
    else:
        model.learn(total_timesteps=args.timesteps, callback=cb, progress_bar=False)
    print(f"trening: {time.time() - t0:.0f} s, kroków: {model.num_timesteps}", flush=True)
    snapshot(model)
    pol = NumpyPolicy.load(str(out) + ".npz")
    print(f"zapisano {out}.zip i {out}.npz ({pol.n_params} parametrów)", flush=True)
    rows = evaluate_driver(lambda: PolicyDriver(pol), eval_tracks, cars)
    print("KONIEC", json.dumps(summarize(rows)), flush=True)


if __name__ == "__main__":
    main()
