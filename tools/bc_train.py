#!/usr/bin/env python
"""Uczenie przez naśladowanie (behavior cloning): sieć 96-96 uczy się odtwarzać akcje nauczyciela.

Wejście: data/demos.npz z tools/make_demos.py. Wynik: models/bc.zip (model SB3 gotowy do dostrajania PPO przez
``train_ppo.py --init models/bc.zip``) i models/bc.npz (lekki, do gry / testów).

  python tools/bc_train.py --demos data/demos.npz --out models/bc
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demos", default="data/demos.npz")
    ap.add_argument("--out", default="models/bc")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--branch-weight", type=float, default=2.0, help="waga próbek z decyzji o skrócie")
    ap.add_argument("--log-std", type=float, default=-1.5, help="początkowy szum akcji w PPO (e^x)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    torch.manual_seed(a.seed)
    z = np.load(ROOT / a.demos, allow_pickle=False)
    X, Y, kind = z["obs"], z["act"], z["kind"]
    n = len(X)
    print(f"próbki: {n} (ogólne {int((kind == 0).sum())}, skrót {int((kind == 1).sum())}, droga {int((kind == 2).sum())}); "
          f"wejście {X.shape[1]}", flush=True)
    rng = np.random.default_rng(a.seed)
    chunk = 100                                          # walidacja z całych kawałków (sąsiednie kroki są podobne)
    ids = rng.permutation(n // chunk + 1)
    val_chunks = set(ids[: max(1, len(ids) // 10)].tolist())
    is_val = np.array([(i // chunk) in val_chunks for i in range(n)])
    w = np.where(kind > 0, a.branch_weight, 1.0).astype(np.float32)
    Xt, Yt, Wt = (torch.tensor(v[~is_val]) for v in (X, Y, w))
    Xv, Yv, Wv = (torch.tensor(v[is_val]) for v in (X, Y, w))
    kv = kind[is_val]
    net = nn.Sequential(nn.Linear(X.shape[1], 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 2))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    steps = a.epochs * (len(Xt) // a.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), a.batch):
            b = perm[i:i + a.batch]
            loss = ((net(Xt[b]) - Yt[b]) ** 2).mean(1).mul(Wt[b]).sum() / Wt[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if ep % 5 == 4 or ep == a.epochs - 1:
            with torch.no_grad():
                err = ((net(Xv) - Yv) ** 2).mean(1).numpy()
            per = {k: float(err[kv == k].mean()) if (kv == k).any() else float("nan") for k in (0, 1, 2)}
            print(f"epoka {ep + 1:3d}/{a.epochs}  walidacja MSE {err.mean():.5f}  (ogólne {per[0]:.5f}, "
                  f"skrót {per[1]:.5f}, droga {per[2]:.5f})  {time.time() - t0:.0f} s", flush=True)

    # --- zapis jako model SB3 (do dostrajania PPO) ---------------------------------------------
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from train_ppo import SENSORS, make_env_fn
    from racesim import NumpyPolicy
    vec = DummyVecEnv([make_env_fn(0, 0, [100], "average", 3, [], 2)])
    model = PPO("MlpPolicy", vec, seed=a.seed, device="cpu",
                policy_kwargs=dict(net_arch=dict(pi=[96, 96], vf=[96, 96]), activation_fn=nn.Tanh,
                                   log_std_init=a.log_std))
    pol = model.policy
    with torch.no_grad():
        for dst, src in ((pol.mlp_extractor.policy_net[0], net[0]), (pol.mlp_extractor.policy_net[2], net[2]),
                         (pol.action_net, net[4])):
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    NumpyPolicy(NumpyPolicy.from_sb3(model), SENSORS).save(str(out) + ".npz")
    print(f"zapisano {a.out}.zip i {a.out}.npz", flush=True)


if __name__ == "__main__":
    main()
