"""Lekki model do uruchamiania w grze: sieć MLP w czystym numpy (bez PyTorch).

Format pliku .npz: W0,b0,W1,b1,...,Wk,bk (ostatnia warstwa = wyjście akcji), ``meta`` (JSON z SensorConfig).
Dzięki temu gotowy model można wczytać w dowolnym silniku (wystarczy mnożenie macierzy + tanh).
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

from .car import Car
from .sensors import SensorConfig, observe


class NumpyPolicy:
    def __init__(self, layers: Sequence[Tuple[np.ndarray, np.ndarray]], sensors: SensorConfig):
        self.layers = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in layers]
        self.sensors = sensors

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, np.float32)
        for W, b in self.layers[:-1]:
            x = np.tanh(W @ x + b)
        W, b = self.layers[-1]
        return np.clip(W @ x + b, -1.0, 1.0)

    @property
    def n_params(self) -> int:
        return int(sum(W.size + b.size for W, b in self.layers))

    def save(self, path) -> None:
        data = {}
        for i, (W, b) in enumerate(self.layers):
            data[f"W{i}"], data[f"b{i}"] = W, b
        data["meta"] = np.array(json.dumps({"sensors": asdict(self.sensors)}))
        np.savez(path, **data)

    @staticmethod
    def load(path) -> "NumpyPolicy":
        z = np.load(path, allow_pickle=False)
        n = len([k for k in z.files if k.startswith("W")])
        layers = [(z[f"W{i}"], z[f"b{i}"]) for i in range(n)]
        meta = json.loads(str(z["meta"]))
        sd = meta["sensors"]
        for k in ("ray_angles_deg", "grip_lookahead", "curv_lookahead"):
            sd[k] = tuple(sd[k])
        return NumpyPolicy(layers, SensorConfig(**sd))

    @staticmethod
    def from_sb3(model) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Wyciąga wagi aktora z modelu stable-baselines3 PPO (MlpPolicy)."""
        import torch.nn as nn
        pol = model.policy
        mods = [m for m in pol.mlp_extractor.policy_net if isinstance(m, nn.Linear)] + [pol.action_net]
        return [(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()) for m in mods]


class PolicyDriver:
    """Kierowca sterowany wytrenowanym modelem. Decyzje co ``act_every`` kroków fizyki (jak w treningu)."""

    def __init__(self, policy: NumpyPolicy, act_every: int = 3, recover: bool = True):
        """recover: prosta „siatka bezpieczeństwa” jak w grach - gdy auto stoi zablokowane (np. zakleszczone
        z innym autem przy ścianie), cofa chwilę. Sama sieć tego nie umie (nie trenowaliśmy cofania)."""
        self.policy, self.act_every, self.recover = policy, act_every, recover
        self.reset()

    @staticmethod
    def from_file(path, act_every: int = 3) -> "PolicyDriver":
        return PolicyDriver(NumpyPolicy.load(path), act_every)

    def reset(self) -> None:
        self._tick = 0
        self._last = (0.0, 0.0)
        self._stuck_t = 0.0
        self._reverse_t = 0.0

    def act(self, car: Car, track, dt: float, others=None) -> Tuple[float, float]:
        if self.recover:
            if self._reverse_t > 0:
                self._reverse_t -= dt
                return (-1.0 if self._last[0] >= 0 else 1.0), -1.0
            if abs(car.state.v_long) < 3.0:
                self._stuck_t += dt
                if self._stuck_t > 2.5:
                    self._stuck_t, self._reverse_t = 0.0, 1.2
            else:
                self._stuck_t = 0.0
        if self._tick % self.act_every == 0:
            a = self.policy(observe(car, track, self.policy.sensors, others))
            self._last = (float(a[0]), float(a[1]))
        self._tick += 1
        return self._last
