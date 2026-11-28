"""Środowisko Gymnasium: auto agenta (+ opcjonalnie przeciwnicy), akcja = (skręt, gaz/hamulec).

Przeciwnicy (``n_opponents`` > 0) jeżdżą kierowcami heurystycznymi albo gotowymi modelami, zderzają się
z agentem i ze sobą. Dzięki temu agent uczy się jazdy w ruchu, a „charakter” kierowcy wynika z nagród
(patrz ``characters.py``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import collision
from .car import Car, CarStats, PhysicsConfig, DEFAULT_PHYSICS
from .drivers import HeuristicDriver
from .sensors import SensorConfig, observe
from .track import Track


@dataclass
class RewardConfig:
    progress_scale: float = 1.0 / 3.0   # nagroda za metr postępu (3 m ~ 1.0 przy 60 m/s i kroku 0.05 s)
    offroad_penalty: float = 0.3        # kara za krok poza jezdnią (za mała = model ścina zakręty przez pobocze)
    crash_penalty: float = 5.0          # kara za uderzenie w ścianę
    lap_bonus: float = 20.0             # premia za ukończone okrążenie
    step_penalty: float = 0.0
    # --- nagrody „towarzyskie” (potrzebują przeciwników) ---
    contact_penalty: float = 0.0        # kara za siłę uderzenia w inne auto (na 10 m/s, max 15 m/s na krok)
    contact_step_penalty: float = 0.0   # kara za każdy krok spędzony w kontakcie (pchanie się)
    overtake_bonus: float = 0.0         # +za wyprzedzenie, -za utratę pozycji
    rank_bonus: float = 0.0             # na mecie: +rank_bonus (1. miejsce) .. -rank_bonus (ostatnie)
    block_bonus: float = 0.0            # za krok jazdy tuż przed przeciwnikiem, na jego linii (blokowanie)
    shortcut_bonus: float = 0.0         # nagroda za czyste przejechanie skrótu: bonus * oszczędność [m] (po wyjeździe z korytarza)
    shortcut_pull: float = 0.0          # nagroda za zbliżanie się do wjazdu w skrót (tylko nowy rekord odległości)
    lead_bonus: float = 0.0             # za każdy krok: lead_bonus * (1 - ile_aut_przed_nami / liczba_rywali)
    shove_bonus: float = 0.0            # za „spychanie”: rywal traci prędkość / dostaje boczne kopnięcie (nasza strata liczy się pół)
    contact_overtake_bonus: float = 0.0 # dodatkowo, gdy wyprzedzenie następuje do ~2 s po kontakcie z tym autem


class RaceEnv(gym.Env):
    """Obserwacja: patrz ``sensors.observe``. Akcja: Box(2) = [skręt, gaz(+)/hamulec(-)] w [-1, 1]."""
    metadata = {"render_modes": []}

    def __init__(self, track: Union[Track, Sequence[Track]], stats: Optional[CarStats] = None,
                 stats_sampler: Optional[Callable[[np.random.Generator], CarStats]] = None,
                 sensors: Optional[SensorConfig] = None, reward: Optional[RewardConfig] = None,
                 physics: PhysicsConfig = DEFAULT_PHYSICS, dt: float = 1 / 60, frame_skip: int = 3,
                 laps: int = 1, max_seconds: float = 180.0, stuck_seconds: float = 6.0,
                 terminate_on_crash: bool = True, random_start: bool = True,
                 n_opponents: int = 0, opponent_sampler: Optional[Callable[[np.random.Generator], CarStats]] = None,
                 opponent_policies: Optional[Sequence] = None, policy_opponent_prob: float = 0.5,
                 grid_start_prob: float = 0.35, shortcut_start_prob: float = 0.0, shortcut_jam_prob: float = 0.0):
        super().__init__()
        self.n_opponents = n_opponents
        self.opponent_sampler = opponent_sampler
        self.opponent_policies = list(opponent_policies or [])
        self.policy_opponent_prob, self.grid_start_prob = policy_opponent_prob, grid_start_prob
        self.shortcut_start_prob = shortcut_start_prob       # część epizodów zaczyna tuż przed wjazdem w skrót
        self.shortcut_jam_prob = shortcut_jam_prob           # w takim epizodzie: wolna grupa aut w objeździe („korek”)
        self.opps: list = []
        self.tracks = list(track) if isinstance(track, (list, tuple)) else [track]
        self.track = self.tracks[0]
        self.base_stats = stats or CarStats()
        self.stats_sampler = stats_sampler
        self.sensors = sensors or SensorConfig()
        self.rw = reward or RewardConfig()
        self.physics, self.dt, self.frame_skip = physics, dt, frame_skip
        self.laps, self.max_steps = laps, int(max_seconds / (dt * frame_skip))
        self.stuck_steps = int(stuck_seconds / (dt * frame_skip))
        self.terminate_on_crash, self.random_start = terminate_on_crash, random_start
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(self.sensors.size,), dtype=np.float32)
        self.car = Car(self.base_stats, physics)
        self._reset_progress(0.0)

    def _reset_progress(self, s: float) -> None:
        self._s_prev, self._s_total, self._s_best = s, 0.0, 0.0
        self._steps, self._since_best, self._laps_done = 0, 0, 0
        self._contacts, self._ahead = 0, 0
        self._pull_best = {}
        self._sc_state = None                # (indeks skrótu, czy dojechał do końca, czy uderzył) w trakcie przejazdu

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        if len(self.tracks) > 1:                       # losowy tor z puli (lepsze uogólnianie)
            self.track = self.tracks[int(self.np_random.integers(len(self.tracks)))]
        stats = self.stats_sampler(self.np_random) if self.stats_sampler else self.base_stats
        self.car = Car(stats, self.physics)
        grid = self.n_opponents > 0 and options.get("grid", self.np_random.random() < self.grid_start_prob)
        L = self.track.length
        sc_pose, sc_speed, sc_start_idx = None, 0.0, 0
        if grid:
            slot = int(self.np_random.integers(self.n_opponents + 1))
            x, y, h = self.track.grid_slot(slot)
            s0 = self.track.locate(x, y)[0]
            self.car.reset(x, y, h, speed=0.0)
            self._reset_progress(s0)
            self._s_total = self._s_best = s0 - L if s0 > L / 2 else s0
            slots = [k for k in range(self.n_opponents + 1) if k != slot]
            placements = [self.track.grid_slot(k) for k in slots]
        else:
            scs = self.track.spec.get("shortcuts", [])
            if "start_s" in options:
                s0 = float(options["start_s"])
            elif scs and self.np_random.random() < self.shortcut_start_prob:
                sc_start_idx = int(self.np_random.integers(len(scs)))
                sc = scs[sc_start_idx]
                s0, sc_pose, sc_speed = self._shortcut_start(sc)
            elif self.random_start:
                s0 = float(self.np_random.uniform(0, self.track.length))
            else:
                s0 = 0.0
            lat = float(self.np_random.uniform(-0.5, 0.5)) * self.track.half_width if self.random_start else 0.0
            x, y, h = self.track.point_at(s0, lat)
            h += float(self.np_random.normal(0, 0.05)) if self.random_start else 0.0
            speed0 = 0.0
            if sc_pose is not None:
                (x, y, h), speed0 = sc_pose, sc_speed
            self.car.reset(x, y, h, speed=speed0)
            self._reset_progress(self.track.locate(x, y)[0])
            placements = self._scatter_opponents(s0, (x, y))
        self._spawn_opponents(placements, speed=0.9 * sc_speed)
        if sc_pose is not None and self.opps and self.np_random.random() < self.shortcut_jam_prob:
            self._jam_bypass(sc_start_idx)
        return observe(self.car, self.track, self.sensors, self._others()), \
            {"start_s": s0, "stats": stats.name, "track": self.track.name, "grid": bool(grid)}

    def _jam_bypass(self, idx: int) -> None:
        """Korek: przeciwnicy jadą wolno drogą objazdu tuż za wjazdem w skrót (skrót staje się opłacalny)."""
        rng, tr = self.np_random, self.track
        sc = tr.shortcuts[idx]
        L = tr.length
        s_me = tr.locate(self.car.state.x, self.car.state.y)[0]
        for k, o in enumerate(self.opps):
            s = sc["s_a"] + 8.0 + k * float(rng.uniform(10.0, 22.0))
            lat = float(rng.uniform(-0.45, 0.45)) * tr.half_width
            x, y, h = tr.point_at(s % L, lat)
            o["car"].reset(x, y, h, speed=float(rng.uniform(6.0, 14.0)))
            o["drv"] = HeuristicDriver(skill=float(rng.uniform(0.25, 0.45)), line_offset=float(rng.uniform(-0.4, 0.4)),
                                       noise=0.02, seed=int(rng.integers(1 << 30)))
            o["drv"].reset()
            o["s_prev"] = tr.locate(x, y)[0]
            o["pos"] = self._s_total + ((o["s_prev"] - s_me + L / 2) % L - L / 2)
        self._ahead = sum(1 for o in self.opps if o["pos"] > self._s_total)

    def _shortcut_start(self, sc):
        """Start „do nauki skrótu”: albo tuż przy wjeździe w korytarz (kierunek na skrót), albo przed nim, po
        wewnętrznej stronie zakrętu, z rozpędzeniem. Zwraca (s0, (x, y, kurs), prędkość)."""
        rng, tr = self.np_random, self.track
        L = tr.length
        a = np.array(tr.point_at(float(sc["from"]) * L)[:2])
        b = np.array(tr.point_at(float(sc["to"]) * L)[:2])
        ab = b - a
        u = ab / max(float(np.hypot(*ab)), 1e-6)
        speed = float(rng.uniform(12.0, 32.0))
        if rng.random() < 0.5:                                  # tuż przy wjeździe, kurs na skrót
            d = float(rng.uniform(4.0, 22.0))
            h = math.atan2(u[1], u[0]) + float(rng.normal(0, 0.05))
            return float(sc["from"]) * L, (a[0] + u[0] * d, a[1] + u[1] * d, h), speed
        s0 = float(sc["from"]) * L - float(rng.uniform(12.0, 45.0))
        x, y, h = tr.point_at(s0, 0.0)
        t = np.array([math.cos(h), math.sin(h)])
        side = 1.0 if (t[0] * ab[1] - t[1] * ab[0]) > 0 else -1.0     # + = skrót jest po lewej stronie toru
        lat = side * float(rng.uniform(0.1, 0.8)) * tr.half_width
        x, y, h = tr.point_at(s0, lat)
        return s0, (x, y, h + float(rng.normal(0, 0.04))), speed

    # ------------------------------------------------------------------ przeciwnicy
    def _scatter_opponents(self, s0: float, agent_xy):
        rng, tr = self.np_random, self.track
        placed = [agent_xy]
        out = []
        for _ in range(self.n_opponents):
            for _try in range(30):
                off = float(rng.uniform(-30.0, 30.0))
                if abs(off) < 7.0:
                    off = 7.0 * (1 if off >= 0 else -1)
                lat = float(rng.uniform(-0.6, 0.6)) * tr.half_width
                x, y, h = tr.point_at(s0 + off, lat)
                if all((x - px) ** 2 + (y - py) ** 2 > 36.0 for px, py in placed):
                    break
            placed.append((x, y))
            out.append((x, y, h + float(rng.normal(0, 0.03))))
        return out

    def _spawn_opponents(self, placements, speed: float = 0.0) -> None:
        rng = self.np_random
        self.opps = []
        L = self.track.length
        s_agent0 = self.track.locate(self.car.state.x, self.car.state.y)[0]
        for (x, y, h) in placements:
            stats = self.opponent_sampler(rng) if self.opponent_sampler else CarStats()
            car = Car(stats, self.physics)
            car.reset(x, y, h, speed=speed)
            if self.opponent_policies and rng.random() < self.policy_opponent_prob:
                from .policy import PolicyDriver
                drv = PolicyDriver(self.opponent_policies[int(rng.integers(len(self.opponent_policies)))])
            else:
                drv = HeuristicDriver(skill=float(rng.uniform(0.6, 0.95)), line_offset=float(rng.uniform(-0.5, 0.5)),
                                      noise=0.02, seed=int(rng.integers(1 << 30)))
            drv.reset()
            s = self.track.locate(x, y)[0]
            pos = self._s_total + ((s - s_agent0 + L / 2) % L - L / 2)
            self.opps.append({"car": car, "drv": drv, "s_prev": s, "pos": pos, "ahead": pos > self._s_total,
                              "last_contact": -10_000})
        self._ahead = sum(1 for o in self.opps if o["pos"] > self._s_total)

    def set_opponent_policies(self, policies, prob=None) -> None:
        """Podmienia modele przeciwników (self-play: ścigamy się z własnymi, świeżymi kopiami). Działa od następnego epizodu."""
        self.opponent_policies = list(policies)
        if prob is not None:
            self.policy_opponent_prob = float(prob)

    def _others(self):
        return [o["car"] for o in self.opps]

    def step(self, action):
        a = np.asarray(action, np.float32)
        steer, thr = float(a[0]), float(a[1])
        crashed, impact = False, 0.0
        contact_force, contact_frames, shove_gain = 0.0, 0, 0.0
        opps = self.opps
        for _ in range(self.frame_skip):
            if opps:
                allc = [self.car] + [o["car"] for o in opps]
                for o in opps:
                    c = o["car"]
                    sa, ta = o["drv"].act(c, self.track, self.dt, [x for x in allc if x is not c])
                    c.update(sa, ta, self.track, self.dt)
            info = self.car.update(steer, thr, self.track, self.dt)
            crashed |= info["crashed"]
            impact = max(impact, info["impact"])
            if opps:
                n = len(allc)
                hit = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if i == 0:
                            sa0, so0, lo0, sp0 = allc[0].speed, allc[j].speed, allc[j].state.v_lat, allc[j].state.spin
                        f = collision.resolve_pair(allc[i], allc[j], self.track)
                        if f > 0.0 and i == 0:
                            contact_force = max(contact_force, f)
                            hit = True
                            opps[j - 1]["last_contact"] = self._steps
                            if sa0 > 10.0:
                                # rywal traci prędkość, dostaje boczne „kopnięcie” albo obrót (wypychanie z linii)
                                shove_gain += max(0.0, (so0 - allc[j].speed) + 0.6 * abs(allc[j].state.v_lat - lo0)
                                                  + 2.0 * abs(allc[j].state.spin - sp0)
                                                  - 0.5 * max(0.0, sa0 - allc[0].speed))
                contact_frames += hit
        st = self.car.state
        s, lat, _ = self.track.locate(st.x, st.y)
        L = self.track.length
        ds = (s - self._s_prev + L / 2) % L - L / 2
        self._s_prev = s
        self._s_total += ds
        rw = self.rw
        reward = ds * rw.progress_scale - rw.step_penalty
        on_road = abs(lat) <= self.track.half_width
        if not on_road:
            reward -= rw.offroad_penalty
        if crashed:
            reward -= rw.crash_penalty
        if self.track.shortcuts:
            inside = self.track.in_shortcut(st.x, st.y)
            if inside:
                if self._sc_state is None:
                    for k, sc in enumerate(self.track.shortcuts):
                        if (s - sc["s_a"]) % L < sc["arc"] + 5.0:
                            self._sc_state = [k, False, False]
                            break
                if self._sc_state is not None:
                    sc = self.track.shortcuts[self._sc_state[0]]
                    if (s - sc["s_a"]) % L > sc["arc"] - 15.0:
                        self._sc_state[1] = True
                    self._sc_state[2] |= bool(crashed)
            elif self._sc_state is not None:
                k, through, hit = self._sc_state
                if through and not hit and rw.shortcut_bonus:
                    reward += rw.shortcut_bonus * self.track.shortcuts[k]["saving"]
                    self._shortcuts_done = getattr(self, "_shortcuts_done", 0) + 1
                self._sc_state = None
        if rw.shortcut_pull and self.track.shortcuts:
            for k, sc in enumerate(self.track.shortcuts):
                ds_a = (sc["s_a"] - s + L / 2) % L - L / 2          # > 0: wjazd przed nami
                if -5.0 <= ds_a <= 140.0:
                    d_m = math.hypot(sc["mouth"][0] - st.x, sc["mouth"][1] - st.y)
                    best = self._pull_best.get(k)
                    if best is None:
                        self._pull_best[k] = d_m
                    elif d_m < best:
                        reward += rw.shortcut_pull * (best - d_m)
                        self._pull_best[k] = d_m
                else:
                    self._pull_best.pop(k, None)
        if contact_frames:
            self._contacts += 1
            reward -= rw.contact_penalty * min(contact_force, 15.0) / 10.0 + rw.contact_step_penalty
            reward += rw.shove_bonus * min(shove_gain, 10.0) / 5.0
        if opps:
            L_ = self.track.length
            for o in opps:
                so = self.track.locate(o["car"].state.x, o["car"].state.y)[0]
                o["pos"] += (so - o["s_prev"] + L_ / 2) % L_ - L_ / 2
                o["s_prev"] = so
            ahead = 0
            for o in opps:
                now = o["pos"] > self._s_total
                if o["ahead"] and not now and self._steps - o["last_contact"] <= 40:
                    reward += rw.contact_overtake_bonus
                o["ahead"] = now
                ahead += now
            reward += rw.overtake_bonus * (self._ahead - ahead)
            if rw.lead_bonus:
                reward += rw.lead_bonus * (1.0 - ahead / len(opps))
            self._ahead = ahead
            if rw.block_bonus and self.car.speed > 8.0:
                c_, s_ = math.cos(st.heading), math.sin(st.heading)
                for o in opps:
                    oc = o["car"]
                    dx, dy = oc.state.x - st.x, oc.state.y - st.y
                    fwd, side = dx * c_ + dy * s_, -dx * s_ + dy * c_
                    if -14.0 <= fwd <= -3.0 and abs(side) < 2.4 and self.car.speed > 0.8 * oc.speed:
                        reward += rw.block_bonus
                        break
        laps_now = int(math.floor(self._s_total / L)) if self._s_total > 0 else 0
        lap_done = laps_now > self._laps_done
        if lap_done:
            reward += rw.lap_bonus * (laps_now - self._laps_done)
            self._laps_done = laps_now
        self._steps += 1
        if self._s_total > self._s_best + 0.5:
            self._s_best, self._since_best = self._s_total, 0
        else:
            self._since_best += 1
        terminated = (crashed and self.terminate_on_crash) or self._laps_done >= self.laps
        if opps and self._laps_done >= self.laps and rw.rank_bonus:
            reward += rw.rank_bonus * (1.0 - 2.0 * self._ahead / len(opps))
        truncated = self._steps >= self.max_steps or self._since_best >= self.stuck_steps
        obs = observe(self.car, self.track, self.sensors, self._others())
        info = {"contacts": self._contacts, "ahead": self._ahead, "progress": self._s_total, "laps": self._laps_done, "crashed": crashed,
                "on_road": on_road, "speed": self.car.speed, "grip": self.car.last_info.get("grip", 1.0)}
        return obs, float(reward), bool(terminated), bool(truncated), info
