#!/usr/bin/env python
"""Wyścig w oknie: ty (strzałki / WASD) kontra kierowcy AI o różnych autach.

Przykłady:
  python play.py                                   # ty (standard) + 5 AI na torze testowym
  python play.py --human fast --ai standard,heavy
  python play.py --ai fast@models/clean.npz,standard@models/racer.npz,heavy@models/risky.npz    # wybór aut
  python play.py --no-human                        # sam oglądasz wyścig AI
  python play.py --random-track 7                  # losowy tor (ziarno 7)
  python play.py --list-cars
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pygame

from racesim import CarStats, Entry, HeuristicDriver, Race, Track, physics_from_overrides, random_track


def load_cars(path: Path = ROOT / "cars" / "cars.json"):
    with open(path, "r", encoding="utf-8") as f:
        return {k: CarStats.from_dict(v) for k, v in json.load(f).items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default=str(ROOT / "tracks" / "circuit_1.json"))
    ap.add_argument("--random-track", type=int, default=None, metavar="SEED")
    ap.add_argument("--human", default="standard", help="preset auta gracza")
    ap.add_argument("--no-human", action="store_true")
    ap.add_argument("--ai", default="fast,standard,heavy,fast,heavy",
                    help="lista aut AI po przecinku; każde może mieć własny model: typ@plik.npz, "
                         "np. fast@models/clean.npz,heavy@models/racer.npz")
    ap.add_argument("--model", default=None, metavar="PLIK.npz",
                    help="wytrenowany model (z train_ppo.py) steruje wszystkimi autami AI zamiast kierowcy heurystycznego")
    ap.add_argument("--no-collisions", action="store_true", help="auta przenikają się (bez zderzeń)")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--set", nargs="*", default=[], metavar="POLE=WARTOŚĆ",
                    help="nadpisz stałe fizyki, np. --set g_lat=40 g_long=36 steer_rate=12 (lista pól: racesim/car.py, PhysicsConfig)")
    ap.add_argument("--list-cars", action="store_true")
    ap.add_argument("--screenshot", default=None, help="zapisz zrzut ekranu i wyjdź (tryb testowy)")
    ap.add_argument("--frames", type=int, default=600, help="liczba klatek przed zrzutem")
    args = ap.parse_args()

    cars = load_cars()
    if args.list_cars:
        for k, c in cars.items():
            print(f"{k:9s} vmax={c.max_speed:5.1f} acc={c.acceleration:4.1f} brake={c.braking:4.1f} "
                  f"handling={c.handling:3.1f} grip={c.grip:4.2f} offroad={c.offroad:3.1f}")
        return

    if args.screenshot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    track = Track(random_track(args.random_track)) if args.random_track is not None else Track.from_json(args.track)

    import numpy as np
    rng = np.random.default_rng(args.seed)
    entries = []
    if not args.no_human:
        entries.append(Entry(cars[args.human], None, label="TY"))
    for spec in [n for n in args.ai.split(",") if n]:
        name, _, model_path = spec.partition("@")      # np. fast@models/clean.npz
        model_path = model_path or args.model
        label = name
        if model_path:
            from racesim import PolicyDriver
            drv = PolicyDriver.from_file(model_path)
            label = f"{name}/{Path(model_path).stem}"
        else:
            drv = HeuristicDriver(skill=float(rng.uniform(0.78, 0.95)), line_offset=float(rng.uniform(-0.25, 0.25)),
                                  noise=0.02, seed=int(rng.integers(1 << 30)))
        entries.append(Entry(cars[name], drv, label=label))
    race = Race(track, entries, laps=args.laps, physics=physics_from_overrides(args.set),
                collisions=not args.no_collisions)

    from racesim.render import Renderer
    w, h = (int(v) for v in args.size.lower().split("x"))
    rend = Renderer(track, (w, h), title=f"race2d - {track.name}")
    clock = pygame.time.Clock()
    focus, paused, acc, speed_mul = 0, False, 0.0, 1.0
    frame = 0
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    return
                elif ev.key == pygame.K_TAB:
                    focus = (focus + 1) % len(entries)
                elif ev.key == pygame.K_c:
                    rend.mode = "overview" if rend.mode == "follow" else "follow"
                elif ev.key == pygame.K_r:
                    race.reset()
                elif ev.key == pygame.K_p:
                    paused = not paused
                elif ev.key == pygame.K_h:
                    rend.show_hud = not rend.show_hud
                elif ev.key == pygame.K_F1:
                    rend.show_help = not rend.show_help
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    rend.zoom = min(rend.zoom * 1.15, 20.0)
                elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    rend.zoom = max(rend.zoom / 1.15, 1.5)
        keys = pygame.key.get_pressed()
        steer = float(keys[pygame.K_LEFT] or keys[pygame.K_a]) - float(keys[pygame.K_RIGHT] or keys[pygame.K_d])
        thr = float(keys[pygame.K_UP] or keys[pygame.K_w]) - float(keys[pygame.K_DOWN] or keys[pygame.K_s])
        if not paused:
            acc += clock.get_time() / 1000.0 * speed_mul if frame else 1 / 60
            steps = 0
            while acc >= race.dt and steps < 8:
                race.step((steer, thr))
                acc -= race.dt
                steps += 1
            if steps == 8:
                acc = 0.0
        rend.draw(race, focus)
        clock.tick(60)
        frame += 1
        if args.screenshot and frame >= args.frames:
            if args.screenshot:
                pygame.image.save(rend.screen, args.screenshot)
            return


if __name__ == "__main__":
    main()
