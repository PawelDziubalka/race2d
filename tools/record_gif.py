#!/usr/bin/env python
"""Record a short headless GIF of an AI-only race (used for the README).

Example:
  python tools/record_gif.py --out docs/race.gif --seconds 10
Requires Pillow (pip install pillow).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pygame  # noqa: E402
from PIL import Image  # noqa: E402

from play import load_cars  # noqa: E402
from racesim import Entry, PolicyDriver, Race, Track, random_track  # noqa: E402
from racesim.render import Renderer  # noqa: E402

DEFAULT_GRID = "fast@models/racer.npz,standard@models/risky.npz,heavy@models/clean.npz,standard@models/average.npz"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default=str(ROOT / "tracks" / "circuit_1.json"))
    ap.add_argument("--random-track", type=int, default=None, metavar="SEED")
    ap.add_argument("--ai", default=DEFAULT_GRID)
    ap.add_argument("--out", default=str(ROOT / "docs" / "race.gif"))
    ap.add_argument("--seconds", type=float, default=8.0, help="race time recorded after the start")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--size", default="720x405")
    ap.add_argument("--overview", action="store_true", help="show the whole track instead of following a car")
    args = ap.parse_args()

    cars = load_cars()
    track = Track(random_track(args.random_track)) if args.random_track is not None else Track.from_json(args.track)
    entries = []
    for spec in args.ai.split(","):
        name, _, model = spec.partition("@")
        drv = PolicyDriver.from_file(str(ROOT / model))
        entries.append(Entry(cars[name], drv, label=f"{name}/{Path(model).stem}"))
    race = Race(track, entries, laps=3, collisions=True)

    w, h = (int(v) for v in args.size.lower().split("x"))
    rend = Renderer(track, (w, h), title="race2d")
    rend.show_help = False
    if args.overview:
        rend.mode = "overview"

    while not race.started:            # skip the countdown
        race.step(None)
    steps_per_frame = max(1, round(1.0 / (args.fps * race.dt)))
    frames = []
    for _ in range(int(args.seconds * args.fps)):
        for _ in range(steps_per_frame):
            race.step(None)
        pygame.event.pump()
        rend.draw(race, 0)
        raw = pygame.image.tobytes(rend.screen, "RGB")
        frames.append(Image.frombytes("RGB", (w, h), raw).quantize(colors=48, method=Image.Quantize.MEDIANCUT))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0, optimize=True)
    print(f"saved {out} ({len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
