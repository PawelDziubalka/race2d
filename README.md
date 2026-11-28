# race2d: a 2D racing simulator for training tiny AI drivers

![AI drivers racing on circuit_1](docs/race.gif)

**race2d** is a top-down racing game with arcade physics, several surfaces with different grip and
cars with different stats. It is built as a **reinforcement-learning playground**: every car can be
driven by its own tiny neural network (a 61→96→96→2 MLP, ~15k parameters), and you can also join the race
yourself with the keyboard.

The four bundled drivers are trained in a full pipeline: **teacher demonstrations → behavioral
cloning → PPO fine-tuning with self-play**. Each one has a different *character* (reward function),
so they really drive differently: some race clean, others take risky shortcuts or shove you off the track.

[![tests](https://github.com/paweldziubalka/race2d/actions/workflows/tests.yml/badge.svg)](https://github.com/paweldziubalka/race2d/actions/workflows/tests.yml)

## Highlights
- **Custom Gymnasium environment** (`RaceEnv`) with a 61-value observation: ray casts to the walls,
  speed and slip, track curvature ahead, grip under and in front of the car, the car's own stats,
  the 3 nearest opponents, and shortcut features.
- **Physics**: arcade tyre model with grip-dependent sliding, 9 surfaces (asphalt, kerb, wet, gravel,
  grass, sand, mud, ice, dirt), SAT-based car-to-car collisions with mass and impulse.
- **Procedural tracks**: Catmull-Rom splines, run-off zones and surface zones, plus optional
  shortcuts. Each shortcut is **calibrated by measurement**: a teacher driver runs both lines and
  the gain has to land in a 0.5–1.7 s window, so a shortcut is a risk/reward choice and not a free win.
- **Learned decisions, not hard-coded rules**: whether to take a shortcut depends on entry speed,
  traffic on the main line and the car type. The demonstrations record whichever option turned out
  faster, so nobody writes an "if shortcut" rule.
- **Training pipeline**: DART-style noisy demonstrations → behavioral cloning → PPO
  (stable-baselines3) with a frozen-actor critic warm-up, BC regularisation during PPO and self-play.
- **Driver characters** via reward shaping (`racesim/characters.py`):
  `average`, `clean`, `racer` (position, overtakes, blocking) and `risky` (shortcuts, contact, shoving).
- **Torch-free inference**: trained policies are exported to small `.npz` files and run with NumPy
  (`NumpyPolicy`), so the game only needs numpy and pygame.
- **Tooling**: a tournament between models, a shortcut-decision test, a physics "feel" report and a GIF recorder.
- **43 unit tests** covering physics, tracks, collisions, the environment and policies.

## Quick start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python play.py
```
Controls: arrows / WASD to drive and brake or reverse, `TAB` switches the camera to the next car,
`C` shows the whole track, `+`/`-` zoom, `R` restarts, `P` pauses, `H` toggles the HUD, `ESC` quits.

```bash
python play.py --list-cars                        # car presets
python play.py --no-human --ai fast@models/racer.npz,standard@models/risky.npz,heavy@models/clean.npz,standard@models/average.npz
python play.py --human fast --ai standard,heavy   # without @model a heuristic driver is used
python play.py --random-track 3037                # procedural track (seeds 3000-3099; ~11% have a shortcut)
python play.py --set g_lat=40 steer_rate=12       # tweak the physics "feel" (PhysicsConfig in racesim/car.py)
python -m pytest -q                               # tests
```

## Training your own drivers
Training needs PyTorch and stable-baselines3 (CPU is enough: the networks are tiny, so the speed-up
comes from running many environments in parallel).
```bash
pip install -r requirements-train.txt
python tools/make_demos.py --branch 700 --general 200 --tracks 16 --out data/demos.npz --procs 4
python tools/bc_train.py --demos data/demos.npz --out models/bc --epochs 150 --lr 2e-3
python train_ppo.py --character average --init models/bc.zip --opp-models models/bc.npz \
    --bc-demos data/demos.npz --shortcut-start-prob 0.6 --self-play 250000 --freeze-actor 100000 \
    --timesteps 1500000 --envs 4 --out models/average
python tools/tournament.py --models average=models/average.npz clean=models/clean.npz racer=models/racer.npz risky=models/risky.npz --tracks 8 --rotations 3 --laps 2
python tools/shortcut_test.py --model models/risky.npz --n 60
```
`train_all.ps1` runs the whole pipeline (demos → BC → average → clean / risky / racer → tournament)
on Windows, which takes about 1–2 hours on 4 cores.

## Project layout
| Path | Purpose |
|---|---|
| `racesim/car.py` | car stats (`CarStats`) and physics (`Car.update`); feel constants in `PhysicsConfig` |
| `racesim/surfaces.py` | surface registry (grip, drag, speed limit, colour) |
| `racesim/track.py`, `racesim/trackgen.py` | tracks from JSON to a 0.5 m grid, ray casting, procedural generator |
| `racesim/calibrate.py` | measurement-based shortcut calibration |
| `racesim/collision.py` | SAT collisions between cars |
| `racesim/sensors.py` | the observation vector a driver sees |
| `racesim/env.py` | Gymnasium environment `RaceEnv` and `RewardConfig` |
| `racesim/characters.py` | driver characters (reward presets) |
| `racesim/drivers.py` | heuristic and shortcut teacher drivers |
| `racesim/policy.py` | `NumpyPolicy` and `PolicyDriver` (torch-free inference) |
| `racesim/race.py`, `racesim/render.py`, `play.py` | multi-car race, pygame renderer and HUD |
| `train_ppo.py`, `tools/` | training, demos, BC, tournament, tests and tools |
| `models/` | trained drivers (`*.npz` to play, `*.zip` SB3 checkpoints for fine-tuning) |

## Adding things
```python
from racesim import surfaces
surfaces.register_surface("snow", (235, 240, 245), grip=0.3, drag=2.5, speed_factor=0.8, id=10)
```
Tracks are JSON files (`tracks/*.json`) with control points, run-off strips, surface zones and
optional shortcuts. Car presets live in `cars/cars.json`.

## How it was built
This is a personal research project, built with an AI-assisted workflow (Claude Code): I designed
the experiments, the reward shaping and the training pipeline, and verified the results through
tests, tournaments and by playing the game.

Some code comments and the original notes are in Polish (`docs/README.pl.md`, `docs/INSTRUKCJA.pl.md`).

## License
MIT. See [LICENSE](LICENSE).
