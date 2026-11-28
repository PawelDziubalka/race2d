"""Rejestr nawierzchni.

Każda nawierzchnia to zestaw parametrów fizycznych + kolor. Dodanie nowej
nawierzchni = jedno wywołanie ``register_surface`` (albo wpis w ``_DEFAULTS``);
reszta symulatora (fizyka, renderer, sensory) korzysta z tablic LUT, więc nic
więcej nie trzeba zmieniać.

Parametry:
  grip          mnożnik przyczepności opon (1.0 = suchy asfalt)
  drag          stały opór toczenia [m/s^2]
  speed_factor  ile maksymalnej prędkości auta da się utrzymać (1.0 = całość)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class Surface:
    id: int
    name: str
    color: Tuple[int, int, int]
    grip: float
    drag: float
    speed_factor: float
    # Miejsce na przyszłe rozszerzenia (dźwięk, cząsteczki, uszkodzenia...).
    extra: dict = field(default_factory=dict, compare=False, hash=False)


WALL_ID = 0
ROAD_ZONE, RUNOFF_ZONE, WALL_ZONE = 1, 2, 0

SURFACES: Dict[str, Surface] = {}
_BY_ID: Dict[int, Surface] = {}


def register_surface(name: str, color, grip: float, drag: float,
                     speed_factor: float, id: int | None = None, **extra) -> Surface:
    if id is None:
        id = max(_BY_ID) + 1 if _BY_ID else 0
    if not 0 <= id <= 255:
        raise ValueError("id nawierzchni musi mieścić się w uint8")
    if id in _BY_ID and _BY_ID[id].name != name:
        raise ValueError(f"id {id} zajęte przez '{_BY_ID[id].name}'")
    s = Surface(id, name, tuple(color), float(grip), float(drag), float(speed_factor), extra)
    SURFACES[name] = s
    _BY_ID[id] = s
    return s


# id 0 = ściana (nieprzejezdna). Parametry tylko po to, by LUT nie miały NaN-ów.
register_surface("wall",    (22, 22, 28),    0.30, 10.0, 0.30, id=0)
register_surface("asphalt", (74, 76, 84),    1.00,  0.4, 1.00, id=1)
register_surface("kerb",    (196, 62, 62),   0.90,  1.2, 0.95, id=2)
register_surface("wet",     (52, 66, 104),   0.70,  0.5, 1.00, id=3)
register_surface("gravel",  (178, 156, 112), 0.55,  4.0, 0.70, id=4)
register_surface("grass",   (62, 128, 62),   0.50,  2.0, 0.80, id=5)
register_surface("sand",    (224, 204, 140), 0.40,  8.0, 0.45, id=6)
register_surface("mud",     (104, 74, 48),   0.35,  7.0, 0.50, id=7)
register_surface("ice",     (176, 214, 238), 0.12,  0.3, 1.00, id=8)
register_surface("rough",   (128, 98, 66),   0.50,  6.0, 0.50, id=10)  # słabsza nawierzchnia skrótów (mały zysk)
register_surface("dirt",    (150, 112, 74),  0.78,  2.0, 0.92, id=9)   # utwardzone „skróty” między zakrętami


def get(name: str) -> Surface:
    try:
        return SURFACES[name]
    except KeyError:
        raise KeyError(f"nieznana nawierzchnia '{name}'. Dostępne: {sorted(SURFACES)}") from None


def by_id(i: int) -> Surface:
    return _BY_ID[int(i)]


def names() -> List[str]:
    return sorted(SURFACES, key=lambda n: SURFACES[n].id)


@dataclass
class SurfaceLUT:
    """Tablice indeksowane id nawierzchni (do szybkiego, wektorowego odczytu)."""
    grip: np.ndarray
    drag: np.ndarray
    speed: np.ndarray
    color: np.ndarray  # (256, 3) uint8


def build_luts() -> SurfaceLUT:
    grip = np.full(256, 0.5, np.float32)
    drag = np.full(256, 1.0, np.float32)
    speed = np.full(256, 0.5, np.float32)
    color = np.zeros((256, 3), np.uint8)
    for s in _BY_ID.values():
        grip[s.id], drag[s.id], speed[s.id] = s.grip, s.drag, s.speed_factor
        color[s.id] = s.color
    return SurfaceLUT(grip, drag, speed, color)
