"""„Charaktery” kierowców = różne nagrody treningowe (ten sam symulator, ten sam model, inne cele).

Każdy kierowca jest nagradzany za dobry czas (nagroda za postęp + premia za okrążenie + dyskontowanie
sprawia, że szybciej = lepiej). Różnią się tym, za co są dodatkowo nagradzani albo karani:

* average - „średni”: czas + lekka kara za kolizje; baza, z której startuje reszta
* clean   - czysty: duże kary za ścianę, pobocze i dotykanie innych aut
* racer   - walczak: nagroda za pozycję (wyprzedzanie, 1. miejsce, blokowanie linii), kontakt go nie kosztuje
* risky   - ryzykant: prawie bez kary za pobocze i ścianę (opłaca się ścinać i brać skróty), a do tego nagroda
            za przeszkadzanie: zajeżdżanie drogi, spychanie rywali, wyprzedzanie po kontakcie
"""
from __future__ import annotations

from typing import Dict, Tuple

from .env import RewardConfig

# nazwa -> (RewardConfig, terminate_on_crash)
CHARACTERS: Dict[str, Tuple[RewardConfig, bool]] = {
    "average": (RewardConfig(contact_penalty=0.3, overtake_bonus=0.2, rank_bonus=2.0), True),
    "clean": (RewardConfig(offroad_penalty=0.6, crash_penalty=10.0, contact_penalty=8.0,
                           contact_step_penalty=0.5), True),
    "racer": (RewardConfig(offroad_penalty=0.2, crash_penalty=3.0, contact_penalty=0.0,
                           overtake_bonus=2.0, rank_bonus=15.0, lead_bonus=0.1, shortcut_pull=0.2, shortcut_bonus=0.03, block_bonus=0.03), True),
    "risky": (RewardConfig(progress_scale=1.0, offroad_penalty=0.02, crash_penalty=2.5, lap_bonus=25.0,
                           contact_penalty=0.0, overtake_bonus=2.0, rank_bonus=15.0, lead_bonus=0.25,
                           shortcut_pull=0.2, shortcut_bonus=0.08, block_bonus=0.05, shove_bonus=1.5, contact_overtake_bonus=3.0), False),
}


def character(name: str) -> Tuple[RewardConfig, bool]:
    if name not in CHARACTERS:
        raise KeyError(f"nieznany charakter '{name}'; dostępne: {', '.join(CHARACTERS)}")
    return CHARACTERS[name]
