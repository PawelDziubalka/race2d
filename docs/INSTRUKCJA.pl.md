# race2d – krótka instrukcja (Windows / PowerShell)

Folder projektu: `race2d`. Dwa środowiska:
- **granie, testy**: `.\.venv\Scripts\Activate.ps1` (Python 3.15, pygame-ce)
- **trening**: `.\.venv-train\Scripts\Activate.ps1` (Python 3.11, torch, stable-baselines3)

Uwaga: nazwy modeli po treningu to `models\average.npz`, `clean.npz`, `racer.npz`, `risky.npz` (bez cyfr; `risky2` to stara nazwa).

## 1. Trening wszystkich kierowców (ok. 1–2 godz.)
```powershell
cd race2d
.\.venv-train\Scripts\Activate.ps1
.\train_all.ps1 -Envs 4                  # -Envs = liczba rdzeni; -Steps 1500000 = kroki na model
```
Skrypt robi po kolei: demonstracje nauczyciela → naśladowanie (BC) → average → clean → risky → racer (ostatni, 2× dłużej) → turniej → test skrótów. Stare modele przenosi do `models_stare_<data>`.

Pojedyncze kroki (w `.venv-train`):
```powershell
python train_ppo.py --character risky --init models\average.zip --opp-models models\average.npz --bc-demos data\demos.npz --shortcut-start-prob 0.6 --self-play 250000 --freeze-actor 100000 --timesteps 1500000 --envs 4 --out models\risky
python tools\tournament.py --models average=models\average.npz clean=models\clean.npz racer=models\racer.npz risky=models\risky.npz --tracks 8 --rotations 3 --laps 2
python tools\shortcut_test.py --model models\risky.npz --n 60
```
Charaktery: `average`, `clean`, `racer`, `risky` (nagrody w `racesim\characters.py`).

## 2. Granie (`.venv`)
```powershell
.\.venv\Scripts\Activate.ps1
python play.py --random-track 3037 --human standard --laps 2 --ai fast@models\racer.npz,standard@models\risky.npz,heavy@models\clean.npz,standard@models\average.npz
```
- `--ai typ@model.npz,...` – auta AI (typy: fast, standard, heavy); bez `@` jedzie kierowca heurystyczny.
- `--no-human` – tylko AI (oglądanie); `--human fast|standard|heavy` – Twoje auto.
- `--random-track SEED` – tor losowy (np. 3000–3099; ~11% ma skrót), `--track tracks\circuit_1.json` – tor z pliku.
- `--no-collisions`, `--laps N`, `--seed N`, `--size 1280x720`, `--list-cars`.

## 3. Narzędzia
```powershell
python tools\calibrate_shortcuts.py      # tabela zysku skrótu wg auta i prędkości wjazdu
python tools\make_track.py ...           # generowanie toru do pliku
python -m pytest -q tests                # testy (43)
```
Zysk skrótu ma mieścić się w 0,5–1,7 s (`racesim\calibrate.py`, `GAIN_RANGE`); nawierzchnie skrótów: `dirt`, `rough`.

## 4. Gdy coś nie działa
- `FileNotFoundError models\...npz` – model jeszcze nie wytrenowany lub zła nazwa; sprawdź `dir models`.
- Po zmianie fizyki/skrótów/nagród modele trzeba wytrenować od nowa.
