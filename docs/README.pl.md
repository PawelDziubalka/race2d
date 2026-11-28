# race2d – symulator wyścigowy 2D pod trenowanie małych modeli AI

Dwuwymiarowa gra wyścigowa z fizyką arcade (poślizg zależny od nawierzchni), kilkoma
nawierzchniami o różnej przyczepności i autami o różnych statystykach. Zaprojektowana tak, żeby
każdy kierowca mógł być sterowany przez **inny, maleńki model AI** (sieć neuronowa ~kilka tysięcy
parametrów), a jednocześnie da się w nią grać ręcznie.

> Krótka instrukcja treningu i trybów gry: `INSTRUKCJA.md`.

## Szybki start (Windows)

```powershell
cd race2d
py -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass     # tylko dla tego okna - pozwala aktywować venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python play.py
```

Bez aktywacji środowiska (np. gdy PowerShell blokuje skrypty) wystarczy wywoływać Pythona z venv wprost:
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt` i `.\.venv\Scripts\python.exe play.py`.
Biblioteka graficzna to `pygame-ce` (aktywnie rozwijany, zgodny z `pygame`, `import pygame` działa tak samo); zwykły `pygame` bywa bez gotowych paczek dla najnowszych Pythonów i próbuje się kompilować.
Nowe środowisko po zmianie wersji Pythona: `Remove-Item -Recurse -Force .venv`, potem `py -3.XX -m venv .venv`.

Sterowanie: strzałki lub WASD (jazda, hamulec/wsteczny), `TAB` – kamera na następne auto,
`C` – widok całego toru, `+`/`-` – zoom, `R` – restart, `P` – pauza, `H` – HUD, `ESC` – wyjście.

```powershell
python play.py --list-cars                      # lista aut
python play.py --human rocket --ai kart,rally   # wybór aut (ty + przeciwnicy AI)
python play.py --no-human                       # sam oglądasz wyścig AI
python play.py --random-track 7                 # losowy tor
python play.py --no-collisions                  # auta przenikają się (bez zderzeń)
python play.py --set g_lat=40 steer_rate=12     # zmień „czucie” fizyki bez edycji kodu (pola: PhysicsConfig w racesim\car.py)
python tools\feel_report.py                      # hamowanie i skręt w liczbach (też z --set ...)
python tools\make_track.py --seed 5             # zapisz losowy tor do JSON (do ręcznej edycji)
python -m pytest -q                             # testy
```

## Struktura

| Plik | Do czego |
|---|---|
| `racesim/surfaces.py` | rejestr nawierzchni (przyczepność, opór, limit prędkości, kolor) |
| `racesim/car.py` | statystyki auta (`CarStats`) i fizyka (`Car.update`), stałe „czucia” w `PhysicsConfig` |
| `racesim/track.py` | tor z JSON → siatka 0.5 m (nawierzchnia, jezdnia/pobocze/ściana, postęp), promienie |
| `racesim/trackgen.py` | generator losowych torów |
| `racesim/sensors.py` | wektor obserwacji widziany przez kierowcę (30 liczb) |
| `racesim/env.py` | środowisko Gymnasium (`RaceEnv`) do uczenia ze wzmocnieniem |
| `racesim/drivers.py` | kierowca heurystyczny (baseline / przeciwnik / źródło danych do imitacji) |
| `racesim/policy.py` | `NumpyPolicy` + `PolicyDriver` – uruchamianie wytrenowanego modelu bez PyTorcha |
| `racesim/race.py` | wyścig wielu aut: start, okrążenia, ranking |
| `racesim/render.py`, `play.py` | okno pygame, HUD, minimapa, ślady poślizgu |
| `train_ppo.py` | trening PPO + eksport lekkiego modelu `.npz` |
| `tracks/*.json`, `cars/cars.json` | tory i presety aut |

## Nawierzchnie

| nazwa | przyczepność | opór [m/s²] | limit prędkości |
|---|---|---|---|
| asphalt | 1.00 | 0.4 | 100% |
| kerb | 0.90 | 1.2 | 95% |
| wet | 0.70 | 0.5 | 100% |
| gravel | 0.55 | 4.0 | 70% |
| grass | 0.50 | 2.0 | 80% |
| sand | 0.40 | 8.0 | 45% |
| mud | 0.35 | 7.0 | 50% |
| ice | 0.12 | 0.3 | 100% |
| dirt | 0.60 | 3.5 | 75% |

Przyczepność wpływa na: przyspieszanie, hamowanie, skręcanie i siłę boczną opon (poślizg).
Nawierzchnia jest liczona jako średnia z czterech kół, więc wjazd jedną stroną na lód/żwir
działa naturalnie. Nową nawierzchnię dodajesz jedną linijką:

```python
from racesim import surfaces
surfaces.register_surface("snow", (235, 240, 245), grip=0.3, drag=2.5, speed_factor=0.8, id=10)
```

### „Czucie” jazdy (stałe fizyki)

Najważniejsze pokrętła w `PhysicsConfig` (`racesim/car.py`), każde można też zmienić z linii poleceń (`--set`):
`g_long` (limit hamowania/napędu, m/s²), `g_lat` (limit siły bocznej – jak ostro auto skręca przy dużej prędkości),
`steer_rate` i `yaw_response` (jak żwawo reaguje na skręt), `slip_allow` (jak łatwo wpada w poślizg przy pełnym skręcie).
`python tools\feel_report.py` wypisuje, ile metrów auto hamuje i jaki ma promień skrętu, więc zmiany widać w liczbach.

## Statystyki auta (`cars/cars.json`)

| pole | znaczenie |
|---|---|
| `max_speed` | prędkość maksymalna na asfalcie [m/s] (55 ≈ 200 km/h) |
| `acceleration` | przyspieszenie startowe [m/s²] |
| `braking` | maksymalne hamowanie [m/s²] |
| `handling` | zwrotność – maks. prędkość kątowa skrętu [rad/s] |
| `grip` | mnożnik przyczepności opon (0.7–1.3) |
| `offroad` | 0–1: ile ze strat na złych nawierzchniach auto „odzyskuje” (rajdówka ≈ 0.9) |
| `mass` | masa [kg] – tylko do zderzeń (ciężkie auto spycha lekkie); nie wchodzi do obserwacji modelu |

Dodanie nowej statystyki: pole w `CarStats`, użycie w `Car.update`, wpis do `CarStats.vector()`
(wtedy trafia też do obserwacji modelu).

## Zderzenia aut (`racesim/collision.py`)

* Auta to prostokąty (`length` × `width`). Wykrywanie: test osi rozdzielających (SAT), z głębokością wnikania i normalną.
* Rozwiązanie: rozsunięcie proporcjonalne do mas + impuls w punkcie styku (odbicie `car_restitution`,
  tarcie `car_friction`). Uderzenie poza środkiem masy zakręca auto (`CarState.spin`, wygasa z `spin_damping`).
* `Race(..., collisions=True)`; `race.pop_contacts()` oddaje listę `(x, y, siła)` – używa jej renderer do iskier.
* `Car.bumps` liczy kroki fizyki w kontakcie (długi kontakt = auta się „pchają”), `Car.crashes` – uderzenia w ścianę.
* `HeuristicDriver` widzi inne auta: omija wolniejsze przed sobą (przesuwa tor w bok) i zwalnia, gdy nie ma jak.
* Model uczony (`--model`) **nie widzi** innych aut (obserwacja bez zmian, żeby stary model dalej działał), więc
  jeździ „ślepo” i częściej się z innymi zderza. Dodanie czujników przeciwników = nowa obserwacja = ponowny trening.

## Format toru

```json
{
  "name": "...", "width": 14.0, "base_surface": "asphalt",
  "control_points": [[0,-110], [90,-120], ...],          // zamknięta pętla (splajn Catmull-Rom)
  "runoff": [{"surface": "kerb", "width": 1.2}, {"surface": "grass", "width": 6.0}],
  "zones":  [{"surface": "ice", "from": 0.33, "to": 0.39, "lateral": [-1, 0.2]}]
}
```

`shortcuts` (opcjonalnie) wycinają w ścianie korytarz z `dirt` po prostej między dwoma punktami toru:
`{"from": 0.31, "to": 0.51, "width": 6.0, "surface": "dirt"}` (ułamki długości okrążenia). Skraca drogę o kilkadziesiąt metrów,
ale jest wąski, ma lejkowate wloty i gorszą przyczepność, więc wymaga ryzyka. Postęp na torze rośnie w nim płynnie (liniowo
od zjazdu z jezdni do powrotu na nią, razem tyle co droga naokoło), więc skrót opłaca się tylko oszczędnością czasu.
Generator torów (`random_track`) dobiera skróty automatycznie i **kalibruje je pomiarem**: kierowca-nauczyciel
(`ShortcutDriver`) jedzie skrótem i drogą, a zysk (liczony razem z włączeniem się do ruchu po wyjeździe) musi mieścić się
w oknie `calibrate.GAIN_RANGE` (0,5–1,7 s, ok. 1–3% okrążenia) bez uderzeń. Zysk zależy głównie od oszczędności dystansu, więc gdy wersja z `dirt` daje za dużo, generator próbuje gorszej nawierzchni `rough` (grip 0,5, opór 6, limit 50%); skrót ma być opłacalny, ale nie gwarantować wygranej. Wyniki są w `tracks/.sc_cache`. Tabela zysków: `python tools\calibrate_shortcuts.py`.
Wjazd w trawę z dużą prędkością zabiera ją powoli (opór 2 m/s² + łagodne dochodzenie do limitu; `over_speed_decel`).

`runoff` to pasy za krawędzią jezdni (od wewnątrz na zewnątrz); za ostatnim jest ściana.
`zones` nadpisują nawierzchnię jezdni na odcinku `from`–`to` (ułamek długości okrążenia),
`lateral` zawęża strefę w poprzek (−1 prawa krawędź, +1 lewa). Nowe „atrakcje” (pola
przyspieszenia, kałuże oleju, zmienna pogoda) najłatwiej dodać jako nowe typy stref albo
nowe nawierzchnie z dodatkowymi parametrami w `Surface.extra`.

## Uczenie ze wzmocnieniem

- **Akcja**: `[skręt, gaz]` w [−1, 1] (gaz < 0 = hamulec, a przy staniu – wsteczny). Decyzja co 3 kroki fizyki (20 Hz).
- **Obserwacja (52 liczby w nowych modelach; 30 w starym `demo_driver.npz`)**: 9 promieni do ściany, prędkość wzdłużna i boczna, obrót, kierownica,
  błąd kierunku względem toru, położenie w poprzek jezdni, przyczepność pod autem i 3 punkty przed nim,
  krzywizna toru z wyprzedzeniem (4 punkty), statystyki auta (6 liczb – dzięki nim jeden model może jeździć różnymi autami); w nowych modelach dodatkowo masa auta i
  3 najbliższych przeciwników (czy są, wzdłuż/bok, prędkość względna, kąt, stosunek mas).
- **Nagroda**: postęp wzdłuż toru, kara za wyjazd z jezdni i uderzenie, premia za okrążenie (`RewardConfig`).
- Epizod kończy się po uderzeniu w ścianę, po ukończeniu okrążeń lub gdy auto długo nie robi postępu.

```powershell
pip install -r requirements-train.txt
python train_ppo.py --timesteps 2000000 --envs 8 --out models\driver_balanced
python train_ppo.py --randomize-cars --timesteps 4000000 --out models\driver_any_car
python play.py --model models\driver_balanced.npz     # AI z twojego modelu jeździ w grze
```

Wynik drugiego treningu (`models/demo_driver.npz`, nowa fizyka „arcade”, 1,5 mln kroków, 35 min na 2 rdzeniach, 12 torów,
jeden model dla wszystkich aut): wypróbuj `python play.py --model models\demo_driver.npz`. Na torach, których model nie widział,
`kart`, `rally` i `heavy` jeżdżą czysto (0 uderzeń) i ok. 25–30% szybciej niż kierowca heurystyczny, `balanced` prawie czysto
(2–3 uderzenia na 2 okrążenia). Szybkie auta o słabszej przyczepności (`rocket`, `drifter`) nadal często uderzają w ściany
(kilkanaście–kilkadziesiąt razy na 2 okrążenia) i ścinają zakręty. To naturalny następny krok do poprawy: dłuższy trening,
osobne modele dla skrajnych aut albo kara zależna od prędkości przy uderzeniu.

Model to MLP 30→64→64→2 (~6 tys. parametrów). Trenuj na CPU: tak mała sieć nie skorzysta z RTX 4090,
za to przyspiesza wiele równoległych środowisk (`--envs` ≈ liczba rdzeni). GPU przyda się dopiero przy
modelach językowych (kolejny etap projektu).

## Charaktery kierowców i turniej

Trzy typy aut (`cars/cars.json`): `fast` (+5% prędkości, +10% przyspieszenia, mniej zwrotny, lekki, słaby poza asfaltem),
`standard`, `heavy` (wolniejszy, ciężki, dobry na każdej nawierzchni, spycha rywali). Stare auta: `cars/cars_legacy.json`.

Charaktery to różne nagrody (`racesim/characters.py`): `average` (czas + lekka kara za kolizje), `clean` (kary za ścianę,
pobocze i kontakt), `racer` (pozycja, wyprzedzanie, blokowanie linii), `risky` (prawie bez kar za pobocze i ścianę, nagroda
za zajeżdżanie drogi, spychanie i wyprzedzanie po kontakcie). Cały cykl treningowy: `train_all.ps1`.
Ocena: `python tools\tournament.py --models average=models\average2.npz clean=models\clean.npz ...`.
Gra z konkretnymi modelami: `python play.py --ai fast@models\clean.npz,heavy@models\risky.npz`.
Kierowcy-modele mają „siatkę bezpieczeństwa” (cofanie, gdy utkną), bo sieć nie była uczona cofania.

## Skróty i uczenie przez naśladowanie (BC) + PPO

Cel: model sam ma zdecydować, *czy* jechać skrótem (prędkość wjazdu, korek w objeździe, typ auta), a nie dostać regułę.
Obserwacja ma 61 liczb (m.in. 9 o skrócie: odległość i kąt wjazdu, oszczędność, „jestem w korytarzu”, liczba aut w objeździe
i ich prędkość).

1. `python tools\make_demos.py --branch 700 --general 200 --tracks 16 --out data\demos.npz --procs 4`
   - *jazda ogólna*: nauczyciel jedzie okrążenia z szumem (DART: sieć uczy się wracać na tor),
   - *decyzje*: w losowej sytuacji przed skrótem nauczyciel jedzie dwa razy (skrótem i drogą); zapisujemy wariant lepszy
     (koszt = czas + 4 s za uderzenie w ścianę + 0,15 s za kontakt z autem). Nikt nie koduje reguły „kiedy skrót”.
2. `python tools\bc_train.py --demos data\demos.npz --out models\bc150 --epochs 150 --lr 2e-3` – sieć 96-96 naśladuje nauczyciela
   (zapis jako model SB3, gotowy do dostrajania).
3. `python train_ppo.py --character risky --init models\bc150.zip --freeze-actor 100000 --bc-demos data\demos.npz ...`
   – PPO dostraja model nagrodami charakteru; przez pierwsze 100 tys. kroków uczy się tylko krytyk (wartość), a opcja
   `--bc-demos` co rollout dokłada kilka kroków naśladowania sytuacji ze skrótem, żeby PPO nie „zapomniało” skrótów.
4. `python tools\shortcut_test.py --model models\risky.npz --n 80` – test decyzji na torach, których nie było w danych:
   czy model wjeżdża w skrót wtedy, gdy nauczyciel uznał go za lepszy, i jaki ma koszt względem nauczyciela.

## Pomysły na dalej

1. Suwaki „charakteru” kierowcy przed wyścigiem (agresywność, skłonność do driftu…) zamiast
   edycji wag – np. jako dodatkowe wejścia modelu uczone z losowanych wartości.
2. Różne modele dla różnych „charakterów” kierowców (inne nagrody: agresywny, ostrożny) i turniej.
   Do tego model powinien zacząć „widzieć” inne auta (dziś ich nie widzi – patrz niżej).
3. Uczenie przez imitację z nagrań ludzkiej jazdy (`HeuristicDriver` jako źródło danych już jest).
4. Więcej atrakcji: pola przyspieszenia, kałuże oleju, pogoda zmieniająca przyczepność, zużycie opon.
5. Eksport sieci do ONNX / C# / C++ do uruchomienia w innym silniku gry.
