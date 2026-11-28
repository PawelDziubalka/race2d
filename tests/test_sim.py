"""Testy symulatora. Uruchom: python -m pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from racesim import (Car, CarStats, Entry, HeuristicDriver, Race, RaceEnv, Track, make_track,
                     random_track, surfaces as S)


class FlatWorld:
    """Płaski świat z jedną nawierzchnią i opcjonalną ścianą po x > wall_x (do testów fizyki)."""

    def __init__(self, surface="asphalt", wall_x=None):
        self.sid = S.get(surface).id
        self.wall_x = wall_x

    def surface_ids(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        ids = np.full(len(pts), self.sid, np.uint8)
        if self.wall_x is not None:
            ids[pts[:, 0] > self.wall_x] = 0
        return ids

    def inward_normal(self, x, y):
        return (-1.0, 0.0)


def drive(car, world, steer, thr, seconds, dt=1 / 60):
    for _ in range(int(seconds / dt)):
        car.update(steer, thr, world, dt)


def new_car(**kw):
    c = Car(CarStats(**kw))
    c.reset(0, 0, 0)
    return c


def test_surface_registry_and_luts():
    lut = S.build_luts()
    assert lut.grip[S.get("ice").id] < lut.grip[S.get("asphalt").id]
    assert lut.grip.shape == (256,) and lut.color.shape == (256, 3)
    assert S.get("wall").id == 0
    with pytest.raises(KeyError):
        S.get("lava")


def test_new_surface_can_be_registered():
    s = S.register_surface("test_oil", (10, 10, 10), grip=0.05, drag=0.1, speed_factor=1.0, id=200)
    assert S.build_luts().grip[200] == pytest.approx(0.05)
    assert S.by_id(200) is s


def test_top_speed_follows_stat():
    for vmax in (40.0, 55.0, 70.0):
        c = new_car(max_speed=vmax)
        drive(c, FlatWorld(), 0.0, 1.0, 40)
        assert 0.93 * vmax < c.state.v_long <= vmax * 1.001


def test_acceleration_stat_matters():
    fast, slow = new_car(acceleration=18), new_car(acceleration=9)
    for c in (fast, slow):
        drive(c, FlatWorld(), 0, 1, 3)
    assert fast.state.v_long > slow.state.v_long * 1.5


@pytest.mark.parametrize("worse", ["ice", "mud", "sand", "gravel", "grass"])
def test_bad_surfaces_slow_acceleration_and_top_speed(worse):
    a, b = new_car(), new_car()
    drive(a, FlatWorld("asphalt"), 0, 1, 5)
    drive(b, FlatWorld(worse), 0, 1, 5)
    assert b.state.v_long < a.state.v_long


def test_braking_distance_grows_on_ice():
    def stop_distance(surface):
        c = new_car()
        c.state.v_long = 40.0
        w = FlatWorld(surface)
        d = 0.0
        for _ in range(60 * 60):
            c.update(0, -1, w, 1 / 60)
            if c.state.v_long < 0.5:
                break
        return c.state.x
    assert stop_distance("ice") > 3 * stop_distance("asphalt")


def test_turning_radius_larger_on_ice_at_speed():
    def heading_change(surface):
        c = new_car()
        c.state.v_long = 30.0
        w = FlatWorld(surface)
        drive(c, w, 1.0, 0.3, 2.0)
        return abs(math.atan2(c.state.y, c.state.x))   # jak daleko skręcił tor jazdy
    assert heading_change("asphalt") > 2 * heading_change("ice")


def test_handling_stat_turns_faster():
    def yaw(handling):
        c = new_car(handling=handling)
        c.state.v_long = 12.0
        drive(c, FlatWorld(), 1.0, 0.0, 1.0)
        return abs(c.state.heading)
    assert yaw(3.0) > yaw(1.6) * 1.3


def test_grip_stat_helps_cornering():
    """Przy dużej prędkości auto z lepszą przyczepnością skręca ciaśniej (większa prędkość kątowa)."""
    def yaw(grip):
        c = new_car(grip=grip)
        c.state.v_long = 35.0
        drive(c, FlatWorld(), 1.0, 0.0, 1.0)
        return c.state.yaw_rate
    assert yaw(1.2) > yaw(0.7) * 1.3


def test_full_lock_at_speed_drifts_on_asphalt_and_understeers_on_ice():
    def run(surface, steer):
        c = new_car()
        c.state.v_long = 30.0
        drive(c, FlatWorld(surface), steer, 0.0, 1.0)
        return c
    mild, hard, ice = run("asphalt", 0.3), run("asphalt", 1.0), run("ice", 1.0)
    assert abs(hard.state.v_lat) > 3 * abs(mild.state.v_lat)      # zbyt mocny skręt = poślizg
    assert abs(hard.state.v_lat) > 0.1 * abs(hard.state.v_long)
    assert abs(ice.state.yaw_rate) < 0.2 * abs(hard.state.yaw_rate)  # na lodzie auto prawie nie skręca


def test_offroad_stat_reduces_penalty():
    a, b = new_car(offroad=0.0), new_car(offroad=1.0)
    for c in (a, b):
        drive(c, FlatWorld("mud"), 0, 1, 10)
    assert b.state.v_long > a.state.v_long * 1.1


def test_wall_stops_car_without_penetration():
    c = new_car()
    w = FlatWorld(wall_x=60.0)
    for _ in range(60 * 10):
        c.update(0, 1, w, 1 / 60)
        assert not (w.surface_ids(c.body_points()[:8]) == 0).any(), "auto wjechało w ścianę"
    assert c.crashes > 0
    assert c.state.x < 60.0


def test_cannot_steer_when_stationary():
    c = new_car()
    drive(c, FlatWorld(), 1.0, 0.0, 2.0)
    assert abs(c.state.heading) < 1e-3


def test_reverse_possible():
    c = new_car()
    drive(c, FlatWorld(), 0, -1, 4)
    assert c.state.v_long < -3


# ------------------------------------------------------------------------- tor
@pytest.fixture(scope="module")
def circuit():
    return Track.from_json(ROOT / "tracks" / "circuit_1.json")


def test_track_geometry(circuit):
    x, y, h = circuit.point_at(0.0)
    assert circuit.surface_name_at(x, y) == "asphalt"
    assert circuit.surface_ids_xy(x + 5000, y) == 0              # poza siatką = ściana
    s, lat, _ = circuit.locate(*circuit.point_at(300.0, 3.0)[:2])
    assert abs(s - 300.0) < 2.0 and abs(lat - 3.0) < 0.6
    # lewa strona = dodatnie lat
    assert circuit.locate(*circuit.point_at(100.0, 5.0)[:2])[1] > 0


def test_track_zones_and_runoff(circuit):
    L = circuit.length
    names = set()
    for f in np.linspace(0, 1, 400, endpoint=False):
        for lat in np.linspace(-circuit.half_width, circuit.half_width, 9):
            x, y, _ = circuit.point_at(f * L, lat * 0.98)
            names.add(circuit.surface_name_at(x, y))
    assert {"asphalt", "ice", "mud", "wet", "sand"} <= names
    x, y, _ = circuit.point_at(10, circuit.half_width + 0.6)
    assert circuit.surface_name_at(x, y) == "kerb"
    x, y, _ = circuit.point_at(10, circuit.half_width + 4.0)
    assert circuit.surface_name_at(x, y) == "grass"
    x, y, _ = circuit.point_at(10, circuit.half_width + 9.0)
    assert circuit.surface_name_at(x, y) == "gravel"
    x, y, _ = circuit.point_at(10, circuit.half_width + 30.0)
    assert circuit.surface_name_at(x, y) == "wall"


def test_rays(circuit):
    x, y, h = circuit.point_at(50.0)
    d = circuit.cast_rays(x, y, h, [0.0, math.pi / 2, -math.pi / 2], max_range=60.0)
    assert d[0] > 20                         # prosto - daleko
    assert d[1] < 30 and d[2] < 30           # na boki - ściana blisko
    r = circuit.cast_rays(x, y, h, [math.pi / 2], 60.0, target="road")
    assert r[0] == pytest.approx(circuit.half_width, abs=1.0)


def test_random_tracks_are_valid_and_buildable():
    for seed in range(4):
        spec = random_track(seed)
        t = Track(spec)
        assert t.length > 500
        assert min(abs(1 / (np.abs(t.cl_curv).max())), 1e9) > t.half_width


# ----------------------------------------------------------------------- env
def test_env_api_and_determinism(circuit):
    from gymnasium.utils.env_checker import check_env
    env = RaceEnv(circuit)
    check_env(env, skip_render_check=True)

    def roll(seed):
        e = RaceEnv(circuit)
        e.reset(seed=seed)
        rng = np.random.default_rng(1)
        tot = 0.0
        for _ in range(150):
            o, r, te, tu, _ = e.step(rng.uniform(-1, 1, 2))
            tot += r
            if te or tu:
                break
        return tot, o
    a, b = roll(7), roll(7)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])


def test_env_rewards_progress_and_penalizes_crash(circuit):
    env = RaceEnv(circuit, random_start=False)
    env.reset(seed=0, options={"start_s": 5.0})
    total = 0.0
    for _ in range(60):
        _, r, te, tu, info = env.step([0.0, 1.0])
        total += r
        if te or tu:
            break
    assert info["progress"] > 20 and total > 0
    env.reset(seed=0, options={"start_s": 5.0})
    crashed = False
    for _ in range(400):
        _, r, te, tu, info = env.step([1.0, 1.0])       # pełny skręt w lewo - ściana
        if info["crashed"]:
            crashed = True
            assert r < 0 and te
            break
    assert crashed


# --------------------------------------------------------------------- kierowca
def test_heuristic_driver_finishes_laps(circuit):
    entries = [Entry(CarStats(), HeuristicDriver(skill=0.85, seed=1), label="a"),
               Entry(CarStats(name="kart", max_speed=44, handling=3.0, grip=1.15),
                     HeuristicDriver(skill=0.85, seed=2), label="b")]
    race = Race(circuit, entries, laps=1)
    while race.time < 200 and not all(e.finish_time for e in entries):
        race.step()
    for e in entries:
        assert e.finish_time is not None, f"{e.label} nie ukończył okrążenia"
        assert e.car.crashes <= 2


def test_ai_is_slower_on_bad_surface():
    """Ten sam kierowca/auto: tor z lodem i błotem jest wolniejszy niż czysty asfalt."""
    base = random_track(3, n_zones=0)
    icy = dict(base, zones=[{"surface": "ice", "from": 0.0, "to": 0.5, "lateral": [-1, 1]}])

    def lap_time(spec):
        t = Track(spec)
        e = Entry(CarStats(), HeuristicDriver(skill=0.85, seed=1))
        race = Race(t, [e], laps=1)
        while race.time < 400 and e.finish_time is None:
            race.step()
        return e.finish_time or 1e9
    assert lap_time(icy) > lap_time(base) * 1.05


# ------------------------------------------------------------ „czucie” i start
def test_braking_and_cornering_feel_on_asphalt():
    """Auto 'standard' na asfalcie: ostre hamowanie i skręt (progi pilnują, żeby nie wróciła „ślamazarność”)."""
    c = new_car()
    c.state.v_long = 100 / 3.6
    w = FlatWorld()
    while c.state.v_long > 0.5:
        c.update(0, -1, w, 1 / 60)
    assert c.state.x < 15.0                     # 100 km/h -> 0 na mniej niż 15 m

    c = new_car()
    v0 = 120 / 3.6
    c.state.v_long = v0
    for _ in range(180):
        c.update(1.0, 0.0, w, 1 / 60)
        c.state.v_long = v0
    assert v0 * c.state.yaw_rate / 9.81 > 3.0   # przy 120 km/h ponad 3 g bocznych
    assert v0 / c.state.yaw_rate < 40.0         # promień poniżej 40 m


def test_physics_overrides():
    from racesim import physics_from_overrides
    ph = physics_from_overrides(["g_lat=50", "steer_rate=12"])
    assert ph.g_lat == 50 and ph.steer_rate == 12
    with pytest.raises(ValueError):
        physics_from_overrides(["nie_ma_takiego=1"])


def test_ai_cars_do_not_reverse_at_start(circuit):
    """Regresja: kierowcy zaczynali od cofania, bo licznik „utknął” liczył też czas odliczania."""
    entries = [Entry(CarStats(), HeuristicDriver(seed=i), label=str(i)) for i in range(4)]
    race = Race(circuit, entries, laps=1)
    while race.time < 2.0:               # 3 s odliczania + 2 s jazdy
        race.step()
    assert all(e.car.state.v_long > 3.0 for e in entries)
    assert all(e.car.state.v_long > -0.1 for e in entries)
    assert min(e.car.crashes for e in entries) == 0


def test_cars_stand_still_during_countdown(circuit):
    entries = [Entry(CarStats(), HeuristicDriver(seed=1))]
    race = Race(circuit, entries, laps=1)
    for _ in range(int(2.5 * 60)):
        race.step()
    assert abs(entries[0].car.state.v_long) < 1e-6 and race.time < 0


def test_cars_slow_down_after_finish_without_hitting_wall(circuit):
    entries = [Entry(CarStats(), HeuristicDriver(seed=1), label="a"),
               Entry(CarStats(name="rocket", max_speed=68, acceleration=17, handling=1.7, grip=0.9),
                     HeuristicDriver(seed=2), label="b")]
    race = Race(circuit, entries, laps=1)
    while race.time < 200 and not all(e.finish_time for e in entries):
        race.step()
    t_end = race.time + 25.0
    while race.time < t_end:
        race.step()
    for e in entries:
        assert e.car.speed < 1.0, f"{e.label} nie zatrzymał się po mecie"
        assert e.car.crashes == 0, f"{e.label} uderzył w ścianę po mecie"


# ------------------------------------------------------------------------------ zderzenia
from racesim import collision  # noqa: E402


def two_cars(xb=4.0, yb=0.0, hb=math.pi, va=20.0, vb=20.0, ma=1200.0, mb=1200.0):
    a = Car(CarStats(mass=ma)); a.reset(0, 0, 0.0); a.state.v_long = va
    b = Car(CarStats(mass=mb)); b.reset(xb, yb, hb); b.state.v_long = vb
    return a, b


def test_no_overlap_means_no_contact():
    a, b = two_cars(xb=20.0)
    assert collision.overlap(a, b) is None
    assert collision.resolve_pair(a, b) == 0.0


def test_head_on_equal_cars_bounce_back_and_keep_momentum():
    a, b = two_cars()
    f = collision.resolve_pair(a, b)
    assert f == pytest.approx(40.0, rel=1e-3)
    # pęd (suma prędkości świata) zachowany: oba miały +-20, teraz oba jadą do tyłu wolniej
    assert a.state.v_long < 0 and b.state.v_long < 0
    assert abs(a.state.spin) < 1e-6
    assert a.bumps == 1 and b.bumps == 1


def test_heavy_car_pushes_light_car():
    light, heavy = two_cars(ma=600.0, mb=2000.0, va=20.0, vb=0.0, hb=math.pi)
    # lekkie wjeżdża w stojące ciężkie
    collision.resolve_pair(light, heavy)
    assert light.state.v_long < 2.0                    # lekkie wyhamowało niemal do zera
    vx, _ = heavy.world_velocity()
    assert 3 < vx < 8                                  # ciężkie ruszyło wolniej (ok. 5.8 m/s)


def test_off_center_hit_creates_spin_and_spin_decays():
    a, b = two_cars(xb=3.9, yb=0.9, hb=math.pi, va=25.0, vb=0.0)
    collision.resolve_pair(a, b)
    assert abs(a.state.spin) > 0.05 or abs(b.state.spin) > 0.05
    world = FlatWorld()
    spin0 = abs(b.state.spin)
    for _ in range(120):
        b.update(0.0, 0.0, world, 1 / 60)
    assert abs(b.state.spin) < 0.2 * max(spin0, 1e-9) + 1e-9


def test_race_collisions_can_be_disabled(circuit):
    def run(flag):
        # dwa auta na tej samej pozycji startowej +- nakładają się od pierwszej klatki
        ents = [Entry(CarStats(), None, "a"), Entry(CarStats(), None, "b")]
        r = Race(circuit, ents, laps=1, collisions=flag)
        x, y, h = circuit.grid_slot(0)
        ents[1].car.reset(x + 1.0 * math.cos(h), y + 1.0 * math.sin(h), h)
        r.time = 0.0                       # po odliczaniu
        ents[0].car.state.v_long = 10.0    # auto z tyłu wjeżdża w to z przodu
        r.step()
        return r.pop_contacts()
    assert run(True) != [] and run(False) == []


def test_ai_race_with_collisions_finishes_without_overlap_or_chaos(circuit):
    import itertools
    names = [("balanced", 1200), ("heavy", 2000), ("kart", 600), ("rocket", 1000)]
    ents = [Entry(CarStats(name=n, mass=m), HeuristicDriver(seed=i), n) for i, (n, m) in enumerate(names)]
    race = Race(circuit, ents, laps=1)
    worst, hits = 0.0, 0
    while race.time < 150 and not race.finished:
        race.step()
        hits += len(race.pop_contacts())
        for a, b in itertools.combinations(ents, 2):
            h = collision.overlap(a.car, b.car)
            if h:
                worst = max(worst, h[0])
    assert race.finished
    assert worst < 0.3, f"auta wnikają w siebie ({worst:.2f} m)"
    assert hits < 600


# ------------------------------------------------------------------ trawa, skróty, spychanie
def test_grass_slows_gently_at_speed():
    """Wjazd w trawę prosto z dużą prędkością nie zabiera jej gwałtownie (pierwsza sekunda: < 4 m/s)."""
    c = new_car()
    c.state.v_long = 45.0
    drive(c, FlatWorld("grass"), 0.0, 1.0, 1.0)
    assert c.state.v_long > 41.0
    drive(c, FlatWorld("grass"), 0.0, 1.0, 3.0)
    assert c.state.v_long > 40.0             # z gazem trzyma limit trawy (~44 m/s dla standardowego auta)


def test_shortcut_is_drivable_and_credited_as_progress():
    spec = random_track(100)
    assert spec["shortcuts"], "generator powinien znaleźć skrót na torze 100"
    tr = Track(spec)
    sc = spec["shortcuts"][0]
    L = tr.length
    a = np.array(tr.point_at(sc["from"] * L)[:2])
    b = np.array(tr.point_at(sc["to"] * L)[:2])
    ab = b - a
    chord = float(np.hypot(*ab))
    arc = ((sc["to"] - sc["from"]) % 1.0) * L
    assert chord < 0.9 * arc
    car = Car(CarStats())
    car.reset(a[0] - 20 * ab[0] / chord, a[1] - 20 * ab[1] / chord, math.atan2(ab[1], ab[0]))
    car.state.v_long = 30.0
    s_prev, total = tr.locate(car.state.x, car.state.y)[0], 0.0
    for _ in range(60 * 14):
        st = car.state
        to = b - np.array([st.x, st.y])
        d = float(np.hypot(*to))
        if d < 8:
            break
        tgt = np.array([st.x, st.y]) + to / d * min(10.0, d)
        err = (math.atan2(tgt[1] - st.y, tgt[0] - st.x) - st.heading + math.pi) % (2 * math.pi) - math.pi
        car.update(max(-1, min(1, 2 * err - 0.35 * st.yaw_rate / 2.2)), 0.5 if st.v_long < 32 else 0.0, tr, 1 / 60)
        s = tr.locate(car.state.x, car.state.y)[0]
        total += (s - s_prev + L / 2) % L - L / 2
        s_prev = s
    assert car.crashes == 0
    assert total > arc - 10                       # skrót zalicza się jako przebyty odcinek toru


def test_shove_rewards_pushing_a_rival_sideways():
    """Boczne uderzenie w jadącego obok rywala (kopnięcie w bok) daje nagrodę za spychanie."""
    from racesim.env import RewardConfig
    env = RaceEnv(Track(random_track(100)), n_opponents=1, laps=1, random_start=True,
                  reward=RewardConfig(shove_bonus=5.0, progress_scale=0.0, offroad_penalty=0.0, crash_penalty=0.0))
    env.reset(seed=1)
    c = env.car.state
    o = env.opps[0]["car"]
    hx, hy = math.cos(c.heading), math.sin(c.heading)
    o.reset(c.x - 1.75 * hy, c.y + 1.75 * hx, c.heading)      # rywal tuż obok z lewej
    o.state.v_long = 25.0
    c.v_long, c.v_lat = 25.0, 3.0                             # jedziemy równo, ale „wjeżdżamy” w bok rywala
    _, r, *_ = env.step(np.array([0.0, 0.0]))
    assert env.car.bumps >= 1 and r > 0.0


def test_progress_is_smooth_inside_shortcut():
    """Postęp w korytarzu rośnie płynnie (bez skoku na końcu): kroki co ~3 m cięciwy dają niewielkie przyrosty s."""
    tr = Track(random_track(100))
    sc = tr.shortcuts[0]
    a, b = sc["a"], sc["b"]
    ab = b - a
    ss = np.array([tr.locate(*(a + ab * t))[0] for t in np.linspace(-0.1, 1.1, 120)])
    d = (np.diff(ss) + tr.length / 2) % tr.length - tr.length / 2
    assert d.max() < 10.0 and d.min() > -1.0
    assert abs(d.sum() - (((sc["s_b"] - sc["s_a"]) % tr.length) + 0.2 * 0)) < 40.0


def test_shortcut_is_calibrated_to_pay_off_a_little():
    """Nauczyciel jedzie skrótem czysto i zyskuje czas względem drogi (w oknie kalibracji)."""
    from racesim import calibrate as C
    spec = random_track(100)
    tr = Track(spec)
    gain, crashes = C.shortcut_gain(tr, tr.shortcuts[0])
    assert crashes == 0
    assert C.GAIN_RANGE[0] - 0.3 <= gain <= C.GAIN_RANGE[1] + 0.3


def test_shortcut_bonus_paid_only_for_clean_pass():
    """Nagroda za skrót (shortcut_bonus * oszczędność) jest wypłacana raz za czyste przejechanie korytarza."""
    from racesim import ShortcutDriver
    from racesim.env import RewardConfig
    tr = Track(random_track(100))
    sc = tr.shortcuts[0]
    totals = []
    for take in (False, True):
        env = RaceEnv(tr, n_opponents=0, terminate_on_crash=False, grid_start_prob=0.0, random_start=True,
                      reward=RewardConfig(progress_scale=0.0, shortcut_bonus=0.1, offroad_penalty=0.0, crash_penalty=0.0))
        env.reset(seed=1, options={"start_s": (sc["s_a"] - 100) % tr.length, "grid": False})
        env.car.state.v_long = 30.0
        drv = ShortcutDriver(take, skill=0.9)
        tot = 0.0
        for _ in range(400):
            st, th = drv.act(env.car, env.track, 0.05, [])
            tot += env.step(np.array([st, th]))[1]
        totals.append(tot)
    assert totals[0] == 0.0
    assert abs(totals[1] - 0.1 * sc["saving"]) < 1e-6
