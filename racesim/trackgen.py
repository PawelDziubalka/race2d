"""Generator losowych torów (do treningu na wielu torach i do szybkiego prototypowania)."""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

from .track import Track, _catmull_rom_closed, _resample_uniform

DEFAULT_RUNOFF = [{"surface": "kerb", "width": 1.2},
                  {"surface": "grass", "width": 6.0},
                  {"surface": "gravel", "width": 3.0}]


def _valid(ctrl: np.ndarray, width: float, runoff_total: float, min_radius: float) -> bool:
    dense = _catmull_rom_closed(ctrl, 30)
    cl, ds = _resample_uniform(dense, 2.0)
    n = len(cl)
    d = np.roll(cl, -1, 0) - np.roll(cl, 1, 0)
    h = np.arctan2(d[:, 1], d[:, 0])
    dh = (np.roll(h, -1) - np.roll(h, 1) + np.pi) % (2 * np.pi) - np.pi
    curv = np.abs(dh) / (2 * ds)
    if curv.max() > 1.0 / min_radius:
        return False
    # odległość między odległymi (po łuku) fragmentami toru
    dist = np.hypot(cl[:, None, 0] - cl[None, :, 0], cl[:, None, 1] - cl[None, :, 1])
    idx = np.arange(n)
    arc = np.abs(idx[:, None] - idx[None, :])
    arc = np.minimum(arc, n - arc) * ds
    far = arc > 4 * (width + runoff_total)
    need = width + 2 * runoff_total * 0.8 + 6.0
    return bool((dist[far] > need).all())


def random_track(seed: int = 0, n_points: int = 28, radius: float = 150.0, width: float = 14.0,
                 n_zones: int = 3, zone_surfaces=("ice", "mud", "wet", "sand", "gravel"),
                 runoff=None, min_radius: Optional[float] = None, name: Optional[str] = None,
                 complexity: float = 1.0, n_shortcuts: int = 2) -> dict:
    """Zwraca specyfikację toru (dict gotowy do ``Track(spec)`` / zapisu do JSON).

    Kształt: okrąg z losowymi zaburzeniami niskich harmonicznych (gładki z założenia),
    walidowany pod kątem minimalnego promienia łuku i odległości między odległymi odcinkami.
    ``complexity`` > 1 = bardziej powyginany tor.
    """
    rng = np.random.default_rng(seed)
    runoff = runoff or DEFAULT_RUNOFF
    run_total = sum(b["width"] for b in runoff)
    min_radius = min_radius or (width / 2 + run_total * 0.5 + 14.0)
    theta = np.arange(n_points) * 2 * np.pi / n_points
    for attempt in range(600):
        r = np.ones(n_points)
        for k in range(2, 7):
            amp = rng.uniform(0.0, 0.34) * complexity / (k - 0.5)
            r += amp * np.cos(k * theta + rng.uniform(0, 2 * np.pi))
        r = np.clip(r, 0.35, None) * radius
        # lekko spłaszczony / wydłużony
        sx, sy = rng.uniform(0.8, 1.35), rng.uniform(0.7, 1.05)
        ctrl = np.stack([sx * r * np.cos(theta), sy * r * np.sin(theta)], axis=1)
        if _valid(ctrl, width, run_total, min_radius):
            break
    else:
        raise RuntimeError("nie udało się wygenerować toru - zmniejsz complexity albo zwiększ radius")
    zones = []
    for k in range(n_zones):
        start = (k + rng.uniform(0.15, 0.6)) / max(n_zones, 1)
        length = rng.uniform(0.03, 0.06)
        lat = [-1.0, 1.0] if rng.random() < 0.6 else ([-1.0, 0.1] if rng.random() < 0.5 else [-0.1, 1.0])
        zones.append({"surface": str(rng.choice(zone_surfaces)), "from": round(start % 1.0, 4),
                      "to": round((start + length) % 1.0, 4), "lateral": lat})
    spec = {
        "name": name or f"random_{seed}",
        "control_points": [[round(float(x), 2), round(float(y), 2)] for x, y in ctrl],
        "width": width, "base_surface": "asphalt", "runoff": runoff, "zones": zones,
    }
    if n_shortcuts:
        spec["shortcuts"] = calibrated_shortcuts(spec, n_shortcuts, seed)
    return spec


def calibrated_shortcuts(spec: dict, n: int, seed: int, gain_range=None, tries: int = 8) -> list:
    """Wybiera skróty, które się opłacają, ale nie za bardzo (zysk dla auta standardowego w ``gain_range`` s).

    Mierzy zysk kierowcą-nauczycielem na pustym torze (patrz ``calibrate.py``). Wynik trafia do pamięci podręcznej
    (``tracks/.sc_cache``), bo pomiar trwa kilka sekund na tor.
    """
    import json as _json
    from . import calibrate as C
    gain_range = gain_range or C.GAIN_RANGE
    tag = f"n{n}_g{gain_range[0]}-{gain_range[1]}"
    path = C.cache_path(seed, tag)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return _json.load(f)
    except (OSError, ValueError):
        pass
    base = Track(spec)
    cands = find_shortcuts(base, n=tries, min_saving=40.0, seed=seed, unique=False)
    chosen = []
    stats = C.standard_stats()
    for sc0 in cands:
        ok = False
        for surf in ("dirt", "rough"):          # im większa oszczędność, tym gorsza nawierzchnia
            sc = {**sc0, "surface": surf}
            t = Track({**spec, "shortcuts": [sc]})
            gain, crashes = C.shortcut_gain(t, t.shortcuts[0], stats)
            if gain == gain and gain_range[0] <= gain <= gain_range[1] and crashes == 0:
                ok = True
                break
        if ok:
            span = lambda c: {(int(c["from"] * 200) + k) % 200 for k in range(-4, int(((c["to"] - c["from"]) % 1.0) * 200) + 5)}
            if any(span(sc) & span(o) for o in chosen):
                continue
            chosen.append({**sc, "gain": round(float(gain), 2)})
            if len(chosen) >= n:
                break
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            _json.dump(chosen, f)
        os.replace(tmp, path)
    except OSError:
        pass
    return chosen


def find_shortcuts(track: Track, n: int = 1, width: float = 8.0, min_saving: float = 35.0,
                   seed: int = 0, unique: bool = True, max_saving: float = 1e9) -> list:
    """Szuka miejsc, gdzie prosty korytarz przez ścianę skraca drogę (zakręt, nawrotka).

    Warunki: odcinek łuku 80..230 m (do 30% okrążenia), cięciwa >= 45 m i <= 85% łuku, cięciwa przechodzi tylko
    przez ścianę (poza końcami), a kąt wjazdu/wyjazdu względem toru < 55 stopni (da się wjechać bez nawrotu).
    Zwraca listę wpisów do ``spec["shortcuts"]``.
    """
    L = track.length
    step = 5.0
    ns = int(L // step)
    pts = track.points_at(np.arange(ns) * step)
    head = track.cl_heading[(np.arange(ns) * step / track.ds).astype(int) % track.n_cl]
    arc_max = min(320.0, 0.4 * L)
    cands = []
    for i in range(ns):
        for gap in range(int(80 / step), int(arc_max / step) + 1):
            j = (i + gap) % ns
            arc = gap * step
            ab = pts[j] - pts[i]
            chord = float(np.hypot(*ab))
            if chord < 45.0 or chord > 0.85 * arc or arc - chord < min_saving:
                continue
            ang = math.atan2(ab[1], ab[0])
            da = abs((ang - head[i] + math.pi) % (2 * math.pi) - math.pi)
            db = abs((ang - head[j] + math.pi) % (2 * math.pi) - math.pi)
            if da > math.radians(48) or db > math.radians(48):
                continue
            t = np.arange(0.0, chord, 1.5)
            u = ab / chord
            nrm = np.array([-u[1], u[0]])
            q = pts[i][None, :] + t[:, None] * u[None, :]
            wall = track.surface_ids(q) == 0
            w_idx = np.flatnonzero(wall)
            if len(w_idx) < 10 or (w_idx[-1] - w_idx[0] + 1) != len(w_idx):
                continue                                   # ściana ma być jednym ciągłym odcinkiem w środku
            ok = True
            for off in (-width / 2 - 1.5, width / 2 + 1.5):
                qs = q[w_idx[0] + 2:w_idx[-1] - 1] + off * nrm[None, :]
                if (track.surface_ids(qs) != 0).any():
                    ok = False
                    break
            if ok:
                cands.append((arc - chord, i, j))
    cands.sort(reverse=True)
    if not unique:                                      # warianty do kalibracji: od największej oszczędności, bez kopii
        out, firsts = [], []
        for saving, i, j in cands:
            if saving > max_saving:
                continue
            if any(min((i - k) % ns, (k - i) % ns) < 8 for k in firsts):
                continue
            firsts.append(i)
            out.append({"from": float(round(i * step / L, 4)), "to": float(round(j * step / L, 4)),
                        "width": width, "surface": "dirt"})
            if len(out) >= n:
                break
        return out
    chosen, used = [], []
    for saving, i, j in cands:
        span = [(i + k) % ns for k in range(((j - i) % ns) + 1)]
        if any(k in used for k in span):
            continue
        chosen.append({"from": float(round(i * step / L, 4)), "to": float(round(j * step / L, 4)), "width": width,
                       "surface": "dirt"})
        used.extend(span)
        used.extend(((i - k) % ns for k in range(1, 8)))
        used.extend(((j + k) % ns for k in range(1, 8)))
        if len(chosen) >= n:
            break
    return chosen


def make_track(seed: int = 0, **kw) -> Track:
    return Track(random_track(seed, **kw))


def pick_seeds(start: int, n_with: int, n_without: int, max_scan: int = 400):
    """Seedy torów: ``n_with`` ze skrótem i ``n_without`` bez (skanuje kolejne seedy od ``start``).

    Skróty są kalibrowane przy pierwszym użyciu seeda (ok. 2 s) i zapamiętywane.
    """
    with_sc, without = [], []
    for s in range(start, start + max_scan):
        if len(with_sc) >= n_with and len(without) >= n_without:
            break
        has = bool(random_track(s).get("shortcuts"))
        if has and len(with_sc) < n_with:
            with_sc.append(s)
        elif not has and len(without) < n_without:
            without.append(s)
    return with_sc, without
