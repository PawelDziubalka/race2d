"""Tor wyścigowy.

Tor opisuje plik JSON (patrz ``tracks/*.json``):

    {
      "name": "...",
      "control_points": [[x, y], ...],      # zamknięta pętla, wygładzana splajnem Catmull-Rom
      "width": 14.0,                        # szerokość jezdni [m]
      "base_surface": "asphalt",
      "runoff": [{"surface": "kerb", "width": 1.2},      # pasy za krawędzią jezdni,
                 {"surface": "grass", "width": 7.0}],    # potem ściana
      "runoff_left" / "runoff_right": [...],             # opcjonalnie osobno dla stron
      "zones": [{"surface": "ice", "from": 0.30, "to": 0.36,   # ułamek długości okrążenia
                 "lateral": [-1, 1]}]                           # -1 = prawa krawędź, +1 = lewa
    }

Przy wczytaniu tor jest „rasteryzowany” do siatki (domyślnie 0.5 m/komórkę):
dla każdej komórki zapamiętujemy nawierzchnię, strefę (jezdnia/pobocze/ściana),
indeks najbliższego punktu linii środkowej i odległość boczną od niej. Dzięki temu
zapytania (nawierzchnia pod kołem, promienie, postęp na torze) to zwykłe
indeksowanie tablic numpy - wystarczająco szybko na wiele aut i na trening RL.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from . import surfaces as S


def _catmull_rom_closed(pts: np.ndarray, samples_per_seg: int = 40) -> np.ndarray:
    n = len(pts)
    out = []
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.concatenate(out, axis=0)


def _resample_uniform(poly: np.ndarray, ds: float) -> Tuple[np.ndarray, float]:
    """Resampling zamkniętej łamanej do równych odstępów łuku. Zwraca (punkty, faktyczne ds)."""
    closed = np.vstack([poly, poly[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    n = max(8, int(round(total / ds)))
    s = np.linspace(0.0, total, n, endpoint=False)
    return np.stack([np.interp(s, cum, closed[:, 0]), np.interp(s, cum, closed[:, 1])], axis=1), total / n


def _wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Track:
    def __init__(self, spec: dict, resolution: float = 0.5, centerline_ds: float = 1.0):
        self.spec = spec
        self.name = spec.get("name", "track")
        self.res = float(resolution)
        self.half_width = float(spec["width"]) / 2.0
        self.luts = S.build_luts()
        self._build_centerline(np.asarray(spec["control_points"], float), centerline_ds)
        self._rasterize()

    # ------------------------------------------------------------------ wczytywanie
    @classmethod
    def from_json(cls, path: str | Path, **kw) -> "Track":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f), **kw)

    def to_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.spec, f, indent=2, ensure_ascii=False)

    # ----------------------------------------------------------------- linia środkowa
    def _build_centerline(self, ctrl: np.ndarray, ds: float) -> None:
        dense = _catmull_rom_closed(ctrl)
        self.cl, self.ds = _resample_uniform(dense, ds)
        n = len(self.cl)
        self.n_cl = n
        self.length = self.ds * n
        d = np.roll(self.cl, -1, axis=0) - np.roll(self.cl, 1, axis=0)
        self.cl_heading = np.arctan2(d[:, 1], d[:, 0])
        self.cl_tangent = np.stack([np.cos(self.cl_heading), np.sin(self.cl_heading)], axis=1)
        dh = _wrap_angle(np.roll(self.cl_heading, -1) - np.roll(self.cl_heading, 1)) / (2 * self.ds)
        k = max(1, int(round(6.0 / self.ds)))            # wygładzenie ~6 m
        ker = np.ones(2 * k + 1) / (2 * k + 1)
        ext = np.concatenate([dh[-k:], dh, dh[:k]])
        self.cl_curv = np.convolve(ext, ker, mode="valid")  # krzywizna znakowana: + = w lewo
        self.cl_tree = cKDTree(self.cl)
        self._clx, self._cly, self._clh = self.cl[:, 0].tolist(), self.cl[:, 1].tolist(), self.cl_heading.tolist()
        # Kierunek jazdy: dodatnia odległość boczna = lewa strona.

    # ------------------------------------------------------------------ rasteryzacja
    def _bands(self, side: str) -> List[Tuple[float, str]]:
        key = "runoff_left" if side == "left" else "runoff_right"
        bands = self.spec.get(key, self.spec.get("runoff", [{"surface": "grass", "width": 8.0}]))
        out, acc = [], 0.0
        for b in bands:
            acc += float(b["width"])
            out.append((acc, b["surface"]))
        return out

    def _rasterize(self) -> None:
        spec, res, hw = self.spec, self.res, self.half_width
        left_b, right_b = self._bands("left"), self._bands("right")
        margin = 6.0
        reach = hw + max(left_b[-1][0] if left_b else 0, right_b[-1][0] if right_b else 0) + margin
        self.x0 = float(self.cl[:, 0].min() - reach)
        self.y0 = float(self.cl[:, 1].min() - reach)
        x1 = float(self.cl[:, 0].max() + reach)
        y1 = float(self.cl[:, 1].max() + reach)
        self.W = int(math.ceil((x1 - self.x0) / res))
        self.H = int(math.ceil((y1 - self.y0) / res))

        gx = self.x0 + (np.arange(self.W) + 0.5) * res
        gy = self.y0 + (np.arange(self.H) + 0.5) * res
        cells = np.stack(np.meshgrid(gx, gy, indexing="ij"), axis=-1).reshape(-1, 2)
        dist, idx = self.cl_tree.query(cells, workers=-1)
        t = self.cl_tangent[idx]
        rel = cells - self.cl[idx]
        sign = np.sign(t[:, 0] * rel[:, 1] - t[:, 1] * rel[:, 0])
        sign[sign == 0] = 1.0
        lat = (sign * dist).astype(np.float32)

        surf = np.zeros(len(cells), np.uint8)               # 0 = ściana
        zone = np.zeros(len(cells), np.uint8)
        base = S.get(spec.get("base_surface", "asphalt")).id
        road = np.abs(lat) <= hw
        surf[road] = base
        zone[road] = S.ROAD_ZONE
        for side_sign, bands in ((+1.0, left_b), (-1.0, right_b)):
            d_out = side_sign * lat - hw                    # odległość od krawędzi jezdni na danej stronie
            prev = 0.0
            for end, name in bands:
                m = (d_out > prev) & (d_out <= end)
                surf[m] = S.get(name).id
                zone[m] = S.RUNOFF_ZONE
                prev = end

        # strefy nawierzchni na jezdni (późniejsze nadpisują wcześniejsze)
        prog_frac = (idx * self.ds / self.length).astype(np.float32)
        f_lat = lat / hw
        for z in spec.get("zones", []):
            a, b = float(z["from"]) % 1.0, float(z["to"]) % 1.0
            in_s = (prog_frac >= a) & (prog_frac < b) if a <= b else (prog_frac >= a) | (prog_frac < b)
            lo, hi = z.get("lateral", [-1.0, 1.0])
            m = road & in_s & (f_lat >= lo) & (f_lat <= hi)
            surf[m] = S.get(z["surface"]).id

        shape = (self.W, self.H)
        self.surf = surf.reshape(shape)
        self.zone = zone.reshape(shape)
        self.nidx = idx.astype(np.int32).reshape(shape)
        self.lat = lat.reshape(shape)
        self._carve_shortcuts(gx, gy)

    def _carve_shortcuts(self, gx: np.ndarray, gy: np.ndarray) -> None:
        """Skróty: korytarze (domyślnie z ``dirt``) wycięte w ścianie po prostej między dwoma punktami toru.

        Wpis w specyfikacji: {"from": 0.12, "to": 0.31, "width": 6.0, "surface": "dirt"} (ułamki długości okrążenia).
        Postęp (``locate``) „przeskakuje” na końcu korytarza, więc skrót liczy się jako przebyty odcinek toru.
        Wewnątrz korytarza normalna ściany liczona jest z gradientu maski (a nie względem linii środkowej).
        """
        self._sc_mask = None
        self._sc_cell = None                     # komórki korytarzy skrótów (bez jezdni) - do czujnika „jestem w skrócie”
        self.shortcuts = []                      # opis skrótów dla sensorów: s wjazdu/wyjazdu, punkty, oszczędność
        scs = self.spec.get("shortcuts", [])
        if not scs:
            return
        from scipy.ndimage import uniform_filter
        near = np.zeros((self.W, self.H), bool)
        sc_cell = np.zeros((self.W, self.H), bool)
        for sc in scs:
            a = np.array(self.point_at(float(sc["from"]) * self.length)[:2])
            b = np.array(self.point_at(float(sc["to"]) * self.length)[:2])
            half0 = float(sc.get("width", 8.0)) / 2.0
            flare, flare_len = float(sc.get("flare", 5.0)), float(sc.get("flare_len", 18.0))
            ab = b - a
            arc = ((float(sc["to"]) - float(sc["from"])) % 1.0) * self.length
            self.shortcuts.append({"s_a": float(sc["from"]) * self.length, "s_b": float(sc["to"]) * self.length,
                                   "a": a, "b": b, "heading": math.atan2(ab[1], ab[0]),
                                   "mouth": a + ab / max(float(np.hypot(*ab)), 1e-6) * 20.0,   # umowny „wjazd” w korytarz
                                   "arc": arc, "chord": float(np.hypot(*ab)),
                                   "saving": arc - float(np.hypot(*ab))})
            L2 = float(ab @ ab)
            px, py = gx[:, None] - a[0], gy[None, :] - a[1]
            u = np.clip((px * ab[0] + py * ab[1]) / L2, 0.0, 1.0)
            d = np.hypot(px - u * ab[0], py - u * ab[1])
            clen = math.sqrt(L2)
            e_end = np.minimum(u, 1.0 - u) * clen                      # odległość od najbliższego końca cięciwy [m]
            half = half0 + flare * np.clip(1.0 - e_end / flare_len, 0.0, 1.0)   # rozszerzone („lejek”) wloty
            # Płynny postęp w skrócie: między miejscem, gdzie cięciwa opuszcza jezdnię, a miejscem, gdzie na nią wraca,
            # s rośnie liniowo (od rzeczywistego s przy zjeździe do rzeczywistego s przy powrocie). Brak skoków.
            n_s = max(int(math.sqrt(L2) / 0.25), 8)
            tt = np.linspace(0.0, 1.0, n_s)
            chord_pts = a[None, :] + tt[:, None] * ab[None, :]
            dd, ii = self.cl_tree.query(chord_pts)
            off = np.where(dd > self.half_width)[0]
            carved = (d <= half) & (self.surf == 0)
            nonroad = (d <= half) & (self.zone != S.ROAD_ZONE)
            if len(off) >= 2:
                u_in, u_out = tt[off[0]], tt[off[-1]]
                s_in, s_out = ii[off[0]] * self.ds, ii[off[-1]] * self.ds
                span = (s_out - s_in) % self.length
                w = np.clip((u - u_in) / max(u_out - u_in, 1e-6), 0.0, 1.0)
                s_here = (s_in + w * span) % self.length
                idx_here = np.rint(s_here / self.ds).astype(np.int64) % self.n_cl
                side = (ab[0] * py - ab[1] * px) / math.sqrt(L2)      # + = lewa strona cięciwy
                self.nidx[nonroad] = idx_here[nonroad].astype(self.nidx.dtype)
                self.lat[nonroad] = side[nonroad].astype(self.lat.dtype)
            sc_cell |= nonroad
            self.surf[carved] = S.get(sc.get("surface", "dirt")).id
            self.zone[(d <= half) & (self.zone == S.WALL_ZONE)] = S.RUNOFF_ZONE
            near |= d <= half + 4.0
        k = max(3, int(round(6.0 / self.res)))
        op = uniform_filter((self.surf != 0).astype(np.float32), size=k, mode="constant")
        grad_x, grad_y = np.gradient(op)
        norm = np.hypot(grad_x, grad_y)
        ok = norm > 1e-6
        self._sc_nx = np.where(ok, grad_x / np.maximum(norm, 1e-9), 0.0).astype(np.float32)
        self._sc_ny = np.where(ok, grad_y / np.maximum(norm, 1e-9), 0.0).astype(np.float32)
        self._sc_mask = near & ok
        self._sc_cell = sc_cell

    # --------------------------------------------------------------------- zapytania
    def _cell(self, x: np.ndarray, y: np.ndarray):
        ix = np.floor((x - self.x0) / self.res).astype(np.int64)
        iy = np.floor((y - self.y0) / self.res).astype(np.int64)
        inside = (ix >= 0) & (ix < self.W) & (iy >= 0) & (iy < self.H)
        return np.minimum(np.maximum(ix, 0), self.W - 1), np.minimum(np.maximum(iy, 0), self.H - 1), inside

    def surface_ids(self, pts: np.ndarray) -> np.ndarray:
        """Id nawierzchni dla punktów (N,2). Poza siatką = ściana."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        ix, iy, inside = self._cell(pts[:, 0], pts[:, 1])
        return np.where(inside, self.surf[ix, iy], 0).astype(np.uint8)

    def surface_ids_xy(self, x: float, y: float) -> int:
        ix = math.floor((x - self.x0) / self.res)
        iy = math.floor((y - self.y0) / self.res)
        if ix < 0 or iy < 0 or ix >= self.W or iy >= self.H:
            return 0
        return int(self.surf[ix, iy])

    def zone_at(self, x: float, y: float) -> int:
        ix = math.floor((x - self.x0) / self.res)
        iy = math.floor((y - self.y0) / self.res)
        if ix < 0 or iy < 0 or ix >= self.W or iy >= self.H:
            return 0
        return int(self.zone[ix, iy])

    def project(self, x: float, y: float) -> Tuple[float, float, int]:
        """(postęp s [m], odległość boczna [m], indeks linii środkowej) - dokładnie, przez KD-tree."""
        d, i = self.cl_tree.query([x, y])
        t = self.cl_tangent[i]
        rel = np.array([x, y]) - self.cl[i]
        sgn = 1.0 if (t[0] * rel[1] - t[1] * rel[0]) >= 0 else -1.0
        return float(i * self.ds), float(sgn * d), int(i)

    def locate(self, x: float, y: float) -> Tuple[float, float, int]:
        """Szybka wersja ``project`` z siatki; poza siatką wraca do KD-tree."""
        ix = math.floor((x - self.x0) / self.res)
        iy = math.floor((y - self.y0) / self.res)
        if ix < 0 or iy < 0 or ix >= self.W or iy >= self.H:
            return self.project(x, y)
        i = int(self.nidx[ix, iy])
        return i * self.ds, float(self.lat[ix, iy]), i

    def in_shortcut(self, x: float, y: float) -> bool:
        """Czy punkt leży w korytarzu skrótu (poza jezdnią)?"""
        if self._sc_cell is None:
            return False
        ix = math.floor((x - self.x0) / self.res)
        iy = math.floor((y - self.y0) / self.res)
        return bool(0 <= ix < self.W and 0 <= iy < self.H and self._sc_cell[ix, iy])

    def inward_normal(self, x: float, y: float) -> Tuple[float, float]:
        """Wektor jednostkowy od ściany w stronę jezdni (w korytarzach skrótów: w stronę wolnej przestrzeni)."""
        if self._sc_mask is not None:
            ix = math.floor((x - self.x0) / self.res)
            iy = math.floor((y - self.y0) / self.res)
            if 0 <= ix < self.W and 0 <= iy < self.H and self._sc_mask[ix, iy]:
                return float(self._sc_nx[ix, iy]), float(self._sc_ny[ix, iy])
        _, lat, i = self.locate(x, y)
        t = self.cl_tangent[i]
        left = np.array([-t[1], t[0]])
        n = -left if lat >= 0 else left
        return float(n[0]), float(n[1])

    def _interp_s(self, arr: np.ndarray, s: np.ndarray) -> np.ndarray:
        u = (np.asarray(s, float) % self.length) / self.ds
        i0 = np.floor(u).astype(int) % self.n_cl
        f = u - np.floor(u)
        return arr[i0] * (1 - f) + arr[(i0 + 1) % self.n_cl] * f

    def point_at(self, s: float, lateral: float = 0.0) -> Tuple[float, float, float]:
        """(x, y, kierunek toru) dla postępu ``s`` i przesunięcia bocznego (+ = lewo)."""
        u = (s % self.length) / self.ds
        i0 = int(u)
        f = u - i0
        i1 = i0 + 1 if i0 + 1 < self.n_cl else 0
        x = self._clx[i0] * (1 - f) + self._clx[i1] * f
        y = self._cly[i0] * (1 - f) + self._cly[i1] * f
        h0, h1 = self._clh[i0], self._clh[i1]
        dh = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
        h = h0 + f * dh
        return x - math.sin(h) * lateral, y + math.cos(h) * lateral, h

    def points_at(self, s: np.ndarray, lateral: float = 0.0) -> np.ndarray:
        """Wektorowo: punkty (N,2) na torze dla tablicy postępów ``s``."""
        x = self._interp_s(self.cl[:, 0], s)
        y = self._interp_s(self.cl[:, 1], s)
        u = (np.asarray(s, float) % self.length) / self.ds
        i0 = np.floor(u).astype(int) % self.n_cl
        i1 = (i0 + 1) % self.n_cl
        f = u - np.floor(u)
        h = self.cl_heading[i0] + f * _wrap_angle(self.cl_heading[i1] - self.cl_heading[i0])
        return np.stack([x - np.sin(h) * lateral, y + np.cos(h) * lateral], axis=1)

    def curvature_at(self, s) -> np.ndarray:
        return self._interp_s(self.cl_curv, np.atleast_1d(s))

    def heading_at(self, s: float) -> float:
        return self.point_at(s)[2]

    def grid_slot(self, k: int, spacing: float = 8.0) -> Tuple[float, float, float]:
        """Pozycja startowa k-tego auta: rzędy po dwa za linią startu."""
        row, col = divmod(k, 2)
        lateral = (1 if col == 0 else -1) * 0.45 * self.half_width
        return self.point_at(-(row + 1) * spacing, lateral)

    # ------------------------------------------------------------------- sensory
    def cast_rays(self, x: float, y: float, heading: float, rel_angles: Sequence[float],
                  max_range: float = 60.0, target: str = "wall") -> np.ndarray:
        """Odległości do przeszkody wzdłuż promieni (m).

        target="wall": do ściany; target="road": do krawędzi jezdni.
        """
        step = self.res
        d = np.arange(step, max_range + 1e-6, step)
        ang = heading + np.asarray(rel_angles, float)
        px = x + np.cos(ang)[:, None] * d[None, :]
        py = y + np.sin(ang)[:, None] * d[None, :]
        ix, iy, inside = self._cell(px, py)
        if target == "wall":
            hit = (~inside) | (self.surf[ix, iy] == 0)
        else:
            hit = (~inside) | (self.zone[ix, iy] != S.ROAD_ZONE)
        first = hit.argmax(axis=1)
        any_hit = hit.any(axis=1)
        return np.where(any_hit, d[first], max_range).astype(np.float32)

    def grip_at(self, pts: np.ndarray) -> np.ndarray:
        return self.luts.grip[self.surface_ids(pts)]

    def surface_name_at(self, x: float, y: float) -> str:
        return S.by_id(self.surface_ids_xy(x, y)).name
