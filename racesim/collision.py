"""Zderzenia aut: prostokąty (SAT) + impuls z obrotem i tarciem.

* Wykrywanie: test osi rozdzielających (SAT) dla dwóch obróconych prostokątów -
  daje głębokość wnikania i normalną zderzenia.
* Rozwiązanie: rozsunięcie aut (proporcjonalnie do mas), potem impuls w punkcie styku:
  zmienia prędkości liniowe obu aut oraz ich obrót (``CarState.spin``), z tarciem.
  Cięższe auto mniej się odbija i bardziej spycha lżejsze.
* Uderzenie z boku/z rogu zakręca uderzone auto (obrót wygasa, patrz ``spin_damping``).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from .car import Car


def _axes(car: Car):
    h = car.state.heading
    c, s = math.cos(h), math.sin(h)
    return (c, s), (-s, c)


def _corners(car: Car):
    st = car.state
    (ux, uy), (vx, vy) = _axes(car)
    hl, hw = car.stats.length / 2, car.stats.width / 2
    return [(st.x + a * hl * ux + b * hw * vx, st.y + a * hl * uy + b * hw * vy)
            for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def _inside(car: Car, px: float, py: float) -> bool:
    st = car.state
    (ux, uy), (vx, vy) = _axes(car)
    dx, dy = px - st.x, py - st.y
    return abs(dx * ux + dy * uy) <= car.stats.length / 2 and abs(dx * vx + dy * vy) <= car.stats.width / 2


def overlap(a: Car, b: Car) -> Optional[Tuple[float, float, float, float, float]]:
    """None albo (głębokość, nx, ny, px, py); normalna n wskazuje od ``a`` do ``b``."""
    sa, sb = a.state, b.state
    dx, dy = sb.x - sa.x, sb.y - sa.y
    ra = math.hypot(a.stats.length, a.stats.width) / 2
    rb = math.hypot(b.stats.length, b.stats.width) / 2
    if dx * dx + dy * dy > (ra + rb) ** 2:
        return None
    ua, va = _axes(a)
    ub, vb = _axes(b)
    best, best_n = float("inf"), None
    for (ax, ay) in (ua, va, ub, vb):
        pa = (a.stats.length / 2) * abs(ua[0] * ax + ua[1] * ay) + (a.stats.width / 2) * abs(va[0] * ax + va[1] * ay)
        pb = (b.stats.length / 2) * abs(ub[0] * ax + ub[1] * ay) + (b.stats.width / 2) * abs(vb[0] * ax + vb[1] * ay)
        d = dx * ax + dy * ay
        ov = pa + pb - abs(d)
        if ov <= 0:
            return None
        if ov < best:
            best = ov
            best_n = (ax, ay) if d >= 0 else (-ax, -ay)
    pts = [p for p in _corners(a) if _inside(b, *p)] + [p for p in _corners(b) if _inside(a, *p)]
    if pts:
        px = sum(p[0] for p in pts) / len(pts)
        py = sum(p[1] for p in pts) / len(pts)
    else:
        px, py = (sa.x + sb.x) / 2, (sa.y + sb.y) / 2
    return best, best_n[0], best_n[1], px, py


def _inertia(car: Car) -> float:
    return car.stats.mass * (car.stats.length ** 2 + car.stats.width ** 2) / 12.0


def _set_world_velocity(car: Car, vx: float, vy: float) -> None:
    st = car.state
    c, s = math.cos(st.heading), math.sin(st.heading)
    st.v_long = vx * c + vy * s
    st.v_lat = -vx * s + vy * c


def resolve_pair(a: Car, b: Car, track=None) -> float:
    """Rozwiązuje zderzenie pary aut. Zwraca siłę uderzenia (prędkość zbliżania, m/s) albo 0."""
    hit = overlap(a, b)
    if hit is None:
        return 0.0
    depth, nx, ny, px, py = hit
    sa, sb = a.state, b.state
    ma, mb = a.stats.mass, b.stats.mass
    ph = a.phys

    # 1) rozsunięcie (lżejsze auto przesuwa się bardziej)
    total = ma + mb
    push = depth + 0.02
    sa.x -= nx * push * (mb / total)
    sa.y -= ny * push * (mb / total)
    sb.x += nx * push * (ma / total)
    sb.y += ny * push * (ma / total)

    # 2) impuls w punkcie styku
    rax, ray = px - sa.x, py - sa.y
    rbx, rby = px - sb.x, py - sb.y
    vax, vay = a.world_velocity()
    vbx, vby = b.world_velocity()
    wa, wb = sa.yaw_rate + sa.spin, sb.yaw_rate + sb.spin
    # prędkość punktu = v + w x r  (w x r = w * (-ry, rx))
    pax, pay = vax - wa * ray, vay + wa * rax
    pbx, pby = vbx - wb * rby, vby + wb * rbx
    rvx, rvy = pbx - pax, pby - pay
    vn = rvx * nx + rvy * ny
    if vn >= 0:                                   # już się oddalają
        return 0.0
    Ia, Ib = _inertia(a), _inertia(b)
    cra, crb = rax * ny - ray * nx, rbx * ny - rby * nx
    denom = 1 / ma + 1 / mb + cra * cra / Ia + crb * crb / Ib
    j = -(1 + ph.car_restitution) * vn / denom
    # tarcie (styczna)
    tx, ty = -ny, nx
    vt = rvx * tx + rvy * ty
    crta, crtb = rax * ty - ray * tx, rbx * ty - rby * tx
    denom_t = 1 / ma + 1 / mb + crta * crta / Ia + crtb * crtb / Ib
    jt = max(-ph.car_friction * j, min(ph.car_friction * j, -vt / denom_t))

    ix, iy = j * nx + jt * tx, j * ny + jt * ty   # impuls działający na b (na a przeciwny)
    _set_world_velocity(a, vax - ix / ma, vay - iy / ma)
    _set_world_velocity(b, vbx + ix / mb, vby + iy / mb)
    sa.spin -= (rax * iy - ray * ix) / Ia
    sb.spin += (rbx * iy - rby * ix) / Ib
    a.bumps += 1
    b.bumps += 1
    if track is not None:                         # nikt nie wyląduje w ścianie po zepchnięciu
        a.push_out_of_walls(track)
        b.push_out_of_walls(track)
    return -vn
