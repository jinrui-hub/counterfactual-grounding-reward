#!/usr/bin/env python3
"""
math_simulator.py -- parametric, to-scale geometry problem generator.

Generates geometry problem images (triangles, cevians, circles, polygons, shaded
areas, ...) in the style of the classic "Langley's Adventitious Angles" figure,
together with a JSON answer key and a worked solution for every problem.

Every figure is *constructed* from its parameters (coordinates are computed, not
sketched), then *self-verified*: the answer obtained from the theorem/formula
route must agree with the value measured on the constructed coordinates, every
labelled given must match its coordinate probe, and legibility constraints must
hold.  Only verified problems are rendered.

Problem families (30; `--list`, `--describe NAME` for parameters and presets):
  triangles   langley (Langley's adventitious angles), triangle_exterior, isosceles_chain,
              triangle_bisectors, two_cevians (incl. trig-Ceva), triangle_centers,
              altitude_bisector
  lines       parallel_transversal, angles_at_point
  polygons    regular_polygon, polygon_equilateral, two_polygons, polygon_diagonals_star
  circles     inscribed_central, thales, cyclic_quad, tangent_radius, two_tangents,
              tangent_chord, chords_angle, external_angles, power_of_point,
              chord_arc_sector, circle_chase
  measure     square_circle_shaded, semicircle_lunes, pythagorean, similar_triangles,
              quad_area, triangle_area
Everything is tunable: family parameters (--param k=v, --preset), question text
(--question), letters (--letters random|sequential|fixed:...), orientation/reflection,
and every visual knob of the Style dataclass (--style k=v, --random-style).

Rendering backends (all fed by the same backend-independent DrawList):
  * tikz        -- standalone TikZ .tex compiled with tectonic/lualatex/xelatex/
                   pdflatex, rasterised with PyMuPDF (or pdftoppm/magick/...)
  * manim       -- Manim Community Edition still frame (cairo; no LaTeX needed)
  * matplotlib  -- always-available fallback
The core (geometry, families, verification, layout, --selftest, --tex-only)
needs only the Python standard library.

Environment (Apple Silicon, no sudo), from the project directory:
    mkdir -p .tools && curl -Ls https://micro.mamba.pm/api/micromamba/osx-arm64/latest \
        | tar -xj -C .tools bin/micromamba
    export MAMBA_ROOT_PREFIX=$PWD/.tools/mamba
    .tools/bin/micromamba create -y -p ./.env -c conda-forge \
        python=3.11 manim tectonic pymupdf matplotlib numpy pillow
    ./.env/bin/python math_simulator.py --list-backends
Note: the first tectonic compile downloads its TeX bundle (network, ~1-3 min).

Examples:
    python math_simulator.py --list
    python math_simulator.py --describe langley
    python math_simulator.py --family langley --preset reference --backend all -o out/ref
    python math_simulator.py --family langley --param apex=20 --param cbe=70 --param bcf=60 --param ask=x
    python math_simulator.py --family inscribed_central --param variant=reflex --letters random
    python math_simulator.py --family square_circle_shaded --param variant=lens --param s=6
    python math_simulator.py --family polygon_equilateral --preset square_inside --show-answer
    python math_simulator.py --family all --count 200 --seed 42 --workers 4 -o dataset
    python math_simulator.py --family tag:circle --per-family 5 --random-style -o circ
    python math_simulator.py --replay dataset/manifest.jsonl --id <id> --backend manim
    python math_simulator.py --selftest --seeds 50 [--render]

Vision-language dataset (diagram-only images + dataset.jsonl with
images / problem / answer / solution / is_integer):
    python math_simulator.py --vlm --family all --per-family 50 --seed 1 -o out/vlm
    python math_simulator.py --vlm --values-location text ...   # values only in the prompt
    (--values-location image [default] | text | both; --count N for N problems in total)

Outputs (outdir/):
    images/<id>.png            the problem (plus <id>_answer.png with --show-answer)
    answers/<id>.json          answer key: value/display/exact, params, seed, checks, coords
    solutions/<id>.txt         worked step-by-step solution
    manifest.jsonl             one JSON line per problem
    run_config.json            arguments, style, backend availability
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import dataclasses
import functools
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Make `import math_simulator` (e.g. from plugins / worker processes) resolve to
# this very module even when it is executed as a script.
if __name__ in sys.modules:
    sys.modules.setdefault("math_simulator", sys.modules[__name__])

__version__ = "1.0.0"
EPS = 1e-9
PT_CM = 2.54 / 72.0          # one TeX big point in cm


# =============================================================================
# 1. Errors
# =============================================================================
class SimulatorError(Exception):
    pass


class GeometryError(SimulatorError):
    """Degenerate construction (parallel lines, missing intersection, ...)."""


class InvalidParams(SimulatorError):
    """Parameters do not produce a valid / legible problem."""


class VerificationError(SimulatorError):
    """The constructed figure disagrees with the stated givens or answer."""


class LayoutError(SimulatorError):
    """Labels could not be placed legibly."""


class RenderError(SimulatorError):
    pass


class GenerationError(SimulatorError):
    pass


# =============================================================================
# 2. Geometry
# =============================================================================
@dataclass(frozen=True, slots=True)
class V:
    """2-D vector / point.  World and canvas coordinates are both y-up."""
    x: float
    y: float

    def __add__(self, o: "V") -> "V":
        return V(self.x + o.x, self.y + o.y)

    def __sub__(self, o: "V") -> "V":
        return V(self.x - o.x, self.y - o.y)

    def __mul__(self, k: float) -> "V":
        return V(self.x * k, self.y * k)

    __rmul__ = __mul__

    def __truediv__(self, k: float) -> "V":
        return V(self.x / k, self.y / k)

    def __neg__(self) -> "V":
        return V(-self.x, -self.y)

    def dot(self, o: "V") -> float:
        return self.x * o.x + self.y * o.y

    def cross(self, o: "V") -> float:
        return self.x * o.y - self.y * o.x

    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def unit(self) -> "V":
        n = self.norm()
        if n < 1e-12:
            raise GeometryError("zero-length vector has no direction")
        return V(self.x / n, self.y / n)

    def perp(self) -> "V":
        """Rotate +90 degrees (counter-clockwise)."""
        return V(-self.y, self.x)

    def rot(self, deg: float) -> "V":
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return V(c * self.x - s * self.y, s * self.x + c * self.y)

    def ang(self) -> float:
        """Direction in degrees, in [0, 360)."""
        return math.degrees(math.atan2(self.y, self.x)) % 360.0

    def dist(self, o: "V") -> float:
        return math.hypot(self.x - o.x, self.y - o.y)

    def lerp(self, o: "V", t: float) -> "V":
        return V(self.x + (o.x - self.x) * t, self.y + (o.y - self.y) * t)

    def tup(self, nd: int = 6) -> Tuple[float, float]:
        return (round(self.x, nd), round(self.y, nd))


ORIGIN = V(0.0, 0.0)


def vdir(deg: float) -> V:
    r = math.radians(deg)
    return V(math.cos(r), math.sin(r))


def rotate_about(p: V, c: V, deg: float) -> V:
    return c + (p - c).rot(deg)


def rotate_toward(u: V, target: V, deg: float) -> V:
    """Unit vector obtained by rotating direction `u` by `deg` degrees *towards*
    direction `target` (sign chosen from the cross product -- never by hand)."""
    s = 1.0 if u.cross(target) >= 0 else -1.0
    return u.unit().rot(s * deg)


def angle_at(p: V, v: V, q: V) -> float:
    """Non-reflex angle PVQ in degrees, in [0, 180]."""
    a, b = p - v, q - v
    return math.degrees(math.atan2(abs(a.cross(b)), a.dot(b)))


def ccw_angle(u: V, w: V) -> float:
    """Counter-clockwise angle from direction u to direction w, in [0, 360)."""
    return (w.ang() - u.ang()) % 360.0


def line_params(p: V, d: V, q: V, e: V) -> Optional[Tuple[float, float]]:
    """Solve p + t d = q + s e.  Returns (t, s) or None if parallel."""
    den = d.cross(e)
    if abs(den) < 1e-12:
        return None
    w = q - p
    return w.cross(e) / den, w.cross(d) / den


def line_intersect(p: V, d: V, q: V, e: V) -> V:
    """Intersection of the lines p + t d and q + s e."""
    r = line_params(p, d, q, e)
    if r is None:
        raise GeometryError("parallel lines do not intersect")
    return p + d * r[0]


def lines_meet(a: V, b: V, c: V, d: V) -> V:
    """Intersection of line AB with line CD."""
    return line_intersect(a, b - a, c, d - c)


def ray_segment(o: V, d: V, a: V, b: V, eps: float = 1e-9) -> Tuple[V, float, float]:
    """Intersection of the ray o + t d (t > 0) with segment AB.
    Returns (point, t, s) where s in [0,1] is the parameter along AB."""
    r = line_params(o, d, a, b - a)
    if r is None:
        raise GeometryError("ray parallel to segment")
    t, s = r
    if t <= eps or s < -eps or s > 1 + eps:
        raise GeometryError(f"ray misses segment (t={t:.4g}, s={s:.4g})")
    return o + d * t, t, s


def seg_intersect(a: V, b: V, c: V, d: V, strict: bool = True) -> Optional[V]:
    r = line_params(a, b - a, c, d - c)
    if r is None:
        return None
    t, s = r
    lo, hi = (EPS, 1 - EPS) if strict else (-EPS, 1 + EPS)
    if lo <= t <= hi and lo <= s <= hi:
        return a + (b - a) * t
    return None


def circle_line(c: V, r: float, p: V, d: V) -> List[Tuple[float, V]]:
    """Intersections of circle (c, r) with the line p + t d, sorted by t."""
    f = p - c
    A = d.dot(d)
    B = 2 * f.dot(d)
    C = f.dot(f) - r * r
    disc = B * B - 4 * A * C
    if disc < -1e-12:
        return []
    disc = max(disc, 0.0)
    sq = math.sqrt(disc)
    ts = sorted({(-B - sq) / (2 * A), (-B + sq) / (2 * A)})
    return [(t, p + d * t) for t in ts]


def circle_circle(c1: V, r1: float, c2: V, r2: float) -> List[V]:
    d = c1.dist(c2)
    if d < EPS or d > r1 + r2 + 1e-12 or d < abs(r1 - r2) - 1e-12:
        return []
    a = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h = math.sqrt(max(r1 * r1 - a * a, 0.0))
    u = (c2 - c1) / d
    m = c1 + u * a
    if h < 1e-12:
        return [m]
    return [m + u.perp() * h, m - u.perp() * h]


def tangent_points(c: V, r: float, p: V) -> List[V]:
    """Tangency points of the tangents from external point p to circle (c, r)."""
    d = c.dist(p)
    if d <= r + EPS:
        return []
    a = math.degrees(math.acos(r / d))
    base = (p - c).ang()
    return [c + vdir(base + a) * r, c + vdir(base - a) * r]


def proj_t(p: V, a: V, b: V) -> float:
    ab = b - a
    return (p - a).dot(ab) / ab.dot(ab)


def foot(p: V, a: V, b: V) -> V:
    """Foot of the perpendicular from p to line AB."""
    return a + (b - a) * proj_t(p, a, b)


def dist_point_line(p: V, a: V, b: V) -> float:
    return abs((b - a).cross(p - a)) / (b - a).norm()


def dist_point_segment(p: V, a: V, b: V) -> float:
    ab = b - a
    L2 = ab.dot(ab)
    if L2 < 1e-18:
        return p.dist(a)
    t = max(0.0, min(1.0, (p - a).dot(ab) / L2))
    return p.dist(a + ab * t)


def point_on_circle(c: V, r: float, deg: float) -> V:
    return c + vdir(deg) * r


def bisector_dir(v: V, p: V, q: V) -> V:
    """Unit direction of the internal bisector of angle PVQ."""
    u1, u2 = (p - v).unit(), (q - v).unit()
    s = u1 + u2
    if s.norm() < 1e-9:
        return u1.perp()
    return s.unit()


def circumcenter(a: V, b: V, c: V) -> V:
    d = 2 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y))
    if abs(d) < 1e-12:
        raise GeometryError("collinear points have no circumcenter")
    a2, b2, c2 = a.dot(a), b.dot(b), c.dot(c)
    ux = (a2 * (b.y - c.y) + b2 * (c.y - a.y) + c2 * (a.y - b.y)) / d
    uy = (a2 * (c.x - b.x) + b2 * (a.x - c.x) + c2 * (b.x - a.x)) / d
    return V(ux, uy)


def incenter(a: V, b: V, c: V) -> V:
    la, lb, lc = b.dist(c), c.dist(a), a.dist(b)
    return (a * la + b * lb + c * lc) / (la + lb + lc)


def excenter(a: V, b: V, c: V, opposite: str = "A") -> V:
    """Excenter opposite the given vertex ('A', 'B' or 'C') of triangle ABC.
    I_A = (-aA + bB + cC)/(-a+b+c), I_B = (aA - bB + cC)/(a-b+c), ..."""
    la, lb, lc = b.dist(c), c.dist(a), a.dist(b)
    wa, wb, wc = {"A": (-la, lb, lc), "B": (la, -lb, lc), "C": (la, lb, -lc)}[opposite]
    return (a * wa + b * wb + c * wc) / (wa + wb + wc)


def orthocenter(a: V, b: V, c: V) -> V:
    o = circumcenter(a, b, c)
    return a + b + c - o * 2


def centroid(pts: Sequence[V]) -> V:
    n = len(pts)
    return V(sum(p.x for p in pts) / n, sum(p.y for p in pts) / n)


def signed_area(pts: Sequence[V]) -> float:
    s = 0.0
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        s += p.x * q.y - q.x * p.y
    return s / 2


def polygon_area(pts: Sequence[V]) -> float:
    return abs(signed_area(pts))


def is_convex(pts: Sequence[V]) -> bool:
    n = len(pts)
    sgn = 0
    for i in range(n):
        a, b, c = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        cr = (b - a).cross(c - b)
        if abs(cr) < 1e-12:
            return False
        s = 1 if cr > 0 else -1
        if sgn == 0:
            sgn = s
        elif s != sgn:
            return False
    return True


def triangle_by_base_angles(angB: float, angC: float, base: float = 1.0) -> Tuple[V, V, V]:
    """Triangle with B=(0,0), C=(base,0), apex A above BC with the given base
    angles at B and C (degrees).  Returns (A, B, C)."""
    if angB <= 0 or angC <= 0 or angB + angC >= 180:
        raise GeometryError("invalid base angles")
    B, C = V(0.0, 0.0), V(base, 0.0)
    A = line_intersect(B, vdir(angB), C, vdir(180 - angC))
    return A, B, C


def triangle_from_sides(a: float, b: float, c: float) -> Tuple[V, V, V]:
    """Triangle with BC=a, CA=b, AB=c; B=(0,0), C=(a,0), A above.  Returns (A,B,C)."""
    if a + b <= c or b + c <= a or a + c <= b:
        raise GeometryError("triangle inequality violated")
    x = (a * a + c * c - b * b) / (2 * a)
    y = math.sqrt(max(c * c - x * x, 0.0))
    return V(x, y), V(0.0, 0.0), V(a, 0.0)


def triangle_sas(b_len: float, c_len: float, angle_A: float) -> Tuple[V, V, V]:
    """A=(0,0), AB along +x with length c_len, AC at angle_A with length b_len."""
    A = V(0.0, 0.0)
    return A, V(c_len, 0.0), vdir(angle_A) * b_len


def regular_polygon(n: int, side: float = 1.0, start: V = ORIGIN,
                    heading: float = 0.0, turn: int = 1) -> List[V]:
    """Vertices of a regular n-gon: first edge from `start` in direction
    `heading`; turn=+1 -> counter-clockwise polygon (interior to the left)."""
    pts = [start]
    h = heading
    for _ in range(n - 1):
        pts.append(pts[-1] + vdir(h) * side)
        h += turn * 360.0 / n
    return pts


def regular_polygon_circum(n: int, R: float = 1.0, center: V = ORIGIN,
                           start_deg: float = 90.0) -> List[V]:
    return [center + vdir(start_deg + 360.0 * i / n) * R for i in range(n)]


def polygon_with_angles(interior: Sequence[float], rng: random.Random,
                        lmin: float = 0.8, lmax: float = 1.3,
                        accept: Tuple[float, float] = (0.5, 2.0), tries: int = 200) -> List[V]:
    """Convex CCW polygon with the given interior angles (sum must be 180(n-2)).
    Edge i goes from V_i to V_{i+1}; heading h_0 = 0, h_i = h_{i-1} + 180 - beta_i."""
    n = len(interior)
    if abs(sum(interior) - 180.0 * (n - 2)) > 1e-6:
        raise GeometryError("interior angles do not sum to 180(n-2)")
    heads = [0.0]
    for i in range(1, n):
        heads.append(heads[-1] + 180.0 - interior[i])
    for _ in range(tries):
        L = [0.0, 0.0] + [rng.uniform(lmin, lmax) for _ in range(n - 2)]
        rest = V(0.0, 0.0)
        for i in range(2, n):
            rest = rest + vdir(heads[i]) * L[i]
        # L0 d0 + L1 d1 = -rest
        r = line_params(ORIGIN, vdir(heads[0]), -rest, vdir(heads[1]) * -1)
        if r is None:
            continue
        L0, L1 = r[0], r[1]
        if not (accept[0] <= L0 <= accept[1] and accept[0] <= L1 <= accept[1]):
            continue
        L[0], L[1] = L0, L1
        pts = [ORIGIN]
        for i in range(n - 1):
            pts.append(pts[-1] + vdir(heads[i]) * L[i])
        return pts
    raise GeometryError("could not close polygon with requested angles")


# =============================================================================
# 3. Paths and regions (exact areas by Green's theorem)
# =============================================================================
# Path ops: ('M', V) | ('L', V) | ('A', center V, r, start_deg, sweep_deg) | ('Z',)
# An 'A' op draws an arc from center + r*dir(start) sweeping `sweep` degrees
# (positive = counter-clockwise).  A line is implied from the current point to
# the arc start if they differ.

def arc_point(c: V, r: float, deg: float) -> V:
    return c + vdir(deg) * r


def arc_op(c: V, r: float, start: float, sweep: float):
    return ("A", c, r, start, sweep)


def arc_between(c: V, p: V, q: V, ccw: bool = True):
    """Arc op on the circle centred c from point p to point q (ccw or cw)."""
    r = c.dist(p)
    a0, a1 = (p - c).ang(), (q - c).ang()
    sweep = (a1 - a0) % 360.0
    if not ccw:
        sweep = sweep - 360.0 if sweep > 0 else sweep
    return ("A", c, r, a0, sweep)


def flatten_ops(ops, step_deg: float = 2.0) -> List[List[V]]:
    """Convert path ops to a list of polylines (closed loops repeat first pt)."""
    polys: List[List[V]] = []
    cur: List[V] = []
    for op in ops:
        k = op[0]
        if k == "M":
            if len(cur) > 1:
                polys.append(cur)
            cur = [op[1]]
        elif k == "L":
            cur.append(op[1])
        elif k == "A":
            _, c, r, st, sw = op
            n = max(2, int(math.ceil(abs(sw) / step_deg)) + 1)
            pts = [c + vdir(st + sw * i / (n - 1)) * r for i in range(n)]
            if cur and cur[-1].dist(pts[0]) < 1e-9:
                cur.extend(pts[1:])
            else:
                cur.extend(pts)
        elif k == "Z":
            if cur:
                cur.append(cur[0])
                polys.append(cur)
            cur = []
    if len(cur) > 1:
        polys.append(cur)
    return polys


def ops_green_area(ops) -> float:
    """Signed area of closed loops in `ops` (CCW positive), exact for arcs."""
    total = 0.0
    cur: Optional[V] = None
    start: Optional[V] = None

    def line(p: V, q: V) -> float:
        return 0.5 * (p.x * q.y - q.x * p.y)

    for op in ops:
        k = op[0]
        if k == "M":
            if cur is not None and start is not None:
                total += line(cur, start)
            cur = start = op[1]
        elif k == "L":
            total += line(cur, op[1])
            cur = op[1]
        elif k == "A":
            _, c, r, st, sw = op
            p0 = c + vdir(st) * r
            p1 = c + vdir(st + sw) * r
            if cur is not None and cur.dist(p0) > 1e-12:
                total += line(cur, p0)
            dth = math.radians(sw)
            total += 0.5 * (r * r * dth + c.x * (p1.y - p0.y) - c.y * (p1.x - p0.x))
            cur = p1
            if start is None:
                start = p0
        elif k == "Z":
            if cur is not None and start is not None:
                total += line(cur, start)
            cur = start
    if cur is not None and start is not None and cur.dist(start) > 1e-12:
        total += line(cur, start)
    return total


@dataclass
class Region:
    """Shaded region: an outer loop minus hole loops (each loop = path ops)."""
    outer: list
    holes: list = field(default_factory=list)

    def area(self) -> float:
        return abs(ops_green_area(self.outer)) - sum(abs(ops_green_area(h)) for h in self.holes)

    def loops(self) -> list:
        return [self.outer] + list(self.holes)

    def contains(self, p: V) -> bool:
        """Even-odd point-in-region test on flattened loops."""
        inside = False
        for loop in self.loops():
            for poly in flatten_ops(loop, 1.0):
                for i in range(len(poly) - 1):
                    a, b = poly[i], poly[i + 1]
                    if (a.y > p.y) != (b.y > p.y):
                        x = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)
                        if x > p.x:
                            inside = not inside
        return inside


def loop_polygon(pts: Sequence[V]) -> list:
    return [("M", pts[0])] + [("L", p) for p in pts[1:]] + [("Z",)]


def loop_disk(c: V, r: float) -> list:
    return [("M", c + V(r, 0)), ("A", c, r, 0.0, 360.0), ("Z",)]


def loop_sector(c: V, r: float, start: float, sweep: float) -> list:
    return [("M", c), ("L", arc_point(c, r, start)), ("A", c, r, start, sweep), ("Z",)]


def loop_segment(c: V, r: float, start: float, sweep: float) -> list:
    """Circular segment between chord and arc."""
    return [("M", arc_point(c, r, start)), ("A", c, r, start, sweep), ("Z",)]


# =============================================================================
# 4. Exact numbers  (Fraction coefficients over the basis {1, pi, sqrt k})
# =============================================================================
def simplify_sqrt(n: int) -> Tuple[int, int]:
    """sqrt(n) = p * sqrt(q) with q square-free.  Returns (p, q)."""
    p, q, f = 1, n, 2
    while f * f <= q:
        while q % (f * f) == 0:
            q //= f * f
            p *= f
        f += 1
    return p, q


class Exact:
    """Exact value sum(coef_k * basis_k), basis keys: '1', 'pi', 'sqrtN'."""

    def __init__(self, terms: Optional[Dict[str, Any]] = None):
        self.terms: Dict[str, Fraction] = {}
        for k, v in (terms or {}).items():
            fv = Fraction(v)
            if fv != 0:
                self.terms[k] = self.terms.get(k, Fraction(0)) + fv
        self.terms = {k: v for k, v in self.terms.items() if v != 0}

    @staticmethod
    def q(v) -> "Exact":
        return Exact({"1": Fraction(v)})

    @staticmethod
    def pi(coef=1) -> "Exact":
        return Exact({"pi": Fraction(coef)})

    @staticmethod
    def sqrt(n: int, coef=1) -> "Exact":
        p, qf = simplify_sqrt(int(n))
        if qf == 1:
            return Exact({"1": Fraction(coef) * p})
        return Exact({f"sqrt{qf}": Fraction(coef) * p})

    def __add__(self, o) -> "Exact":
        o = o if isinstance(o, Exact) else Exact.q(o)
        t = dict(self.terms)
        for k, v in o.terms.items():
            t[k] = t.get(k, Fraction(0)) + v
        return Exact(t)

    __radd__ = __add__

    def __neg__(self) -> "Exact":
        return Exact({k: -v for k, v in self.terms.items()})

    def __sub__(self, o) -> "Exact":
        o = o if isinstance(o, Exact) else Exact.q(o)
        return self + (-o)

    def __rsub__(self, o) -> "Exact":
        return Exact.q(o) - self

    def __mul__(self, k) -> "Exact":
        if isinstance(k, Exact):
            if set(k.terms) <= {"1"}:
                k = k.terms.get("1", Fraction(0))
            elif set(self.terms) <= {"1"}:
                return k * self.terms.get("1", Fraction(0))
            else:
                raise ValueError("Exact*Exact only supported when one side is rational")
        k = Fraction(k)
        return Exact({kk: v * k for kk, v in self.terms.items()})

    __rmul__ = __mul__

    def __truediv__(self, k) -> "Exact":
        return self * (1 / Fraction(k))

    @staticmethod
    def _basis_value(k: str) -> float:
        if k == "1":
            return 1.0
        if k == "pi":
            return math.pi
        if k.startswith("sqrt"):
            return math.sqrt(int(k[4:]))
        raise KeyError(k)

    @property
    def value(self) -> float:
        return float(sum(float(v) * self._basis_value(k) for k, v in self.terms.items()))

    def is_rational(self) -> bool:
        return set(self.terms) <= {"1"}

    @staticmethod
    def _term_str(k: str, v: Fraction) -> str:
        a = abs(v)
        num, den = a.numerator, a.denominator
        if k == "1":
            return str(num) if den == 1 else f"{num}/{den}"
        sym = "π" if k == "pi" else "√" + k[4:]
        head = sym if num == 1 else f"{num}{sym}"
        return head if den == 1 else f"{head}/{den}"

    def display(self) -> str:
        if not self.terms:
            return "0"
        order = sorted(self.terms, key=lambda k: (0 if k == "pi" else 1 if k.startswith("sqrt") else 2, k))
        pos = [k for k in order if self.terms[k] > 0]
        neg = [k for k in order if self.terms[k] < 0]
        seq = pos + neg if pos else neg
        out = ""
        for i, k in enumerate(seq):
            v = self.terms[k]
            s = self._term_str(k, v)
            if i == 0:
                out = ("−" if v < 0 else "") + s
            else:
                out += (" − " if v < 0 else " + ") + s
        return out

    def to_json(self) -> dict:
        return {k: str(v) for k, v in self.terms.items()}

    def __repr__(self) -> str:
        return f"Exact({self.display()})"


# =============================================================================
# 5. Rich text (tiny markup shared by all backends)
# =============================================================================
# Markup:  **bold**   *italic*   ^{superscript}   {x} unknown symbol (italic)
# Tokens:  {deg} {pi} {angle} {tri} {par} {perp} {sq} {times} {minus} {approx} {cdot} {arc}
# Point placeholders {A}, {B1}, ... (ids starting with an uppercase letter) are
# replaced by the assigned letters *before* parsing.

TOKENS = {"pi": "π", "angle": "∠", "tri": "△", "par": "∥", "perp": "⊥", "sq": "√",
          "times": "×", "minus": "−", "approx": "≈", "cdot": "·", "arc": "⌒",
          "cong": "≅", "sim": "∼", "deg_sym": "°", "labelnote": ""}

_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


@dataclass
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    sup: bool = False
    color: Optional[str] = None


def subst_letters(s: str, mapping: Dict[str, str]) -> str:
    def rep(m):
        k = m.group(1)
        return mapping.get(k, m.group(0))
    return re.sub(r"\{([A-Z][A-Za-z0-9_]*)\}", rep, s)


def parse_rich(s: str, symbol: str = "x", degree: str = "sup_o",
               bold: bool = False, italic: bool = False, color: Optional[str] = None) -> List[Run]:
    runs: List[Run] = []

    def emit(text, b, it, sup=False):
        if not text:
            return
        if runs and runs[-1].bold == b and runs[-1].italic == it and runs[-1].sup == sup:
            runs[-1].text += text
        else:
            runs.append(Run(text, b, it, sup, color))

    i, b, it, sup = 0, bold, italic, False
    while i < len(s):
        if s.startswith("**", i):
            b = not b
            i += 2
        elif s[i] == "*":
            it = not it
            i += 1
        elif s.startswith("^{", i):
            j = s.index("}", i)
            for r in parse_rich(s[i + 2:j], symbol, degree, b, it, color):
                emit(r.text, r.bold, r.italic, True)
            i = j + 1
        elif s[i] == "{":
            j = s.find("}", i)
            tok = s[i + 1:j] if j > 0 else ""
            if tok == "deg":
                if degree == "sup_o":
                    emit("o", b, False, True)
                else:
                    emit("°", b, False)
            elif tok == "x":
                emit(symbol, b, True)
            elif tok in TOKENS:
                emit(TOKENS[tok], b, it)
            else:
                emit(s[i:j + 1] if j > 0 else s[i], b, it)
                if j < 0:
                    i += 1
                    continue
            i = j + 1
        else:
            emit(s[i], b, it, sup)
            i += 1
    return runs


LABEL_NOTE = "{labelnote}"


def label_note(s: str) -> str:
    """Mark a sentence that only explains drawn labels ("Arc measures are marked next to
    their arcs.").  It renders normally, but the --vlm export drops it when the labelled
    values are moved from the diagram into the text prompt."""
    return LABEL_NOTE + s


def plain_text(s: str, symbol: str = "x") -> str:
    """Markup -> plain unicode text (for solutions / JSON)."""
    s = s.replace("**", "")
    s = re.sub(r"\^\{([^}]*)\}", lambda m: m.group(1).translate(_SUP) if m.group(1).isdigit() else "^" + m.group(1), s)
    s = s.replace("{deg}", "°").replace("{x}", symbol)
    for k, v in TOKENS.items():
        s = s.replace("{" + k + "}", v)
    s = s.replace("*", "")
    return s


# =============================================================================
# 6. Style and letters
# =============================================================================
@dataclass
class Style:
    fig_w_cm: float = 14.0          # target width of the figure (content)
    fig_h_cm: float = 9.5           # maximum height of the figure (content)
    margin_cm: float = 0.6
    title_gap_cm: float = 0.55
    dpi: int = 200
    font: str = "Times New Roman"
    title_pt: float = 30.0
    extra_pt: float = 16.0
    vertex_pt: float = 19.0
    angle_pt: float = 14.0
    length_pt: float = 14.0
    lw_main_pt: float = 2.6
    lw_aux_pt: float = 2.0
    lw_mark_pt: float = 1.3
    vertex_bold: bool = True
    vertex_italic: bool = True
    angle_bold: bool = True
    title_bold: bool = True
    degree: str = "sup_o"           # 'sup_o' (raised o, like the reference) | 'symbol' (°)
    angle_arcs: str = "none"        # 'none' | 'unknown' | 'all' | 'never' (marks with arcs>0 always drawn)
    auto_arc_cm: float = 1.8        # angle labels farther than this from the vertex get an arc
    arc_r_cm: float = 0.55
    right_sq_cm: float = 0.30
    tick_len_cm: float = 0.30
    tick_gap_cm: float = 0.11
    label_gap_cm: float = 0.13
    angle_label_min_cm: float = 0.45
    shade_color: str = "#bcd7ee"
    color: str = "#000000"
    bg: str = "#ffffff"
    answer_color: str = "#d62728"
    letters: str = "canonical"      # 'canonical' | 'random' | 'sequential' | 'fixed:BCAFE'
    orientation: str = "hint"       # 'hint' | 'canonical' | 'random' | '<degrees>'
    reflect: str = "no"             # 'no' | 'yes' | 'random'
    min_label_angle: float = 8.0
    dot_r_cm: float = 0.075

    def updated(self, **kw) -> "Style":
        d = dataclasses.asdict(self)
        fields = {f.name: f for f in dataclasses.fields(self)}
        for k, v in kw.items():
            if k not in fields:
                raise SimulatorError(f"unknown style key {k!r}; valid: {', '.join(sorted(fields))}")
            cur = d[k]
            if isinstance(v, str) and not isinstance(cur, str):
                if isinstance(cur, bool):
                    v = v.lower() in ("1", "true", "yes", "on")
                elif isinstance(cur, int):
                    v = int(v)
                elif isinstance(cur, float):
                    v = float(v)
            d[k] = v
        return Style(**d)

    def randomized(self, rng: random.Random) -> "Style":
        return self.updated(
            angle_arcs=rng.choice(["none", "none", "unknown", "all"]),
            letters=rng.choice(["canonical", "random", "random", "sequential"]),
            reflect=rng.choice(["no", "random"]),
            degree=rng.choice(["sup_o", "symbol"]),
            lw_main_pt=round(self.lw_main_pt * rng.uniform(0.85, 1.15), 2),
        )


LETTER_POOL = "ABCDEFGHJKLMNPRTUVWYZ"   # excludes I, O (centres), Q, S, X


def display_id(pid: str) -> str:
    m = re.match(r"^([A-Za-z]+)(\d+)$", pid)
    if m:
        return m.group(1) + m.group(2).translate(_SUB)
    return pid


def assign_letters(ids: Sequence[str], style: Style, rng: random.Random) -> Dict[str, str]:
    """Map point ids -> displayed letters.  'O' (centres) is always kept."""
    mode = style.letters
    ids = list(ids)
    canon = {i: display_id(i) for i in ids}
    movable = [i for i in ids if i != "O"]
    if mode == "canonical" or not movable:
        return canon
    pool = [c for c in LETTER_POOL]
    if mode.startswith("fixed:"):
        seq = list(mode[6:])
        out = dict(canon)
        for i, c in zip(movable, seq):
            out[i] = c
        return out
    if len(movable) > len(pool):
        return canon
    if mode == "sequential":
        return {**canon, **{i: pool[k] for k, i in enumerate(movable)}}
    if mode == "random":
        start = rng.randrange(0, len(pool) - len(movable) + 1)
        if rng.random() < 0.5:
            chosen = pool[start:start + len(movable)]      # consecutive letters look natural
        else:
            chosen = rng.sample(pool, len(movable))
        rng.shuffle(chosen) if rng.random() < 0.3 else None
        return {**canon, **dict(zip(movable, chosen))}
    return canon


# =============================================================================
# 7. Figure model (world coordinates; no backend knowledge)
# =============================================================================
@dataclass
class Point:
    id: str
    p: V
    show: bool = True        # draw the letter
    dot: bool = False        # draw a filled dot


@dataclass
class Segment:
    a: str
    b: str
    style: str = "main"      # 'main' | 'aux' | 'dashed' | 'thin'


@dataclass
class CircleG:
    c: V
    r: float
    style: str = "main"


@dataclass
class ArcG:
    c: V
    r: float
    start: float
    sweep: float
    style: str = "main"


@dataclass
class AngleMark:
    v: str
    p: str
    q: str
    text: Optional[str] = None     # markup, e.g. "60{deg}" or "{x}"
    value: Optional[float] = None  # claimed measure (verified against coordinates)
    role: str = "given"            # 'given' | 'unknown' | 'mark'
    reflex: bool = False
    right: bool = False
    arcs: int = 0                  # >0 forces that many arcs (equal-angle marks)
    arc_to_label: bool = False     # draw one arc just inside the placed label (label sits on its arc)
    arc_r: Optional[float] = None  # preferred arc radius in cm (default: from the angle size)


@dataclass
class LengthMark:
    a: str
    b: str
    text: str
    value: Optional[float] = None  # claimed length (verified; world units == stated units)
    role: str = "given"
    side: int = 0                  # +1 left of a->b, -1 right, 0 auto (away from centre)


@dataclass
class TickMark:
    a: str
    b: str
    n: int = 1


@dataclass
class ParallelMark:
    a: str
    b: str
    n: int = 1


@dataclass
class Shade:
    region: Region
    color: Optional[str] = None
    alpha: float = 1.0


@dataclass
class FreeLabel:
    pos: V
    text: str
    dir: Optional[V] = None        # preferred offset direction (world)
    role: str = "given"
    size: str = "angle"            # 'angle' | 'length' | 'vertex'
    ref: Optional[str] = None      # name of the quantity, e.g. "arc {A}{B}" (lets --vlm state it in text)


class Figure:
    """Pure geometry + annotations in world coordinates."""

    def __init__(self):
        self.points: Dict[str, Point] = {}
        self.segments: List[Segment] = []
        self.circles: List[CircleG] = []
        self.arcs: List[ArcG] = []
        self.angles: List[AngleMark] = []
        self.lengths: List[LengthMark] = []
        self.ticks: List[TickMark] = []
        self.parallels: List[ParallelMark] = []
        self.shades: List[Shade] = []
        self.labels: List[FreeLabel] = []
        self.orientation_hint: Optional[float] = None
        self.allow_rotation: bool = True
        self.allow_reflection: bool = True   # False when the text refers to left/right etc.
        self.auto_arcs: bool = True          # arcs on angle labels that sit far from their vertex
        self.equalities: List[Tuple[Tuple[Tuple[str, str, str], ...], Optional[float]]] = []

    # ---- builders ---------------------------------------------------------
    def pt(self, pid: str, p: V, show: Optional[bool] = None, dot: bool = False) -> V:
        if show is None:
            show = not pid.startswith("_")
        self.points[pid] = Point(pid, p, show, dot)
        return p

    def P(self, pid: str) -> V:
        return self.points[pid].p

    def seg(self, a: str, b: str, style: str = "main") -> None:
        self.segments.append(Segment(a, b, style))

    def segs(self, *pairs: str, style: str = "main") -> None:
        """fig.segs('AB', 'BC') -- only for single-character ids."""
        for pr in pairs:
            self.seg(pr[0], pr[1], style)

    def poly(self, ids: Sequence[str], style: str = "main", closed: bool = True) -> None:
        n = len(ids)
        for i in range(n if closed else n - 1):
            self.seg(ids[i], ids[(i + 1) % n], style)

    def circle(self, c: V, r: float, style: str = "main") -> None:
        self.circles.append(CircleG(c, r, style))

    def arc(self, c: V, r: float, start: float, sweep: float, style: str = "main") -> None:
        self.arcs.append(ArcG(c, r, start, sweep, style))

    def angle(self, v: str, p: str, q: str, text: Optional[str] = None,
              value: Optional[float] = None, role: str = "given", reflex: bool = False,
              arcs: int = 0) -> AngleMark:
        if value is not None and text is None:
            text = deg_text(value)
        m = AngleMark(v, p, q, text, value, role, reflex, False, arcs)
        self.angles.append(m)
        return m

    def unknown_angle(self, v: str, p: str, q: str, value: float, text: str = "{x}",
                      reflex: bool = False, arcs: int = 0) -> AngleMark:
        return self.angle(v, p, q, text, value, "unknown", reflex, arcs)

    def right(self, v: str, p: str, q: str) -> AngleMark:
        m = AngleMark(v, p, q, None, 90.0, "given", False, True, 0)
        self.angles.append(m)
        return m

    def equal_angle(self, v: str, p: str, q: str, arcs: int = 1, value: Optional[float] = None) -> AngleMark:
        m = AngleMark(v, p, q, None, value, "mark", False, False, arcs)
        self.angles.append(m)
        return m

    def equal_angles(self, *angles: Tuple[str, str, str], value: Optional[float] = None) -> None:
        """State that angles are equal, e.g. equal_angles(("B","A","D"), ("D","A","C")) for
        ∠BAD = ∠DAC (each triple is (vertex, p, q)).  Nothing is drawn: the equality is
        written under the question ("∠BAD = ∠DAC.") and verified on the coordinates."""
        if len(angles) < 2:
            raise ValueError("equal_angles needs at least two angles")
        self.equalities.append((tuple(angles), value))

    def equality_text(self) -> Optional[str]:
        parts = []
        for angles, _ in self.equalities:
            for v, p, q in angles:
                if any(pid.startswith("_") for pid in (v, p, q)):
                    raise ValueError(f"equal_angles: hidden point in angle {p}{v}{q}")
            parts.append(" = ".join("{angle}{%s}{%s}{%s}" % (p, v, q) for v, p, q in angles))
        return (" and ".join(parts) + ".") if parts else None

    def length(self, a: str, b: str, text: Optional[str] = None, value: Optional[float] = None,
               role: str = "given", side: int = 0) -> LengthMark:
        if text is None:
            text = fmt_num(value) if value is not None else "?"
        m = LengthMark(a, b, text, value, role, side)
        self.lengths.append(m)
        return m

    def tick(self, a: str, b: str, n: int = 1) -> None:
        self.ticks.append(TickMark(a, b, n))

    def parallel(self, a: str, b: str, n: int = 1) -> None:
        self.parallels.append(ParallelMark(a, b, n))

    def shade(self, region: Region, color: Optional[str] = None, alpha: float = 1.0) -> None:
        self.shades.append(Shade(region, color, alpha))

    def label(self, pos: V, text: str, dir: Optional[V] = None, role: str = "given",
              size: str = "angle", ref: Optional[str] = None) -> None:
        self.labels.append(FreeLabel(pos, text, dir, role, size, ref))

    # ---- probes -----------------------------------------------------------
    def ang(self, p: str, v: str, q: str) -> float:
        return angle_at(self.P(p), self.P(v), self.P(q))

    def dist(self, a: str, b: str) -> float:
        return self.P(a).dist(self.P(b))

    def mark_measure(self, m: AngleMark) -> float:
        a = self.ang(m.p, m.v, m.q)
        return 360.0 - a if m.reflex else a

    def all_world_points(self) -> List[V]:
        pts = [pt.p for pt in self.points.values() if self._used(pt.id)]
        for c in self.circles:
            pts += [c.c + vdir(a) * c.r for a in range(0, 360, 10)]
        for a in self.arcs:
            for poly in flatten_ops([("M", arc_point(a.c, a.r, a.start)), arc_op(a.c, a.r, a.start, a.sweep)], 5):
                pts += poly
        for s in self.shades:
            for loop in s.region.loops():
                for poly in flatten_ops(loop, 5):
                    pts += poly
        return pts

    def _used(self, pid: str) -> bool:
        pt = self.points[pid]
        if pt.show or pt.dot:
            return True
        return any(s.a == pid or s.b == pid for s in self.segments)

    def to_json(self) -> dict:
        return {
            "points": {k: [round(p.p.x, 9), round(p.p.y, 9)] for k, p in self.points.items()},
            "segments": [[s.a, s.b, s.style] for s in self.segments],
            "circles": [[round(c.c.x, 9), round(c.c.y, 9), round(c.r, 9)] for c in self.circles],
            "arcs": [[round(a.c.x, 9), round(a.c.y, 9), round(a.r, 9), round(a.start, 6), round(a.sweep, 6)] for a in self.arcs],
            "angles": [{"at": m.v, "rays": [m.p, m.q], "text": m.text, "value": m.value, "role": m.role,
                        "right": m.right, "reflex": m.reflex} for m in self.angles],
            "lengths": [{"seg": [m.a, m.b], "text": m.text, "value": m.value, "role": m.role} for m in self.lengths],
            "shaded_area": [round(s.region.area(), 9) for s in self.shades],
        }

    def coord_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()[:16]


# =============================================================================
# 8. Problem, answer, checks
# =============================================================================
def is_int(v: float, tol: float = 1e-9) -> bool:
    return abs(v - round(v)) < tol


def fmt_num(v: float, nd: int = 2) -> str:
    if is_int(v, 1e-9):
        return str(int(round(v)))
    return f"{v:.{nd}f}".rstrip("0").rstrip(".")


def deg_text(v: float) -> str:
    return f"{fmt_num(v)}{{deg}}"


@dataclass
class Answer:
    value: float
    unit: str = "deg"              # 'deg' | 'len' | 'area' | 'none'
    exact: Optional[Exact] = None
    symbol: str = "x"
    display: str = ""

    def __post_init__(self):
        if not self.display:
            self.display = self.default_display()

    def default_display(self) -> str:
        if self.exact is not None and not self.exact.is_rational():
            base = self.exact.display()
            s = f"{base} ≈ {fmt_num(self.value, 2)}"
        elif self.exact is not None:
            s = self.exact.display()
        else:
            s = fmt_num(self.value, 2)
        return s + "°" if self.unit == "deg" else s

    def is_nice(self) -> bool:
        if self.exact is not None:
            return True
        return is_int(self.value, 1e-7)

    def to_json(self) -> dict:
        return {"value": self.value, "display": self.display, "unit": self.unit, "symbol": self.symbol,
                "exact": self.exact.to_json() if self.exact is not None else None}


@dataclass
class Check:
    name: str
    ok: bool
    expected: Any = None
    got: Any = None
    tol: Optional[float] = None

    def to_json(self) -> dict:
        def j(v):
            return round(v, 10) if isinstance(v, float) else v
        return {"name": self.name, "ok": self.ok, "expected": j(self.expected), "got": j(self.got), "tol": self.tol}


@dataclass
class Problem:
    family: str
    params: Dict[str, Any]
    figure: Figure
    question: str                      # markup; may use {A} placeholders and {x}
    answer: Answer
    solution: List[str] = field(default_factory=list)   # markup steps
    extra_text: List[str] = field(default_factory=list)  # lines shown under the title
    difficulty: str = "medium"
    checks: List[Check] = field(default_factory=list)
    letters: Dict[str, str] = field(default_factory=dict)
    seed: int = 0
    id: str = ""
    style: Optional[Style] = None

    # ---- verification helpers used by families ------------------------------
    def check(self, name: str, expected: float, got: float, tol: float = 1e-6, rel: bool = False) -> bool:
        if rel:
            ok = abs(expected - got) <= tol * max(1.0, abs(expected))
        else:
            ok = abs(expected - got) <= tol
        self.checks.append(Check(name, bool(ok), expected, got, tol))
        return ok

    def require(self, name: str, cond: bool, detail: Any = None) -> bool:
        self.checks.append(Check(name, bool(cond), True, detail if detail is not None else bool(cond)))
        return bool(cond)

    def on_circle(self, pid: str, c: V, r: float, tol: float = 1e-9) -> bool:
        return self.check(f"on_circle:{pid}", r, self.figure.P(pid).dist(c), tol, rel=True)

    def collinear(self, a: str, b: str, c: str, tol: float = 1e-9) -> bool:
        f = self.figure
        d = dist_point_line(f.P(c), f.P(a), f.P(b))
        return self.check(f"collinear:{a}{b}{c}", 0.0, d, tol)

    def parallel_check(self, a: str, b: str, c: str, d: str, tol: float = 1e-9) -> bool:
        f = self.figure
        u, w = (f.P(b) - f.P(a)).unit(), (f.P(d) - f.P(c)).unit()
        return self.check(f"parallel:{a}{b}|{c}{d}", 0.0, u.cross(w), tol)

    # ---- text helpers ------------------------------------------------------
    def text(self, s: str) -> str:
        """Substitute point placeholders {A} -> assigned letters.  {AUX1}, {AUX2}, ...
        name auxiliary points used only in solutions; they get letters not in the figure."""
        mapping = dict(self.letters) if self.letters else {}
        if "{AUX" in s:
            used = set(mapping.values()) | {pid for pid in self.figure.points}
            free = [c for c in "GHKLMNPRTUVWYZJ" + LETTER_POOL if c not in used]
            for i in range(1, 6):
                mapping.setdefault(f"AUX{i}", free[i - 1] if i - 1 < len(free) else f"G{i}")
        return subst_letters(s, mapping) if mapping else s

    def plain(self, s: str) -> str:
        return plain_text(self.text(s), self.answer.symbol)

    def question_plain(self) -> str:
        parts = [self.plain(t).strip() for t in [self.question] + self.extra_text]
        parts = [p if p[-1:] in ".?!:" else p + "." for p in parts if p]
        return " ".join(parts)

    def solution_text(self) -> str:
        lines = [f"Problem: {self.question_plain()}", ""]
        for i, s in enumerate(self.solution, 1):
            lines.append(f"{i}. {self.plain(s)}")
        lines.append("")
        lines.append(f"Answer: {self.answer.symbol} = {self.answer.display}")
        return "\n".join(lines) + "\n"


def verify_problem(prob: Problem, style: Style) -> List[Check]:
    """Generic checks on top of the family's own checks.  Returns failures."""
    f = prob.figure
    for m in f.angles:
        if m.value is not None:
            got = f.mark_measure(m)
            prob.check(f"angle:{m.p}{m.v}{m.q}", m.value, got, 1e-6)
        if m.text and not m.right and m.role != "mark":
            got = f.mark_measure(m)
            prob.require(f"legible_angle:{m.p}{m.v}{m.q}", got >= style.min_label_angle - 1e-9, round(got, 4))
    for m in f.lengths:
        if m.value is not None:
            prob.check(f"length:{m.a}{m.b}", m.value, f.dist(m.a, m.b), 1e-9, rel=True)
    for angles, value in f.equalities:
        meas = [f.ang(p, v, q) for v, p, q in angles]
        ref = value if value is not None else meas[0]
        names = "=".join(f"{p}{v}{q}" for v, p, q in angles)
        for got in meas:
            prob.check(f"equal_angles:{names}", ref, got, 1e-6)
    unknowns = [m for m in f.angles if m.role == "unknown" and m.value is not None]
    for m in unknowns:
        if prob.answer.unit == "deg":
            prob.check("answer:unknown_mark", prob.answer.value, f.mark_measure(m), 1e-6)
    prob.require("answer:has_check", any(c.name.startswith("answer") for c in prob.checks))
    prob.require("answer:finite", math.isfinite(prob.answer.value))
    # point separation & aspect ratio
    rot0 = f.orientation_hint or 0.0
    pts = [p.rot(rot0) for p in f.all_world_points()]
    xs, ys = [p.x for p in pts], [p.y for p in pts]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    diag = math.hypot(w, h)
    shown = [p for p in f.points.values() if p.show]
    min_sep = min((a.p.dist(b.p) for i, a in enumerate(shown) for b in shown[i + 1:]), default=diag)
    prob.require("legible:point_separation", min_sep >= 0.035 * diag, round(min_sep / diag if diag else 0, 4))
    aspect = w / h if h > EPS else 99.0
    prob.require("legible:aspect", 0.22 <= aspect <= 4.5, round(aspect, 3))
    return [c for c in prob.checks if not c.ok]


# =============================================================================
# 9. Parameters, registry, generator base
# =============================================================================
@dataclass
class ParamSpec:
    name: str
    kind: str                     # 'int' | 'float' | 'choice' | 'bool' | 'str'
    default: Any = None
    lo: Optional[float] = None
    hi: Optional[float] = None
    step: Optional[float] = None
    choices: Tuple[Any, ...] = ()
    help: str = ""

    def coerce(self, v: Any) -> Any:
        if self.kind == "int":
            v = int(float(v))
        elif self.kind == "float":
            v = float(v)
        elif self.kind == "bool":
            v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
        elif self.kind == "choice":
            if self.choices and v not in self.choices:
                conv = [c for c in self.choices if str(c) == str(v)]
                if not conv:
                    raise SimulatorError(f"param {self.name}: {v!r} not in {list(self.choices)}")
                v = conv[0]
        else:
            v = str(v)
        return v

    def sample(self, rng: random.Random) -> Any:
        if self.kind == "int":
            return rng.randrange(int(self.lo), int(self.hi) + 1, int(self.step or 1))
        if self.kind == "float":
            return round(rng.uniform(self.lo, self.hi), 4)
        if self.kind == "choice":
            return rng.choice(list(self.choices))
        if self.kind == "bool":
            return rng.random() < 0.5
        return self.default

    def describe(self) -> str:
        rng_s = ""
        if self.kind in ("int", "float") and self.lo is not None:
            rng_s = f" in [{self.lo}, {self.hi}]" + (f" step {self.step}" if self.step else "")
        elif self.kind == "choice":
            rng_s = f" one of {list(self.choices)}"
        return f"{self.name} ({self.kind}{rng_s}; default {self.default!r}) {self.help}"


REGISTRY: Dict[str, type] = {}


def register(cls):
    if not cls.name:
        raise SimulatorError("generator needs a name")
    REGISTRY[cls.name] = cls
    return cls


class Picker:
    """Helper for dependent sampling: returns the user override when present."""

    def __init__(self, gen: "ProblemGenerator", rng: random.Random, fixed: Dict[str, Any]):
        self.gen, self.rng, self.fixed = gen, rng, fixed
        self.values: Dict[str, Any] = {}

    def __call__(self, name: str, fn: Callable[[], Any]) -> Any:
        spec = self.gen.spec(name)
        if name in self.fixed:
            v = spec.coerce(self.fixed[name]) if spec else self.fixed[name]
        else:
            v = fn()
        self.values[name] = v
        return v

    def default(self, name: str) -> Any:
        spec = self.gen.spec(name)
        return self(name, lambda: spec.sample(self.rng))


class ProblemGenerator:
    """Base class for problem families.

    Subclasses define `name`, `summary`, `tags`, `difficulty`, `PARAMS`,
    optional `PRESETS` / `GOLDEN`, and implement `build(p, rng) -> Problem`.
    Override `sample(rng, fixed)` for dependent parameters (use `Picker`).
    `build` must raise InvalidParams / GeometryError for invalid parameters and
    must add at least one check named 'answer...' comparing the theorem/formula
    answer with a measurement on the constructed coordinates.
    """
    name: str = ""
    summary: str = ""
    tags: Tuple[str, ...] = ()
    difficulty: str = "medium"
    PARAMS: Tuple[ParamSpec, ...] = ()
    PRESETS: Dict[str, Dict[str, Any]] = {}
    GOLDEN: List[Tuple[Dict[str, Any], float]] = []

    def spec(self, name: str) -> Optional[ParamSpec]:
        for s in self.PARAMS:
            if s.name == name:
                return s
        return None

    def sample(self, rng: random.Random, fixed: Dict[str, Any]) -> Dict[str, Any]:
        pk = Picker(self, rng, fixed)
        for s in self.PARAMS:
            pk.default(s.name)
        return pk.values

    def build(self, p: Dict[str, Any], rng: random.Random) -> Problem:
        raise NotImplementedError

    @classmethod
    def describe(cls) -> str:
        lines = [f"{cls.name}  [{cls.difficulty}]  tags: {', '.join(cls.tags)}", f"  {cls.summary}", "  params:"]
        for s in cls.PARAMS:
            lines.append("    " + s.describe())
        if cls.PRESETS:
            lines.append("  presets:")
            for k, v in cls.PRESETS.items():
                lines.append(f"    {k}: {v}")
        return "\n".join(lines)


def coerce_overrides(gen: ProblemGenerator, overrides: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in overrides.items():
        s = gen.spec(k)
        if s is None:
            valid = ", ".join(x.name for x in gen.PARAMS)
            raise SimulatorError(f"family {gen.name!r} has no parameter {k!r}; valid: {valid}")
        out[k] = s.coerce(v)
    return out


def seed_for(base: int, family: str, index: int) -> int:
    return int(hashlib.sha256(f"{base}|{family}|{index}".encode()).hexdigest()[:12], 16)


def generate_problem(family: str, seed: int, overrides: Optional[Dict[str, Any]] = None,
                     style: Optional[Style] = None, preset: Optional[str] = None,
                     question: Optional[str] = None, nice_only: bool = False,
                     max_tries: int = 80, index: int = 0, show_answer: bool = False,
                     post: Optional[Callable[[Problem], Any]] = None
                     ) -> Tuple[Problem, "DrawList"]:
    """Sample -> build -> verify -> layout, retrying with fresh samples."""
    if family not in REGISTRY:
        raise SimulatorError(f"unknown family {family!r}; see --list")
    gen = REGISTRY[family]()
    style = style or Style()
    fixed: Dict[str, Any] = {}
    if preset:
        if preset not in gen.PRESETS:
            raise SimulatorError(f"family {family!r} has no preset {preset!r}; presets: {list(gen.PRESETS)}")
        fixed.update(gen.PRESETS[preset])
    fixed.update(coerce_overrides(gen, overrides or {}))
    rng = random.Random(seed)
    errors: List[str] = []
    fallback = None
    for attempt in range(max_tries):
        try:
            params = gen.sample(rng, fixed)
            prob = gen.build(dict(params), rng)
            prob.family, prob.seed, prob.style = family, seed, style
            prob.params = {k: params[k] for k in params}
            prob.id = f"{family}-{index:05d}-{seed & 0xffff:04x}"
            if question:
                prob.question = question
            eq_text = prob.figure.equality_text()
            if eq_text and eq_text not in prob.extra_text:
                prob.extra_text.append(eq_text)
            if nice_only and not prob.answer.is_nice():
                raise InvalidParams("answer is not an integer / exact value")
            bad = verify_problem(prob, style)
            if bad:
                raise VerificationError("; ".join(f"{c.name} (expected {c.expected}, got {c.got})" for c in bad[:4]))
            ids = [pid for pid in prob.figure.points if not pid.startswith("_")]
            prob.letters = assign_letters(ids, style, random.Random(seed ^ 0x5EED))
            try:
                dl = layout(prob, style, strict=True, show_answer=show_answer)
            except LayoutError as e:
                if fallback is None:
                    fallback = (prob, e)
                raise
            if post is not None:
                post(prob)          # e.g. the --vlm diagram; a LayoutError there resamples too
            return prob, dl
        except (InvalidParams, GeometryError, VerificationError, LayoutError) as e:
            errors.append(f"{type(e).__name__}: {e}")
            continue
        except SimulatorError:
            raise
        except Exception as e:  # noqa: BLE001 -- a family bug on one sample: record it and resample
            errors.append(f"{type(e).__name__}: {e} [{traceback.format_exc(limit=2).splitlines()[-2].strip()}]")
            continue
    if fallback is not None:
        prob, err = fallback
        prob.checks.append(Check("layout:strict", False, "no overlaps", str(err)))
        dl = layout(prob, style, strict=False, show_answer=show_answer)
        return prob, dl
    tail = "\n  ".join(errors[-5:])
    raise GenerationError(f"{family}: no valid problem after {max_tries} tries; last errors:\n  {tail}")


# =============================================================================
# 10. Problem families
# =============================================================================
def _langley_solve(apex: float, b: float, c: float) -> Tuple[float, float]:
    """Langley configuration: returns (x = angle BEF, y = angle CFE)."""
    be = (180.0 - apex) / 2.0
    r = math.radians
    BE = math.sin(r(be)) / math.sin(r(b + be))
    BF = math.sin(r(c)) / math.sin(r(be + c))
    x = math.degrees(math.atan2(BF * math.sin(r(be - b)), BE - BF * math.cos(r(be - b))))
    CF = math.sin(r(be)) / math.sin(r(c + be))
    CE = math.sin(r(b)) / math.sin(r(be + b))
    y = math.degrees(math.atan2(CE * math.sin(r(be - c)), CF - CE * math.cos(r(be - c))))
    return x, y


@functools.lru_cache(maxsize=1)
def langley_integer_table() -> Tuple[Tuple[int, int, int, int, int], ...]:
    """All (apex, b, c, x, y) with even apex, integer b != c and integer x."""
    out = []
    for apex in range(2, 179, 2):
        be = (180 - apex) // 2
        for b in range(1, be):
            for c in range(1, be):
                if b == c:
                    continue
                x, y = _langley_solve(apex, b, c)
                if abs(x - round(x)) < 1e-7 and x > 0.5:
                    out.append((apex, b, c, int(round(x)), int(round(y)) if is_int(y, 1e-7) else -1))
    return tuple(out)


@register
class Langley(ProblemGenerator):
    name = "langley"
    summary = ("Langley's adventitious angles: isosceles triangle ABC (AB = AC) with cevians BE and CF; "
               "find angle BEF (or CFE).")
    tags = ("triangle", "angle", "cevian", "hard")
    difficulty = "hard"
    PARAMS = (
        ParamSpec("apex", "int", 20, 2, 178, 2, help="apex angle A (even, degrees)"),
        ParamSpec("cbe", "int", 60, 1, 88, help="angle CBE at B (between BC and BE)"),
        ParamSpec("bcf", "int", 50, 1, 88, help="angle BCF at C (between CB and CF)"),
        ParamSpec("ask", "choice", "x", choices=("x", "y"), help="x = angle BEF, y = angle CFE"),
        ParamSpec("mode", "choice", "integer", choices=("classic", "integer", "free"),
                  help="classic: apex 20 integer configs; integer: any integer-answer config; free: random"),
        ParamSpec("show_apex", "bool", False, help="label the apex angle"),
        ParamSpec("show_equal", "bool", False, help="tick marks on AB = AC"),
        ParamSpec("arcs", "choice", "auto", choices=("auto", "none", "all"),
                  help="angle arcs: auto (only for far labels), none (like the classic figure), all"),
    )
    PRESETS = {
        "reference": dict(apex=20, cbe=60, bcf=50, ask="x", mode="free", show_apex=False, show_equal=False,
                          arcs="none"),
        "classic": dict(apex=20, cbe=60, bcf=50, ask="x", mode="free"),
        "langley2": dict(apex=20, cbe=70, bcf=60, ask="x", mode="free"),
    }
    GOLDEN = [
        (dict(apex=20, cbe=60, bcf=50, ask="x", mode="free"), 30.0),
        (dict(apex=20, cbe=60, bcf=50, ask="y", mode="free"), 80.0),
        (dict(apex=20, cbe=70, bcf=60, ask="x", mode="free"), 20.0),
        (dict(apex=50, cbe=30, bcf=40, ask="x", mode="free"), 46.307835),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        mode = pk("mode", lambda: rng.choice(["classic", "integer", "integer", "free"]))
        pk.default("ask")
        pk.default("show_apex")
        pk.default("show_equal")
        pk("arcs", lambda: "auto")
        if mode in ("classic", "integer") and not {"apex", "cbe", "bcf"} <= set(fixed):
            m = 8
            table = [t for t in langley_integer_table()
                     if (mode == "integer" or t[0] == 20)
                     and all(v >= m for v in (t[1], (180 - t[0]) // 2 - t[1], t[2], (180 - t[0]) // 2 - t[2], t[3]))
                     and (fixed.get("apex") is None or t[0] == int(fixed["apex"]))
                     and (fixed.get("cbe") is None or t[1] == int(fixed["cbe"]))
                     and (fixed.get("bcf") is None or t[2] == int(fixed["bcf"]))]
            if pk.values["ask"] == "y":
                table = [t for t in table if t[4] >= m] or table
            if not table:
                raise InvalidParams("no integer Langley configuration matches the fixed parameters")
            a, b, c, _, _ = rng.choice(table)
            pk("apex", lambda: a)
            pk("cbe", lambda: b)
            pk("bcf", lambda: c)
        else:
            a = pk("apex", lambda: rng.randrange(12, 101, 2))
            be = (180 - a) // 2
            pk("cbe", lambda: rng.randint(8, max(8, be - 8)))
            pk("bcf", lambda: rng.randint(8, max(8, be - 8)))
        return pk.values

    def build(self, p, rng):
        a, b, c = p["apex"], p["cbe"], p["bcf"]
        if a % 2:
            raise InvalidParams("apex must be even so the base angles are integers")
        be = (180 - a) / 2
        if not (0 < b < be and 0 < c < be) or b == c:
            raise InvalidParams("need 0 < cbe, bcf < base angle and cbe != bcf")
        f = Figure()
        B, C = f.pt("B", V(0, 0)), f.pt("C", V(1, 0))
        A = f.pt("A", V(0.5, 0.5 * math.tan(math.radians(be))))
        E, _, sE = ray_segment(B, rotate_toward(C - B, A - B, b), A, C)
        F, _, sF = ray_segment(C, rotate_toward(B - C, A - C, c), A, B)
        f.pt("E", E)
        f.pt("F", F)
        f.poly(["A", "B", "C"])
        f.seg("B", "E")
        f.seg("C", "F")
        f.seg("F", "E")
        f.orientation_hint = -90.0
        f.allow_rotation = False          # thin figure: keep the classic B-top / C-bottom / A-right view
        arcs = p.get("arcs", "auto")
        f.auto_arcs = arcs == "auto"
        n_arcs = 1 if arcs == "all" else 0
        f.angle("B", "C", "E", value=b, arcs=n_arcs)
        f.angle("B", "E", "A", value=be - b, arcs=n_arcs)
        f.angle("C", "B", "F", value=c, arcs=n_arcs)
        f.angle("C", "F", "A", value=be - c, arcs=n_arcs)
        if p.get("show_apex"):
            f.angle("A", "B", "C", value=a, arcs=n_arcs)
        if p.get("show_equal"):
            f.tick("A", "B")
            f.tick("A", "C")
        x, y = _langley_solve(a, b, c)
        ask = p["ask"]
        val = x if ask == "x" else y
        if ask == "x":
            f.unknown_angle("E", "B", "F", val, arcs=n_arcs)
        else:
            f.unknown_angle("F", "C", "E", val, arcs=n_arcs)
        ans = Answer(val, "deg")
        prob = Problem(self.name, p, f, "**Solve for *{x}***", ans, difficulty=self.difficulty)
        if not (0 < sE < 1 and 0 < sF < 1):
            raise InvalidParams("cevian feet outside the sides")
        measured = f.ang("B", "E", "F") if ask == "x" else f.ang("C", "F", "E")
        prob.check("answer:formula_vs_coords", val, measured, 1e-6)
        prob.check("isosceles:AB=AC", f.dist("A", "B"), f.dist("A", "C"), 1e-12, rel=True)
        if not p.get("show_equal"):
            prob.extra_text = []
        prob.solution = self._solution(a, b, c, be, x, y, ask)
        return prob

    @staticmethod
    def _solution(a, b, c, be, x, y, ask) -> List[str]:
        d = "{deg}"
        if (a, b, c) == (20, 60, 50) and ask == "x":
            return [
                f"In {{tri}}{{A}}{{B}}{{C}}: {{angle}}{{B}} = 60{d} + 20{d} = 80{d} and {{angle}}{{C}} = 50{d} + 30{d} = 80{d}, so {{A}}{{B}} = {{A}}{{C}} and {{angle}}{{A}} = 20{d}.",
                f"In {{tri}}{{B}}{{C}}{{F}}: {{angle}}{{B}}{{C}}{{F}} = 50{d} and {{angle}}{{C}}{{B}}{{F}} = 80{d}, so {{angle}}{{B}}{{F}}{{C}} = 50{d} and {{B}}{{F}} = {{B}}{{C}}.",
                f"Choose {{AUX1}} on {{A}}{{C}} with {{angle}}{{AUX1}}{{B}}{{C}} = 20{d}. Then {{angle}}{{B}}{{AUX1}}{{C}} = 180{d} − 20{d} − 80{d} = 80{d} = {{angle}}{{B}}{{C}}{{AUX1}}, so {{B}}{{AUX1}} = {{B}}{{C}}.",
                f"Hence {{B}}{{F}} = {{B}}{{AUX1}}, and {{angle}}{{F}}{{B}}{{AUX1}} = 80{d} − 20{d} = 60{d}, so {{tri}}{{B}}{{F}}{{AUX1}} is equilateral: {{AUX1}}{{F}} = {{AUX1}}{{B}}.",
                f"In {{tri}}{{B}}{{AUX1}}{{E}}: {{angle}}{{AUX1}}{{B}}{{E}} = 60{d} − 20{d} = 40{d} and {{angle}}{{B}}{{AUX1}}{{E}} = 180{d} − 80{d} = 100{d}, so {{angle}}{{AUX1}}{{E}}{{B}} = 40{d} and {{AUX1}}{{E}} = {{AUX1}}{{B}}.",
                f"So {{AUX1}}{{E}} = {{AUX1}}{{B}} = {{AUX1}}{{F}}: {{tri}}{{AUX1}}{{E}}{{F}} is isosceles with {{angle}}{{F}}{{AUX1}}{{E}} = 180{d} − 60{d} − 80{d} = 40{d}, hence {{angle}}{{AUX1}}{{E}}{{F}} = 70{d}.",
                f"Therefore {{x}} = {{angle}}{{B}}{{E}}{{F}} = {{angle}}{{AUX1}}{{E}}{{F}} − {{angle}}{{AUX1}}{{E}}{{B}} = 70{d} − 40{d} = 30{d}.",
            ]
        steps = [
            f"{{angle}}{{B}} = {fmt_num(b)}{d} + {fmt_num(be - b)}{d} = {fmt_num(be)}{d} and {{angle}}{{C}} = {fmt_num(c)}{d} + {fmt_num(be - c)}{d} = {fmt_num(be)}{d}, "
            f"so {{tri}}{{A}}{{B}}{{C}} is isosceles with {{angle}}{{A}} = 180{d} − 2·{fmt_num(be)}{d} = {fmt_num(a)}{d}. Take {{B}}{{C}} = 1.",
            f"In {{tri}}{{B}}{{C}}{{E}}: {{angle}}{{B}}{{E}}{{C}} = 180{d} − {fmt_num(b)}{d} − {fmt_num(be)}{d} = {fmt_num(180 - b - be)}{d}; by the law of sines "
            f"{{B}}{{E}} = sin {fmt_num(be)}{d} / sin {fmt_num(b + be)}{d}, {{C}}{{E}} = sin {fmt_num(b)}{d} / sin {fmt_num(b + be)}{d}.",
            f"In {{tri}}{{B}}{{C}}{{F}}: {{angle}}{{B}}{{F}}{{C}} = {fmt_num(180 - c - be)}{d}; {{B}}{{F}} = sin {fmt_num(c)}{d} / sin {fmt_num(c + be)}{d}, "
            f"{{C}}{{F}} = sin {fmt_num(be)}{d} / sin {fmt_num(c + be)}{d}.",
        ]
        if ask == "x":
            steps.append(f"In {{tri}}{{B}}{{E}}{{F}}: {{angle}}{{F}}{{B}}{{E}} = {fmt_num(be - b)}{d}, so tan {{x}} = "
                         f"{{B}}{{F}}·sin {fmt_num(be - b)}{d} / ({{B}}{{E}} − {{B}}{{F}}·cos {fmt_num(be - b)}{d}).")
            steps.append(f"Evaluating gives {{x}} = {{angle}}{{B}}{{E}}{{F}} = {fmt_num(x)}{d}.")
        else:
            steps.append(f"In {{tri}}{{C}}{{F}}{{E}}: {{angle}}{{E}}{{C}}{{F}} = {fmt_num(be - c)}{d}, so tan {{x}} = "
                         f"{{C}}{{E}}·sin {fmt_num(be - c)}{d} / ({{C}}{{F}} − {{C}}{{E}}·cos {fmt_num(be - c)}{d}).")
            steps.append(f"Evaluating gives {{x}} = {{angle}}{{C}}{{F}}{{E}} = {fmt_num(y)}{d}.")
        return steps



# =============================================================================
# 10a. Families: triangles
# =============================================================================
# Triangle problem families (T2-T7) for math_simulator.py.
#
#     triangle_exterior    exterior-angle theorem (forward / reverse / algebraic / two exteriors)
#     isosceles_chain      zig-zag of equal segments between two rays; closed 36-72-72 type chains
#     triangle_bisectors   incentre / excentre / mixed internal-external bisector angles
#     two_cevians          two cevians: direct angle chase and trigonometric Ceva
#     triangle_centers     circumcentre / orthocentre angle chase (optional obtuse)
#     altitude_bisector    angle between altitude and angle bisector from the same vertex
#
# Load with:  python math_simulator.py --plugin parts/fam_triangles.py ...
# All figures are constructed from the parameters; every answer is computed by the
# theorem route and compared with the value measured on the coordinates.
import functools
import math
import random
from fractions import Fraction
from string import Template

__all__ = []

BASE = 10.0          # world length of BC (angle problems: lengths are not labelled)

_FIND = ("**Find *{x}***", "**Solve for *{x}***", "**Find the value of *{x}***",
         "**Calculate *{x}***", "**Determine *{x}***")
_FIND_ALG = ("**Solve for *{x}***", "**Find the value of *{x}***", "**Find *{x}***")


def _tri_t(_tpl: str, /, **kw) -> str:
    """Template helper: `$name` -> fmt_num(value); markup braces are untouched."""
    return Template(_tpl).substitute({k: (fmt_num(v) if isinstance(v, (int, float)) else v)
                                   for k, v in kw.items()})


def _tri_expr(k: int, m: int) -> str:
    """Angle expression label: 'x', '3x', '(2x + 10)', '(x − 5)' + degree mark."""
    s = ("" if k == 1 else str(k)) + "{x}"
    if m > 0:
        s = f"({s} + {m})"
    elif m < 0:
        s = f"({s} − {-m})"
    return s + "{deg}"


def _expr_plain(k: int, m: int) -> str:
    s = ("" if k == 1 else str(k)) + "{x}"
    if m > 0:
        s += f" + {m}"
    elif m < 0:
        s += f" − {-m}"
    return s


def _num(v) -> str:
    return fmt_num(v).replace("-", "−")


def _tri_lin(k: int) -> str:
    return ("" if k == 1 else str(k)) + "{x}"


def _ival(fixed, name):
    v = fixed.get(name)
    return None if v is None else int(float(v))


def _pick_angles(pk, rng, fixed, ok, lo=20, hi=140, tries=400):
    """Pick integer triangle angles A, B, C (sum 180) honouring fixed values and a predicate."""
    fA, fB, fC = _ival(fixed, "A"), _ival(fixed, "B"), _ival(fixed, "C")
    A = B = C = None
    for _ in range(tries):
        A = fA if fA is not None else (180 - fB - fC if fB is not None and fC is not None
                                       else rng.randint(lo, hi))
        B = fB if fB is not None else (180 - A - fC if fC is not None else rng.randint(lo, hi))
        C = fC if fC is not None else 180 - A - B
        if A + B + C == 180 and min(A, B, C) > 0 and ok(A, B, C):
            break
    pk("A", lambda: A)
    pk("B", lambda: B)
    pk("C", lambda: C)
    return A, B, C


def _triangle(fig: Figure, A: float, B: float, C: float, base: float = BASE):
    if abs(A + B + C - 180) > 1e-9 or min(A, B, C) <= 0:
        raise InvalidParams("triangle angles must be positive and sum to 180")
    pa, pb, pc = triangle_by_base_angles(B, C, base)
    fig.pt("A", pa)
    fig.pt("B", pb)
    fig.pt("C", pc)
    return pa, pb, pc


def _tri_ans_deg(v: float, exact: Optional[Fraction] = None) -> Answer:
    if exact is not None and exact.denominator != 1:
        e = Exact.q(exact)
        return Answer(float(exact), "deg", exact=e, display=f"{e.display()}° ≈ {fmt_num(float(exact), 2)}°")
    return Answer(v, "deg")


_ROOM_STYLE = Style()
OWN_RATIO = 0.7
_CLEAR_CM = 0.07          # math_simulator._Placer.CLEAR


def _view_scale(fig: Figure, style: Style = _ROOM_STYLE, spread: float = 0.0) -> float:
    """cm-per-world-unit scale of the default rendering (orientation hint); with spread > 0
    the smallest scale over rotations hint ± spread is used."""
    pts = fig.all_world_points()
    base = fig.orientation_hint or 0.0
    if spread <= 0 and fig.allow_rotation:
        # --orientation random may turn the figure any way: use the worst-case (smallest) scale,
        # otherwise a label that fits upright is pushed past the next line when the figure is
        # rotated so that its long side meets the (shorter) height limit
        rots = [base + 10.0 * k for k in range(18)]
    else:
        rots = [base] if spread <= 0 else [base + k * spread / 3.0 for k in range(-3, 4)]
    best = 1e18
    for rot in rots:
        rp = [q.rot(rot) for q in pts]
        w = max(q.x for q in rp) - min(q.x for q in rp)
        h = max(q.y for q in rp) - min(q.y for q in rp)
        best = min(best, style.fig_w_cm / max(w, 1e-9), style.fig_h_cm / max(h, 1e-9))
    return best


def _ray_room(fig: Figure, v: V, d: V) -> float:
    """World distance from v along direction d to the first stroke not incident to v."""
    best = float("inf")
    for sg in fig.segments:
        a, b = fig.P(sg.a), fig.P(sg.b)
        if dist_point_segment(v, a, b) < 1e-7:
            continue
        r = line_params(v, d, a, b - a)
        if r is not None and r[0] > 1e-9 and -1e-9 <= r[1] <= 1 + 1e-9:
            best = min(best, r[0])
    for c in fig.circles:
        for t, _ in circle_line(c.c, c.r, v, d):
            if t > 1e-6:
                best = min(best, t)
    return best


def _label_margins(f: Figure, m, scale: float, style: Style = _ROOM_STYLE,
                   max_frac: float = 0.55) -> Optional[Tuple[float, float]]:
    """(room, near, own-vertex) margins in cm for the label of angle mark m (None = not checked)."""
    if not m.text or m.right or m.role == "mark" or m.reflex:
        return None
    gg = style.label_gap_cm + style.lw_main_pt * PT_CM / 2
    v, P, Q = f.P(m.v), f.P(m.p), f.P(m.q)
    u1, u2 = (P - v).unit(), (Q - v).unit()
    theta = angle_at(P, v, Q)
    if theta > 179.0:
        return None
    bis = (u1 + u2).unit()
    tw, th = text_size(parse_rich(m.text, "x", style.degree, True), style.angle_pt)
    big, small = max(tw, th) / 2, min(tw, th) / 2
    need = (gg + big) / math.sin(math.radians(theta / 2)) + small
    need = max(need, style.angle_label_min_cm + small)
    # extent of the label box beyond its centre along the bisector: the text box is axis-aligned
    # on the page, so this depends on the drawing rotation (worst case = half-diagonal when the
    # figure may be turned any way); plus the placer's stroke clearance
    if f.allow_rotation:
        far = math.hypot(tw, th) / 2
    else:
        far = _supp(bis.rot(f.orientation_hint or 0.0), tw, th)
    far += _CLEAR_CM
    room = min(_ray_room(f, v, bis), min(v.dist(P), v.dist(Q))) * scale - (far - small)
    # other labelled points close to the bisector (their letters / angle labels sit there)
    for pt in f.points.values():
        if not pt.show or pt.p.dist(v) < 1e-9:
            continue
        if abs(u1.cross(pt.p - v)) < 1e-7 or abs(u2.cross(pt.p - v)) < 1e-7:
            continue            # on an arm of the angle: its letter sits outside the wedge
        t = (pt.p - v).dot(bis)
        off = abs(bis.cross(pt.p - v)) * scale
        if t > 0 and off < 0.6:
            room = min(room, t * scale - 0.55)
    # a label pushed more than ~half-way along its shorter arm reads as the other vertex's angle
    arm = min(v.dist(P), v.dist(Q)) * scale
    # the label must sit closer to its own vertex than to any other lettered point, otherwise it
    # reads as that point's angle (thin wedges push the label out towards the next vertex)
    # (a label clearly between the two arms still reads as its own angle when it is only a little
    # nearer another point, e.g. the thin base angles of two crossing cevians: ratio OWN_RATIO)
    cdist = need - small
    c = v + bis * (cdist / scale)
    own = min((c.dist(pt.p) * scale - OWN_RATIO * cdist - 0.1 for pt in f.points.values()
               if pt.show and pt.p.dist(v) > 1e-9), default=1.0)
    return room - need, max_frac * arm - need + small, own, _box_clearance(f, m.v, v, bis, cdist, scale, tw, th)


def _box_clearance(f: Figure, vid: str, v: V, bis: V, cdist: float, scale: float,
                   tw: float, th: float) -> float:
    """Best clearance (cm, minus the placer's margin) of the label box over the core's
    candidate distances along the bisector, against strokes not through the vertex (also
    those crossing the wedge sideways, which the ray test misses) and other points' letters.
    The box is taken in its page orientation for an upright figure, else as its circumcircle."""
    rot = f.orientation_hint or 0.0
    R = math.hypot(tw, th) / 2
    allsegs = [(f.P(g.a), f.P(g.b)) for g in f.segments]
    segs = [(a, b) for a, b in allsegs if dist_point_segment(v, a, b) > 1e-7]
    through_v = [(a, b) for a, b in allsegs if dist_point_segment(v, a, b) <= 1e-7]
    pts = []
    for pt in f.points.values():
        if not pt.show or pt.p.dist(v) < 1e-9:
            continue
        # a point on a line through the vertex usually has its letter outside the wedge
        on_arm = any(dist_point_segment(pt.p, a, b) < 1e-7 for a, b in through_v)
        pts.append((pt.p, 0.25 if on_arm else 0.55))
    best = -1e9
    for k in (1.0, 1.15, 1.35, 1.6, 2.0):
        c = v + bis * (cdist * k / scale)
        if f.allow_rotation:
            cl = min((dist_point_segment(c, a, b) * scale - R for a, b in segs), default=9.0)
            cl = min([cl] + [abs(c.dist(ci.c) - ci.r) * scale - R for ci in f.circles
                             if abs(v.dist(ci.c) - ci.r) > 1e-7])
            cl = min([cl] + [c.dist(q) * scale - R - rq for q, rq in pts])
        else:
            cc = c.rot(rot) * scale
            box = Box(cc.x, cc.y, tw, th)
            cl = min((seg_box_dist(a.rot(rot) * scale, b.rot(rot) * scale, box) for a, b in segs), default=9.0)
            cl = min([cl] + [abs(c.dist(ci.c) - ci.r) * scale - R for ci in f.circles
                             if abs(v.dist(ci.c) - ci.r) > 1e-7])
            cl = min([cl] + [box.dist_point(q.rot(rot) * scale) - rq for q, rq in pts])
        best = max(best, cl)
    return best - _CLEAR_CM


def label_room_checks(prob: Problem, style: Style = _ROOM_STYLE, max_frac: float = 0.55) -> None:
    """Legibility guard: every labelled angle must have room for its label inside its own
    wedge, before the bisector ray meets another stroke (the core layout may otherwise push
    labels of thin wedges past the next line, where they read as a different angle)."""
    f = prob.figure
    if f.allow_rotation:
        # labels must fit at the worst-case scale over all rotations (--orientation random);
        # a figure whose labels only fit in its designed orientation is kept upright instead
        sc = _view_scale(f, style)
        if any(r is not None and min(r) < 0 for r in (_label_margins(f, m, sc, style, max_frac)
                                                       for m in f.angles)):
            f.allow_rotation = False
    scale = _view_scale(f, style)
    for m in f.angles:
        r = _label_margins(f, m, scale, style, max_frac)
        if r is None:
            continue
        prob.require(f"legible:label_room:{m.p}{m.v}{m.q}", r[0] >= 0, round(r[0], 3))
        prob.require(f"legible:label_near:{m.p}{m.v}{m.q}", r[1] >= 0, round(r[1], 3))
        prob.require(f"legible:label_own_vertex:{m.p}{m.v}{m.q}", r[2] >= 0, round(r[2], 3))
        prob.require(f"legible:label_box_clear:{m.p}{m.v}{m.q}", r[3] >= 0, round(r[3], 3))
    if all(c.ok for c in prob.checks):
        trial_layout_checks(prob, style)


# label boxes are axis-aligned on the page and symmetric, so rotation r behaves like r + 180 and a
# mirrored drawing at r like the plain one at 180 − r: 0..157.5 in 22.5° steps covers all orientations
# (the failure windows seen are >= 30° wide)
_TRIAL_ROTS = tuple(22.5 * k for k in range(8))
_TRIAL_CACHE: Dict[Any, Tuple[bool, List[str]]] = {}
PLACED_OWN_RATIO = 0.6


def _placed_label_faults(prob: Problem, style: Style) -> List[str]:
    """Run the core layout and check where it actually put each angle label: inside its own
    wedge, reachable from its vertex without crossing another stroke, and not much nearer to
    another lettered point than to its own vertex.  (The core placer falls back to ANY
    stroke-free spot, e.g. across the next line, when the wedge is blocked by vertex letters
    or by strokes crossing the wedge sideways, which the ray-based room check cannot see.)"""
    f = prob.figure
    try:
        dl = layout(prob, style, strict=True)
    except LayoutError as e:
        return [f"layout:{e}"]
    rot, refl = _resolve_orientation(f, style, prob.seed)
    s0 = Sim(rot, refl)
    w = [s0(q) for q in f.all_world_points()]
    minx, maxx = min(q.x for q in w), max(q.x for q in w)
    miny, maxy = min(q.y for q in w), max(q.y for q in w)
    sc = min(style.fig_w_cm / max(maxx - minx, 1e-9), style.fig_h_cm / max(maxy - miny, 1e-9))
    sim = Sim(rot, refl, sc, V(-minx * sc, -miny * sc))
    P = {k: sim(pt.p) for k, pt in f.points.items()}
    off = None
    sg = f.segments[0]
    for it in dl.items:          # the canvas shift (margins, title block): match the first segment
        if isinstance(it, StrokeP) and len(it.ops) == 2 and it.ops[0][0] == "M" and it.ops[1][0] == "L":
            o = it.ops[0][1] - P[sg.a]
            if (it.ops[1][1] - o).dist(P[sg.b]) < 1e-6:
                off = o
                break
    if off is None:
        return []
    texts = [t for t in dl.items if isinstance(t, TextP) and t.role == "angle"]
    marks = sorted((m for m in f.angles if m.text), key=lambda m: 0 if m.role == "unknown" else 1)
    faults = []
    for m, t in zip(marks, texts):
        if m.reflex or m.right:
            continue
        v, p, q = P[m.v] + off, P[m.p] + off, P[m.q] + off
        c = t.pos
        u1, u2, d = (p - v).unit(), (q - v).unit(), c - v
        name = f"{m.p}{m.v}{m.q}"
        if not (u1.cross(d) * u1.cross(u2) > 0 and u2.cross(d) * u2.cross(u1) > 0):
            faults.append(f"outside_wedge:{name}")
            continue
        for g in f.segments:
            a, b = P[g.a] + off, P[g.b] + off
            if dist_point_segment(v, a, b) > 1e-6 and seg_intersect(v, c, a, b) is not None:
                faults.append(f"crosses_{g.a}{g.b}:{name}")
                break
        own = d.norm()
        near = min(((c - (P[k] + off)).norm() for k, pt in f.points.items()
                    if pt.show and k != m.v), default=1e9)
        if near < PLACED_OWN_RATIO * own:
            faults.append(f"nearer_other_point:{name}")
    return faults


def trial_layout_checks(prob: Problem, style: Style = _ROOM_STYLE) -> None:
    """Lay the figure out (placeholder letters) at several rotations when it may be rotated,
    else at its designed orientation (plain and mirrored); a figure whose labels only land
    correctly upright is kept upright."""
    f = prob.figure
    # geometry + label texts determine the result (the rng only varies the title text), and the
    # rejection sampler builds the accepted parameters twice: cache
    key = (f.coord_hash(), f.allow_rotation, f.orientation_hint, style.fig_w_cm, style.fig_h_cm,
           tuple((m.v, m.p, m.q, m.text, m.arcs) for m in f.angles),
           tuple(sorted((k, pt.show) for k, pt in f.points.items())))
    if key in _TRIAL_CACHE:
        f.allow_rotation, fl = _TRIAL_CACHE[key]
        prob.require("legible:placed_labels", not fl, ", ".join(fl[:3]))
        return
    if len(_TRIAL_CACHE) > 4000:
        _TRIAL_CACHE.clear()
    saved = (dict(prob.letters), prob.seed)
    prob.letters = {pid: display_id(pid) for pid in f.points if not pid.startswith("_")}
    try:
        def faults(rots, refls):
            for r in rots:
                for rf in refls:
                    st = style.updated(orientation=str(r), reflect=rf)
                    fl = _placed_label_faults(prob, st)
                    if fl:
                        return fl
            return []
        if f.allow_rotation:
            base = f.orientation_hint or 0.0
            if faults([base + r for r in _TRIAL_ROTS], ["no"]):
                f.allow_rotation = False
        fl = [] if f.allow_rotation else faults([f.orientation_hint or 0.0], ["no", "yes"])
        _TRIAL_CACHE[key] = (f.allow_rotation, fl)
        prob.require("legible:placed_labels", not fl, ", ".join(fl[:3]))
    finally:
        prob.letters, prob.seed = saved


def textify_cramped(prob: Problem, style: Style = _ROOM_STYLE, max_frac: float = 0.55) -> None:
    """room_check=False (classic cramped configurations): a GIVEN angle whose label has no room
    in its own wedge is removed from the figure and stated in the text instead
    ("∠PCA = 20°"), so no label is pushed across a line where it reads as another angle.
    Unknown labels stay in the figure."""
    f = prob.figure
    scale = _view_scale(f, style)
    moved = []
    keep = []
    for m in f.angles:
        r = _label_margins(f, m, scale, style, max_frac)
        if r is not None and m.role == "given" and m.value is not None and min(r) < 0:
            moved.append(m)
        else:
            keep.append(m)
    if not moved:
        return
    f.angles = keep
    parts = [f"{{angle}}{{{m.p}}}{{{m.v}}}{{{m.q}}} = {m.text}" for m in moved]
    lines, cur = [], ""
    for s in parts:                       # at most ~2 givens per text line
        cur = s if not cur else cur + ", " + s
        if cur.count("{angle}") >= 2:
            lines.append(cur + ".")
            cur = ""
    if cur:
        lines.append(cur + ".")
    prob.extra_text = list(prob.extra_text) + lines


class _RejectionSampler(ProblemGenerator):
    """sample() = rejection sampling over _sample1(): a candidate is kept only if it builds and
    passes every family + generic check (so generate_problem nearly always succeeds first try)."""
    SAMPLE_TRIES = 40

    def _sample1(self, rng, fixed):
        return ProblemGenerator.sample(self, rng, fixed)

    def _valid(self, vals) -> bool:
        try:
            prob = self.build(dict(vals), random.Random(0))
            return not verify_problem(prob, _ROOM_STYLE)
        except (SimulatorError, ValueError, ZeroDivisionError):
            return False

    STICKY: Tuple[str, ...] = ()     # kept from the first draw, so rejection does not skew the mix

    def sample(self, rng, fixed):
        vals = prev = None
        fx = dict(fixed)
        for i in range(self.SAMPLE_TRIES):
            vals = self._sample1(rng, fx)
            if vals == prev or self._valid(vals):      # fully fixed parameters: no point retrying
                break
            if i == 0:
                fx.update({k: vals[k] for k in self.STICKY if k in vals and k not in fixed})
            prev = vals
        return vals


# =============================================================================
# T2  triangle_exterior
# =============================================================================
@register
class TriangleExterior(_RejectionSampler):
    name = "triangle_exterior"
    STICKY = ("variant",)
    summary = ("Exterior angle theorem in a triangle: exterior angle = sum of the remote interior "
               "angles (forward, reverse, algebraic, two exterior angles).")
    tags = ("triangle", "angle", "easy")
    difficulty = "easy"
    VARIANTS = ("forward", "reverse", "algebraic_ext", "algebraic_sum", "two_exterior")
    PARAMS = (
        ParamSpec("variant", "choice", "forward", choices=VARIANTS,
                  help="forward: x = ∠ACD = A + B; reverse: x = ext − known; algebraic_ext: "
                       "expressions in x with ext = A + B; algebraic_sum: expressions summing to 180; "
                       "two_exterior: exterior angles at B and C, x = ∠A"),
        ParamSpec("A", "int", 70, 15, 150, help="angle BAC"),
        ParamSpec("B", "int", 50, 15, 150, help="angle ABC"),
        ParamSpec("C", "int", 60, 15, 150, help="angle ACB (= 180 − A − B)"),
        ParamSpec("known", "choice", "A", choices=("A", "B"), help="reverse: which remote interior angle is given"),
        ParamSpec("x0", "int", 20, 5, 40, help="algebraic: the value of x"),
        ParamSpec("kA", "int", 2, 1, 5, help="algebraic: coefficient of x in ∠A"),
        ParamSpec("mA", "int", 30, -30, 40, help="algebraic: constant in ∠A"),
        ParamSpec("kB", "int", 1, 1, 5, help="algebraic: coefficient of x in ∠B"),
        ParamSpec("mB", "int", 30, -30, 40, help="algebraic: constant in ∠B"),
        ParamSpec("k3", "int", 3, 1, 6, help="algebraic: coefficient of x in the exterior angle (ext) or ∠C (sum)"),
        ParamSpec("m3", "int", 0, -90, 120, help="algebraic: constant of the third expression (derived)"),
        ParamSpec("ext", "float", 0.45, 0.3, 0.6, help="extension length as a fraction of BC"),
        ParamSpec("line_text", "bool", False, help="add the line 'BCD is a straight line'"),
        ParamSpec("room_check", "bool", True,
                  help="require room for every angle label inside its wedge (off: cramped given angles are stated in the text instead)"),
    )
    PRESETS = {
        "classic": dict(variant="forward", A=70, B=50, C=60),
        "reverse": dict(variant="reverse", A=45, B=65, C=70, known="A"),
        "algebra": dict(variant="algebraic_ext", x0=20, kA=2, mA=10, kB=1, mB=30, k3=4, A=50, B=50, C=80, m3=20),
        "sum": dict(variant="algebraic_sum", x0=25, kA=2, mA=0, kB=1, mB=15, k3=3, A=50, B=40, C=90, m3=15),
        "two_exterior": dict(variant="two_exterior", A=50, B=60, C=70),
    }
    GOLDEN = [
        (dict(variant="forward", A=70, B=50, C=60, ext=0.45, line_text=False), 120.0),
        (dict(variant="reverse", A=45, B=65, C=70, known="A", ext=0.45, line_text=False), 65.0),
        (dict(variant="reverse", A=45, B=65, C=70, known="B", ext=0.45, line_text=False), 45.0),
        (dict(variant="two_exterior", A=50, B=60, C=70, ext=0.45, line_text=False), 50.0),
        (dict(variant="forward", A=60, B=40, C=80, ext=0.45, line_text=True), 100.0),
        (dict(variant="algebraic_ext", x0=20, kA=2, mA=10, kB=1, mB=30, k3=4, m3=20, A=50, B=50, C=80,
              ext=0.45, line_text=False), 20.0),
        (dict(variant="algebraic_sum", x0=25, kA=2, mA=0, kB=1, mB=15, k3=3, m3=15, A=50, B=40, C=90,
              ext=0.45, line_text=False), 25.0),
    ]

    def _sample1(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        pk("room_check", lambda: True)
        v = pk("variant", lambda: rng.choice(self.VARIANTS))
        pk("ext", lambda: round(rng.uniform(0.32, 0.55), 3))
        pk("line_text", lambda: rng.random() < 0.4)
        pk("known", lambda: rng.choice(["A", "B"]))
        if v in ("algebraic_ext", "algebraic_sum"):
            fx = {k: _ival(fixed, k) for k in ("x0", "kA", "mA", "kB", "mB", "k3", "m3")}
            best = None
            for _ in range(400):
                x0 = fx["x0"] if fx["x0"] is not None else rng.randint(5, 40)
                kA = fx["kA"] if fx["kA"] is not None else rng.randint(1, 4)
                kB = fx["kB"] if fx["kB"] is not None else rng.randint(1, 4)
                mA = fx["mA"] if fx["mA"] is not None else rng.randint(-30, 40)
                mB = fx["mB"] if fx["mB"] is not None else rng.randint(-30, 40)
                A, B = kA * x0 + mA, kB * x0 + mB
                C = 180 - A - B
                if not (25 <= A <= 140 and 25 <= B <= 140 and 20 <= C <= 140):
                    continue
                target = A + B if v == "algebraic_ext" else C
                ks = [k for k in range(1, 7) if not (v == "algebraic_ext" and k == kA + kB)]
                k3 = fx["k3"] if fx["k3"] is not None else rng.choice(ks)
                m3 = target - k3 * x0
                if fx["m3"] is not None and m3 != fx["m3"]:
                    continue
                if not (-60 <= m3 <= 100) or (v == "algebraic_ext" and k3 == kA + kB):
                    continue
                best = (x0, kA, mA, kB, mB, k3, m3, A, B, C)
                break
            if best is None:
                raise InvalidParams("no algebraic configuration matches the fixed parameters")
            for name, val in zip(("x0", "kA", "mA", "kB", "mB", "k3", "m3", "A", "B", "C"), best):
                pk(name, lambda val=val: val)
        else:
            for name in ("x0", "kA", "mA", "kB", "mB", "k3", "m3"):
                pk.default(name)
            lo = 20 if v != "two_exterior" else 25
            _pick_angles(pk, rng, fixed, lambda A, B, C: lo <= min(A, B, C) and max(A, B, C) <= 140,
                         lo=lo, hi=130)
        return pk.values

    def build(self, p, rng):
        v = p["variant"]
        A, B, C = int(p["A"]), int(p["B"]), int(p["C"])
        if A + B + C != 180 or min(A, B, C) < 15 or max(A, B, C) > 150:
            raise InvalidParams("need A + B + C = 180 with each angle in [15, 150]")
        alg = v.startswith("algebraic")
        x0, kA, mA, kB, mB, k3, m3 = (int(p[k]) for k in ("x0", "kA", "mA", "kB", "mB", "k3", "m3"))
        if alg:
            if kA * x0 + mA != A or kB * x0 + mB != B:
                raise InvalidParams("A, B must equal kA·x0 + mA and kB·x0 + mB")
            target = A + B if v == "algebraic_ext" else C
            if k3 * x0 + m3 != target:
                raise InvalidParams("third expression inconsistent with x0")
            if v == "algebraic_ext" and k3 == kA + kB:
                raise InvalidParams("k3 = kA + kB makes the equation degenerate")
        f = Figure()
        pa, pb, pc = _triangle(f, A, B, C)
        L = p["ext"] * BASE
        dvec = (pc - pb).unit()
        if v != "algebraic_sum":
            f.pt("D", pc + dvec * L)
        if v == "two_exterior":
            f.pt("E", pb - dvec * L)
        # strokes
        f.seg("A", "B")
        f.seg("A", "C")
        if v == "two_exterior":
            f.seg("E", "D")
        elif v == "algebraic_sum":
            f.seg("B", "C")
        else:
            f.seg("B", "D")
        d = "{deg}"
        ext_c = 180 - C
        prob_q = rng.choice(_FIND_ALG if alg else _FIND)
        extra: List[str] = []
        steps: List[str] = []
        if v == "forward":
            f.angle("A", "B", "C", value=A)
            f.angle("B", "A", "C", value=B)
            x = A + B
            f.unknown_angle("C", "A", "D", x)
            ans = Answer(x, "deg")
            measured = f.ang("A", "C", "D")
            steps = [
                _tri_t("{angle}{A}{C}{D} is an exterior angle of {tri}{A}{B}{C} (it is formed by side {A}{C} and "
                   "side {B}{C} extended beyond {C}).", ),
                _tri_t("The exterior angle theorem: an exterior angle equals the sum of the two remote interior "
                   "angles, here {angle}{A} and {angle}{B}."),
                _tri_t("{x} = {angle}{A} + {angle}{B} = $A$d + $B$d = $x$d.", A=A, B=B, x=x, d=d),
                _tri_t("Check: {angle}{A}{C}{B} = 180$d − $A$d − $B$d = $C$d, and $C$d + $x$d = 180$d "
                   "(angles on the straight line {B}{C}{D}).", A=A, B=B, C=C, x=x, d=d),
            ]
        elif v == "reverse":
            f.angle("C", "A", "D", value=A + B)
            if p["known"] == "A":
                f.angle("A", "B", "C", value=A)
                x, kn, kname, uname = B, A, "{A}", "{B}"
                f.unknown_angle("B", "A", "C", x)
                measured = f.ang("A", "B", "C")
            else:
                f.angle("B", "A", "C", value=B)
                x, kn, kname, uname = A, B, "{B}", "{A}"
                f.unknown_angle("A", "B", "C", x)
                measured = f.ang("B", "A", "C")
            ans = Answer(x, "deg")
            steps = [
                _tri_t("{angle}{A}{C}{D} = $e$d is an exterior angle of {tri}{A}{B}{C}.", e=A + B, d=d),
                _tri_t("By the exterior angle theorem it equals the sum of the remote interior angles: "
                   "{angle}$k + {angle}$u = $e$d.", k=kname, u=uname, e=A + B, d=d),
                _tri_t("So {x} = $e$d − $kn$d = $x$d.", e=A + B, kn=kn, x=x, d=d),
                _tri_t("Check: {angle}{A}{C}{B} = 180$d − $e$d = $C$d and $kn$d + $x$d + $C$d = 180$d.",
                   e=A + B, C=C, kn=kn, x=x, d=d),
            ]
        elif v == "two_exterior":
            eb, ec = 180 - B, 180 - C
            f.angle("B", "A", "E", value=eb)
            f.angle("C", "A", "D", value=ec)
            x = eb + ec - 180
            f.unknown_angle("A", "B", "C", x)
            measured = f.ang("B", "A", "C")
            ans = Answer(x, "deg")
            extra.append("{E}, {B}, {C}, {D} lie on a straight line.")
            steps = [
                _tri_t("Angles on a straight line: {angle}{A}{B}{C} = 180$d − $eb$d = $B$d.", eb=eb, B=B, d=d),
                _tri_t("Similarly {angle}{A}{C}{B} = 180$d − $ec$d = $C$d.", ec=ec, C=C, d=d),
                _tri_t("Angle sum in {tri}{A}{B}{C}: {x} = 180$d − $B$d − $C$d = $x$d.", B=B, C=C, x=x, d=d),
                _tri_t("Equivalently {x} = $eb$d + $ec$d − 180$d = $x$d (the exterior angles at {B} and {C} "
                   "together exceed 180$d by {angle}{A}).", eb=eb, ec=ec, x=x, d=d),
            ]
        elif v == "algebraic_ext":
            f.angle("A", "B", "C", text=_tri_expr(kA, mA), value=A)
            f.angle("B", "A", "C", text=_tri_expr(kB, mB), value=B)
            f.angle("C", "A", "D", text=_tri_expr(k3, m3), value=A + B)
            num, den = mA + mB - m3, k3 - kA - kB
            xf = Fraction(num, den)
            x = float(xf)
            ans = Answer(x, "none", exact=Exact.q(xf) if xf.denominator != 1 else None)
            measured = (f.ang("B", "A", "C") - mA) / kA
            prob_eq = (f.ang("A", "C", "D") - m3) / k3
            steps = [
                "By the exterior angle theorem, {angle}{A}{C}{D} = {angle}{A} + {angle}{B}.",
                _tri_t("So $e = ($a) + ($b).", e=_expr_plain(k3, m3), a=_expr_plain(kA, mA), b=_expr_plain(kB, mB)),
                _tri_t("Collect the {x} terms on one side: $l = $r.", l=_tri_lin(abs(den)),
                   r=_num(num if den > 0 else -num)),
                _tri_t("Hence {x} = $r / $k = $x.", r=_num(num if den > 0 else -num), k=abs(den), x=x),
                _tri_t("Check: {angle}{A} = $A$d, {angle}{B} = $B$d, {angle}{A}{C}{D} = $e$d = $A$d + $B$d.",
                   A=A, B=B, e=A + B, d=d),
            ]
            if abs(den) == 1:
                del steps[3]          # "x = r" is already the collected equation
        else:  # algebraic_sum
            f.angle("A", "B", "C", text=_tri_expr(kA, mA), value=A)
            f.angle("B", "A", "C", text=_tri_expr(kB, mB), value=B)
            f.angle("C", "A", "B", text=_tri_expr(k3, m3), value=C)
            num, den = 180 - mA - mB - m3, kA + kB + k3
            xf = Fraction(num, den)
            x = float(xf)
            ans = Answer(x, "none", exact=Exact.q(xf) if xf.denominator != 1 else None)
            measured = (f.ang("B", "A", "C") - mA) / kA
            prob_eq = (f.ang("A", "C", "B") - m3) / k3
            steps = [
                "The angles of a triangle add up to 180{deg}.",
                _tri_t("($a) + ($b) + ($c) = 180.", a=_expr_plain(kA, mA), b=_expr_plain(kB, mB), c=_expr_plain(k3, m3)),
                (_tri_t("$k + $m = 180, so $k = 180 − $m = $r.", k=_tri_lin(den), m=mA + mB + m3, r=_num(num))
                 if mA + mB + m3 > 0 else
                 _tri_t("$k − $m = 180, so $k = 180 + $m = $r.", k=_tri_lin(den), m=-(mA + mB + m3), r=_num(num))
                 if mA + mB + m3 < 0 else _tri_t("$k = 180.", k=_tri_lin(den))),
                _tri_t("{x} = $r / $k = $x.", r=_num(num), k=den, x=x),
                _tri_t("Check: the angles are $A$d, $B$d and $C$d.", A=A, B=B, C=C, d=d),
            ]
        if v not in ("algebraic_sum", "two_exterior") and p.get("line_text"):
            extra.append("{B}, {C}, {D} lie on a straight line.")
        prob = Problem(self.name, p, f, prob_q, ans, difficulty=self.difficulty)
        prob.extra_text = extra
        prob.solution = steps
        prob.check("answer:formula_vs_coords", ans.value, measured, 1e-6)
        if alg:
            prob.check("answer:equation_consistent", ans.value, prob_eq, 1e-6)
        prob.check("triangle:angle_sum", 180.0, f.ang("B", "A", "C") + f.ang("A", "B", "C") + f.ang("A", "C", "B"), 1e-9)
        if "D" in f.points:
            prob.collinear("B", "C", "D")
            prob.check("exterior:theorem", f.ang("A", "C", "D"), f.ang("B", "A", "C") + f.ang("A", "B", "C"), 1e-9)
        if "E" in f.points:
            prob.collinear("E", "B", "C")
        if p.get("room_check", True):
            label_room_checks(prob)
        else:
            textify_cramped(prob)
        return prob


# =============================================================================
# T3  isosceles_chain
# =============================================================================
def _chain(theta: float, count: int, s: float = 1.0, psi: float = 0.0) -> List[V]:
    """Q0 = O and Q1..Q_count: |OQ1| = |Q_k Q_{k+1}| = s, alternating between the rays
    u1 = dir(psi) (Q1, Q3, ...) and u2 = dir(psi + theta) (Q2, Q4, ...)."""
    u = (vdir(psi), vdir(psi + theta))
    pts = [ORIGIN, u[0] * s]
    for k in range(1, count):
        uu = u[k % 2]
        qk = pts[-1]
        pr = qk.dot(uu)
        disc = pr * pr - qk.dot(qk) + s * s
        if disc <= 1e-9:
            raise GeometryError("chain cannot continue (angle reached 90)")
        t = pr + math.sqrt(disc)
        t_prev = pts[-2].dot(uu)
        if t <= t_prev + 1e-9:
            raise GeometryError("chain does not advance along the ray")
        pts.append(uu * t)
    return pts


@register
class IsoscelesChain(_RejectionSampler):
    name = "isosceles_chain"
    STICKY = ("variant",)
    summary = ("Chain of equal segments zig-zagging between two rays (OQ1 = Q1Q2 = ...): base angles grow "
               "θ, 2θ, 3θ ...; closed variant gives the 36-72-72 / 180/7 triangles.")
    tags = ("triangle", "angle", "isosceles", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "zigzag", choices=("zigzag", "closed"),
                  help="zigzag: open chain between two rays; closed: last two points form an isosceles triangle"),
        ParamSpec("theta", "int", 15, 8, 40, help="zigzag: angle between the rays (degrees)"),
        ParamSpec("n", "int", 3, 1, 4, help="number of isosceles triangles in the chain (zigzag: nθ < 90 "
                                             "and θ large enough for the labels; closed: 2..4)"),
        ParamSpec("ask", "choice", "apex", choices=("apex", "base", "reverse"),
                  help="zigzag: apex = last apex angle 180 − 2nθ, base = last base angle nθ, reverse = find θ; "
                       "closed: apex = ∠A = 180/(2n+1), base = ∠ACB"),
        ParamSpec("psi", "float", 12.0, -10.0, 40.0, help="direction of the first ray (world tilt, degrees)"),
        ParamSpec("room_check", "bool", True,
                  help="require room for every angle label inside its wedge (off: cramped given angles are stated in the text instead)"),
    )
    PRESETS = {
        "classic36": dict(variant="closed", n=2, ask="apex"),
        "seventh": dict(variant="closed", n=3, ask="apex"),
        "zigzag20": dict(variant="zigzag", theta=20, n=3, ask="apex"),
        "zigzag_reverse": dict(variant="zigzag", theta=20, n=3, ask="reverse"),
    }
    GOLDEN = [
        (dict(variant="zigzag", theta=10, n=1, ask="apex", psi=15.0, room_check=False), 160.0),
        (dict(variant="zigzag", theta=10, n=2, ask="apex", psi=15.0, room_check=False), 140.0),
        (dict(variant="zigzag", theta=10, n=3, ask="apex", psi=15.0, room_check=False), 120.0),
        (dict(variant="zigzag", theta=10, n=4, ask="apex", psi=15.0, room_check=False), 100.0),
        (dict(variant="zigzag", theta=10, n=1, ask="base", psi=15.0, room_check=False), 10.0),
        (dict(variant="zigzag", theta=10, n=2, ask="base", psi=15.0, room_check=False), 20.0),
        (dict(variant="zigzag", theta=10, n=3, ask="base", psi=15.0, room_check=False), 30.0),
        (dict(variant="zigzag", theta=15, n=3, ask="reverse", psi=15.0, room_check=False), 15.0),
        (dict(variant="closed", n=2, ask="apex", psi=0.0, theta=36), 36.0),
        (dict(variant="closed", n=2, ask="base", psi=0.0, theta=36), 72.0),
        (dict(variant="closed", n=3, ask="apex", psi=0.0, theta=26), 180.0 / 7.0),
        (dict(variant="closed", n=4, ask="apex", psi=0.0, theta=20), 20.0),
        # own, independently verified (legible, room checks on)
        (dict(variant="zigzag", theta=20, n=2, ask="apex", psi=15.0), 100.0),
        (dict(variant="zigzag", theta=20, n=3, ask="base", psi=15.0), 60.0),
        (dict(variant="zigzag", theta=24, n=2, ask="reverse", psi=15.0), 24.0),
    ]

    def _sample1(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        pk("room_check", lambda: True)
        # closed chains fix θ = 180/(2n+1), n in 2..4 and ask apex/base: a user-fixed θ, n or ask that
        # contradicts this selects the zigzag chain (otherwise the fixed θ would be silently ignored)
        fth, fn, fask = _ival(fixed, "theta"), _ival(fixed, "n"), fixed.get("ask")
        closed_ok = ((fn is None or 2 <= fn <= 4) and fask in (None, "apex", "base")
                     and (fth is None or any(fth == int(round(180 / (2 * k + 1))) for k in range(2, 5)
                                             if fn in (None, k))))
        v = pk("variant", lambda: "zigzag" if (not closed_ok or rng.random() < 0.7) else "closed")
        if v == "closed":
            if fth is not None and fn is None:
                ks = [k for k in range(2, 5) if fth == int(round(180 / (2 * k + 1)))]
                if ks:
                    pk("n", lambda: ks[0])
            n = pk("n", lambda: rng.choice([2, 2, 3, 4]))
            pk("theta", lambda: int(round(180 / (2 * n + 1))))
            pk("ask", lambda: rng.choice(["apex", "apex", "base"]))
            pk("psi", lambda: round(rng.uniform(-5.0, 20.0), 2))
        else:
            ask = pk("ask", lambda: rng.choice(["apex", "base", "reverse"]))
            # apex/base: the given θ label must fit at A nearer to A than to the first chain point
            # (scanned over the sampled psi range: n=1 θ>=17, n=2 θ>=22, n=3 θ>=24, n=4 never,
            # since 180 − 8θ >= 8 caps θ at 21); smaller θ would always be moved into the text
            n = pk("n", lambda: rng.choice([2, 2, 3, 3, 4] if ask == "reverse" else [2, 2, 3, 3]))
            if ask == "reverse":
                lo = {1: 10, 2: 12, 3: 14}.get(n, 16)
            else:
                lo = {1: 17, 2: 22, 3: 24}.get(n, 19)
            hi = min(40, (180 - 16) // (2 * n))
            if ask == "reverse":
                hi = min(hi, 30)
            pk("theta", lambda: rng.randint(lo, max(lo, hi)))
            th = pk.values["theta"]
            pk("psi", lambda: round(max(-5.0, rng.uniform(22.0, 32.0) - th / 2.0), 2))
        return pk.values

    def build(self, p, rng):
        v, n, ask = p["variant"], int(p["n"]), p["ask"]
        psi = float(p["psi"])
        d = "{deg}"
        f = Figure()
        if v == "closed":
            if not 2 <= n <= 4:
                raise InvalidParams("closed chain needs n in 2..4")
            if ask == "reverse":
                raise InvalidParams("closed chain supports ask = apex | base")
            thf = Fraction(180, 2 * n + 1)
            th = float(thf)
            if p.get("theta") is not None and int(p["theta"]) != int(round(th)):
                raise InvalidParams(f"closed chain: θ = 180/(2n+1) is set by n (n={n}: θ ≈ {round(th)}), "
                                    f"not {p['theta']}")
            Q = _chain(th, n + 1, BASE, psi)
            ids = ["A"] + ["D", "E", "F"][:n - 1] + ["B", "C"]
        else:
            th = float(int(p["theta"]))
            if not (1 <= n <= 4 and 8 <= th and n * th < 90 and 180 - 2 * n * th >= 8):
                raise InvalidParams("need 8 <= θ, 1 <= n <= 4 and 180 − 2nθ >= 8")
            Q = _chain(th, n + 1, BASE, psi)
            ids = ["A"] + [chr(ord("B") + i) for i in range(n + 1)]
        for pid, q in zip(ids, Q):
            f.pt(pid, q)
        u1, u2 = vdir(psi), vdir(psi + th)
        if v == "zigzag":
            t1 = max(q.dot(u1) for i, q in enumerate(Q) if i % 2 == 1)
            t2 = max(q.dot(u2) for i, q in enumerate(Q) if i % 2 == 0 and i > 0)
            f.pt("_R1", u1 * (t1 + 0.28 * BASE))
            f.pt("_R2", u2 * (t2 + 0.28 * BASE))
            f.seg("A", "_R1")
            f.seg("A", "_R2")
        else:
            f.seg("A", ids[-2])
            f.seg("A", ids[-1])
        for k in range(1, n + 1):
            f.seg(ids[k], ids[k + 1])
        for k in range(0, n + 1):
            f.tick(ids[k], ids[k + 1])
        idQ = lambda k: "{" + ids[k] + "}"   # noqa: E731
        steps: List[str] = []
        extra: List[str] = []
        if v == "zigzag":
            apex = 180 - 2 * n * th
            base = n * th
            eq_chain = " = ".join(f"{idQ(k)}{idQ(k + 1)}" for k in range(0, min(n + 1, 4)))
            if n + 1 > 4:
                eq_chain += " = …"
            steps.append(_tri_t("The marked segments are equal: $c; each consecutive pair forms an isosceles "
                            "triangle.", c=eq_chain))
            tsym = "{x}" if ask == "reverse" else fmt_num(th) + d
            steps.append(_tri_t("{tri}{A}$q1$q2 is isosceles ($a$q1 = $q1$q2), so {angle}$q1$q2{A} = {angle}{A} = $t.",
                            a="{A}", q1=idQ(1), q2=idQ(2), t=tsym))
            if ask == "reverse":
                blist = ", ".join(f"{{angle}}{idQ(k)}{idQ(k + 1)}{{A}} = " + ("{x}" if k == 1 else f"{k}{{x}}")
                                  for k in range(1, n + 1))
            else:
                blist = ", ".join(f"{{angle}}{idQ(k)}{idQ(k + 1)}{{A}} = {fmt_num(k * th)}{d}" for k in range(1, n + 1))
            if n >= 2:
                steps.append(_tri_t("In each next isosceles triangle the base angle at the earlier point (e.g. {angle}$q2$q1$q3 "
                                "in {tri}$q1$q2$q3) is an exterior angle of the triangle it forms with {A}, so it equals "
                                "{angle}{A} + the previous base angle; the base angle at the far end is equal to it: ",
                                q1=idQ(1), q2=idQ(2), q3=idQ(3)) + blist + ".")
            if ask == "apex":
                x = apex
                f.angle("A", ids[1], ids[2], value=th)
                f.unknown_angle(ids[n], ids[n - 1], ids[n + 1], x)
                measured = f.ang(ids[n - 1], ids[n], ids[n + 1])
                steps.append(_tri_t("In the last triangle $a$b$c the base angles at $a and $c are both $n·$th$d = $b0$d.",
                                a=idQ(n - 1), b=idQ(n), c=idQ(n + 1), n=n, th=th, b0=base, d=d))
                steps.append(_tri_t("So {x} = 180$d − 2·$b0$d = $x$d.", b0=base, x=x, d=d))
                ans = Answer(x, "deg")
            elif ask == "base":
                x = base
                f.angle("A", ids[1], ids[2], value=th)
                f.unknown_angle(ids[n + 1], ids[n], "A", x)
                measured = f.ang(ids[n], ids[n + 1], "A")
                steps.append(_tri_t("The base angles are θ = $th$d, 2θ, …, so at $c the base angle is $n·$th$d.",
                                c=idQ(n + 1), n=n, th=th, d=d))
                steps.append(_tri_t("So {x} = $x$d.", x=x, d=d))
                ans = Answer(x, "deg")
            else:
                x = th
                f.angle(ids[n], ids[n - 1], ids[n + 1], value=apex)
                f.unknown_angle("A", ids[1], ids[2], x)
                measured = f.ang(ids[1], "A", ids[2])
                steps.append(_tri_t("With {angle}{A} = {x}, the last isosceles triangle $a$b$c has base angles $nx, so its apex "
                                "angle is 180$d − 2·$nx.", a=idQ(n - 1), b=idQ(n), c=idQ(n + 1), nx=_tri_lin(n), d=d))
                steps.append(_tri_t("180 − $k{x} = $ap, so $k{x} = $r and {x} = $x$d.",
                                k=2 * n, ap=apex, r=180 - apex, x=x, d=d))
                ans = Answer(x, "deg")
            prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty=self.difficulty)
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
            for k in range(1, n + 1):
                prob.check(f"chain:base_angle_{k}", k * th, f.ang(ids[k], ids[k + 1], "A"), 1e-6)
                prob.check(f"chain:apex_{k}", 180 - 2 * k * th, f.ang(ids[k - 1], ids[k], ids[k + 1]), 1e-6)
        else:
            if ask == "apex":
                x, xf = th, thf
                f.unknown_angle("A", ids[-2], ids[-1], th)
                measured = f.ang(ids[-2], "A", ids[-1])
            else:
                xf = thf * n
                x = float(xf)
                f.unknown_angle("C", "A", "B", x)
                measured = f.ang("A", "C", "B")
            ans = _tri_ans_deg(x, xf)
            extra.append("{A}{B} = {A}{C}.")
            names = [idQ(k) for k in range(n + 2)]
            chain_eq = " = ".join(f"{names[k]}{names[k + 1]}" for k in range(n + 1))
            steps.append(_tri_t("Let {angle}{A} = θ. The marked segments are equal: $c.", c=chain_eq))
            steps.append(_tri_t("Walking along the chain, each isosceles triangle gives base angles θ, 2θ, …; "
                            "the exterior angle at each point is the sum of the two remote interior angles. "
                            "So {angle}{A}{C}{B} = $n·θ.", n=n))
            steps.append(_tri_t("{A}{B} = {A}{C}, so {angle}{A}{B}{C} = {angle}{A}{C}{B} = $n·θ.", n=n))
            steps.append(_tri_t("Angle sum: θ + $n·θ + $n·θ = 180$d, i.e. $k·θ = 180$d, θ = 180$d/$k$ap.",
                            n=n, k=2 * n + 1, d=d, ap=("" if thf.denominator != 1 else f" = {fmt_num(th)}{d}")))
            if ask == "apex":
                steps.append(_tri_t("So {x} = {angle}{A} = $v.", v=(f"180/{2 * n + 1}{d} ≈ {fmt_num(th)}{d}"
                                                               if thf.denominator != 1 else f"{fmt_num(th)}{d}")))
            else:
                steps.append(_tri_t("So {x} = {angle}{A}{C}{B} = $n·180$d/$k = $v.", n=n, k=2 * n + 1, d=d,
                                v=(f"{xf.numerator}/{xf.denominator}{d} ≈ {fmt_num(x)}{d}"
                                   if xf.denominator != 1 else f"{fmt_num(x)}{d}")))
            prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty=self.difficulty)
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
            prob.check("closed:AB=AC", f.dist("A", "B"), f.dist("A", "C"), 1e-9, rel=True)
            prob.check("closed:BC=chain", BASE, f.dist("B", "C"), 1e-9, rel=True)
            prob.check("closed:base_angles_equal", f.ang("A", "B", "C"), f.ang("A", "C", "B"), 1e-6)
        for k in range(0, n + 1):
            prob.check(f"chain:equal_{k}", BASE, f.dist(ids[k], ids[k + 1]), 1e-9, rel=True)
        for k in range(1, n + 2):
            ray = u1 if k % 2 == 1 else u2
            prob.check(f"chain:on_ray_{k}", 0.0, abs(ray.cross(f.P(ids[k]))), 1e-9)
        prob.extra_text = extra
        prob.solution = steps
        # a given angle that has no room at its vertex even upright (small θ, long chain) is
        # stated in the text ("∠BAC = 12°"); the unknown must still fit in the figure
        f.allow_rotation = False
        textify_cramped(prob, max_frac=0.8)
        f.allow_rotation = True
        if p.get("room_check", True):
            label_room_checks(prob, max_frac=0.8)   # label stays nearer its own vertex
        return prob


# =============================================================================
# T4  triangle_bisectors
# =============================================================================
@register
class TriangleBisectors(_RejectionSampler):
    name = "triangle_bisectors"
    STICKY = ("mode",)
    summary = ("Angle between angle bisectors: ∠BIC = 90 + A/2 (incentre), ∠BJC = 90 − A/2 (excentre), "
               "∠BKC = A/2 (internal bisector of B meets external bisector of C); reverse mode.")
    tags = ("triangle", "angle", "bisector", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("mode", "choice", "incenter", choices=("incenter", "excenter", "mixed", "reverse"),
                  help="incenter: ∠BIC; excenter: ∠BJC (external bisectors of B, C); mixed: ∠BKC "
                       "(internal B, external C); reverse: given ∠BIC find ∠A"),
        ParamSpec("A", "int", 70, 20, 140, 2, help="angle A (even)"),
        ParamSpec("B", "int", 50, 20, 140, help="angle B"),
        ParamSpec("C", "int", 60, 20, 140, help="angle C = 180 − A − B"),
        ParamSpec("given", "choice", "A", choices=("A", "halves"),
                  help="incenter mode: label ∠A, or label the half angles ∠ABI and ∠ACI"),
        ParamSpec("room_check", "bool", True,
                  help="require room for every angle label inside its wedge (off: cramped given angles are stated in the text instead)"),
    )
    PRESETS = {
        "incenter": dict(mode="incenter", A=70, B=50, C=60, given="A"),
        "excenter": dict(mode="excenter", A=70, B=50, C=60),
        "mixed": dict(mode="mixed", A=70, B=50, C=60),
        "reverse": dict(mode="reverse", A=70, B=50, C=60),
    }
    GOLDEN = [
        (dict(mode="incenter", A=70, B=50, C=60, given="A"), 125.0),
        (dict(mode="incenter", A=70, B=50, C=60, given="halves"), 125.0),
        (dict(mode="excenter", A=70, B=50, C=60, given="A"), 55.0),
        (dict(mode="mixed", A=70, B=50, C=60, given="A"), 35.0),
        (dict(mode="reverse", A=70, B=50, C=60, given="A"), 70.0),
        (dict(mode="incenter", A=40, B=70, C=70, given="A"), 110.0),
        (dict(mode="excenter", A=60, B=50, C=70, given="A"), 60.0),
        (dict(mode="mixed", A=80, B=60, C=40, given="A"), 40.0),
    ]

    def _sample1(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        pk("room_check", lambda: True)
        mode = pk("mode", lambda: rng.choice(["incenter", "incenter", "excenter", "mixed", "reverse"]))
        given = pk("given", lambda: rng.choice(["A", "halves"]) if mode == "incenter" else "A")

        def ok(A, B, C):
            if A % 2 or min(A, B, C) < 20:
                return False
            if given == "halves" and mode == "incenter" and (B % 2 or C % 2 or min(B, C) < 24):
                return False
            # bisected angles >= 26 so each half (equal-angle arc) is still visible
            if mode in ("incenter", "reverse") and min(B, C) < 26:
                return False
            if mode == "mixed":
                return 30 <= A <= 120 and 26 <= B <= 100 and C <= 110
            if mode == "excenter":
                return A <= 120 and B <= 110 and C <= 110
            return A <= 104 and max(B, C) <= 120      # obtuse A puts I very close to A
        _pick_angles(pk, rng, fixed, ok, lo=20, hi=120)
        return pk.values

    def build(self, p, rng):
        mode, given = p["mode"], p["given"]
        A, B, C = int(p["A"]), int(p["B"]), int(p["C"])
        if A + B + C != 180 or min(A, B, C) < 16 or A % 2:
            raise InvalidParams("need A + B + C = 180, angles >= 16, A even")
        if mode == "mixed" and A < 30:
            raise InvalidParams("mixed mode needs A >= 30")
        if mode != "incenter" and given != "A":
            raise InvalidParams("given=halves only in incenter mode")
        d = "{deg}"
        f = Figure()
        pa, pb, pc = _triangle(f, A, B, C)
        steps: List[str] = []
        extra: List[str] = []
        if mode in ("incenter", "reverse"):
            I = f.pt("I", incenter(pa, pb, pc))
            f.poly(["A", "B", "C"])
            f.seg("B", "I")
            f.seg("C", "I")
            bic = 90 + A / 2
            extra.append("{B}{I} and {C}{I} bisect {angle}{B} and {angle}{C}.")
            if mode == "incenter":
                if given == "A":
                    f.angle("A", "B", "C", value=A)
                    f.equal_angles(("B", "A", "I"), ("B", "I", "C"), value=B / 2)
                    f.equal_angles(("C", "A", "I"), ("C", "I", "B"), value=C / 2)
                    steps = [
                        _tri_t("{angle}{B} + {angle}{C} = 180$d − $A$d = $s$d.", A=A, s=B + C, d=d),
                        _tri_t("{B}{I} and {C}{I} are bisectors, so {angle}{I}{B}{C} + {angle}{I}{C}{B} = "
                           "½({angle}{B} + {angle}{C}) = $h$d.", h=(B + C) / 2, d=d),
                        _tri_t("In {tri}{B}{I}{C}: {x} = 180$d − $h$d = $x$d.", h=(B + C) / 2, x=bic, d=d),
                        _tri_t("(In general {angle}{B}{I}{C} = 90$d + ½{angle}{A} = 90$d + $a$d = $x$d.)",
                           a=A / 2, x=bic, d=d),
                    ]
                else:
                    f.angle("B", "A", "I", value=B / 2)
                    f.angle("C", "A", "I", value=C / 2)
                    f.equal_angles(("B", "A", "I"), ("B", "I", "C"), value=B / 2)
                    f.equal_angles(("C", "A", "I"), ("C", "I", "B"), value=C / 2)
                    steps = [
                        _tri_t("{B}{I} bisects {angle}{B}, so {angle}{I}{B}{C} = {angle}{A}{B}{I} = $b$d.", b=B / 2, d=d),
                        _tri_t("{C}{I} bisects {angle}{C}, so {angle}{I}{C}{B} = {angle}{A}{C}{I} = $c$d.", c=C / 2, d=d),
                        _tri_t("In {tri}{B}{I}{C}: {x} = 180$d − $b$d − $c$d = $x$d.", b=B / 2, c=C / 2, x=bic, d=d),
                    ]
                x = bic
                f.unknown_angle("I", "B", "C", x)
                measured = f.ang("B", "I", "C")
                q = rng.choice(_FIND)
                ans = Answer(x, "deg")
            else:
                f.angle("I", "B", "C", value=bic)
                f.equal_angles(("B", "A", "I"), ("B", "I", "C"), value=B / 2)
                f.equal_angles(("C", "A", "I"), ("C", "I", "B"), value=C / 2)
                x = A
                f.unknown_angle("A", "B", "C", x)
                measured = f.ang("B", "A", "C")
                q = rng.choice(_FIND)
                ans = Answer(x, "deg")
                steps = [
                    _tri_t("In {tri}{B}{I}{C}: {angle}{I}{B}{C} + {angle}{I}{C}{B} = 180$d − $bic$d = $s$d.",
                       bic=bic, s=180 - bic, d=d),
                    _tri_t("These are halves of {angle}{B} and {angle}{C}, so {angle}{B} + {angle}{C} = 2·$s$d = $t$d.",
                       s=180 - bic, t=2 * (180 - bic), d=d),
                    _tri_t("{x} = 180$d − $t$d = $x$d  (equivalently {x} = 2({angle}{B}{I}{C} − 90$d)).",
                       t=2 * (180 - bic), x=x, d=d),
                ]
            prob = Problem(self.name, p, f, q, ans, difficulty=self.difficulty)
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
            prob.check("bisector:B", f.ang("A", "B", "I"), f.ang("I", "B", "C"), 1e-9)
            prob.check("bisector:C", f.ang("A", "C", "I"), f.ang("I", "C", "B"), 1e-9)
            prob.check("incenter:BIC=90+A/2", 90 + A / 2, f.ang("B", "I", "C"), 1e-6)
        elif mode == "excenter":
            J = f.pt("J", excenter(pa, pb, pc, "A"))
            ext = 0.55 * max(pb.dist(J), pc.dist(J))
            f.pt("D", pb + (pb - pa).unit() * max(ext, 0.3 * BASE))
            f.pt("E", pc + (pc - pa).unit() * max(ext, 0.3 * BASE))
            f.seg("A", "D")
            f.seg("A", "E")
            f.seg("B", "C")
            f.seg("B", "J")
            f.seg("C", "J")
            f.angle("A", "B", "C", value=A)
            eb, ec = (180 - B) / 2, (180 - C) / 2
            f.equal_angles(("B", "C", "J"), ("B", "J", "D"), value=eb)
            f.equal_angles(("C", "B", "J"), ("C", "J", "E"), value=ec)
            x = 90 - A / 2
            f.unknown_angle("J", "B", "C", x)
            measured = f.ang("B", "J", "C")
            extra.append("{B}{J} and {C}{J} bisect the exterior angles at {B} and {C}.")
            steps = [
                _tri_t("Let {angle}{B} = β and {angle}{C} = γ with β + γ = 180$d − $A$d = $s$d.", A=A, s=B + C, d=d),
                "The exterior angle at {B} is {angle}{C}{B}{D} = 180{deg} − β, so {angle}{J}{B}{C} = 90{deg} − β/2; "
                "likewise {angle}{J}{C}{B} = 90{deg} − γ/2.",
                _tri_t("In {tri}{B}{J}{C}: {x} = 180$d − (90$d − β/2) − (90$d − γ/2) = (β + γ)/2 = $h$d.", h=x, d=d),
                _tri_t("So {x} = 90$d − ½{angle}{A} = 90$d − $a$d = $x$d.", a=A / 2, x=x, d=d),
            ]
            ans = Answer(x, "deg")
            prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty=self.difficulty)
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
            prob.collinear("A", "B", "D")
            prob.collinear("A", "C", "E")
            prob.check("excenter:ext_bisector_B", f.ang("C", "B", "J"), f.ang("J", "B", "D"), 1e-9)
            prob.check("excenter:ext_bisector_C", f.ang("B", "C", "J"), f.ang("J", "C", "E"), 1e-9)
            prob.check("excenter:int_bisector_A", f.ang("B", "A", "J"), f.ang("J", "A", "C"), 1e-9)
        else:  # mixed: K = I_B = (aA − bB + cC)/(a − b + c)
            K = f.pt("K", excenter(pa, pb, pc, "B"))
            Dp = f.pt("D", pc + (pc - pb).unit() * max(0.35 * BASE, 0.6 * pc.dist(K)))
            f.seg("A", "B")
            f.seg("A", "C")
            f.seg("B", "D")
            f.seg("B", "K")
            f.seg("C", "K")
            f.angle("A", "B", "C", value=A)
            f.equal_angles(("B", "A", "K"), ("B", "K", "C"), value=B / 2)
            f.equal_angles(("C", "A", "K"), ("C", "K", "D"), value=(A + B) / 2)
            x = A / 2
            f.unknown_angle("K", "B", "C", x)
            measured = f.ang("B", "K", "C")
            extra.append("{B}{K} bisects {angle}{A}{B}{C}; {C}{K} bisects {angle}{A}{C}{D}.")
            steps = [
                _tri_t("Exterior angle theorem in {tri}{A}{B}{C}: {angle}{A}{C}{D} = {angle}{A} + {angle}{B} = $A$d + {angle}{B}.",
                   A=A, d=d),
                "{C}{K} bisects it: {angle}{K}{C}{D} = ½({angle}{A} + {angle}{B}); {B}{K} bisects {angle}{B}: "
                "{angle}{K}{B}{C} = ½{angle}{B}.",
                "{angle}{K}{C}{D} is an exterior angle of {tri}{K}{B}{C}, so {angle}{K}{C}{D} = {angle}{K}{B}{C} + {x}.",
                _tri_t("½{angle}{A} + ½{angle}{B} = ½{angle}{B} + {x}, hence {x} = ½{angle}{A} = $x$d.", x=x, d=d),
            ]
            ans = Answer(x, "deg")
            prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty=self.difficulty)
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
            prob.check("mixed:KBC=B/2", B / 2, f.ang("K", "B", "C"), 1e-9)
            prob.check("mixed:KCD=(A+B)/2", (A + B) / 2, f.ang("K", "C", "D"), 1e-9)
            prob.check("mixed:exterior", f.ang("K", "C", "D"), f.ang("K", "B", "C") + f.ang("B", "K", "C"), 1e-9)
            prob.collinear("B", "C", "D")
        prob.extra_text = extra
        prob.solution = steps
        if p.get("room_check", True):
            label_room_checks(prob)
        else:
            textify_cramped(prob)
        return prob


# =============================================================================
# T5  two_cevians
# =============================================================================
def _ceva_x(A: float, B: float, C: float, p1: float, q1: float) -> float:
    """P inside ABC with ∠PBC = p1, ∠PCB = q1; returns ∠PAC by trig Ceva."""
    s = lambda v: math.sin(math.radians(v))  # noqa: E731
    p2, q2 = B - p1, C - q1
    K = s(p2) * s(q1) / (s(p1) * s(q2))
    return math.degrees(math.atan2(s(A), K + math.cos(math.radians(A))))


@functools.lru_cache(maxsize=1)
def ceva_integer_table() -> Tuple[Tuple[int, int, int, int, int, int], ...]:
    """(A, B, C, p1, q1, x) with B, C in 20..140 step 5 (superset of the spec's step 10), integer p1, q1, integer x = ∠PAC,
    all labelled angles >= 8, excluding the trivial x = A/2 (symmetric / incentre / bisector)
    and P on the symmetry axis of an isosceles triangle."""
    out = []
    sn = [math.sin(math.radians(k)) for k in range(181)]
    for B in range(20, 141, 5):
        for C in range(20, 141, 5):
            A = 180 - B - C
            if A < 20:
                continue
            cA, sA = math.cos(math.radians(A)), sn[A]
            for p1 in range(8, B - 7):
                for q1 in range(8, C - 7):
                    K = sn[B - p1] * sn[q1] / (sn[p1] * sn[C - q1])
                    x = math.degrees(math.atan2(sA, K + cA))
                    xr = round(x)
                    if abs(x - xr) > 1e-7 or xr < 8 or A - xr < 8 or 2 * xr == A:
                        continue
                    # P on the symmetry axis of an isosceles triangle: answer follows by symmetry
                    if (A == B and 2 * q1 == C) or (A == C and 2 * p1 == B):
                        continue
                    out.append((A, B, C, p1, q1, int(xr)))
    return tuple(out)


@register
class TwoCevians(_RejectionSampler):
    name = "two_cevians"
    STICKY = ("mode",)
    summary = ("Two cevians BD and CE meeting at P (direct angle chase), or a point P with the four base "
               "angles given: find ∠PAC by trigonometric Ceva (integer 'adventitious' configurations).")
    tags = ("triangle", "angle", "cevian", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("mode", "choice", "direct", choices=("direct", "trig_ceva"),
                  help="direct: ∠BPC etc. by angle chase; trig_ceva: find ∠PAC (hard)"),
        ParamSpec("A", "int", 70, 20, 140, help="angle A"),
        ParamSpec("B", "int", 50, 20, 140, help="angle B"),
        ParamSpec("C", "int", 60, 20, 140, help="angle C"),
        ParamSpec("p", "int", 20, 8, 132, help="direct: ∠ABD; trig_ceva: ∠PBC"),
        ParamSpec("q", "int", 25, 8, 132, help="direct: ∠ACE; trig_ceva: ∠PCB"),
        ParamSpec("ask", "choice", "BPC", choices=("BPC", "BPE", "DPC"), help="direct: which angle at P"),
        ParamSpec("givens", "choice", "apq", choices=("apq", "base"),
                  help="direct: apq = ∠A, ∠ABD, ∠ACE given; base = ∠DBC and ∠ECB given"),
        ParamSpec("integer", "bool", True, help="trig_ceva: restrict to integer-answer configurations"),
        ParamSpec("room_check", "bool", True,
                  help="require room for every angle label inside its wedge (off: cramped given angles are stated in the text instead)"),
    )
    PRESETS = {
        "direct": dict(mode="direct", A=70, B=50, C=60, p=20, q=25, ask="BPC", givens="apq"),
        "ceva_80_50_50": dict(mode="trig_ceva", A=80, B=50, C=50, p=10, q=30, integer=False, room_check=False),
        "ceva_100_40_40": dict(mode="trig_ceva", A=100, B=40, C=40, p=10, q=20, integer=False, room_check=False),
        "ceva_free": dict(mode="trig_ceva", A=60, B=70, C=50, p=20, q=30, integer=False, room_check=False),
        "ceva_60_12_6": dict(mode="trig_ceva", A=60, B=60, C=60, p=12, q=6, integer=False, room_check=False),
    }
    GOLDEN = [
        (dict(mode="direct", A=70, B=50, C=60, p=20, q=25, ask="BPC", givens="apq", integer=False), 115.0),
        (dict(mode="direct", A=70, B=50, C=60, p=20, q=25, ask="BPE", givens="apq", integer=False), 65.0),
        (dict(mode="direct", A=70, B=50, C=60, p=20, q=25, ask="DPC", givens="base", integer=False), 65.0),
        (dict(mode="trig_ceva", A=60, B=70, C=50, p=20, q=30, ask="BPC", givens="apq", integer=False,
              room_check=False), 12.92295521),
        (dict(mode="trig_ceva", A=80, B=50, C=50, p=10, q=30, ask="BPC", givens="apq", integer=False,
              room_check=False), 10.0),
        (dict(mode="trig_ceva", A=100, B=40, C=40, p=10, q=20, ask="BPC", givens="apq", integer=False,
              room_check=False), 20.0),
        (dict(mode="trig_ceva", A=54, B=42, C=84, p=24, q=27, ask="BPC", givens="apq", integer=True), 39.0),
        (dict(mode="trig_ceva", A=60, B=60, C=60, p=12, q=6, ask="BPC", givens="apq", integer=False,
              room_check=False), 42.0),
    ]

    def _sample1(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        pk("room_check", lambda: True)
        mode = pk("mode", lambda: "direct" if rng.random() < 0.55 else "trig_ceva")
        pk("ask", lambda: rng.choice(["BPC", "BPC", "BPE", "DPC"]))
        pk("givens", lambda: rng.choice(["apq", "apq", "base"]))
        fx = {k: _ival(fixed, k) for k in ("A", "B", "C", "p", "q")}
        table = []
        if mode == "trig_ceva" and None in (fx["B"], fx["C"], fx["p"], fx["q"]):
            table = [t for t in ceva_integer_table()
                     if all(fx[k] is None or fx[k] == t[i] for i, k in enumerate(("A", "B", "C", "p", "q")))]
        # integer answers when a matching table entry exists (never raise from sample(): an
        # exception here would escape generate_problem's retry loop)
        integer = pk("integer", lambda: bool(table) and rng.random() < 0.8)
        if mode == "trig_ceva" and integer and table:
            nice = [t for t in table if min(t[3], t[4], t[1] - t[3], t[2] - t[4]) >= 18 and t[5] >= 12
                    and t[0] - t[5] >= 10]
            A, B, C, p1, q1, _ = rng.choice(nice or table)
            for k, val in zip(("A", "B", "C", "p", "q"), (A, B, C, p1, q1)):
                pk(k, lambda val=val: val)
            return pk.values
        A, B, C = _pick_angles(pk, rng, fixed, lambda A, B, C: min(A, B, C) >= 30 and max(A, B, C) <= 115,
                               lo=30, hi=110)
        fp, fq = _ival(fixed, "p"), _ival(fixed, "q")
        p1 = q1 = None
        for _ in range(60):
            lo_ = 20 if mode == "direct" else 18
            p1 = fp if fp is not None else rng.randint(max(lo_, round(0.25 * B)), max(lo_, min(B - 15, round(0.75 * B))))
            q1 = fq if fq is not None else rng.randint(max(lo_, round(0.25 * C)), max(lo_, min(C - 15, round(0.75 * C))))
            if mode == "direct":
                if 40 <= 180 - (B - p1) - (C - q1) <= 150:
                    break
            else:
                x = _ceva_x(A, B, C, p1, q1)
                if x >= 10 and A - x >= 10:
                    break
        pk("p", lambda: p1)
        pk("q", lambda: q1)
        return pk.values

    def build(self, p, rng):
        mode = p["mode"]
        A, B, C, p1, q1 = (int(p[k]) for k in ("A", "B", "C", "p", "q"))
        if A + B + C != 180 or min(A, B, C) < 16:
            raise InvalidParams("need A + B + C = 180 with angles >= 16")
        m8 = 8 if p.get("room_check", True) else 1     # room_check off: thin givens go to the text
        if not (m8 <= p1 <= B - m8 and m8 <= q1 <= C - m8):
            raise InvalidParams("need 8 <= p <= B − 8 and 8 <= q <= C − 8")
        d = "{deg}"
        f = Figure()
        pa, pb, pc = _triangle(f, A, B, C)
        f.poly(["A", "B", "C"])
        if mode == "direct":
            D, _, sD = ray_segment(pb, rotate_toward(pa - pb, pc - pb, p1), pa, pc)
            E, _, sE = ray_segment(pc, rotate_toward(pa - pc, pb - pc, q1), pa, pb)
            if p.get("room_check", True) and not (0.18 <= sD <= 0.82 and 0.18 <= sE <= 0.82):
                raise InvalidParams("cevian foot too close to a vertex")
            P = seg_intersect(pb, D, pc, E)
            if P is None:
                raise GeometryError("cevians do not cross")
            f.pt("P", P)          # crossing point first: its letter gets the first choice of place
            f.pt("D", D)
            f.pt("E", E)
            f.seg("B", "D")
            f.seg("C", "E")
            bpc = 180 - (B - p1) - (C - q1)
            givens, ask = p["givens"], p["ask"]
            if givens == "apq":
                f.angle("A", "B", "C", value=A)
                f.angle("B", "A", "D", value=p1)
                f.angle("C", "A", "E", value=q1)
            else:
                f.angle("B", "D", "C", value=B - p1)
                f.angle("C", "E", "B", value=C - q1)
            if ask == "BPC":
                x = bpc
                f.unknown_angle("P", "B", "C", x)
                measured = f.ang("B", "P", "C")
            elif ask == "BPE":
                x = 180 - bpc
                f.unknown_angle("P", "B", "E", x)
                measured = f.ang("B", "P", "E")
            else:
                x = 180 - bpc
                f.unknown_angle("P", "D", "C", x)
                measured = f.ang("D", "P", "C")
            if x < 8:
                raise InvalidParams("unknown angle too small to label")
            if givens == "apq":
                steps = [
                    _tri_t("In {tri}{A}{B}{D}, {angle}{B}{D}{C} is an exterior angle: {angle}{B}{D}{C} = "
                       "{angle}{A} + {angle}{A}{B}{D} = $A$d + $p$d = $s$d.", A=A, p=p1, s=A + p1, d=d),
                    _tri_t("In {tri}{P}{D}{C}, {angle}{B}{P}{C} is an exterior angle: {angle}{B}{P}{C} = "
                       "{angle}{P}{D}{C} + {angle}{P}{C}{D} = $s$d + $q$d = $t$d.", s=A + p1, q=q1, t=bpc, d=d),
                ]
            else:
                steps = [
                    _tri_t("In {tri}{P}{B}{C}: {angle}{P}{B}{C} = $b$d and {angle}{P}{C}{B} = $c$d.",
                       b=B - p1, c=C - q1, d=d),
                    _tri_t("Angle sum: {angle}{B}{P}{C} = 180$d − $b$d − $c$d = $t$d.", b=B - p1, c=C - q1, t=bpc, d=d),
                ]
            if ask == "BPC":
                steps.append(_tri_t("So {x} = $x$d.", x=x, d=d))
            else:
                other = "{B}{P}{E}" if ask == "BPE" else "{D}{P}{C}"
                steps.append(_tri_t("{angle}$o and {angle}{B}{P}{C} are angles on a straight line "
                                "($l), so {x} = 180$d − $t$d = $x$d.", o=other,
                                l="{E}{P}{C}" if ask == "BPE" else "{B}{P}{D}", t=bpc, x=x, d=d))
            ans = Answer(x, "deg")
            prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty="easy")
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
            prob.collinear("B", "P", "D")
            prob.collinear("C", "P", "E")
            prob.collinear("A", "D", "C")
            prob.collinear("A", "E", "B")
        else:
            dB = rotate_toward(pc - pb, pa - pb, p1)
            dC = rotate_toward(pb - pc, pa - pc, q1)
            P = f.pt("P", line_intersect(pb, dB, pc, dC))
            bary = [dist_point_line(P, u, w) / dist_point_line(t, u, w) for t, u, w in
                    ((pa, pb, pc), (pb, pc, pa), (pc, pa, pb))]
            if p.get("room_check", True) and min(bary) < 0.1:
                raise InvalidParams("P too close to a side")
            f.seg("A", "P")
            f.seg("B", "P")
            f.seg("C", "P")
            p2, q2 = B - p1, C - q1
            f.angle("B", "C", "P", value=p1)
            f.angle("B", "P", "A", value=p2)
            f.angle("C", "B", "P", value=q1)
            f.angle("C", "P", "A", value=q2)
            x = _ceva_x(A, B, C, p1, q1)
            if p.get("integer") and not is_int(x, 1e-7):
                raise InvalidParams("integer=True but ∠PAC is not an integer")
            if x < 8 or A - x < 8:
                raise InvalidParams("∠PAC or ∠PAB too small")
            f.unknown_angle("A", "P", "C", x)
            measured = f.ang("P", "A", "C")
            s = lambda v: math.sin(math.radians(v))  # noqa: E731
            K = s(p2) * s(q1) / (s(p1) * s(q2))
            steps = [
                _tri_t("{angle}{A} = 180$d − $B$d − $C$d = $A$d. Let {x} = {angle}{P}{A}{C}, so {angle}{P}{A}{B} = $A$d − {x}.",
                   A=A, B=B, C=C, d=d),
                "Trigonometric Ceva for the concurrent cevians {A}{P}, {B}{P}, {C}{P}: "
                "sin{angle}{P}{A}{B}·sin{angle}{P}{B}{C}·sin{angle}{P}{C}{A} = "
                "sin{angle}{P}{A}{C}·sin{angle}{P}{B}{A}·sin{angle}{P}{C}{B}.",
                _tri_t("sin($A$d − {x}) / sin {x} = sin $p2$d·sin $q1$d / (sin $p1$d·sin $q2$d) = $K.",
                   A=A, p1=p1, p2=p2, q1=q1, q2=q2, K=f"{K:.5f}", d=d),
                _tri_t("Expanding, cot {x} = ($K + cos $A$d) / sin $A$d, so {x} = $x$d.",
                   K=f"{K:.5f}", A=A, x=(fmt_num(round(x)) if is_int(x, 1e-7) else f"{x:.4f}"), d=d),
            ]
            if is_int(x, 1e-7):
                steps.append(_tri_t("Check: sin $a$d / sin $x$d = $K (equal to the right-hand side).",
                                a=A - round(x), x=round(x), K=f"{s(A - x) / s(x):.5f}", d=d))
                ans = Answer(float(round(x)), "deg")
            else:
                ans = Answer(x, "deg", display=f"{fmt_num(x, 3)}°")
            prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty="hard")
            prob.check("answer:trig_ceva_vs_coords", ans.value if is_int(x, 1e-7) else x, measured, 1e-6)
            prob.check("ceva:product", s(A - measured) * s(p1) * s(q2), s(measured) * s(p2) * s(q1), 1e-9)
            prob.require("ceva:P_inside", Region(loop_polygon([pa, pb, pc])).contains(P))
        prob.solution = steps
        if p.get("room_check", True):
            label_room_checks(prob)
        else:
            textify_cramped(prob)
        return prob


# =============================================================================
# T6  triangle_centers
# =============================================================================
@register
class TriangleCenters(_RejectionSampler):
    name = "triangle_centers"
    STICKY = ("mode",)
    summary = ("Circumcentre / orthocentre angle chase: ∠BOC = 2A (or 360 − 2A), ∠OBC = |90 − A|, "
               "∠BHC = 180 − A (= A when B or C is obtuse); reverse: A from ∠BOC.")
    tags = ("triangle", "circle", "angle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("mode", "choice", "BOC", choices=("BOC", "OBC", "BHC", "reverse"),
                  help="BOC: central angle; OBC: angle between OB and BC; BHC: orthocentre angle; "
                       "reverse: given ∠BOC find ∠A"),
        ParamSpec("A", "int", 70, 20, 140, help="angle A"),
        ParamSpec("B", "int", 50, 20, 140, help="angle B"),
        ParamSpec("C", "int", 60, 20, 140, help="angle C"),
        ParamSpec("obtuse", "choice", "no", choices=("no", "A", "B", "C"),
                  help="opt-in: which angle is obtuse (default acute, angles 25..85)"),
        ParamSpec("room_check", "bool", True,
                  help="require room for every angle label inside its wedge (off: cramped given angles are stated in the text instead)"),
    )
    PRESETS = {
        "central": dict(mode="BOC", A=70, B=50, C=60, obtuse="no"),
        "orthocentre": dict(mode="BHC", A=70, B=50, C=60, obtuse="no"),
        "orthocentre_obtuse_B": dict(mode="BHC", A=40, B=110, C=30, obtuse="B"),
        "central_obtuse": dict(mode="BOC", A=110, B=40, C=30, obtuse="A"),
    }
    GOLDEN = [
        (dict(mode="BOC", A=70, B=50, C=60, obtuse="no"), 140.0),
        (dict(mode="OBC", A=70, B=50, C=60, obtuse="no"), 20.0),
        (dict(mode="BHC", A=70, B=50, C=60, obtuse="no"), 110.0),
        (dict(mode="BHC", A=40, B=110, C=30, obtuse="B"), 40.0),
        (dict(mode="BOC", A=110, B=40, C=30, obtuse="A"), 140.0),
        (dict(mode="OBC", A=110, B=40, C=30, obtuse="A"), 20.0),
        (dict(mode="BHC", A=110, B=40, C=30, obtuse="A"), 70.0),
        (dict(mode="reverse", A=70, B=50, C=60, obtuse="no"), 70.0),
        (dict(mode="BHC", A=60, B=70, C=50, obtuse="no"), 120.0),
        (dict(mode="OBC", A=60, B=70, C=50, obtuse="no"), 30.0),
    ]

    def _sample1(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        pk("room_check", lambda: True)
        # an obtuse angle fixed by the user implies the obtuse flag (and vice versa below)
        fob = [k for k in "ABC" if _ival(fixed, k) is not None and _ival(fixed, k) > 90]
        ob = pk("obtuse", lambda: fob[0] if fob else "no")
        # reverse is acute only; never raise from sample() (it would escape the retry loop)
        mode = pk("mode", lambda: rng.choice(["BOC", "OBC", "BHC", "BHC"] + (["reverse"] if ob == "no" else [])))

        def ok(A, B, C):
            ang = {"A": A, "B": B, "C": C}
            if ob == "no":
                if not (25 <= min(A, B, C) and max(A, B, C) <= (78 if mode == "BHC" else 85)):
                    return False
            else:
                if not (98 <= ang[ob] <= 135 and all(20 <= ang[k] <= 80 for k in "ABC" if k != ob)):
                    return False
            if A < 30:
                return False
            if mode == "OBC" and abs(90 - A) < 10:
                return False
            if mode == "BOC" and abs(90 - A) < 6:
                return False
            return True
        _pick_angles(pk, rng, fixed, ok, lo=20, hi=135)
        return pk.values

    def build(self, p, rng):
        mode, ob = p["mode"], p["obtuse"]
        A, B, C = int(p["A"]), int(p["B"]), int(p["C"])
        if A + B + C != 180 or min(A, B, C) < 15 or 90 in (A, B, C):
            raise InvalidParams("need A + B + C = 180, no right angle")
        ang = {"A": A, "B": B, "C": C}
        actual_obtuse = [k for k in "ABC" if ang[k] > 90]
        if (ob == "no" and actual_obtuse) or (ob != "no" and actual_obtuse != [ob]):
            raise InvalidParams("obtuse flag does not match the angles")
        if mode == "reverse" and A > 90:
            raise InvalidParams("reverse mode needs an acute angle A")
        d = "{deg}"
        f = Figure()
        pa, pb, pc = _triangle(f, A, B, C)
        f.poly(["A", "B", "C"])
        steps: List[str] = []
        extra: List[str] = []
        if mode in ("BOC", "OBC", "reverse"):
            O = circumcenter(pa, pb, pc)
            R = O.dist(pa)
            f.pt("O", O, dot=True)
            f.circle(O, R)
            f.seg("O", "B")
            f.seg("O", "C")
            extra.append(rng.choice(["{O} is the centre of the circle.",
                                     "{O} is the circumcentre of {tri}{A}{B}{C}."]))
            boc = 2 * A if A < 90 else 360 - 2 * A
            if mode == "BOC":
                f.angle("A", "B", "C", value=A)
                x = boc
                f.unknown_angle("O", "B", "C", x)
                measured = f.ang("B", "O", "C")
                if A < 90:
                    steps = [
                        "{angle}{B}{O}{C} (at the centre) and {angle}{B}{A}{C} (at the circumference) stand on the same arc {B}{C}.",
                        "The angle at the centre is twice the angle at the circumference.",
                        _tri_t("{x} = 2·$A$d = $x$d.", A=A, x=x, d=d),
                    ]
                else:
                    steps = [
                        _tri_t("{A} lies on the minor arc {B}{C} ({angle}{A} = $A$d is obtuse), so {angle}{B}{A}{C} "
                           "stands on the major arc {B}{C}.", A=A, d=d),
                        _tri_t("The reflex angle {B}{O}{C} = 2·$A$d = $r$d (angle at the centre).", A=A, r=2 * A, d=d),
                        _tri_t("{x} = 360$d − $r$d = $x$d.", r=2 * A, x=x, d=d),
                    ]
            elif mode == "OBC":
                f.angle("A", "B", "C", value=A)
                x = abs(90 - A)
                # with C obtuse, side BA lies inside ∠OBC (the label would read as ∠ABO):
                # ask for the equal base angle ∠OCB instead (CA is outside ∠OCB then)
                bv, cv = ("C", "B") if C > 90 else ("B", "C")
                f.unknown_angle(bv, "O", cv, x)
                measured = f.ang("O", bv, cv)
                prob_ok = f.ang("A", bv, cv) > f.ang("O", bv, cv) or A > 90
                steps = [
                    ("{angle}{B}{O}{C} = 2{angle}{A} = " + fmt_num(2 * A) + d + " (angle at the centre)."
                     if A < 90 else
                     "Reflex {angle}{B}{O}{C} = 2{angle}{A} = " + fmt_num(2 * A) + d + ", so {angle}{B}{O}{C} = "
                     + fmt_num(boc) + d + "."),
                    "{O}{B} = {O}{C} (radii), so {tri}{O}{B}{C} is isosceles and {angle}{O}{B}{C} = {angle}{O}{C}{B}.",
                    _tri_t("{x} = {angle}{O}$v$w = (180$d − $b$d) / 2 = $x$d.", v="{" + bv + "}", w="{" + cv + "}",
                       b=boc, x=x, d=d),
                ]
            else:
                f.angle("O", "B", "C", value=boc)
                x = A
                f.unknown_angle("A", "B", "C", x)
                measured = f.ang("B", "A", "C")
                steps = [
                    "{angle}{B}{O}{C} is at the centre and {angle}{B}{A}{C} at the circumference, on the same arc {B}{C}.",
                    _tri_t("So {angle}{B}{O}{C} = 2{x}, i.e. 2{x} = $b$d.", b=boc, d=d),
                    _tri_t("{x} = $x$d.", x=x, d=d),
                ]
            ans = Answer(x, "deg")
            prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty=self.difficulty)
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
            if mode == "OBC":
                prob.require("wedge:no_side_inside_unknown", prob_ok)
            for pid in "ABC":
                prob.on_circle(pid, O, R)
        else:  # BHC
            H = orthocenter(pa, pb, pc)
            E = foot(pb, pa, pc)
            F = foot(pc, pa, pb)
            f.pt("E", E)
            f.pt("F", F)
            f.pt("H", H)

            def draw_alt(X: str, Ft: str, side: Tuple[str, str]):
                px, pf = f.P(X), f.P(Ft)
                f.seg(X, Ft, "main")
                t = proj_t(H, px, pf)
                if t > 1 + 1e-9:
                    f.seg(Ft, "H", "dashed")
                elif t < -1e-9:
                    f.seg(X, "H", "dashed")
                s0, s1 = side
                ts = proj_t(pf, f.P(s0), f.P(s1))
                if ts < -1e-9:
                    f.seg(s0, Ft, "dashed")
                elif ts > 1 + 1e-9:
                    f.seg(s1, Ft, "dashed")
            draw_alt("B", "E", ("A", "C"))
            draw_alt("C", "F", ("A", "B"))
            f.right("E", "B", "C")
            f.right("F", "C", "B")
            f.angle("A", "B", "C", value=A)
            obtuse_base = B > 90 or C > 90
            x = A if obtuse_base else 180 - A
            f.unknown_angle("H", "B", "C", x)
            measured = f.ang("B", "H", "C")
            extra.append("{B}{E} {perp} {A}{C} and {C}{F} {perp} {A}{B}; {H} is the orthocentre."
                         if not actual_obtuse else
                         "{B}{E} {perp} {A}{C}, {C}{F} {perp} {A}{B}; lines {B}{E}, {C}{F} meet at {H}.")
            if not obtuse_base:
                steps = [
                    _tri_t("{angle}{B} + {angle}{C} = 180$d − $A$d = $s$d.", A=A, s=B + C, d=d),
                    "In right {tri}{B}{E}{C}: {angle}{H}{B}{C} = 90{deg} − {angle}{C}. In right {tri}{C}{F}{B}: "
                    "{angle}{H}{C}{B} = 90{deg} − {angle}{B}.",
                    _tri_t("In {tri}{B}{H}{C}: {x} = 180$d − (90$d − {angle}{C}) − (90$d − {angle}{B}) = "
                       "{angle}{B} + {angle}{C} = $s$d.", s=B + C, d=d),
                    _tri_t("So {x} = 180$d − {angle}{A} = $x$d.", x=x, d=d),
                ]
            else:
                ob_v, ac_v = ("{B}", "{C}") if B > 90 else ("{C}", "{B}")
                obv, acv = (B, C) if B > 90 else (C, B)
                ft = "{F}" if B > 90 else "{E}"          # foot of the altitude from the acute base vertex
                steps = [
                    _tri_t("$o is obtuse ($ov$d), so {H} lies outside {tri}{A}{B}{C}, beyond $o.", o=ob_v, ov=obv, d=d),
                    _tri_t("$a$f meets line {A}$o extended beyond $o at a right angle. In right {tri}$a$f$o the angle at "
                       "$o is 180$d − $ov$d = $e$d, so {angle}{H}$a$o = 90$d − $e$d = $f0$d.",
                       a=ac_v, f=ft, o=ob_v, ov=obv, e=180 - obv, f0=obv - 90, d=d),
                    _tri_t("On the other altitude, {angle}{H}$o$a = 90$d + {angle}$a = 90$d + $av$d = $g$d.",
                       o=ob_v, a=ac_v, av=acv, g=90 + acv, d=d),
                    _tri_t("In {tri}{B}{H}{C}: {x} = 180$d − $f$d − $g$d = $x$d = {angle}{A} "
                       "({A} is the orthocentre of {tri}{H}{B}{C}).", f=obv - 90, g=90 + acv, x=x, d=d),
                ]
            ans = Answer(x, "deg")
            prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty=self.difficulty)
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
            prob.collinear("B", "E", "H")
            prob.collinear("C", "F", "H")
            prob.collinear("A", "C", "E")
            prob.collinear("A", "B", "F")
            prob.check("ortho:AH_perp_BC", 0.0, abs((H - pa).unit().dot((pc - pb).unit())), 1e-9)
        prob.extra_text = extra
        prob.solution = steps
        if p.get("room_check", True):
            label_room_checks(prob)
        else:
            textify_cramped(prob)
        return prob


# =============================================================================
# T7  altitude_bisector
# =============================================================================
@register
class AltitudeBisector(_RejectionSampler):
    name = "altitude_bisector"
    STICKY = ("ask",)
    summary = ("Altitude AH and angle bisector AD from the same vertex: ∠HAD = |B − C|/2; "
               "also ∠ADC = B + A/2 and ∠ADB = C + A/2.")
    tags = ("triangle", "angle", "bisector", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("ask", "choice", "HAD", choices=("HAD", "ADC", "ADB"), help="which angle is x"),
        ParamSpec("A", "int", 70, 20, 140, 2, help="angle A (even)"),
        ParamSpec("B", "int", 50, 20, 140, help="angle B"),
        ParamSpec("C", "int", 60, 20, 140, help="angle C (B − C even)"),
        ParamSpec("allow_obtuse", "bool", False, help="allow an obtuse base angle (altitude foot outside BC)"),
        ParamSpec("room_check", "bool", True,
                  help="require room for every angle label inside its wedge (off: cramped given angles are stated in the text instead)"),
    )
    PRESETS = {
        "classic": dict(ask="HAD", A=60, B=80, C=40),
        "obtuse": dict(ask="ADC", A=40, B=100, C=40, allow_obtuse=True),
        "adc": dict(ask="ADC", A=70, B=50, C=60),
    }
    GOLDEN = [
        (dict(ask="ADC", A=70, B=50, C=60, allow_obtuse=False), 85.0),
        (dict(ask="ADB", A=70, B=50, C=60, allow_obtuse=False), 95.0),
        (dict(ask="HAD", A=60, B=80, C=40, allow_obtuse=False), 20.0),
        # obtuse base angle + HAD: formula-only goldens (the figure would be ambiguous, see build)
        (dict(ask="HAD", A=40, B=100, C=40, allow_obtuse=True, room_check=False), 30.0),
        (dict(ask="HAD", A=50, B=35, C=95, allow_obtuse=True, room_check=False), 30.0),
        (dict(ask="ADC", A=40, B=100, C=40, allow_obtuse=True), 120.0),
        (dict(ask="ADB", A=50, B=35, C=95, allow_obtuse=True), 120.0),
        (dict(ask="HAD", A=80, B=70, C=30, allow_obtuse=False), 20.0),
        (dict(ask="ADC", A=80, B=70, C=30, allow_obtuse=False), 110.0),
    ]

    def _sample1(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        pk("room_check", lambda: True)
        ask = pk("ask", lambda: rng.choice(["HAD", "HAD", "ADC", "ADB"]))
        allow = pk("allow_obtuse", lambda: rng.random() < 0.25)

        def ok(A, B, C):
            if (B - C) % 2 or min(A, B, C) < 20 or A < 40 or 90 in (B, C):
                return False
            if not allow and max(B, C) > 90:
                return False
            if max(B, C) > 125 or A > 130:
                return False
            if ask == "HAD" and (abs(B - C) < 20 or max(B, C) > 90):
                return False
            # keep B, C, D, H well separated on the base line
            pa, pb, pc = triangle_by_base_angles(B, C, 1.0)
            la, lb, lc = 1.0, pc.dist(pa), pa.dist(pb)
            xs = [0.0, 1.0, lc / (lb + lc), pa.x]
            span = max(xs) - min(xs)
            xs.sort()
            if min(xs[i + 1] - xs[i] for i in range(3)) < 0.08 * span:
                return False
            return min(abs(pa.x), abs(pa.x - 1.0)) >= 0.12 * span
        _pick_angles(pk, rng, fixed, ok, lo=20, hi=125)
        return pk.values

    def build(self, p, rng):
        ask = p["ask"]
        A, B, C = int(p["A"]), int(p["B"]), int(p["C"])
        if A + B + C != 180 or min(A, B, C) < 16 or (B - C) % 2 or 90 in (B, C):
            raise InvalidParams("need A + B + C = 180, B − C even, no right base angle")
        if not p.get("allow_obtuse") and max(B, C) > 90:
            raise InvalidParams("obtuse base angle not allowed")
        d = "{deg}"
        f = Figure()
        pa, pb, pc = _triangle(f, A, B, C)
        a, b, c = pb.dist(pc), pc.dist(pa), pa.dist(pb)
        D = f.pt("D", pb + (pc - pb) * (c / (b + c)))
        H = f.pt("H", foot(pa, pb, pc))
        f.poly(["A", "B", "C"])
        f.seg("A", "D")
        f.seg("A", "H")
        th = proj_t(H, pb, pc)
        if ask == "HAD" and not (0 < th < 1) and p.get("room_check", True):
            # the foot lies on an extension: side AB (or AC) then runs INSIDE ∠HAD, and the x label
            # lands in the sub-wedge ∠HAB or ∠BAD, where it reads as the wrong angle
            raise InvalidParams("ask=HAD needs acute base angles (use ask=ADC/ADB with an obtuse base angle)")
        if th < 0:
            f.seg("H", "B", "dashed")
        elif th > 1:
            f.seg("C", "H", "dashed")
        # right-angle square on the side of AH away from D (inside the sliver ∠AHD it would crowd
        # the x label of ∠HAD / ∠ADC); a foot outside BC has a stroke on one side only
        td = proj_t(D, pb, pc)
        if th < 0:
            rside = "C"
        elif th > 1:
            rside = "B"
        else:
            rside = "C" if td < th else "B"
        f.right("H", "A", rside)
        f.angle("B", "A", "C", value=B)
        f.angle("C", "A", "B", value=C)
        f.equal_angles(("A", "B", "D"), ("A", "D", "C"), value=A / 2)
        extra = ["{A}{D} bisects {angle}{B}{A}{C} and {A}{H} {perp} {B}{C}."]
        steps = [_tri_t("{angle}{B}{A}{C} = 180$d − $B$d − $C$d = $A$d, so {angle}{B}{A}{D} = {angle}{D}{A}{C} = $h$d.",
                    A=A, B=B, C=C, h=A / 2, d=d)]
        if ask == "HAD":
            x = abs(B - C) / 2
            f.unknown_angle("A", "H", "D", x)
            measured = f.ang("H", "A", "D")
            # use the acute base vertex for the right triangle
            if C < 90:
                steps.append(_tri_t("In right {tri}{A}{H}{C}: {angle}{H}{A}{C} = 90$d − $C$d = $k$d.", C=C, k=90 - C, d=d))
                steps.append(_tri_t("{x} = |{angle}{H}{A}{C} − {angle}{D}{A}{C}| = |$k$d − $h$d| = $x$d.",
                                k=90 - C, h=A / 2, x=x, d=d))
            else:
                steps.append(_tri_t("In right {tri}{A}{H}{B}: {angle}{H}{A}{B} = 90$d − $B$d = $k$d.", B=B, k=90 - B, d=d))
                steps.append(_tri_t("{x} = |{angle}{H}{A}{B} − {angle}{D}{A}{B}| = |$k$d − $h$d| = $x$d.",
                                k=90 - B, h=A / 2, x=x, d=d))
            steps.append(_tri_t("In general {x} = |{angle}{B} − {angle}{C}| / 2 = |$B$d − $C$d| / 2 = $x$d.",
                            B=B, C=C, x=x, d=d))
        elif ask == "ADC":
            x = B + A / 2
            f.unknown_angle("D", "A", "C", x)
            measured = f.ang("A", "D", "C")
            steps.append("{angle}{A}{D}{C} is an exterior angle of {tri}{A}{B}{D}.")
            steps.append(_tri_t("{x} = {angle}{B} + {angle}{B}{A}{D} = $B$d + $h$d = $x$d.", B=B, h=A / 2, x=x, d=d))
        else:
            x = C + A / 2
            f.unknown_angle("D", "A", "B", x)
            measured = f.ang("A", "D", "B")
            steps.append("{angle}{A}{D}{B} is an exterior angle of {tri}{A}{D}{C}.")
            steps.append(_tri_t("{x} = {angle}{C} + {angle}{D}{A}{C} = $C$d + $h$d = $x$d.", C=C, h=A / 2, x=x, d=d))
        ans = Answer(x, "deg")
        prob = Problem(self.name, p, f, rng.choice(_FIND), ans, difficulty=self.difficulty)
        prob.check("answer:formula_vs_coords", x, measured, 1e-6)
        prob.check("bisector:BAD=DAC", f.ang("B", "A", "D"), f.ang("D", "A", "C"), 1e-9)
        prob.check("altitude:AH_perp_BC", 0.0, abs((pa - H).unit().dot((pc - pb).unit())), 1e-9)
        prob.collinear("B", "C", "D")
        prob.collinear("B", "C", "H")
        prob.check("had:formula", abs(B - C) / 2, f.ang("H", "A", "D"), 1e-6)
        prob.extra_text = extra
        prob.solution = steps
        if p.get("room_check", True):
            label_room_checks(prob)
        else:
            textify_cramped(prob)
        return prob


# =============================================================================
# 10b. Families: lines & polygons
# =============================================================================
# Lines-and-angles and polygon problem families for math_simulator.py.
#
# Families (all registered as plugins):
#   L1 parallel_transversal     parallel lines + transversal (slot relations, algebraic pairs),
#                               single bend (x = alpha + beta) and two-bend zigzag
#   L2 angles_at_point          angles on a straight line / around a point / vertically opposite
#   P1 regular_polygon          interior / exterior / central / centre-triangle / angle-sum of a
#                               regular n-gon, and an irregular polygon with one missing angle
#   P2 polygon_equilateral      regular n-gon with an equilateral triangle on a side (inside/outside)
#   P3 two_polygons             two regular polygons sharing a side (gap + isosceles base angle)
#                               or meeting at a vertex (gap, or which polygon fits the gap)
#   P4 polygon_diagonals_star   inscribed / crossing diagonals of a regular n-gon, regular {n/k}
#                               stars and irregular pentagrams
#
# Every figure is constructed from its parameters; every answer is computed by the
# theorem route and compared with the coordinate measurement (checks named 'answer:*').
import math
import random
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

POOL = LETTER_POOL            # "ABCDEFGHJKLMNPRTUVWYZ" (no I, O, Q, S, X)
DEG = "{deg}"

POLY_NAME = {3: "triangle", 4: "quadrilateral", 5: "pentagon", 6: "hexagon", 7: "heptagon",
             8: "octagon", 9: "nonagon", 10: "decagon", 11: "hendecagon", 12: "dodecagon"}


# =============================================================================
# helpers
# =============================================================================
def _d(v) -> str:
    """'65{deg}' (value may be float/int/Fraction)."""
    if isinstance(v, Fraction):
        return _frd(v)
    return f"{fmt_num(v)}{DEG}"


def _fr(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def _frd(v: Fraction) -> str:
    """Fraction as degrees, with a decimal approximation when not an integer."""
    s = _fr(v) + DEG
    if v.denominator != 1:
        s = f"{s} ≈ {fmt_num(float(v))}{DEG}"
    return s


def _lp_ans_deg(v, symbol: str = "x") -> Answer:
    v = Fraction(v)
    return Answer(float(v), "deg", exact=None if v.denominator == 1 else Exact.q(v), symbol=symbol)


def _ans_num(v, symbol: str = "x") -> Answer:
    v = Fraction(v)
    return Answer(float(v), "none", exact=None if v.denominator == 1 else Exact.q(v), symbol=symbol)


def _alpha(n: int) -> Fraction:
    """Interior angle of a regular n-gon."""
    return Fraction(180 * (n - 2), n)


def _poly_word(n: int, regular: bool = True) -> str:
    if n == 3:
        return "equilateral triangle" if regular else "triangle"
    if n == 4:
        return "square" if regular else "quadrilateral"
    return ("regular " if regular else "") + POLY_NAME[n]


def _a(word: str) -> str:
    return ("an " if word[0] in "aeiou" else "a ") + word


def _lp_lin(k: int, m: int, sym: str = "{x}") -> str:
    """Linear expression text without degree sign: '3{x} + 10'."""
    if k == 0:
        return str(m)
    t = sym if k == 1 else f"{k}{sym}"
    if m == 0:
        return t
    return f"{t} {'+' if m > 0 else '−'} {abs(m)}"


def _lp_expr(k: int, m: int, sym: str = "{x}") -> str:
    """Angle label: '(3{x} + 10){deg}', '2{x}{deg}', '40{deg}'."""
    if k == 0 or m == 0:
        return _lp_lin(k, m, sym) + DEG
    return f"({_lp_lin(k, m, sym)}){DEG}"


def _solve_line(k: int, rhs: int, sym: str = "{x}") -> str:
    """'3{x} = 45, so {x} = 15.'  (or just '{x} = 15.' when k == 1)"""
    val = _fr(Fraction(rhs, k))
    if k == 1:
        return f"{sym} = {val}."
    return f"{_lp_lin(k, 0, sym)} = {rhs}, so {sym} = {val}."


def _neg(v) -> str:
    return f"− {abs(v)}" if v < 0 else f"+ {v}"


def _sum_str(vals: Sequence) -> str:
    return " + ".join(fmt_num(v) for v in vals)


def _rand_excl(rng: random.Random, lo: int, hi: int, xlo: int, xhi: int) -> int:
    while True:
        v = rng.randint(lo, hi)
        if not (xlo <= v <= xhi):
            return v


def _partition(rng: random.Random, total: int, k: int, lo: int, hi: int, tries: int = 400) -> List[int]:
    """k integers in [lo, hi] summing to total (often multiples of 5)."""
    step = 5 if rng.random() < 0.55 and total % 5 == 0 else 1
    for _ in range(tries):
        vals = [rng.randrange(lo + (-lo) % step, hi + 1, step) for _ in range(k - 1)]
        last = total - sum(vals)
        if lo <= last <= hi:
            vals.append(last)
            rng.shuffle(vals)
            return vals
    raise InvalidParams("could not partition the angle sum")


def _parse_ints(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    return [int(float(t)) for t in s.replace(";", ",").split(",") if t.strip()]


def _interior_at(f: Figure, ids: Sequence[str], i: int) -> float:
    n = len(ids)
    return f.ang(ids[i - 1], ids[i], ids[(i + 1) % n])


def _check_regular(prob: Problem, ids: Sequence[str], alpha: float) -> None:
    f = prob.figure
    n = len(ids)
    s0 = f.dist(ids[0], ids[1])
    prob.require("regular:equal_sides",
                 all(abs(f.dist(ids[i], ids[(i + 1) % n]) - s0) < 1e-9 * max(1, s0) for i in range(n)))
    prob.require("regular:equal_angles",
                 all(abs(_interior_at(f, ids, i) - alpha) < 1e-7 for i in range(n)))
    prob.require("regular:convex", is_convex([f.P(i) for i in ids]))


def _rays_at(f: Figure, v: str) -> List[V]:
    """Directions of all drawn strokes leaving point v (segments ending at or passing through v)."""
    pv = f.P(v)
    out = []
    for sg in f.segments:
        a, b = f.P(sg.a), f.P(sg.b)
        if sg.a == v or a.dist(pv) < 1e-9:
            out.append((b - pv).unit())
        elif sg.b == v or b.dist(pv) < 1e-9:
            out.append((a - pv).unit())
        elif dist_point_segment(pv, a, b) < 1e-9:
            out += [(a - pv).unit(), (b - pv).unit()]
    return out


def _check_wedges(prob: Problem) -> None:
    """A labelled angle must be unambiguous: no other drawn ray from its vertex may lie strictly
    inside its wedge (unless an arc is drawn for it)."""
    f = prob.figure
    for m in f.angles:
        if not m.text or m.right or m.arcs or m.reflex or m.role == "mark":
            continue
        pv = f.P(m.v)
        u1, u2 = (f.P(m.p) - pv).unit(), (f.P(m.q) - pv).unit()
        th = angle_at(pv + u1, pv, pv + u2)
        inside = False
        for r in _rays_at(f, m.v):
            a1, a2 = angle_at(pv + u1, pv, pv + r), angle_at(pv + r, pv, pv + u2)
            if a1 > 1e-6 and a2 > 1e-6 and abs(a1 + a2 - th) < 1e-6:
                inside = True
        prob.require(f"unambiguous_wedge:{m.p}{m.v}{m.q}", not inside)


LABEL_ROOM = 0.8     # max (label distance needed) / (shorter ray length), see _label_room
LABEL_ARC = 0.45     # above this ratio the angle also gets an arc


def _label_room(prob: Problem, m) -> float:
    """Estimate how far along the bisector the core layout must put the label of angle mark m
    (so that its box clears both rays), as a fraction of the shorter drawn ray.  Values > ~0.8
    mean the label ends up beyond the end of a ray, next to some other point (misleading)."""
    f = prob.figure
    st = Style()
    rot = f.orientation_hint or 0.0
    pts = [q.rot(rot) for q in f.all_world_points()]
    w = max(q.x for q in pts) - min(q.x for q in pts)
    h = max(q.y for q in pts) - min(q.y for q in pts)
    sc = min(st.fig_w_cm / max(w, 1e-9), st.fig_h_cm / max(h, 1e-9))
    runs = parse_rich(m.text, prob.answer.symbol, st.degree, st.angle_bold, False)
    tw, th = text_size(runs, st.angle_pt)
    v, p, q = (f.P(k).rot(rot) for k in (m.v, m.p, m.q))
    u1, u2 = (p - v).unit(), (q - v).unit()
    if (u1 + u2).norm() < 1e-6:
        return 0.0
    bis = (u1 + u2).unit()
    n1 = u1.perp() if u1.perp().dot(bis) > 0 else -u1.perp()
    n2 = u2.perp() if u2.perp().dot(bis) > 0 else -u2.perp()
    gg = st.label_gap_cm + st.lw_main_pt * PT_CM / 2
    dmin = max((gg + _supp(n1, tw, th)) / n1.dot(bis), (gg + _supp(n2, tw, th)) / n2.dot(bis),
               st.angle_label_min_cm + _supp(bis, tw, th) * 0.5)
    return dmin / (min(v.dist(p), v.dist(q)) * sc)


def _check_label_room(prob: Problem) -> None:
    """Narrow angles get their label pushed along the bisector beyond the end of the shorter ray,
    where it reads as an angle at a different point.  An unknown angle whose three points are
    lettered is then named in the title and marked with an arc instead; any other such label
    fails the check (the problem is resampled)."""
    f = prob.figure
    for m in f.angles:
        if not m.text or m.right or m.reflex or m.role == "mark" or f.mark_measure(m) > 120:
            continue
        r = _label_room(prob, m)
        if r <= LABEL_ROOM:
            if r > LABEL_ARC:
                # the label sits well away from its vertex (often nearer another point): an arc
                # at the vertex shows which angle it belongs to
                m.arcs = max(1, m.arcs)
            continue
        lettered = all(f.points[k].show for k in (m.v, m.p, m.q))
        if m.role == "unknown" and lettered and prob.answer.unit == "deg":
            m.text, m.role, m.arcs = None, "mark", max(1, m.arcs)
            nm = f"{{angle}}{{{m.p}}}{{{m.v}}}{{{m.q}}}"
            prob.question = f"**Find {nm}**"
            prob.solution = [s.replace("{x}", nm).replace(f"{nm} = {nm}", nm) for s in prob.solution]
            continue
        prob.require(f"label_room:{m.p}{m.v}{m.q}", False, round(r, 3))


class _Family(ProblemGenerator):
    """Shared post-build checks for the families in this file."""

    def build(self, p, rng):
        prob = self._build(p, rng)
        _check_wedges(prob)
        _check_label_room(prob)
        return prob


TITLE_ANGLE = ["**Find *{x}***", "**Solve for *{x}***", "**Find the value of *{x}***",
               "**Find the size of angle *{x}***", "**Calculate *{x}***"]
TITLE_ALG = ["**Solve for *{x}***", "**Find the value of *{x}***", "**Find *{x}***"]


# =============================================================================
# L1  parallel_transversal
# =============================================================================
# Slots: four angles at each crossing, counted counter-clockwise from the rightward ray.
# Upper crossing G (on AB): 0 = (right, up), 1 = (up, left), 2 = (left, down), 3 = (down, right)
# Lower crossing H (on CD): 4..7 likewise.  Value = theta for even slots, 180 - theta for odd.
_SLOT_RAYS = {0: ("G", "B", "E"), 1: ("G", "E", "A"), 2: ("G", "A", "H"), 3: ("G", "H", "B"),
              4: ("H", "D", "G"), 5: ("H", "G", "C"), 6: ("H", "C", "F"), 7: ("H", "F", "D")}
_RELATIONS = ("corresponding", "alternate_interior", "alternate_exterior", "co_interior",
              "co_exterior", "vertical", "linear_pair", "two_step")
_REL_WEIGHTS = (5, 5, 2, 4, 1, 3, 3, 2)
_REL_TEXT = {
    "corresponding": "corresponding angles",
    "alternate_interior": "alternate interior angles",
    "alternate_exterior": "alternate exterior angles",
    "co_interior": "co-interior (same-side interior) angles",
    "co_exterior": "same-side exterior angles",
    "vertical": "vertically opposite angles",
    "linear_pair": "adjacent angles on a straight line",
}
_REL_EQUAL = {"corresponding", "alternate_interior", "alternate_exterior", "vertical"}


def _slot_value(s: int, theta: float) -> float:
    return theta if s % 2 == 0 else 180.0 - theta


def _slot_relation(s1: int, s2: int) -> Optional[str]:
    if s1 == s2:
        return None
    c1, p1 = divmod(s1, 4)
    c2, p2 = divmod(s2, 4)
    if c1 == c2:
        return "vertical" if (p1 - p2) % 4 == 2 else "linear_pair"
    pg, ph = (p1, p2) if c1 == 0 else (p2, p1)
    if pg == ph:
        return "corresponding"
    table = {(2, 0): "alternate_interior", (3, 1): "alternate_interior",
             (0, 2): "alternate_exterior", (1, 3): "alternate_exterior",
             (3, 0): "co_interior", (2, 1): "co_interior",
             (0, 3): "co_exterior", (1, 2): "co_exterior"}
    return table.get((pg, ph), "two_step")


@register
class ParallelTransversal(_Family):
    name = "parallel_transversal"
    summary = ("Parallel lines: transversal angle relations (corresponding, alternate, co-interior, ...), "
               "algebraic angle pairs, a single bend (x = a + b) and a two-bend zigzag.")
    tags = ("lines", "angle", "parallel", "easy")
    difficulty = "easy"
    PARAMS = (
        ParamSpec("variant", "choice", "slots", choices=("slots", "algebraic", "bend", "two_bend"),
                  help="slots: numeric relation; algebraic: expressions in x; bend: one bend; two_bend: zigzag"),
        ParamSpec("theta", "int", 65, 25, 155, help="slots/algebraic: angle between the lines and the transversal "
                  "(84..96 excluded)"),
        ParamSpec("relation", "choice", "any", choices=("any",) + _RELATIONS,
                  help="slots/algebraic: relation between the given and the unknown angle"),
        ParamSpec("given_slot", "int", 0, 0, 7, help="slot of the given angle (0-3 upper crossing CCW from the "
                  "right ray, 4-7 lower crossing)"),
        ParamSpec("ask_slot", "int", 4, 0, 7, help="slot of the unknown / second angle"),
        ParamSpec("xval", "int", 20, 3, 40, help="algebraic: the value of x"),
        ParamSpec("k1", "int", 2, 1, 6, help="algebraic: x-coefficient of the first expression"),
        ParamSpec("k2", "int", 3, 0, 6, help="algebraic: x-coefficient of the second (0 = plain number)"),
        ParamSpec("alpha", "int", 30, 15, 75, help="bend/two_bend: angle at A between AB and the path"),
        ParamSpec("beta", "int", 40, 15, 75, help="bend: angle at C between CD and the path"),
        ParamSpec("gamma", "int", 80, 30, 150, help="two_bend: angle AEF at the first bend"),
        ParamSpec("delta", "int", 90, 30, 150, help="two_bend: angle EFC at the second bend"),
        ParamSpec("labels", "choice", "acute", choices=("acute", "obtuse"),
                  help="bend: label the angles facing the bend (acute) or the co-interior obtuse ones"),
        ParamSpec("ask", "choice", "x", choices=("x", "angle", "alpha", "beta", "gamma", "delta", "c"),
                  help="algebraic: x|angle; bend: x|alpha|beta; two_bend: alpha|gamma|delta|c"),
        ParamSpec("named", "bool", True, help="show point letters (slots/algebraic)"),
    )
    PRESETS = {
        "corresponding": dict(variant="slots", theta=65, relation="corresponding", given_slot=0, ask_slot=4),
        "alternate": dict(variant="slots", theta=50, relation="alternate_interior", given_slot=2, ask_slot=4),
        "co_interior": dict(variant="slots", theta=70, relation="co_interior", given_slot=3, ask_slot=4),
        "algebraic_alternate": dict(variant="algebraic", theta=70, relation="alternate_interior", given_slot=2,
                                    ask_slot=4, xval=20, k1=3, k2=2, ask="x"),
        "bend": dict(variant="bend", alpha=30, beta=40, labels="acute", ask="x"),
        "bend_obtuse": dict(variant="bend", alpha=35, beta=45, labels="obtuse", ask="x"),
        "zigzag": dict(variant="two_bend", alpha=40, gamma=75, delta=80, ask="c"),
    }
    GOLDEN = [
        (dict(variant="bend", alpha=30, beta=40, labels="acute", ask="x"), 70.0),
        (dict(variant="bend", alpha=30, beta=40, labels="obtuse", ask="x"), 70.0),
        (dict(variant="bend", alpha=30, beta=40, labels="acute", ask="alpha"), 30.0),
        (dict(variant="slots", theta=65, relation="corresponding", given_slot=0, ask_slot=4), 65.0),
        (dict(variant="slots", theta=65, relation="co_interior", given_slot=3, ask_slot=4), 65.0),
        (dict(variant="slots", theta=65, relation="two_step", given_slot=0, ask_slot=5), 115.0),
        (dict(variant="algebraic", theta=70, relation="alternate_interior", given_slot=2, ask_slot=4,
              xval=20, k1=3, k2=2, ask="x"), 20.0),
        (dict(variant="algebraic", theta=70, relation="co_interior", given_slot=3, ask_slot=4,
              xval=15, k1=5, k2=4, ask="angle", named=True), 110.0),
        (dict(variant="two_bend", alpha=40, gamma=75, delta=80, ask="c"), 45.0),
        (dict(variant="two_bend", alpha=40, gamma=75, delta=80, ask="alpha"), 40.0),
    ]

    # ---- sampling ----------------------------------------------------------------
    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["slots", "slots", "algebraic", "algebraic", "bend", "two_bend"]))
        if v in ("slots", "algebraic"):
            pk("named", lambda: rng.random() < 0.7)
            lo, hi = (25, 155) if v == "slots" else (35, 145)
            th = pk("theta", lambda: _rand_excl(rng, lo, hi, 84, 96))

            def pick_rel():
                rels = [r for r in _RELATIONS if not (v == "algebraic" and r == "two_step")]
                w = [_REL_WEIGHTS[_RELATIONS.index(r)] for r in rels]
                return rng.choices(rels, w)[0]
            rel = pk("relation", pick_rel)
            pairs = [(a, b) for a in range(8) for b in range(8)
                     if a != b and (rel == "any" or _slot_relation(a, b) == rel)
                     and not (v == "algebraic" and _slot_relation(a, b) == "two_step")
                     and ("given_slot" not in fixed or a == int(fixed["given_slot"]))
                     and ("ask_slot" not in fixed or b == int(fixed["ask_slot"]))]
            g, a = rng.choice(pairs) if pairs else (0, 4)
            pk("given_slot", lambda: g)
            pk("ask_slot", lambda: a)
            if v == "algebraic":
                ask = pk("ask", lambda: rng.choice(["x", "x", "angle"]))
                x = pk("xval", lambda: rng.randint(4, 30))
                gs, as_ = pk.values["given_slot"], pk.values["ask_slot"]
                v1, v2 = _slot_value(gs, th), _slot_value(as_, th)
                equal = _slot_relation(gs, as_) in _REL_EQUAL
                combos = []
                for k1 in range(1, 7):
                    m1 = v1 - k1 * x
                    if abs(m1) > 80:
                        continue
                    for k2 in range(0 if ask == "x" else 1, 7):
                        m2 = v2 - k2 * x
                        if abs(m2) > 80 or (equal and k1 == k2) or (m1 == 0 and m2 == 0):
                            continue
                        combos.append((k1, k2))
                k1, k2 = rng.choice(combos) if combos else (1, 1)
                pk("k1", lambda: k1)
                pk("k2", lambda: k2)
        elif v == "bend":
            pk("alpha", lambda: rng.randint(15, 75))
            pk("beta", lambda: rng.randint(15, 75))
            pk("labels", lambda: rng.choice(["acute", "acute", "obtuse"]))
            pk("ask", lambda: rng.choice(["x", "x", "x", "alpha", "beta"]))
        else:
            a = pk("alpha", lambda: rng.randint(20, 65))
            phi = rng.randint(12, 55)
            pk("gamma", lambda: a + phi)
            psi = rng.randint(20, 65)
            pk("delta", lambda: phi + psi)
            pk("ask", lambda: rng.choice(["alpha", "gamma", "delta", "c", "c"]))
        return pk.values

    # ---- build -----------------------------------------------------------------------
    def _build(self, p, rng):
        v = p["variant"]
        if v in ("slots", "algebraic"):
            return self._build_crossing(p, rng)
        if v == "bend":
            return self._build_bend(p, rng)
        return self._build_two_bend(p, rng)

    @staticmethod
    def _arrows(f: Figure, y: float, x0: float, tag: str) -> None:
        f.pt(f"_{tag}1", V(x0, y))
        f.pt(f"_{tag}2", V(x0 + 0.6, y))
        f.parallel(f"_{tag}1", f"_{tag}2")

    def _build_crossing(self, p, rng):
        th, gs, as_ = p["theta"], p["given_slot"], p["ask_slot"]
        named = p.get("named", True)
        alg = p["variant"] == "algebraic"
        if not (25 <= th <= 155) or 84 <= th <= 96:
            raise InvalidParams("theta must be in [25, 155] and not within 6 degrees of 90")
        rel = _slot_relation(gs, as_)
        if rel is None:
            raise InvalidParams("given_slot and ask_slot must differ")
        if p.get("relation", "any") not in ("any", rel):
            raise InvalidParams(f"slots {gs},{as_} form {rel}, not {p['relation']}")
        if alg and rel == "two_step":
            raise InvalidParams("algebraic variant needs a direct relation")
        f = Figure()
        nm = {k: (k if named else "_" + k) for k in "ABCDEFGH"}
        Hh = 3.0
        u = vdir(th)
        Hq = V(0.0, 0.0)
        G = Hq + u * (Hh / math.sin(math.radians(th)))
        # long enough that the label of the acute slot fits inside its wedge before the end
        ext = max(1.8, (1.5 if alg else 0.8) / math.sin(math.radians(min(th, 180 - th) / 2.0)))
        E, F = G + u * ext, Hq - u * ext
        xs = [G.x, Hq.x, E.x, F.x]
        xl, xr = min(xs) - 2.7, max(xs) + 2.7
        f.pt(nm["A"], V(xl, Hh))
        f.pt(nm["B"], V(xr, Hh))
        f.pt(nm["C"], V(xl, 0.0))
        f.pt(nm["D"], V(xr, 0.0))
        f.pt(nm["E"], E)
        f.pt(nm["F"], F)
        f.pt(nm["G"], G)
        f.pt(nm["H"], Hq)
        f.seg(nm["A"], nm["B"])
        f.seg(nm["C"], nm["D"])
        f.seg(nm["E"], nm["F"])
        self._arrows(f, Hh, xr - 1.5, "pa")
        self._arrows(f, 0.0, xr - 1.5, "pb")
        f.orientation_hint = 0.0
        f.allow_rotation = False

        def rays(s):
            vv, a, b = _SLOT_RAYS[s]
            return nm[vv], nm[a], nm[b]

        def aname(s):
            vv, a, b = _SLOT_RAYS[s]
            return f"{{angle}}{{{a}}}{{{vv}}}{{{b}}}"

        vg, va = _slot_value(gs, th), _slot_value(as_, th)
        par = "{A}{B} {par} {C}{D}" if named else "the two lines marked with arrows are parallel"
        if not alg:
            f.angle(*rays(gs), value=vg)
            f.unknown_angle(*rays(as_), value=va)
            ans = _lp_ans_deg(va)
            q = rng.choice(TITLE_ANGLE)
            prob = Problem(self.name, p, f, q, ans, difficulty="easy")
            gname = aname(gs) if named else f"the {_d(vg)} angle"
            same = rel in ("vertical", "linear_pair")     # both angles at one crossing
            sol = ["Both angles are at the same crossing, so this needs no property of parallel lines."] if same else \
                [f"Since {par}, the angle relations for a transversal apply." if named else
                 "The two lines marked with arrows are parallel, so the transversal angle relations apply."]
            if rel == "two_step":
                c_g, p_g = divmod(gs, 4)
                corr = (1 - c_g) * 4 + p_g           # corresponding slot at the other crossing
                cname = aname(corr) if named else "the angle in the same position at the other crossing"
                sol.append(f"{cname[0].upper() + cname[1:] if not named else cname} corresponds to {gname}, "
                           f"so it is also {_d(vg)} (corresponding angles).")
                sol.append(f"It lies on a straight line with {{x}}, so {{x}} + {fmt_num(vg)}{DEG} = 180{DEG}.")
                sol.append(f"{{x}} = 180{DEG} − {fmt_num(vg)}{DEG} = {_d(va)}.")
            elif rel in _REL_EQUAL:
                sol.append(f"{{x}} and {gname} are {_REL_TEXT[rel]}, so they are equal.")
                sol.append(f"{{x}} = {_d(va)}.")
            else:
                sol.append(f"{{x}} and {gname} are {_REL_TEXT[rel]}, so they add up to 180{DEG}.")
                sol.append(f"{{x}} = 180{DEG} − {fmt_num(vg)}{DEG} = {_d(va)}.")
            prob.solution = sol
            vv, a, b = rays(as_)
            prob.check("answer:formula_vs_coords", float(va), f.ang(a, vv, b), 1e-6)
        else:
            x, k1, k2 = p["xval"], p["k1"], p["k2"]
            m1, m2 = int(round(vg - k1 * x)), int(round(va - k2 * x))
            if abs(m1) > 90 or abs(m2) > 90:
                raise InvalidParams("expression constants too large")
            is_eq = rel in _REL_EQUAL
            if is_eq and k1 == k2:
                raise InvalidParams("equal angles need different coefficients")
            ask = p.get("ask", "x")
            if ask not in ("x", "angle"):
                raise InvalidParams("algebraic ask must be x or angle")
            if ask == "angle" and k2 == 0:
                raise InvalidParams("ask=angle needs two expressions")
            if ask == "angle" and not named:
                raise InvalidParams("the asked angle needs letters (the question must not quote an expression)")
            sym = "*x*" if ask == "angle" else "{x}"   # {x} renders the answer symbol
            e1, e2 = _lp_expr(k1, m1, sym), _lp_expr(k2, m2, sym)
            f.angle(*rays(gs), text=e1, value=vg)
            f.angle(*rays(as_), text=e2, value=va)
            if is_eq:
                xf = Fraction(m2 - m1, k1 - k2)
            else:
                xf = Fraction(180 - m1 - m2, k1 + k2)
            if xf != x:
                raise InvalidParams("inconsistent expression data")
            if ask == "x":
                ans = _ans_num(xf)
                q = rng.choice(TITLE_ALG)
            else:
                ans = Answer(float(vg), "deg", symbol="θ")
                q = (f"**Find the size of {aname(gs)}**" if named else
                     rng.choice(["**Find the size of the angle marked " + e1 + "**",
                                 "**Find the angle marked " + e1 + "**"]))
            prob = Problem(self.name, p, f, q, ans, difficulty="medium")
            n1 = aname(gs) if named else f"the angle {e1}"
            n2 = aname(as_) if named else f"the angle {e2}"
            if rel in ("vertical", "linear_pair"):          # both angles at one crossing
                sol = [f"{n1[0].upper() + n1[1:]} and {n2} are {_REL_TEXT[rel]} (at the same crossing)."]
            else:
                sol = [f"Since {par}, {n1} and {n2} are {_REL_TEXT[rel]}." if named else
                       f"The lines are parallel, so {n1} and {n2} are {_REL_TEXT[rel]}."]
            if is_eq:
                sol.append(f"They are equal: {_lp_lin(k1, m1, sym)} = {_lp_lin(k2, m2, sym)}.")
                sol.append(_solve_line(abs(k1 - k2), (m2 - m1) if k1 > k2 else (m1 - m2), sym))
            else:
                sol.append(f"They add up to 180{DEG}: ({_lp_lin(k1, m1, sym)}) + ({_lp_lin(k2, m2, sym)}) = 180.")
                sol.append(f"{_lp_lin(k1 + k2, m1 + m2, sym)} = 180")
                sol.append(_solve_line(k1 + k2, 180 - m1 - m2, sym))
            if ask == "angle":
                sol.append(f"Hence {n1} = {k1}·{_fr(xf)}" + (f" {_neg(m1)}" if m1 else "") + f" = {_d(vg)}.")
            prob.solution = sol
            vv, a, b = rays(gs)
            meas = f.ang(a, vv, b)
            prob.check("answer:x_formula_vs_coords", float(xf), (meas - m1) / k1, 1e-6)
            if ask == "angle":
                prob.check("answer:angle_formula_vs_coords", float(k1 * xf + m1), meas, 1e-6)
        prob.extra_text = ["{A}{B} {par} {C}{D}"] if named else []
        if not named:
            prob.extra_text = ["The lines marked with arrows are parallel."]
        prob.parallel_check(nm["A"], nm["B"], nm["C"], nm["D"])
        prob.collinear(nm["E"], nm["F"], nm["G"])
        prob.collinear(nm["E"], nm["F"], nm["H"])
        prob.require("relation:" + rel, _slot_relation(gs, as_) == rel)
        return prob

    def _build_bend(self, p, rng):
        al, be, lab, ask = p["alpha"], p["beta"], p.get("labels", "acute"), p.get("ask", "x")
        if not (10 <= al <= 80 and 10 <= be <= 80 and al + be < 170):
            raise InvalidParams("need 10 <= alpha, beta <= 80 and alpha + beta < 170")
        if ask not in ("x", "alpha", "beta"):
            raise InvalidParams("bend ask must be x, alpha or beta")
        f = Figure()
        Hh = 3.0
        A, C = V(0.0, Hh), V(0.0, 0.0)
        P = line_intersect(A, vdir(-al), C, vdir(be))
        if not (0.25 * Hh < P.y < 0.75 * Hh):
            raise InvalidParams("bend point too close to a line")
        xl, xr = -2.2, P.x + 2.6
        f.pt("A", A)
        f.pt("B", V(xr, Hh))
        f.pt("C", C)
        f.pt("D", V(xr, 0.0))
        f.pt("P", P)
        f.pt("_A0", V(xl, Hh))
        f.pt("_C0", V(xl, 0.0))
        f.seg("_A0", "B")
        f.seg("_C0", "D")
        f.seg("A", "P")
        f.seg("P", "C")
        self._arrows(f, Hh, xr - 1.4, "pa")
        self._arrows(f, 0.0, xr - 1.4, "pb")
        f.orientation_hint = 0.0
        f.allow_rotation = False
        x = al + be
        if lab == "acute":
            ga, gb = al, be
            ra, rc = ("A", "B", "P"), ("C", "D", "P")
        else:
            ga, gb = 180 - al, 180 - be
            ra, rc = ("A", "_A0", "P"), ("C", "_C0", "P")
        vals = {"x": x, "alpha": ga, "beta": gb}
        marks = {"x": ("P", "A", "C"), "alpha": ra, "beta": rc}
        for key in ("alpha", "beta", "x"):
            if key == ask:
                f.unknown_angle(*marks[key], value=vals[key])
            else:
                f.angle(*marks[key], value=vals[key])
        ans = _lp_ans_deg(vals[ask])
        prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, difficulty="easy" if ask == "x" else "medium")
        prob.extra_text = ["{A}{B} {par} {C}{D}"]
        sol = ["Draw a line through {P} parallel to {A}{B} (and hence to {C}{D}); it splits {angle}{A}{P}{C} into two parts."]
        if lab == "acute":
            sol.append(f"Upper part = {{angle}}{{B}}{{A}}{{P}} and lower part = {{angle}}{{D}}{{C}}{{P}} (alternate angles).")
            rel = f"{{angle}}{{A}}{{P}}{{C}} = {{angle}}{{B}}{{A}}{{P}} + {{angle}}{{D}}{{C}}{{P}}"
        else:
            sol.append("Each part is co-interior with the marked angle on its line, so upper part = 180" + DEG +
                       f" − {fmt_num(ga)}{DEG} = {fmt_num(al)}{DEG} and lower part = 180{DEG} − {fmt_num(gb)}{DEG} = "
                       f"{fmt_num(be)}{DEG}." if ask == "x" else
                       "Each part is co-interior with the marked angle on its line (the two add up to 180" + DEG + ").")
            rel = f"the two marked angles and {{angle}}{{A}}{{P}}{{C}} add up to 360{DEG}"
        sol.append(f"So {rel}.")
        if ask == "x":
            if lab == "acute":
                sol.append(f"{{x}} = {fmt_num(ga)}{DEG} + {fmt_num(gb)}{DEG} = {_d(x)}.")
            else:
                sol.append(f"{{x}} = 360{DEG} − {fmt_num(ga)}{DEG} − {fmt_num(gb)}{DEG} = {_d(x)}.")
        else:
            other = gb if ask == "alpha" else ga
            if lab == "acute":
                sol.append(f"{{x}} = {fmt_num(x)}{DEG} − {fmt_num(other)}{DEG} = {_d(vals[ask])}.")
            else:
                sol.append(f"{{x}} = 360{DEG} − {fmt_num(x)}{DEG} − {fmt_num(other)}{DEG} = {_d(vals[ask])}.")
        prob.solution = sol
        prob.check("answer:formula_vs_coords", float(vals[ask]), f.ang(marks[ask][1], marks[ask][0], marks[ask][2]), 1e-6)
        prob.check("bend:x=alpha+beta", float(al + be), f.ang("A", "P", "C"), 1e-6)
        prob.parallel_check("_A0", "B", "_C0", "D")
        prob.collinear("_A0", "B", "A")
        prob.collinear("_C0", "D", "C")
        return prob

    def _build_two_bend(self, p, rng):
        a, g, dl, ask = p["alpha"], p["gamma"], p["delta"], p.get("ask", "c")
        phi = g - a
        psi = dl - phi
        c = a + dl - g
        if ask not in ("alpha", "gamma", "delta", "c"):
            raise InvalidParams("two_bend ask must be alpha, gamma, delta or c")
        if not (15 <= a <= 75 and 10 <= phi <= 65 and 15 <= psi <= 75 and 15 <= c <= 165 and g <= 150 and dl <= 150):
            raise InvalidParams("two-bend angles out of range")
        f = Figure()
        Hh = 4.0
        u1 = rng.uniform(0.58, 0.72)
        u2 = rng.uniform(0.26, 0.40)
        yE, yF = Hh * u1, Hh * u2
        A = V(0.0, Hh)
        E = A + vdir(-a) * ((Hh - yE) / math.sin(math.radians(a)))
        F = E + vdir(180 + phi) * ((yE - yF) / math.sin(math.radians(phi)))
        C = F + vdir(-psi) * (yF / math.sin(math.radians(psi)))
        if E.x - F.x < 0.9 or C.x - F.x < 0.9 or E.x < 0.9:
            raise InvalidParams("zigzag too narrow")
        xmin = min(0.0, F.x, C.x) - 2.4
        xmax = max(E.x, C.x) + 2.4
        f.pt("A", A)
        f.pt("B", V(xmax, Hh))
        f.pt("D", V(xmin, 0.0))
        f.pt("C", C)
        f.pt("E", E)
        f.pt("F", F)
        f.pt("_T0", V(xmin, Hh))
        f.pt("_B1", V(xmax, 0.0))
        f.seg("_T0", "B")
        f.seg("D", "_B1")
        f.seg("A", "E")
        f.seg("E", "F")
        f.seg("F", "C")
        self._arrows(f, Hh, xmax - 1.4, "pa")
        self._arrows(f, 0.0, xmin + 0.8, "pb")
        f.orientation_hint = 0.0
        f.allow_rotation = False
        vals = {"alpha": a, "gamma": g, "delta": dl, "c": c}
        marks = {"alpha": ("A", "B", "E"), "gamma": ("E", "A", "F"), "delta": ("F", "E", "C"), "c": ("C", "D", "F")}
        for k in ("alpha", "gamma", "delta", "c"):
            if k == ask:
                f.unknown_angle(*marks[k], value=vals[k])
            else:
                f.angle(*marks[k], value=vals[k])
        ans = _lp_ans_deg(vals[ask])
        prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, difficulty="medium")
        prob.extra_text = ["{A}{B} {par} {C}{D}"]
        formula = {"alpha": f"{{x}} = {fmt_num(g)}{DEG} + {fmt_num(c)}{DEG} − {fmt_num(dl)}{DEG}",
                   "gamma": f"{{x}} = {fmt_num(a)}{DEG} + {fmt_num(dl)}{DEG} − {fmt_num(c)}{DEG}",
                   "delta": f"{{x}} = {fmt_num(g)}{DEG} + {fmt_num(c)}{DEG} − {fmt_num(a)}{DEG}",
                   "c": f"{{x}} = {fmt_num(a)}{DEG} + {fmt_num(dl)}{DEG} − {fmt_num(g)}{DEG}"}[ask]
        prob.solution = [
            "Draw lines through {E} and {F} parallel to {A}{B} and {C}{D}.",
            "At {E}: the upper part of {angle}{A}{E}{F} equals {angle}{B}{A}{E} (alternate angles); "
            "the lower part equals the upper part of {angle}{E}{F}{C} (alternate angles).",
            "At {F}: the lower part of {angle}{E}{F}{C} equals {angle}{D}{C}{F} (alternate angles).",
            "So the angles pointing one way equal those pointing the other way: "
            "{angle}{B}{A}{E} + {angle}{E}{F}{C} = {angle}{A}{E}{F} + {angle}{D}{C}{F}.",
            f"{formula} = {_d(vals[ask])}.",
        ]
        prob.check("answer:formula_vs_coords", float(vals[ask]),
                   f.ang(marks[ask][1], marks[ask][0], marks[ask][2]), 1e-6)
        prob.check("zigzag:a+delta=gamma+c", f.ang("B", "A", "E") + f.ang("E", "F", "C"),
                   f.ang("A", "E", "F") + f.ang("D", "C", "F"), 1e-6)
        prob.check("on_line:C", 0.0, C.y, 1e-9)
        prob.parallel_check("_T0", "B", "D", "_B1")
        return prob


# =============================================================================
# L2  angles_at_point
# =============================================================================
@register
class AnglesAtPoint(_Family):
    name = "angles_at_point"
    summary = ("Angles on a straight line (sum 180), around a point (sum 360) and vertically opposite "
               "angles, with numeric or algebraic (kx + m) labels.")
    tags = ("lines", "angle", "easy")
    difficulty = "easy"
    PARAMS = (
        ParamSpec("variant", "choice", "straight", choices=("straight", "around", "vertical")),
        ParamSpec("mode", "choice", "numeric", choices=("numeric", "algebraic"),
                  help="numeric: one angle is x; algebraic: angles are expressions kx + m, solve for x"),
        ParamSpec("count", "int", 3, 2, 6, help="number of sectors (straight 2-4, around 3-6)"),
        ParamSpec("values", "str", "", help="comma-separated sector values in degrees (sum 180 / 360)"),
        ParamSpec("coefs", "str", "", help="algebraic: comma-separated x-coefficients per sector (0 = number)"),
        ParamSpec("xval", "int", 20, 2, 40, help="algebraic: the value of x"),
        ParamSpec("unknown", "int", 0, 0, 5, help="numeric: index of the sector marked x "
                  "(vertical: 1 = adjacent, 2 = opposite, 3 = other adjacent)"),
        ParamSpec("theta", "int", 70, 20, 160, help="vertical: angle between the two lines"),
        ParamSpec("k1", "int", 3, 1, 8, help="vertical algebraic: coefficient of the first expression"),
        ParamSpec("k2", "int", 1, 0, 8, help="vertical algebraic: coefficient of the opposite expression"),
        ParamSpec("ask", "choice", "x", choices=("x", "adjacent"),
                  help="vertical algebraic: solve for x, or find the adjacent angle y"),
        ParamSpec("start", "int", 0, 0, 359, help="around: direction of the first ray (degrees)"),
        ParamSpec("named", "bool", True, help="show point letters"),
    )
    PRESETS = {
        "straight_numeric": dict(variant="straight", mode="numeric", count=3, values="40,x,75", unknown=1),
        "straight_algebraic": dict(variant="straight", mode="algebraic", count=3, values="50,60,70",
                                   coefs="2,1,3", xval=20),
        "around": dict(variant="around", mode="numeric", count=4, values="100,80,70,110", unknown=3),
        "vertical": dict(variant="vertical", mode="algebraic", theta=70, k1=3, k2=1, xval=20, ask="x"),
        "vertical_adjacent": dict(variant="vertical", mode="algebraic", theta=50, k1=3, k2=2, xval=10,
                                  ask="adjacent"),
    }
    GOLDEN = [
        (dict(variant="straight", mode="numeric", count=3, values="40,65,75", unknown=1, named=True), 65.0),
        (dict(variant="straight", mode="algebraic", count=3, values="50,60,70", coefs="2,1,3", xval=20,
              named=True), 20.0),
        (dict(variant="around", mode="numeric", count=4, values="100,80,70,110", unknown=3, start=10,
              named=True), 110.0),
        (dict(variant="around", mode="algebraic", count=4, values="100,80,70,110", coefs="3,2,2,3", xval=25,
              start=20, named=False), 25.0),
        (dict(variant="vertical", mode="algebraic", theta=70, k1=3, k2=1, xval=20, ask="x", named=True), 20.0),
        (dict(variant="vertical", mode="algebraic", theta=50, k1=3, k2=2, xval=10, ask="adjacent",
              named=True), 130.0),
        (dict(variant="vertical", mode="numeric", theta=70, unknown=1, named=True), 110.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["straight", "straight", "around", "around", "vertical"]))
        mode = pk("mode", lambda: rng.choice(["numeric", "algebraic"]))
        pk("named", lambda: rng.random() < 0.6)
        if v == "vertical":
            th = pk("theta", lambda: _rand_excl(rng, 25, 155, 84, 96))
            if mode == "numeric":
                pk("unknown", lambda: rng.choice([1, 2, 3]))
            else:
                ask = pk("ask", lambda: rng.choice(["x", "x", "adjacent"]))
                x = pk("xval", lambda: rng.randint(3, 30))
                combos = [(k1, k2) for k1 in range(1, 7) for k2 in range(0, 6)
                          if k1 != k2 and abs(th - k1 * x) <= 80 and abs(th - k2 * x) <= 80
                          and not (th - k1 * x == 0 and th - k2 * x == 0)]
                k1, k2 = rng.choice(combos) if combos else (2, 1)
                pk("k1", lambda: k1)
                pk("k2", lambda: k2)
            return pk.values
        S = 180 if v == "straight" else 360
        cnt = pk("count", lambda: rng.randint(2, 4) if v == "straight" else rng.randint(3, 5))
        lo = 20 if mode == "numeric" else 30
        if v == "straight" and cnt == 2:
            lo = 35                      # keeps the figure from becoming a flat sliver
        vals_s = pk("values", lambda: ",".join(str(t) for t in _partition(rng, S, cnt, lo, 170)))
        vals = _parse_ints(vals_s.replace("x", "0")) if "x" in vals_s else _parse_ints(vals_s)
        if v == "around":
            pk("start", lambda: rng.randrange(0, 360, 5))
        if mode == "numeric":
            pk("unknown", lambda: rng.randrange(0, max(1, len(vals))))
        else:
            x = pk("xval", lambda: rng.randint(4, 30))

            def pick_coefs():
                for _ in range(60):
                    ks = []
                    for s in vals:
                        opts = [k for k in range(0, 6) if abs(s - k * x) <= 80]
                        if not opts:
                            return "1," * (len(vals) - 1) + "1"
                        # prefer x-terms
                        w = [1 if k == 0 else 3 for k in opts]
                        ks.append(rng.choices(opts, w)[0])
                    if sum(1 for k in ks if k > 0) >= min(2, len(ks)):
                        return ",".join(map(str, ks))
                return ",".join("1" for _ in vals)
            pk("coefs", pick_coefs)
        return pk.values

    def _build(self, p, rng):
        if p["variant"] == "vertical":
            return self._build_vertical(p, rng)
        return self._build_sectors(p, rng)

    def _build_sectors(self, p, rng):
        v, mode, named = p["variant"], p["mode"], p.get("named", True)
        S = 180 if v == "straight" else 360
        raw = p.get("values", "")
        toks = [t.strip() for t in str(raw).replace(";", ",").split(",") if t.strip()]
        if mode == "numeric" and "x" in toks:
            # allow 'values=40,x,75' (x solved by closure)
            ui = toks.index("x")
            known = [int(float(t)) for t in toks if t != "x"]
            vals = [int(float(t)) if t != "x" else S - sum(known) for t in toks]
            p["unknown"] = ui
        else:
            vals = [int(float(t)) for t in toks]
        n = len(vals)
        if not ((v == "straight" and 2 <= n <= 4) or (v == "around" and 3 <= n <= 6)):
            raise InvalidParams("wrong number of sectors")
        if sum(vals) != S:
            raise InvalidParams(f"sector values must add up to {S}")
        if any(not (20 <= s <= 170) for s in vals):
            raise InvalidParams("every sector must be in [20, 170]")
        f = Figure()
        R = 3.0
        start = 0 if v == "straight" else p.get("start", 0)
        cid = "O" if named else "_O"
        f.pt(cid, ORIGIN, dot=True)
        ids = [(POOL[i] if named else f"_R{i}") for i in range(n + (1 if v == "straight" else 0))]
        dirs = []
        acc = start
        for i in range(len(ids)):
            dirs.append(acc)
            if i < n:
                acc += vals[i]
        for i, pid in enumerate(ids):
            f.pt(pid, vdir(dirs[i]) * R)
        if v == "straight":
            f.seg(ids[0], ids[-1])
            for pid in ids[1:-1]:
                f.seg(cid, pid)
        else:
            for pid in ids:
                f.seg(cid, pid)
        f.orientation_hint = 0.0
        f.allow_rotation = v != "straight"

        def rays(i):
            return cid, ids[i], ids[(i + 1) % len(ids)]

        rule = ("Angles on a straight line add up to 180" + DEG + "." if v == "straight"
                else "Angles around a point add up to 360" + DEG + ".")
        if mode == "numeric":
            ui = p.get("unknown", 0)
            if not (0 <= ui < n):
                raise InvalidParams("unknown index out of range")
            for i, s in enumerate(vals):
                if i == ui:
                    f.unknown_angle(*rays(i), value=s)
                elif s == 90:
                    f.right(*rays(i))
                else:
                    f.angle(*rays(i), value=s)
            others = [s for i, s in enumerate(vals) if i != ui]
            xv = S - sum(others)
            ans = _lp_ans_deg(xv)
            prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, difficulty="easy")
            prob.solution = [
                rule,
                f"{{x}} + {_sum_str(others)} = {S}" + (" (the square marks a right angle, 90" + DEG + ")"
                                                       if 90 in others else ""),
            ] + ([f"{{x}} + {sum(others)} = {S}"] if len(others) > 1 else []) + [
                f"{{x}} = {S} − {sum(others)} = {_d(xv)}.",
            ]
            prob.check("answer:closure_vs_coords", float(xv), f.ang(rays(ui)[1], cid, rays(ui)[2]), 1e-6)
        else:
            ks = _parse_ints(p.get("coefs", ""))
            x = p["xval"]
            if len(ks) != n or any(k < 0 for k in ks) or sum(ks) == 0:
                raise InvalidParams("coefs must give one non-negative coefficient per sector")
            ms = [s - k * x for s, k in zip(vals, ks)]
            if any(abs(m) > 90 for m in ms):
                raise InvalidParams("expression constants too large")
            for i in range(n):
                f.angle(*rays(i), text=_lp_expr(ks[i], ms[i]), value=vals[i])
            K, M = sum(ks), sum(ms)
            xf = Fraction(S - M, K)
            if xf != x:
                raise InvalidParams("inconsistent data")
            ans = _ans_num(xf)
            prob = Problem(self.name, p, f, rng.choice(TITLE_ALG), ans, difficulty="easy")
            terms = " + ".join((f"({_lp_lin(k, m)})" if (k and m) else _lp_lin(k, m)) for k, m in zip(ks, ms))
            prob.solution = [
                rule,
                f"{terms} = {S}",
                f"Collect terms: {_lp_lin(K, M)} = {S}",
                _solve_line(K, S - M),
                "Check: the angles are " + ", ".join(f"{s}{DEG}" for s in vals) + f", which add up to {S}{DEG}.",
            ]
            j = next(i for i in range(n) if ks[i] > 0)
            meas = f.ang(rays(j)[1], cid, rays(j)[2])
            prob.check("answer:x_formula_vs_coords", float(xf), (meas - ms[j]) / ks[j], 1e-6)
        total = sum(f.ang(rays(i)[1], cid, rays(i)[2]) for i in range(n))
        prob.check("sectors:sum", float(S), total, 1e-6)
        if v == "straight":
            prob.collinear(ids[0], ids[-1], cid)
            prob.extra_text = ["{" + ids[0] + "}{O}{" + ids[-1] + "} is a straight line."] if named else \
                ["The angles lie on a straight line."]
        else:
            prob.extra_text = [] if named else ["The angles meet at a point."]
        return prob

    def _build_vertical(self, p, rng):
        th, mode, named = p["theta"], p["mode"], p.get("named", True)
        if not (20 <= th <= 160):
            raise InvalidParams("theta must be in [20, 160]")
        f = Figure()
        R = 3.0
        cid = "_O"                       # the crossing point needs no letter
        nm = {k: (k if named else "_" + k) for k in "ABCD"}
        f.pt(cid, ORIGIN, dot=True)
        phi = -th / 2.0
        f.pt(nm["A"], vdir(phi) * R)
        f.pt(nm["B"], vdir(phi + th) * R)
        f.pt(nm["C"], vdir(phi + 180) * R)
        f.pt(nm["D"], vdir(phi + th + 180) * R)
        f.seg(nm["A"], nm["C"])
        f.seg(nm["B"], nm["D"])
        f.orientation_hint = 0.0
        sect = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]
        sval = [th, 180 - th, th, 180 - th]

        def rays(i):
            return cid, nm[sect[i][0]], nm[sect[i][1]]

        def sname(i):
            return f"{{angle}}{{{sect[i][0]}}}{{O}}{{{sect[i][1]}}}" if named else None

        if mode == "numeric":
            ui = p.get("unknown", 2)
            if ui not in (1, 2, 3):
                raise InvalidParams("vertical numeric unknown must be 1, 2 or 3")
            f.angle(*rays(0), value=th)
            f.unknown_angle(*rays(ui), value=sval[ui])
            ans = _lp_ans_deg(sval[ui])
            prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, difficulty="easy")
            if ui == 2:
                prob.solution = [f"{{x}} and the {_d(th)} angle are vertically opposite angles.",
                                 "Vertically opposite angles are equal.", f"{{x}} = {_d(th)}."]
            else:
                prob.solution = [f"{{x}} and the {_d(th)} angle are adjacent angles on a straight line.",
                                 "Angles on a straight line add up to 180" + DEG + ".",
                                 f"{{x}} = 180{DEG} − {fmt_num(th)}{DEG} = {_d(180 - th)}."]
            prob.check("answer:formula_vs_coords", float(sval[ui]), f.ang(rays(ui)[1], cid, rays(ui)[2]), 1e-6)
        else:
            x, k1, k2, ask = p["xval"], p["k1"], p["k2"], p.get("ask", "x")
            if k1 == k2:
                raise InvalidParams("k1 must differ from k2")
            m1, m2 = th - k1 * x, th - k2 * x
            if abs(m1) > 90 or abs(m2) > 90:
                raise InvalidParams("expression constants too large")
            sym = "*x*" if ask == "adjacent" else "{x}"
            f.angle(*rays(0), text=_lp_expr(k1, m1, sym), value=th)
            f.angle(*rays(2), text=_lp_expr(k2, m2, sym), value=th)
            xf = Fraction(m2 - m1, k1 - k2)
            if xf != x:
                raise InvalidParams("inconsistent data")
            steps = ["Vertically opposite angles are equal:",
                     f"{_lp_lin(k1, m1, sym)} = {_lp_lin(k2, m2, sym)}",
                     _solve_line(abs(k1 - k2), (m2 - m1) if k1 > k2 else (m1 - m2), sym)]
            if ask == "adjacent":
                f.unknown_angle(*rays(1), value=180 - th, text="{x}")
                ans = _lp_ans_deg(180 - th, symbol="y")
                prob = Problem(self.name, p, f, rng.choice(["**Find *{x}***", "**Find the value of *{x}***",
                                                              "**Find the size of angle *{x}***"]),
                               ans, difficulty="medium")
                steps.append(f"Each of these angles is {k1}·{_fr(xf)} {_neg(m1)} = {_d(th)}." if m1 else
                             f"Each of these angles is {k1}·{_fr(xf)} = {_d(th)}.")
                steps.append(f"{{x}} lies on a straight line with the {_d(th)} angle: {{x}} = 180{DEG} − "
                             f"{fmt_num(th)}{DEG} = {_d(180 - th)}.")
                prob.check("answer:formula_vs_coords", float(180 - th), f.ang(rays(1)[1], cid, rays(1)[2]), 1e-6)
            else:
                ans = _ans_num(xf)
                prob = Problem(self.name, p, f, rng.choice(TITLE_ALG), ans, difficulty="easy")
                steps.append(f"Check: both angles equal {_d(th)}.")
            meas = f.ang(rays(0)[1], cid, rays(0)[2])
            prob.check("answer:x_formula_vs_coords", float(xf), (meas - m1) / k1, 1e-6)
            prob.solution = steps
        prob.collinear(nm["A"], nm["C"], cid)
        prob.collinear(nm["B"], nm["D"], cid)
        prob.extra_text = ["{A}{C} and {B}{D} are straight lines."] if named else ["Two straight lines cross."]
        return prob


# =============================================================================
# P1  regular_polygon
# =============================================================================
def _poly_ids(n: int, named: bool, prefix: str = "_V") -> List[str]:
    return [POOL[i] if named else f"{prefix}{i}" for i in range(n)]


def _name_line(ids: Sequence[str], named: bool, word: str) -> str:
    if named:
        return "".join("{" + i + "}" for i in ids) + f" is {_a(word)}."
    return f"The figure shows {_a(word)}."


@register
class RegularPolygon(_Family):
    name = "regular_polygon"
    summary = ("Regular n-gon: interior, exterior, central or centre-triangle angle, angle sum; "
               "irregular polygon with one missing interior angle.")
    tags = ("polygon", "angle", "easy")
    difficulty = "easy"
    PARAMS = (
        ParamSpec("variant", "choice", "interior",
                  choices=("interior", "exterior", "central", "center_triangle", "sum", "irregular"),
                  help="interior: alpha_n; exterior: 360/n; central: 360/n at O; center_triangle: angle OAB; "
                       "sum: 180(n-2); irregular: missing angle"),
        ParamSpec("n", "int", 6, 5, 12, help="number of sides (regular 5-12; irregular 5-8)"),
        ParamSpec("vertex", "int", 1, 0, 11, help="vertex that carries the marked angle"),
        ParamSpec("angles", "str", "", help="irregular: comma-separated interior angles (sum 180(n-2))"),
        ParamSpec("unknown", "int", 0, 0, 7, help="irregular: index of the vertex marked x"),
        ParamSpec("ticks", "bool", True, help="regular: equal-side tick marks"),
        ParamSpec("named", "bool", True, help="show vertex letters"),
        ParamSpec("cf_target", "str", "", help="optional counterfactual target override"),
    )
    PRESETS = {
        "hexagon_interior": dict(variant="interior", n=6, vertex=1),
        "heptagon_interior": dict(variant="interior", n=7, vertex=1),
        "octagon_exterior": dict(variant="exterior", n=8, vertex=1),
        "pentagon_central": dict(variant="central", n=5, vertex=0),
        "irregular_pentagon": dict(variant="irregular", n=5, angles="100,120,95,110,115", unknown=2),
    }
    GOLDEN = [
        (dict(variant="interior", n=7, vertex=1), 900 / 7),
        (dict(variant="interior", n=8, vertex=2), 135.0),
        (dict(variant="exterior", n=7, vertex=1), 360 / 7),
        (dict(variant="exterior", n=10, vertex=1), 36.0),
        (dict(variant="central", n=9, vertex=0), 40.0),
        (dict(variant="center_triangle", n=7, vertex=0), 450 / 7),
        (dict(variant="center_triangle", n=8, vertex=0), 67.5),
        (dict(variant="sum", n=9), 1260.0),
        (dict(variant="irregular", n=5, angles="100,120,95,110,115", unknown=2), 95.0),
        (dict(variant="irregular", n=6, angles="130,110,125,140,100,115", unknown=4), 100.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["interior", "interior", "exterior", "exterior", "central",
                                              "center_triangle", "sum", "irregular", "irregular"]))
        if v == "irregular":
            n = pk("n", lambda: rng.randint(5, 8))
            ang = pk("angles", lambda: ",".join(map(str, _partition(rng, 180 * (n - 2), n, 95, 165))))
            k = len(_parse_ints(ang)) or n
            pk("unknown", lambda: rng.randrange(k))
            pk("named", lambda: rng.random() < 0.85)
            return pk.values
        n = pk("n", lambda: rng.choice([5, 6, 7, 8, 9, 10, 12]))
        pk("vertex", lambda: rng.randrange(n))
        pk("ticks", lambda: rng.random() < 0.6)
        pk("named", lambda: rng.random() < (0.8 if n <= 8 else 0.35))
        return pk.values

    def _build(self, p, rng):
        v = p["variant"]
        if v == "irregular":
            return self._build_irregular(p, rng)
        n, k, named = p["n"], p.get("vertex", 1), p.get("named", True)
        if n not in (5, 6, 7, 8, 9, 10, 11, 12):
            raise InvalidParams("regular polygon needs 5 <= n <= 12")
        k %= n
        f = Figure()
        s = 2.0
        ids = _poly_ids(n, named)
        pts = regular_polygon(n, s, ORIGIN, 0.0, 1)
        for pid, pt in zip(ids, pts):
            f.pt(pid, pt)
        f.poly(ids)
        if p.get("ticks", True) and v not in ("sum",):
            for i in range(n):
                f.tick(ids[i], ids[(i + 1) % n])
        f.orientation_hint = 0.0
        al = _alpha(n)
        word = _poly_word(n)
        prev, cur, nxt = ids[k - 1], ids[k], ids[(k + 1) % n]
        C = centroid(pts)
        extra = [_name_line(ids, named, word)]
        L = lambda pid: "{" + pid + "}" if named else None  # noqa: E731
        if v == "interior":
            f.unknown_angle(cur, prev, nxt, value=float(al))
            ans = _lp_ans_deg(al)
            sol = [f"The interior angles of {_a(POLY_NAME[n])} add up to ({n} − 2)·180{DEG} = {180 * (n - 2)}{DEG}.",
                   f"In a regular polygon all {n} interior angles are equal.",
                   f"{{x}} = {180 * (n - 2)}{DEG} / {n} = {_frd(al)}."]
            meas = f.ang(prev, cur, nxt)
        elif v == "exterior":
            ext = cur.replace("_V", "_") + "_ext" if not named else "_X"
            f.pt(ext, f.P(cur) + (f.P(cur) - f.P(prev)).unit() * ((0.85 if n <= 8 else 1.35) * s))
            f.seg(cur, ext, "dashed")
            e = Fraction(360, n)
            f.unknown_angle(cur, ext, nxt, value=float(e))
            ans = _lp_ans_deg(e)
            side = f"{L(prev)}{L(cur)}" if named else "a side"
            sol = [f"{{x}} is an exterior angle: it lies between the extension of {side} and the next side.",
                   "The exterior angles of any convex polygon add up to 360" + DEG + ".",
                   f"The {n} exterior angles of a regular {POLY_NAME[n]} are equal, so {{x}} = 360{DEG} / {n} = {_frd(e)}.",
                   f"(Check: {{x}} = 180{DEG} − interior angle = 180{DEG} − {_frd(al)}.)"]
            meas = f.ang(ext, cur, nxt)
        elif v in ("central", "center_triangle"):
            cf_t = p.get("cf_target", "")
            f.pt("O", C, dot=True)
            f.seg("O", cur)
            if cf_t == "span_three":
                nxt3 = ids[(k + 3) % n]
                f.seg("O", nxt3)
                f.seg(cur, nxt3)
            else:
                f.seg("O", nxt)
            extra.append("{O} is the centre of the polygon.")
            e = Fraction(360, n)
            if cf_t == "corner":
                c_idx = (k + 2) % n
                c_prev, c_cur, c_nxt = ids[(c_idx - 1) % n], ids[c_idx], ids[(c_idx + 1) % n]
                f.unknown_angle(c_cur, c_prev, c_nxt, value=float(al))
                ans = _lp_ans_deg(al)
                sol = [f"Each interior angle of a regular {POLY_NAME[n]} is ({n} − 2)·180{DEG} / {n} = {_frd(al)}.",
                       f"{{x}} = {_frd(al)}."]
                meas = f.ang(c_prev, c_cur, c_nxt)
            elif cf_t == "span_three":
                nxt3 = ids[(k + 3) % n]
                e3 = Fraction(3 * 360, n)
                b3 = (180 - e3) / 2
                if b3 <= 0:
                    raise InvalidParams("span_three requires n > 6")
                f.unknown_angle(cur, "O", nxt3, value=float(b3))
                ans = _lp_ans_deg(b3)
                sol = [f"The central angle spanning 3 sides is 3 × 360{DEG} / {n} = {_frd(e3)}.",
                       f"{{x}} = (180{DEG} − {_fr(e3)}{DEG}) / 2 = {_frd(b3)}."]
                meas = f.ang("O", cur, nxt3)
            elif v == "central":
                f.unknown_angle("O", cur, nxt, value=float(e))
                ans = _lp_ans_deg(e)
                sol = ["{O} is the same distance from every vertex, so the polygon splits into "
                       f"{n} congruent isosceles triangles meeting at {{O}}.",
                       "Their angles at {O} fill a full turn of 360" + DEG + ".",
                       f"{{x}} = 360{DEG} / {n} = {_frd(e)}."]
                meas = f.ang(cur, "O", nxt)
            else:
                b = (180 - e) / 2
                f.unknown_angle(cur, "O", nxt, value=float(b))
                ans = _lp_ans_deg(b)
                tri = (f"{{tri}}{{O}}{L(cur)}{L(nxt)}" if named else "the triangle")
                sol = [f"The central angle is 360{DEG} / {n} = {_frd(e)}.",
                       f"{{O}} is equidistant from the vertices, so {tri} is isosceles.",
                       f"{{x}} = (180{DEG} − {_fr(e)}{DEG}) / 2 = {_frd(b)}.",
                       f"(Equivalently {{x}} is half the interior angle {_frd(al)}.)"]
                meas = f.ang("O", cur, nxt)
        else:  # sum
            if p.get("cf_target") == "sum_sub":
                f.seg(ids[0], ids[2])
                sub_ids = [ids[0]] + ids[2:]
                m_sub = len(sub_ids)
                for i in range(m_sub):
                    cs, ps, ns_ = sub_ids[i], sub_ids[i - 1], sub_ids[(i + 1) % m_sub]
                    f.equal_angle(cs, ps, ns_, 1, value=float(f.ang(ps, cs, ns_)))
                tot = Fraction(180 * (n - 3))
                ans = _lp_ans_deg(tot, symbol="S")
                sol = [f"The drawn diagonal cuts off 1 triangle, leaving a {m_sub}-gon with {n - 3} triangles.",
                       f"S = {n - 3} × 180{DEG} = {180 * (n - 3)}{DEG}."]
                meas = sum(f.ang(sub_ids[i - 1], sub_ids[i], sub_ids[(i + 1) % m_sub]) for i in range(m_sub))
            else:
                for i in range(n):
                    f.equal_angle(ids[i], ids[i - 1], ids[(i + 1) % n], 1, value=float(al))
                tot = Fraction(180 * (n - 2))
                ans = _lp_ans_deg(tot, symbol="S")
                sol = [f"Split the {POLY_NAME[n]} into triangles from one vertex: {n} − 2 = {n - 2} triangles.",
                       "Each triangle contributes 180" + DEG + " to the angle sum.",
                       f"S = {n - 2} × 180{DEG} = {180 * (n - 2)}{DEG}."]
                meas = sum(_interior_at(f, ids, i) for i in range(n))
            prob = Problem(self.name, p, f, rng.choice(["**Find the sum of the interior angles**",
                                                         "**Find the sum of the marked angles**"]),
                           ans, sol, extra, difficulty="easy")
            prob.check("answer:sum_vs_coords", float(tot), meas, 1e-6)
            _check_regular(prob, ids, float(al))
            return prob
        prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, sol, extra, difficulty="easy")
        prob.check("answer:formula_vs_coords", ans.value, meas, 1e-6)
        _check_regular(prob, ids, float(al))
        if v in ("central", "center_triangle"):
            for pid in ids:
                prob.on_circle(pid, C, C.dist(pts[0]))
        return prob

    def _build_irregular(self, p, rng):
        vals = _parse_ints(p.get("angles", ""))
        n = len(vals)
        if not (5 <= n <= 8) or n != p.get("n", n):
            raise InvalidParams("irregular polygon needs 5-8 angles matching n")
        S = 180 * (n - 2)
        if sum(vals) != S:
            raise InvalidParams(f"angles must add up to {S}")
        if any(not (95 <= b <= 165) for b in vals):
            raise InvalidParams("irregular angles must be in [95, 165]")
        if len(set(vals)) == 1:
            raise InvalidParams("all angles equal (use the regular variant)")
        u = p.get("unknown", 0)
        if not (0 <= u < n):
            raise InvalidParams("unknown index out of range")
        pts = polygon_with_angles(vals, rng, 0.8, 1.3, (0.5, 2.0))
        named = p.get("named", True)
        ids = _poly_ids(n, named)
        f = Figure()
        for pid, pt in zip(ids, pts):
            f.pt(pid, pt * 2.0)
        f.poly(ids)
        f.orientation_hint = 0.0
        for i in range(n):
            if i == u:
                f.unknown_angle(ids[i], ids[i - 1], ids[(i + 1) % n], value=vals[i])
            else:
                f.angle(ids[i], ids[i - 1], ids[(i + 1) % n], value=vals[i])
        others = [b for i, b in enumerate(vals) if i != u]
        xv = S - sum(others)
        ans = _lp_ans_deg(xv)
        extra = [_name_line(ids, named, POLY_NAME[n])]
        sol = [f"The interior angles of any {POLY_NAME[n]} add up to ({n} − 2)·180{DEG} = {S}{DEG}.",
               f"{{x}} + {_sum_str(others)} = {S}",
               f"{{x}} + {sum(others)} = {S}",
               f"{{x}} = {S} − {sum(others)} = {_d(xv)}."]
        prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, sol, extra, difficulty="easy")
        prob.check("answer:closure_vs_coords", float(xv), _interior_at(f, ids, u), 1e-6)
        prob.require("irregular:convex", is_convex([f.P(i) for i in ids]))
        prob.check("irregular:angle_sum", float(S), sum(_interior_at(f, ids, i) for i in range(n)), 1e-6)
        return prob


# =============================================================================
# P2  polygon_equilateral
# =============================================================================
@register
class PolygonEquilateral(_Family):
    name = "polygon_equilateral"
    summary = ("Regular n-gon ABC... with an equilateral triangle ABX drawn on side AB (inside or outside); "
               "find angle BCX, BXC, XCD, CXD or AXC.")
    tags = ("polygon", "angle", "triangle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("n", "int", 4, 4, 12, help="sides of the regular polygon (inside: 4,5,6,7,8,9,10,12; outside: not 6)"),
        ParamSpec("position", "choice", "inside", choices=("inside", "outside"),
                  help="apex X inside or outside the polygon"),
        ParamSpec("ask", "choice", "BCX", choices=("BCX", "BXC", "XCD", "CXD", "AXC", "CDE"),
                  help="angle to find (CXD only n = 4, 5; CDE for n >= 5)"),
        ParamSpec("mark_unknown", "bool", True, help="mark the unknown with x (else the title names the angle; AXC and angles too narrow "
                       "for a label are always named in the title and marked with an arc)"),
        ParamSpec("ticks", "bool", False, help="tick marks on AB, BX, AX"),
        ParamSpec("cf_reflex", "bool", False, help="mark the reflex angle at the target vertex"),
    )
    PRESETS = {
        "square_inside": dict(n=4, position="inside", ask="BCX"),
        "square_15": dict(n=4, position="inside", ask="XCD"),
        "square_150": dict(n=4, position="inside", ask="CXD"),
        "pentagon_inside": dict(n=5, position="inside", ask="BCX"),
        "pentagon_84": dict(n=5, position="inside", ask="CXD"),
        "square_outside": dict(n=4, position="outside", ask="BCX"),
    }
    GOLDEN = [
        (dict(n=4, position="inside", ask="BCX", mark_unknown=True), 75.0),
        (dict(n=4, position="inside", ask="XCD", mark_unknown=True), 15.0),
        (dict(n=4, position="inside", ask="CXD", mark_unknown=True), 150.0),
        (dict(n=5, position="inside", ask="BCX", mark_unknown=True), 66.0),
        (dict(n=5, position="inside", ask="CXD", mark_unknown=True), 84.0),
        (dict(n=8, position="outside", ask="BCX", mark_unknown=False), 7.5),
        (dict(n=4, position="outside", ask="BCX", mark_unknown=True), 15.0),
        (dict(n=4, position="outside", ask="XCD", mark_unknown=True), 75.0),
        (dict(n=8, position="inside", ask="BXC", mark_unknown=True), 52.5),
        (dict(n=6, position="inside", ask="AXC", mark_unknown=True), 120.0),
    ]

    @staticmethod
    def _x(n: int, pos: str) -> Fraction:
        al = _alpha(n)
        return (240 - al) / 2 if pos == "inside" else abs(120 - al) / 2

    def _value(self, n: int, pos: str, ask: str, mark: bool = True) -> Optional[Fraction]:
        al, x = _alpha(n), self._x(n, pos)
        if ask == "CDE" and n >= 5:
            return al
        if pos == "inside":
            if ask in ("BCX", "BXC"):
                return x
            if ask == "XCD":
                return al - x
            if ask == "AXC":
                return 60 + x
            if ask == "CXD":
                if n == 4:
                    return 180 - 2 * (al - x)
                if n == 5:
                    return 180 - (al - x) - al / 2
            return None
        if n == 6:
            return None
        if ask in ("BCX", "BXC"):
            return x
        if ask == "XCD":
            if al < 120:
                return al - x
            if not mark:
                return al + x
            return None
        if ask == "AXC":
            return (60 - x) if al < 120 else (60 + x)
        if ask == "CXD":
            if n == 4:
                return 180 - 2 * (al - x)
            if n == 5:
                return 180 - (al - x) - al / 2
        return None

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        mark = pk("mark_unknown", lambda: rng.random() < 0.9)
        pos = pk("position", lambda: rng.choice(["inside", "inside", "inside", "outside"]))
        if pos == "inside":
            n = pk("n", lambda: rng.choice([4, 4, 4, 5, 5, 6, 8, 9, 10, 12]))
        else:
            # n = 5, 7 give 6 and 4.3 degrees: the lines XB and XC almost coincide
            ns = [4, 4, 4, 9, 10, 12] if mark else [4, 8, 9, 10, 12]
            n = pk("n", lambda: rng.choice(ns))
        asks = ["BCX", "BXC"] + (["XCD"] if pos == "inside" or n == 4 else [])
        if pos == "inside":
            asks += ["AXC"]
            if n in (4, 5):
                asks += ["CXD", "CXD"]
        ask = pk("ask", lambda: rng.choice(asks))
        if ask == "AXC" and "mark_unknown" not in fixed:
            pk.values["mark_unknown"] = False          # AXC is always named in the title
        pk("ticks", lambda: rng.random() < 0.3)
        return pk.values

    def _build(self, p, rng):
        n, pos, ask = p["n"], p["position"], p["ask"]
        mark = p.get("mark_unknown", True)
        if n not in range(4, 13) or n == 11:
            raise InvalidParams("n must be 4..10 or 12")
        val = self._value(n, pos, ask, mark=mark)
        if val is None:
            raise InvalidParams(f"angle {ask} not offered for n={n} {pos}")
        if pos == "outside" and n == 6:
            raise InvalidParams("outside with n = 6 is degenerate (X, B, C collinear)")
        f = Figure()
        s = 3.0
        ids = [POOL[i] for i in range(n)]
        Xid = POOL[n]
        pts = regular_polygon(n, s, ORIGIN, 0.0, 1)
        for pid, pt in zip(ids, pts):
            f.pt(pid, pt)
        X = V(s / 2, (1 if pos == "inside" else -1) * s * math.sqrt(3) / 2)
        f.pt(Xid, X)
        f.poly(ids)
        f.seg(ids[0], Xid)
        f.seg(ids[1], Xid)
        f.seg(Xid, ids[2])
        if ask == "CXD":
            f.seg(Xid, ids[3])
        if p.get("ticks"):
            f.tick(ids[0], ids[1])
            f.tick(ids[1], Xid)
            f.tick(ids[0], Xid)
            f.tick(ids[1], ids[2])
        f.orientation_hint = 0.0
        # the apex of a square with both XC and XD drawn is cramped; keep AB horizontal there
        f.allow_rotation = not (n == 4 and ask == "CXD")
        nm = {"A": ids[0], "B": ids[1], "C": ids[2], "D": ids[3], "E": ids[min(4, n - 1)], "X": Xid}
        rays = {"BCX": ("C", "B", "X"), "BXC": ("X", "B", "C"), "XCD": ("C", "X", "D"),
                "CXD": ("X", "C", "D"), "AXC": ("X", "A", "C"), "CDE": ("D", "C", "E")}[ask]
        vv, pp, qq = (nm[t] for t in rays)
        cf_reflex = bool(p.get("cf_reflex", False))
        if cf_reflex:
            val = 360 - val
        if mark and ask != "AXC" and not cf_reflex:
            f.unknown_angle(vv, pp, qq, value=float(val))
            q = rng.choice(TITLE_ANGLE)
        else:
            # AXC: its bisector lies within a few degrees of the ray XB (on it for n = 6), so a
            # label would read as AXB or BXC -- always name it in the title and mark it with an arc
            if cf_reflex:
                f.angles.append(AngleMark(vv, pp, qq, None, float(val), "mark", True, False, 1))
            elif ask == "AXC" and (pos == "inside" or n >= 8):
                f.equal_angle(vv, pp, qq, 1, value=float(val))
            q = f"**Find {{angle}}{{{pp}}}{{{vv}}}{{{qq}}}**"
        ans = _lp_ans_deg(val)
        al = _alpha(n)
        x = self._x(n, pos)
        word = _poly_word(n)
        L = {k: "{" + v + "}" for k, v in nm.items()}
        polyname = "".join("{" + i + "}" for i in ids)
        extra = [f"{polyname} is {_a(word)}.",
                 f"{L['A']}{L['B']}{L['X']} is an equilateral triangle."]
        tgt = f"{{angle}}{L[rays[1]]}{L[rays[0]]}{L[rays[2]]}"
        sol = [f"Each interior angle of the {word} is {_frd(al)}; each angle of the equilateral triangle is 60{DEG}.",
               f"{L['B']}{L['X']} = {L['A']}{L['B']} = {L['B']}{L['C']}, so {{tri}}{L['X']}{L['B']}{L['C']} is isosceles "
               f"with {{angle}}{L['B']}{L['C']}{L['X']} = {{angle}}{L['B']}{L['X']}{L['C']}."]
        if pos == "inside":
            apexB = al - 60
            sol.append(f"{{angle}}{L['X']}{L['B']}{L['C']} = {_fr(al)}{DEG} − 60{DEG} = {_frd(apexB)}.")
        elif al < 120:
            apexB = al + 60
            sol.append(f"{{angle}}{L['X']}{L['B']}{L['C']} = {{angle}}{L['X']}{L['B']}{L['A']} + {{angle}}{L['A']}{L['B']}{L['C']} "
                       f"= 60{DEG} + {_fr(al)}{DEG} = {_frd(apexB)}.")
        else:
            apexB = 300 - al
            sol.append(f"Around {L['B']}: {{angle}}{L['X']}{L['B']}{L['C']} = 360{DEG} − 60{DEG} − {_fr(al)}{DEG} = {_frd(apexB)}.")
        sol.append(f"{{angle}}{L['B']}{L['C']}{L['X']} = (180{DEG} − {_fr(apexB)}{DEG}) / 2 = {_frd(x)}.")
        if ask == "XCD":
            if pos == "inside" or al < 120:
                sol.append(f"{{x}} = {tgt} = {{angle}}{L['B']}{L['C']}{L['D']} − {{angle}}{L['B']}{L['C']}{L['X']} = "
                           f"{_fr(al)}{DEG} − {_fr(x)}{DEG} = {_frd(val)}.")
            else:
                sol.append(f"{L['X']} is outside {{angle}}{L['B']}{L['C']}{L['D']}, so {{x}} = {tgt} = "
                           f"{_fr(al)}{DEG} + {_fr(x)}{DEG} = {_frd(val)}.")
        elif ask == "CXD":
            sol.append(f"{{angle}}{L['X']}{L['C']}{L['D']} = {_fr(al)}{DEG} − {_fr(x)}{DEG} = {_frd(al - x)}.")
            if n == 4:
                sol.append(f"By symmetry {L['X']}{L['C']} = {L['X']}{L['D']}, so {{angle}}{L['X']}{L['D']}{L['C']} = "
                           f"{_frd(al - x)} and {{x}} = 180{DEG} − 2·{_fr(al - x)}{DEG} = {_frd(val)}.")
            else:
                sol.append(f"{L['X']} lies on the symmetry axis through {L['D']}, which bisects the {_fr(al)}{DEG} angle at "
                           f"{L['D']}: {{angle}}{L['X']}{L['D']}{L['C']} = {_frd(al / 2)}.")
                sol.append(f"{{x}} = 180{DEG} − {_fr(al - x)}{DEG} − {_fr(al / 2)}{DEG} = {_frd(val)}.")
        elif ask == "AXC":
            if pos == "outside" and al < 120:
                sol.append(f"{{x}} = {{angle}}{L['A']}{L['X']}{L['B']} − {{angle}}{L['B']}{L['X']}{L['C']} = 60{DEG} − "
                           f"{_fr(x)}{DEG} = {_frd(val)}.")
            else:
                sol.append(f"{{x}} = {{angle}}{L['A']}{L['X']}{L['B']} + {{angle}}{L['B']}{L['X']}{L['C']} = 60{DEG} + "
                           f"{_fr(x)}{DEG} = {_frd(val)}.")
        elif ask == "CDE":
            sol.append(f"So {{x}} = {tgt} = {_frd(val)}.")
        else:
            sol.append(f"So {tgt} = {_frd(val)}.")
        prob = Problem(self.name, p, f, q, ans, sol, extra, difficulty="medium")
        meas_ang = (360.0 - f.ang(pp, vv, qq)) if cf_reflex else f.ang(pp, vv, qq)
        prob.check("answer:formula_vs_coords", float(val), meas_ang, 1e-6)
        _check_regular(prob, ids, float(al))
        prob.check("equilateral:AX", s, f.dist(ids[0], Xid), 1e-9, rel=True)
        prob.check("equilateral:BX", s, f.dist(ids[1], Xid), 1e-9, rel=True)
        inside = all((pts[(i + 1) % n] - pts[i]).cross(X - pts[i]) > 1e-9 for i in range(n))
        prob.require("apex_position", inside == (pos == "inside"))
        return prob


# =============================================================================
# P3  two_polygons
# =============================================================================
_P3_NS = (3, 4, 5, 6, 8, 9, 10, 12)


def _int_line(n: int, m: int) -> str:
    if n == m:
        return f"Each interior angle of {_a(_poly_word(n))} is {_frd(_alpha(n))}."
    return (f"Interior angle of the {_poly_word(n)}: {_frd(_alpha(n))}; "
            f"of the {_poly_word(m)}: {_frd(_alpha(m))}.")


def _pair_words(n: int, m: int) -> str:
    if n == m:
        return "Two " + _poly_word(n) + "s"
    return f"{_a(_poly_word(n)).capitalize()} and {_a(_poly_word(m))}"


@register
class TwoPolygons(_Family):
    name = "two_polygons"
    summary = ("Two regular polygons sharing a side (gap angle and isosceles base angle) or meeting at a "
               "vertex (gap angle, or which regular polygon fits the gap).")
    tags = ("polygon", "angle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "shared_side", choices=("shared_side", "two_at_vertex")),
        ParamSpec("n", "int", 4, 3, 12, help="sides of the first polygon (3,4,5,6,8,9,10,12)"),
        ParamSpec("m", "int", 5, 3, 12, help="sides of the second polygon"),
        ParamSpec("ask", "choice", "gap", choices=("gap", "base", "fit"),
                  help="shared_side: gap|base; two_at_vertex: gap|fit"),
        ParamSpec("theta", "int", 0, 0, 100, help="two_at_vertex: angle between the two polygons on the other "
                  "side (0 = sides along a common ray)"),
        ParamSpec("ratio", "float", 0.7, 0.45, 1.8, help="two_at_vertex: side of polygon 2 / side of polygon 1"),
        ParamSpec("cf_target", "str", "", help="optional counterfactual target override"),
    )
    PRESETS = {
        "square_pentagon": dict(variant="shared_side", n=4, m=5, ask="gap"),
        "square_pentagon_base": dict(variant="shared_side", n=4, m=5, ask="base"),
        "hexagon_square_fit": dict(variant="two_at_vertex", n=6, m=4, ask="fit", theta=0, ratio=0.7),
        "pentagon_hexagon_theta": dict(variant="two_at_vertex", n=5, m=6, ask="gap", theta=40, ratio=0.8),
    }
    GOLDEN = [
        (dict(variant="shared_side", n=4, m=5, ask="gap"), 162.0),
        (dict(variant="shared_side", n=4, m=5, ask="base"), 9.0),
        (dict(variant="shared_side", n=6, m=8, ask="base"), 37.5),
        (dict(variant="shared_side", n=3, m=10, ask="gap"), 156.0),
        (dict(variant="two_at_vertex", n=6, m=4, ask="gap", theta=0, ratio=0.7), 150.0),
        (dict(variant="two_at_vertex", n=6, m=4, ask="fit", theta=0, ratio=0.7), 12.0),
        (dict(variant="two_at_vertex", n=5, m=6, ask="gap", theta=40, ratio=0.8), 92.0),
    ]

    @staticmethod
    def _pair_ok(n, m, theta=0):
        if n not in _P3_NS or m not in _P3_NS:
            return False
        if (n == 3 and m < 8) or (m == 3 and n < 8):
            return False
        gap = 360 - _alpha(n) - _alpha(m) - theta
        return 20 <= gap <= 170

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["shared_side", "shared_side", "two_at_vertex"]))
        if v == "shared_side":
            ask = pk("ask", lambda: rng.choice(["gap", "base", "base"]))
            pk("theta", lambda: 0)
            pk("ratio", lambda: 1.0)
            pairs = [(a, b) for a in _P3_NS for b in _P3_NS if self._pair_ok(a, b)
                     and (ask != "base" or (_alpha(a) + _alpha(b) - 180) / 2 >= 8)]
        else:
            ask = pk("ask", lambda: rng.choice(["gap", "gap", "fit"]))
            if ask == "fit":
                th = pk("theta", lambda: 0)
            else:
                # a narrow given angle between two polygon sides has no room for its label
                th = pk("theta", lambda: rng.choice([0, 0] + list(range(40, 91, 5))))
            pk("ratio", lambda: round(rng.choice([rng.uniform(0.5, 0.78), rng.uniform(1.3, 1.8)]), 3))
            pairs = [(a, b) for a in _P3_NS for b in _P3_NS if self._pair_ok(a, b, th)
                     and (ask != "fit" or (360 % (180 - (360 - _alpha(a) - _alpha(b)))) == 0)]
        pairs = [(a, b) for a, b in pairs if ("n" not in fixed or a == int(fixed["n"]))
                 and ("m" not in fixed or b == int(fixed["m"]))] or [(4, 5)]
        a, b = rng.choice(pairs)
        pk("n", lambda: a)
        pk("m", lambda: b)
        return pk.values

    def _build(self, p, rng):
        v, n, m, ask = p["variant"], p["n"], p["m"], p["ask"]
        th = p.get("theta", 0) if v == "two_at_vertex" else 0
        if not self._pair_ok(n, m, th):
            raise InvalidParams("polygon pair not allowed (gap must be in [20, 170])")
        if v == "shared_side" and ask not in ("gap", "base"):
            raise InvalidParams("shared_side ask must be gap or base")
        if v == "two_at_vertex" and ask not in ("gap", "fit"):
            raise InvalidParams("two_at_vertex ask must be gap or fit")
        if th and not (20 <= th <= 100):
            raise InvalidParams("theta must be 0 or in [20, 100]")
        an, am = _alpha(n), _alpha(m)
        cf_t = p.get("cf_target", "")
        gap = abs(an - am) if (v == "shared_side" and cf_t == "same_side") else (360 - an - am - th)
        if cf_t == "same_side" and gap == 0:
            raise InvalidParams("same_side requires n != m")
        f = Figure()
        s1 = 3.0
        s2 = s1 if v == "shared_side" else s1 * float(p.get("ratio", 0.7))
        if v == "two_at_vertex" and th == 0 and abs(s2 / s1 - 1) < 0.15:
            raise InvalidParams("two_at_vertex needs clearly different sizes")
        P1 = regular_polygon(n, s1, ORIGIN, 0.0, 1)
        P2 = regular_polygon(m, s2, ORIGIN, 0.0 if cf_t == "same_side" else -float(th), 1 if cf_t == "same_side" else -1)
        id1 = ["A"] + [f"_U{i}" for i in range(1, n)]
        id2 = ["A"] + [f"_W{i}" for i in range(1, m)]
        id1[-1] = "P"
        id2[-1] = "Q"
        if v == "shared_side":
            id1[1] = id2[1] = "B"
        elif th > 0:
            id1[1], id2[1] = "B", "C"
        for pid, pt in zip(id1, P1):
            f.pt(pid, pt)
        for pid, pt in zip(id2, P2):
            if pid not in f.points:
                f.pt(pid, pt)
        f.poly(id1)
        for i in range(m):
            a, b = id2[i], id2[(i + 1) % m]
            if {a, b} == {"A", "B"}:
                continue
            f.seg(a, b)
        center = (float(an) + 360.0 - th - float(am)) / 2.0
        f.orientation_hint = 90.0 - center
        if v == "shared_side":
            base = (180 - gap) / 2
            extra = [f"{_pair_words(n, m)} share the side {{A}}{{B}}."]
            q = rng.choice(TITLE_ANGLE)
            if cf_t == "same_side":
                f.seg("P", "Q")
                f.equal_angle("P", "A", "Q", 1, value=float(base))
                val = base
                q = "**Find {angle}{A}{P}{Q}**"
                sol = [_int_line(n, m),
                       f"Both polygons lie on the same side of {{A}}{{B}}, so {{angle}}{{P}}{{A}}{{Q}} = {_frd(gap)}.",
                       f"{{angle}}{{A}}{{P}}{{Q}} = (180{DEG} − {_fr(gap)}{DEG}) / 2 = {_frd(base)}."]
                meas = f.ang("A", "P", "Q")
            elif cf_t == "ext_base" and ask == "base":
                f.seg("P", "Q")
                f.pt("_X", f.P("P") + (f.P("P") - f.P("A")).unit() * (0.85 * s1))
                f.seg("P", "_X", "dashed")
                val = 180 - base
                f.unknown_angle("P", "Q", "_X", value=float(val))
                sol = [_int_line(n, m),
                       f"{{angle}}{{A}}{{P}}{{Q}} = {_frd(base)}, so its supplement {{x}} = 180{DEG} − {_fr(base)}{DEG} = {_frd(val)}."]
                meas = f.ang("Q", "P", "_X")
            elif cf_t == "corner" and ask == "gap":
                v_c, arm_c, val_c = ("P", id1[-2], an) if an != gap else ("Q", id2[-2], am)
                val = val_c
                f.unknown_angle(v_c, "A", arm_c, value=float(val))
                sol = [_int_line(n, m), f"So {{x}} = {_frd(val)}."]
                meas = f.ang("A", v_c, arm_c)
            elif ask == "base":
                f.seg("P", "Q")
                f.unknown_angle("P", "A", "Q", value=float(base))
                val = base
                sol = [_int_line(n, m),
                       f"The angles at {{A}} make a full turn: {{angle}}{{P}}{{A}}{{Q}} = 360{DEG} − {_fr(an)}{DEG} − "
                       f"{_fr(am)}{DEG} = {_frd(gap)}.",
                       f"{{A}}{{P}} = {{A}}{{B}} = {{A}}{{Q}} (both polygons have side {{A}}{{B}}), so "
                       f"{{tri}}{{A}}{{P}}{{Q}} is isosceles.",
                       f"{{x}} = {{angle}}{{A}}{{P}}{{Q}} = (180{DEG} − {_fr(gap)}{DEG}) / 2 = {_frd(base)}."]
                meas = f.ang("A", "P", "Q")
            else:
                f.unknown_angle("A", "P", "Q", value=float(gap))
                val = gap
                sol = [_int_line(n, m),
                       f"The angles at {{A}} make a full turn: {{angle}}{{P}}{{A}}{{Q}} = 360{DEG} − {_fr(an)}{DEG} − "
                       f"{_fr(am)}{DEG} = {_frd(gap)}.",
                       f"So {{x}} = {_frd(gap)}."]
                meas = f.ang("P", "A", "Q")
            ans = _lp_ans_deg(val)
            prob = Problem(self.name, p, f, q, ans, sol, extra, difficulty="medium" if ask == "base" else "easy")
            prob.check("answer:formula_vs_coords", float(val), meas, 1e-6)
            prob.check("shared:B", 0.0, P1[1].dist(P2[1]), 1e-9)
        else:
            extra = [f"{_pair_words(n, m)} meet at {{A}}."]
            if not th:
                # the figure shows a side of each polygon along one ray from A: say so
                extra.append("A side of each polygon lies along the same ray from {A}.")
            if th:
                f.angle("A", "B", "C", value=th)
            sol = [_int_line(n, m),
                   "The angles around {A} add up to 360" + DEG + "."]
            if th:
                sol.append(f"{{angle}}{{P}}{{A}}{{Q}} = 360{DEG} − {_fr(an)}{DEG} − {_fr(am)}{DEG} − {th}{DEG} = {_frd(gap)}.")
            else:
                sol.append(f"The two polygons have sides along the same ray from {{A}}, so "
                           f"{{angle}}{{P}}{{A}}{{Q}} = 360{DEG} − {_fr(an)}{DEG} − {_fr(am)}{DEG} = {_frd(gap)}.")
            meas = f.ang("P", "A", "Q")
            if ask == "fit":
                k_orig = Fraction(360) / (180 - gap)
                if cf_t == "fit_split":
                    k_cand = next(
                        (kc for kc in (3, 4, 5, 6)
                         if kc != k_orig and gap - Fraction(180 * (kc - 2), kc) >= 25),
                        None,
                    )
                    if k_cand is None:
                        raise InvalidParams("no valid fit_split candidate")
                    gap_cf = Fraction(180 * (k_cand - 2), k_cand)
                    other_ang = int(gap - gap_cf)
                    f.pt("_R", vdir(float(an) + float(gap_cf)) * (0.85 * s1))
                    f.seg("A", "_R")
                    f.angle("A", "_R", "Q", value=other_ang)
                    f.equal_angle("A", "P", "_R", 1, value=float(gap_cf))
                    k = Fraction(k_cand)
                    meas = f.ang("P", "A", "_R")
                elif cf_t == "fit_corner":
                    if n == k_orig:
                        raise InvalidParams("fit_corner equals original k")
                    f.equal_angle("A", id1[1], "P", 1, value=float(an))
                    k = Fraction(n)
                    meas = f.ang(id1[1], "A", "P")
                else:
                    k = k_orig
                    if k.denominator != 1 or k < 3:
                        raise InvalidParams("no regular polygon fits the gap")
                    f.equal_angle("A", "P", "Q", 1, value=float(gap))
                extra.append("A regular *n*-gon fits exactly into the marked gap.")
                sol += [f"A regular *n*-gon has interior angle 180{DEG} − 360{DEG}/*n*.",
                        f"So *n* = {_fr(k)}."]
                ans = _ans_num(k, symbol="n")
                q = "**Find *n***"
                prob = Problem(self.name, p, f, q, ans, sol, extra, difficulty="medium")
                prob.check("answer:fit_vs_coords", float(180 - 360 / k), meas, 1e-6)
            elif cf_t == "corner":
                v_c, arm_c, val_c = ("P", id1[-2], an) if an != gap else ("Q", id2[-2], am)
                f.unknown_angle(v_c, "A", arm_c, value=float(val_c))
                sol.append(f"{{x}} = {_frd(val_c)}.")
                ans = _lp_ans_deg(val_c)
                meas = f.ang("A", v_c, arm_c)
                prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, sol, extra, difficulty="easy")
                prob.check("answer:formula_vs_coords", float(val_c), meas, 1e-6)
            else:
                f.unknown_angle("A", "P", "Q", value=float(gap))
                sol.append(f"{{x}} = {_frd(gap)}.")
                ans = _lp_ans_deg(gap)
                prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, sol, extra, difficulty="easy")
                prob.check("answer:formula_vs_coords", float(gap), meas, 1e-6)
        _check_regular(prob, id1, float(an))
        _check_regular(prob, id2, float(am))
        if cf_t != "same_side":
            # the two polygons lie on opposite sides (no overlap)
            prob.require("no_overlap", all((q_ - ORIGIN).cross(vdir(-th)) >= -1e-9 for q_ in P2)
                         and all(q_.y >= -1e-9 for q_ in P1))
        return prob


# =============================================================================
# P4  polygon_diagonals_star
# =============================================================================
@register
class PolygonDiagonalsStar(_Family):
    name = "polygon_diagonals_star"
    summary = ("Regular n-gon diagonals (inscribed angle 180s/n, crossing diagonals), regular {n/k} star "
               "tips (180(n-2k)/n) and irregular pentagrams (tips sum to 180).")
    tags = ("polygon", "angle", "circle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "inscribed", choices=("inscribed", "crossing", "star", "irregular_star")),
        ParamSpec("n", "int", 6, 5, 12, help="number of vertices / star points"),
        ParamSpec("vertex", "int", 0, 0, 11, help="inscribed: vertex carrying the angle"),
        ParamSpec("a", "int", 1, 1, 10, help="inscribed: steps (counter-clockwise) to the first chord end"),
        ParamSpec("b", "int", 2, 1, 10, help="inscribed: steps (clockwise) to the second chord end"),
        ParamSpec("quad", "str", "", help="crossing: four vertex indices i<j<k<l (chords ik and jl)"),
        ParamSpec("k", "int", 2, 1, 5, help="star: step {n/k} (1 < k < n/2)"),
        ParamSpec("compound", "bool", False, help="star: allow gcd(n, k) > 1 (compound figure)"),
        ParamSpec("ask", "choice", "tip", choices=("tip", "sum"), help="star: one tip angle or the sum of tips"),
        ParamSpec("betas", "str", "", help="irregular_star: 5 interior angles of the inner pentagon"),
        ParamSpec("tip", "int", 0, 0, 4, help="irregular_star: index of the unknown tip"),
        ParamSpec("circle", "bool", False, help="inscribed/crossing: draw the circumcircle"),
        ParamSpec("named", "bool", True, help="inscribed/crossing: show vertex letters"),
        ParamSpec("cf_angle", "str", "", help="optional counterfactual angle override"),
    )
    PRESETS = {
        "pentagram": dict(variant="star", n=5, k=2, ask="tip"),
        "heptagram": dict(variant="star", n=7, k=2, ask="tip"),
        "hexagon_diagonal": dict(variant="inscribed", n=6, vertex=0, a=1, b=2),
        "octagon_crossing": dict(variant="crossing", n=8, quad="0,2,5,7"),
        "irregular_pentagram": dict(variant="irregular_star", betas="100,112,98,118,112", tip=3),
    }
    GOLDEN = [
        (dict(variant="star", n=5, k=2, ask="tip"), 36.0),
        (dict(variant="star", n=5, k=2, ask="sum"), 180.0),
        (dict(variant="star", n=7, k=2, ask="tip"), 540 / 7),
        (dict(variant="star", n=8, k=3, ask="tip"), 45.0),
        (dict(variant="star", n=6, k=2, ask="tip", compound=True), 60.0),
        (dict(variant="inscribed", n=6, vertex=0, a=1, b=2), 90.0),
        (dict(variant="inscribed", n=5, vertex=0, a=1, b=1), 108.0),
        (dict(variant="inscribed", n=7, vertex=2, a=2, b=3), 360 / 7),
        (dict(variant="crossing", n=8, quad="0,2,5,7"), 90.0),
        (dict(variant="crossing", n=5, quad="0,1,2,3"), 72.0),
        (dict(variant="irregular_star", betas="100,112,98,118,112", tip=0), 32.0),
        (dict(variant="irregular_star", betas="100,112,98,118,112", tip=1), 30.0),
        (dict(variant="irregular_star", betas="100,112,98,118,112", tip=2), 36.0),
        (dict(variant="irregular_star", betas="100,112,98,118,112", tip=3), 50.0),
        (dict(variant="irregular_star", betas="100,112,98,118,112", tip=4), 32.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["inscribed", "inscribed", "crossing", "crossing", "star", "star",
                                              "irregular_star"]))
        if v == "inscribed":
            n = pk("n", lambda: rng.randint(5, 12))
            pk("vertex", lambda: rng.randrange(n))
            a = pk("a", lambda: rng.randint(1, max(1, n - 3)))
            pk("b", lambda: rng.randint(1, max(1, n - 2 - a)))
            pk("circle", lambda: rng.random() < 0.3)
            pk("named", lambda: rng.random() < (0.8 if n <= 8 else 0.4))
        elif v == "crossing":
            n = pk("n", lambda: rng.randint(5, 12))

            def quad():
                for _ in range(100):
                    q = sorted(rng.sample(range(n), 4))
                    val = 180 * ((q[1] - q[0]) + (q[3] - q[2])) / n
                    if 25 <= val <= 155:
                        return ",".join(map(str, q))
                return "0,1,2,3"
            pk("quad", quad)
            pk("circle", lambda: rng.random() < 0.3)
            pk("named", lambda: rng.random() < (0.85 if n <= 8 else 0.5))
        elif v == "star":
            comp = pk("compound", lambda: rng.random() < 0.15)
            opts = [(n, k) for n in range(5, 13) for k in range(2, (n + 1) // 2)
                    if n - 2 * k > 0 and (comp or math.gcd(n, k) == 1)]
            opts = [(n, k) for n, k in opts if ("n" not in fixed or n == int(fixed["n"]))
                    and ("k" not in fixed or k == int(fixed["k"]))] or [(5, 2)]
            n0, k0 = rng.choice(opts)
            pk("n", lambda: n0)
            pk("k", lambda: k0)
            pk("ask", lambda: rng.choice(["tip", "tip", "tip", "sum"]))
        else:
            def betas():
                for _ in range(2000):
                    b = [rng.randint(98, 124) for _ in range(4)]
                    b.append(540 - sum(b))
                    if 98 <= b[4] <= 124 and all(b[i] + b[(i + 1) % 5] >= 204 for i in range(5)):
                        return ",".join(map(str, b))
                return "100,112,98,118,112"
            pk("betas", betas)
            pk("tip", lambda: rng.randrange(5))
        return pk.values

    def _build(self, p, rng):
        v = p["variant"]
        if v == "irregular_star":
            return self._build_irregular(p, rng)
        n = p["n"]
        if not 5 <= n <= 12:
            raise InvalidParams("n must be in 5..12")
        if v == "star":
            return self._build_star(p, rng)
        return self._build_diag(p, rng)

    def _build_diag(self, p, rng):
        v, n = p["variant"], p["n"]
        named = p.get("named", True)
        R = 3.0
        pts = regular_polygon_circum(n, R, ORIGIN, -90.0 - 180.0 / n)
        ids = _poly_ids(n, named)
        f = Figure()
        for pid, pt in zip(ids, pts):
            f.pt(pid, pt)
        f.poly(ids)
        if p.get("circle"):
            f.circle(ORIGIN, R)
        f.orientation_hint = 0.0
        word = _poly_word(n)
        extra = [_name_line(ids, named, word)]
        unit = Fraction(180, n)
        L = (lambda pid: "{" + pid + "}") if named else (lambda pid: "")
        if v == "inscribed":
            j, a, b = p.get("vertex", 0) % n, p["a"], p["b"]
            s = n - a - b
            if a < 1 or b < 1 or s < 1:
                raise InvalidParams("need a, b >= 1 and a + b <= n - 1")
            i, k = (j + a) % n, (j - b) % n
            if a > 1:
                f.seg(ids[j], ids[i])
            if b > 1:
                f.seg(ids[j], ids[k])
            val = unit * s
            f.unknown_angle(ids[j], ids[i], ids[k], value=float(val))
            sol = [f"All vertices of a regular {POLY_NAME[n]} lie on a circle, and the {n} sides cut it into {n} "
                   f"equal arcs of 360{DEG}/{n} = {_frd(Fraction(360, n))}.",
                   f"An inscribed angle is half the arc it subtends, so each side subtends {_frd(unit)} "
                   f"at any other vertex.",
                   (f"{{x}} = {{angle}}{L(ids[i])}{L(ids[j])}{L(ids[k])} subtends the arc " if named else
                    "{x} subtends the arc ") + f"that contains {s} side{'s' if s > 1 else ''} (not containing "
                   f"the vertex of {{x}}).",
                   f"{{x}} = {s} × {_fr(unit)}{DEG} = {_frd(val)}."]
            meas = f.ang(ids[i], ids[j], ids[k])
            prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), _lp_ans_deg(val), sol, extra,
                           difficulty="medium")
            prob.check("answer:formula_vs_coords", float(val), meas, 1e-6)
        else:
            q = _parse_ints(p.get("quad", ""))
            if len(q) != 4 or sorted(q) != q or len(set(q)) != 4 or q[0] < 0 or q[3] >= n:
                raise InvalidParams("quad must be four increasing vertex indices")
            i0, i1, i2, i3 = q
            f.seg(ids[i0], ids[i2])
            f.seg(ids[i1], ids[i3])
            Xp = lines_meet(pts[i0], pts[i2], pts[i1], pts[i3])
            if (Xp.norm() > 0.72 * R or min(Xp.dist(pts[t]) for t in q) < 0.4 * R or
                    min(dist_point_segment(Xp, pts[t], pts[(t + 1) % n]) for t in range(n)) < 0.3 * R):
                raise InvalidParams("diagonals cross too close to the boundary")
            # the crossing point gets no letter (a lettered point hemmed in by four rays is
            # hard to place under rotation); the solution names it {AUX1}
            xid = "_X"
            f.pt(xid, Xp, dot=True)
            val_orig = unit * ((i1 - i0) + (i3 - i2))
            cf_a = p.get("cf_angle", "")
            if cf_a == "supp":
                val = 180 - val_orig
                if not (8 <= val <= 172) or val == val_orig:
                    raise InvalidParams("supp crossing angle illegible or unchanged")
                f.unknown_angle(xid, ids[i1], ids[i2], value=float(val))
                meas_c = f.ang(ids[i1], xid, ids[i2])
            elif cf_a == "corner":
                m_idx = next((idx for idx in range(n) if idx not in q), None)
                if m_idx is None:
                    raise InvalidParams("no free corner vertex")
                val = _alpha(n)
                if val == val_orig:
                    raise InvalidParams("corner angle equals crossing angle")
                f.unknown_angle(ids[m_idx], ids[(m_idx - 1) % n], ids[(m_idx + 1) % n], value=float(val))
                meas_c = f.ang(ids[(m_idx - 1) % n], ids[m_idx], ids[(m_idx + 1) % n])
            else:
                val = val_orig
                if not (8 <= val <= 172):
                    raise InvalidParams("crossing angle illegible")
                f.unknown_angle(xid, ids[i0], ids[i1], value=float(val))
                meas_c = f.ang(ids[i0], xid, ids[i1])
            if named:
                extra.append(f"Diagonals {L(ids[i0])}{L(ids[i2])} and {L(ids[i1])}{L(ids[i3])} cross.")
            s1, s2 = i1 - i0, i3 - i2
            A_, B_, C_, D_ = (L(ids[t]) for t in q)
            Xl = "{AUX1}"
            if named:
                sol = [f"Let {Xl} be the point where the diagonals cross.",
                       f"Each side of the regular {POLY_NAME[n]} subtends an inscribed angle of 180{DEG}/{n} = "
                       f"{_frd(unit)} at any other vertex.",
                       f"{{x}} = {_frd(val)}."]
            else:
                sol = [f"Each side of the regular {POLY_NAME[n]} subtends an inscribed angle of 180{DEG}/{n} = "
                       f"{_frd(unit)} at any other vertex.",
                       "The angle between two crossing chords equals the sum of the inscribed angles on the two "
                       "arcs it faces (exterior angle of a triangle).",
                       f"Those arcs contain {s1} and {s2} sides: {{x}} = {_frd(val)}."]
            prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), _lp_ans_deg(val), sol, extra,
                           difficulty="medium")
            prob.check("answer:formula_vs_coords", float(val), meas_c, 1e-6)
            prob.require("crossing:inside", dist_point_segment(Xp, pts[i0], pts[i2]) < 1e-9 and
                         dist_point_segment(Xp, pts[i1], pts[i3]) < 1e-9)
        _check_regular(prob, ids, float(_alpha(n)))
        for pid in ids:
            prob.on_circle(pid, ORIGIN, R)
        return prob

    def _build_star(self, p, rng):
        n, k, ask = p["n"], p["k"], p.get("ask", "tip")
        if not (2 <= k and n - 2 * k > 0):
            raise InvalidParams("star needs 2 <= k < n/2")
        g = math.gcd(n, k)
        if g > 1 and not p.get("compound", False):
            raise InvalidParams("gcd(n, k) > 1 gives a compound figure (set compound=true)")
        R = 3.0
        pts = regular_polygon_circum(n, R, ORIGIN, 90.0)
        ids = [f"_T{i}" for i in range(n)]
        f = Figure()
        for pid, pt in zip(ids, pts):
            f.pt(pid, pt)
        for i in range(n):
            j = (i + k) % n
            f.seg(ids[i], ids[j])
        f.orientation_hint = 0.0
        tip = Fraction(180 * (n - 2 * k), n)
        if tip < 8:
            raise InvalidParams("tip too narrow")
        meas_tip = f.ang(ids[k], ids[0], ids[n - k])
        if g == 1:
            extra = ["The figure is a regular star polygon."]
        else:   # compound figure; no numbers in the text -- the parts are visible in the image
            part = ("congruent regular star polygons" if k // g > 1 else
                    ("congruent equilateral triangles" if n // g == 3 else "congruent squares" if n // g == 4 else
                     f"congruent regular {POLY_NAME[n // g]}s"))
            extra = [f"The figure is made of {part}."]
        extra.append("Its points lie on a circle, equally spaced.")
        base = [f"The {n} points are equally spaced on a circle, so they cut it into {n} arcs of "
                f"360{DEG}/{n} = {_frd(Fraction(360, n))}.",
                f"Each tip is an inscribed angle whose sides join the tip to the points {k} steps away on either side.",
                f"The arc it subtends (away from the tip) contains {n} − 2·{k} = {n - 2 * k} of the equal arcs.",
                f"Tip angle = ½ × {n - 2 * k} × {_fr(Fraction(360, n))}{DEG} = {_frd(tip)}."]
        if ask == "tip":
            if p.get("cf_angle") == "star_cross":
                Xp = lines_meet(pts[0], pts[k], pts[1], pts[(1 - k) % n])
                xid = "_X"
                f.pt(xid, Xp, dot=True)
                val_cr = Fraction(180 * (2 * k - 2), n)
                if val_cr <= 0 or val_cr == tip:
                    raise InvalidParams("star_cross invalid")
                f.unknown_angle(xid, ids[0], ids[(1 - k) % n], value=float(val_cr))
                ans = _lp_ans_deg(val_cr)
                base[-1] = f"{{x}} = {_frd(val_cr)}."
                prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, base, extra, difficulty="medium")
                prob.check("answer:formula_vs_coords", float(val_cr), f.ang(ids[0], xid, ids[(1 - k) % n]), 1e-6)
            else:
                f.unknown_angle(ids[0], ids[k], ids[n - k], value=float(tip))
                ans = _lp_ans_deg(tip)
                base[-1] = base[-1].replace("Tip angle", "{x}")
                prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), ans, base, extra, difficulty="medium")
                prob.check("answer:formula_vs_coords", float(tip), meas_tip, 1e-6)
        else:
            for i in range(n):
                f.equal_angle(ids[i], ids[(i + k) % n], ids[(i - k) % n], 1, value=float(tip))
            tot = tip * n
            ans = _lp_ans_deg(tot, symbol="S")
            base.append(f"S = {n} × {_fr(tip)}{DEG} = {_frd(tot)}.")
            prob = Problem(self.name, p, f, rng.choice(["**Find the sum of the marked angles**",
                                                         "**Find the sum of the angles at the points**"]),
                           ans, base, extra, difficulty="medium")
            meas = sum(f.ang(ids[(i + k) % n], ids[i], ids[(i - k) % n]) for i in range(n))
            prob.check("answer:sum_vs_coords", float(tot), meas, 1e-6)
        for pid in ids:
            prob.on_circle(pid, ORIGIN, R)
        return prob

    def _build_irregular(self, p, rng):
        bs = _parse_ints(p.get("betas", ""))
        if len(bs) != 5 or sum(bs) != 540:
            raise InvalidParams("betas must be 5 angles summing to 540")
        if any(not (90 <= b <= 130) for b in bs):
            raise InvalidParams("betas must be in [90, 130]")
        tips = [bs[i] + bs[(i + 1) % 5] - 180 for i in range(5)]
        if min(tips) < 20:
            raise InvalidParams("a star tip is too narrow")
        u = p.get("tip", 0)
        if not 0 <= u < 5:
            raise InvalidParams("tip index must be 0..4")
        Vp = [q * 2.0 for q in polygon_with_angles(bs, rng, 0.9, 1.1, (0.8, 1.25))]
        T = []
        for i in range(5):
            T.append(lines_meet(Vp[i - 1], Vp[i], Vp[(i + 1) % 5], Vp[(i + 2) % 5]))
        cT = centroid(Vp)
        rs = [t.dist(cT) for t in T]
        if max(rs) > 1.7 * min(rs):
            raise InvalidParams("star too lopsided")
        f = Figure()
        tid = [f"_T{i}" for i in range(5)]
        vid = [f"_V{i}" for i in range(5)]
        for i in range(5):
            f.pt(tid[i], T[i])
            f.pt(vid[i], Vp[i])
        order = [0, 2, 4, 1, 3]
        for a in range(5):
            f.seg(tid[order[a]], tid[order[(a + 1) % 5]])
        f.orientation_hint = 0.0
        for i in range(5):
            # tip i lies beyond side V_i V_{i+1}; its rays go to V_i and V_{i+1}
            if i == u:
                f.unknown_angle(tid[i], vid[i], vid[(i + 1) % 5], value=tips[i])
            else:
                f.angle(tid[i], vid[i], vid[(i + 1) % 5], value=tips[i])
        others = [t for i, t in enumerate(tips) if i != u]
        xv = 180 - sum(others)
        extra = ["The figure is a five-pointed star (pentagram)."]
        sol = ["The star's sides form an inner pentagon, whose interior angles add up to 540" + DEG + ".",
               "Each point is a triangle on a side of that pentagon; its base angles are the exterior angles "
               "180" + DEG + " − β at the two ends of that side.",
               "So each tip angle = (sum of the two adjacent pentagon angles) − 180" + DEG + ", and adding all five: "
               "2·540" + DEG + " − 5·180" + DEG + " = 180" + DEG + ".",
               "The five tip angles of any pentagram add up to 180" + DEG + ".",
               f"{{x}} = 180{DEG} − ({_sum_str(others)}){DEG} = {_d(xv)}."]
        prob = Problem(self.name, p, f, rng.choice(TITLE_ANGLE), _lp_ans_deg(xv), sol, extra, difficulty="hard")
        prob.check("answer:formula_vs_coords", float(xv), f.ang(vid[u], tid[u], vid[(u + 1) % 5]), 1e-6)
        prob.check("star:tip_sum", 180.0, sum(f.ang(vid[i], tid[i], vid[(i + 1) % 5]) for i in range(5)), 1e-6)
        for i in range(5):
            prob.collinear(tid[i], vid[i], vid[i - 1], 1e-7)
            prob.collinear(tid[i], vid[(i + 1) % 5], vid[(i + 2) % 5], 1e-7)
        prob.require("star:convex_core", is_convex(Vp))
        return prob


# =============================================================================
# 10c. Families: circles (angles, tangents)
# =============================================================================
# fam_circles_a.py -- circle problem families C1..C6 for math_simulator.py.
#
#     inscribed_central   C1  angle at the centre = 2 x angle at the circumference
#                             (standard / reflex / same segment)
#     thales              C2  angle in a semicircle (angle, Pythagorean length, shaded area)
#     cyclic_quad         C3  opposite angles of a cyclic quadrilateral (basic, exterior, algebraic)
#     tangent_radius      C4  tangent perpendicular to the radius (angle, lengths)
#     two_tangents        C5  two tangents from an external point (angles, algebra)
#     tangent_chord       C6  alternate segment theorem
#
# Every figure is constructed from its parameters (angle problems use R = 3 world
# units; length/area problems use world units = stated units) and every answer is
# computed by the theorem route and cross-checked against the coordinates.
#
# Usage:
#     ./.env/bin/python math_simulator.py --plugin parts/fam_circles_a.py --selftest \
#         --family inscribed_central,thales,cyclic_quad,tangent_radius,two_tangents,tangent_chord
import math
import random
from fractions import Fraction

CA_R0 = 3.0          # drawing radius for angle problems
DG = "{deg}"

Q_ANGLE = ("**Solve for *{x}***", "**Find *{x}***", "**Find the value of *{x}***", "**Calculate *{x}***")
Q_LEN = ("**Find *{x}***", "**Solve for *{x}***", "**Find the length *{x}***", "**Calculate *{x}***")
Q_ALG = ("**Solve for *{x}***", "**Find the value of *{x}***", "**Find *{x}***")
CENTRE = ("{O} is the centre of the circle.", "The circle has centre {O}.", "{O} is the centre.")

TRIPLES = ((3, 4, 5), (6, 8, 10), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29), (9, 12, 15))


def _pc(r: float, deg: float, c: V = ORIGIN) -> V:
    return c + vdir(deg) * r


def _ca_n(v) -> str:
    return fmt_num(v)


def _ca_expr(k: int, c: int) -> str:
    """Markup of k*x + c, e.g. '3{x} + 5', '{x} − 4', '2{x}'."""
    s = "{x}" if k == 1 else f"{k}{{x}}"
    if c > 0:
        s += f" + {c}"
    elif c < 0:
        s += f" − {-c}"
    return s


def _ang_expr(k: int, c: int) -> str:
    e = _ca_expr(k, c)
    return f"({e}){DG}" if c != 0 else f"{e}{DG}"


def _triple(s: str):
    a, b, c = (int(v) for v in s.split("-"))
    return a, b, c


def _on_all(prob: Problem, ids, c: V, r: float) -> None:
    for pid in ids:
        prob.on_circle(pid, c, r)


def _sg(v) -> str:
    """Integer with a typographic minus sign."""
    return f"−{-v}" if v < 0 else str(v)


def _par(v) -> str:
    return f"({_sg(v)})" if v < 0 else str(v)


def _pick(rng: random.Random, seq):
    seq = list(seq)
    return rng.choice(seq)


# =============================================================================
# C1 inscribed_central
# =============================================================================
# given=reflex draws the reflex arc at O; the letter O only fits in the minor wedge, which the
# vertex-label placer prefers only when the minor wedge is the widest gap at O (c >= ~116).
REFLEX_GIVEN_MIN_C = 120


@register
class InscribedCentral(ProblemGenerator):
    name = "inscribed_central"
    summary = ("Angle at the centre is twice the angle at the circumference: standard (either direction), "
               "reflex (C on the minor arc) and angles in the same segment.")
    tags = ("circle", "angle", "easy")
    difficulty = "easy"
    PARAMS = (
        ParamSpec("variant", "choice", "standard", choices=("standard", "reflex", "same_arc"),
                  help="standard: C on the major arc; reflex: C on the minor arc; same_arc: two inscribed angles"),
        ParamSpec("ask", "choice", "inscribed", choices=("inscribed", "central"),
                  help="inscribed: x = angle ACB; central: x = angle AOB (standard only)"),
        ParamSpec("c", "int", 100, 40, 150, 2, help="minor central angle AOB (even; reflex needs >= 64)"),
        ParamSpec("dc", "int", 20, -50, 50, help="offset of C from the top (standard/same_arc) or bottom (reflex)"),
        ParamSpec("dd", "int", -20, -50, 50, help="same_arc: offset of D from the top"),
        ParamSpec("given", "choice", "minor", choices=("minor", "reflex"),
                  help="reflex variant: label the minor angle AOB or the reflex angle AOB (reflex needs c >= 120)"),
    )
    PRESETS = {
        "classic": dict(variant="standard", ask="inscribed", c=100, dc=20, dd=0, given="minor"),
        "central": dict(variant="standard", ask="central", c=110, dc=-25, dd=0, given="minor"),
        "reflex": dict(variant="reflex", ask="inscribed", c=100, dc=10, dd=0, given="minor"),
        "reflex_given": dict(variant="reflex", ask="inscribed", c=140, dc=0, dd=0, given="reflex"),
        "same_segment": dict(variant="same_arc", ask="inscribed", c=80, dc=-30, dd=25, given="minor"),
    }
    GOLDEN = [
        (dict(variant="standard", ask="inscribed", c=100, dc=20, dd=0, given="minor"), 50.0),
        (dict(variant="standard", ask="central", c=100, dc=-20, dd=0, given="minor"), 100.0),
        (dict(variant="reflex", ask="inscribed", c=100, dc=10, dd=0, given="minor"), 130.0),
        (dict(variant="reflex", ask="inscribed", c=140, dc=0, dd=0, given="reflex"), 110.0),
        (dict(variant="same_arc", ask="inscribed", c=80, dc=-30, dd=25, given="minor"), 40.0),
        (dict(variant="standard", ask="inscribed", c=40, dc=10, dd=0, given="minor"), 20.0),
    ]

    # A chord CA / CB that crosses the radius OB / OA must do so at least this far (x R) from O;
    # otherwise the label of angle AOB is pushed past the crossing and reads as the angle
    # between the two crossing lines (seen for |OX| < 0.3R).
    CROSS_MIN = 0.4

    @staticmethod
    def _cross_dist(c, dc):
        """Smallest |OX|/R over crossings of chord CA with OB and chord CB with OA (inf if none)."""
        A, B, C = vdir(270 - c / 2), vdir(270 + c / 2), vdir(90 + dc)
        best = math.inf
        for X in (seg_intersect(C, A, ORIGIN, B, strict=False), seg_intersect(C, B, ORIGIN, A, strict=False)):
            if X is not None:
                best = min(best, X.norm())
        return best

    @classmethod
    def _dc_ok(cls, v, c, dc):
        if v == "reflex":
            return abs(dc) <= c / 2 - 24
        lim = min(50, 180 - c / 2 - 30)
        if abs(dc) > lim:
            return False
        if v == "standard":
            return (abs(dc + c / 2) >= 10 and abs(dc - c / 2) >= 10
                    and cls._cross_dist(c, dc) >= cls.CROSS_MIN)
        return True

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["standard", "standard", "reflex", "same_arc"]))
        pk("ask", lambda: rng.choice(["inscribed", "central"]) if v == "standard" else "inscribed")
        # reflex: sample c >= 80 and keep C >= 30 deg from A/B (c = 64 is valid but cramped)
        c = pk("c", lambda: rng.randrange(80 if v == "reflex" else 40, 151, 2))
        opts = [d for d in range(-50, 51) if self._dc_ok(v, c, d)
                and (v != "reflex" or abs(d) <= c / 2 - 30)] or [0]
        dc = pk("dc", lambda: rng.choice(opts))
        if v == "same_arc":
            lim = int(min(50, 180 - c / 2 - 30))
            dopts = [d for d in range(-lim, lim + 1) if abs(d - dc) >= 30] or [0]
            pk("dd", lambda: rng.choice(dopts))
        else:
            pk("dd", lambda: 0)
        pk("given", lambda: rng.choice(["minor", "minor", "reflex"]) if v == "reflex" and c >= REFLEX_GIVEN_MIN_C
           else "minor")
        return pk.values

    def build(self, p, rng):
        v, ask, c, dc, dd, given = p["variant"], p["ask"], p["c"], p["dc"], p["dd"], p["given"]
        if c % 2 or not (40 <= c <= 150):
            raise InvalidParams("c must be even in [40, 150]")
        if v == "reflex" and c < 64:
            raise InvalidParams("reflex variant needs c >= 64")
        if v == "reflex" and given == "reflex" and c < REFLEX_GIVEN_MIN_C:
            raise InvalidParams(f"given=reflex needs c >= {REFLEX_GIVEN_MIN_C} (else the letter O collides with "
                                "the reflex-angle arc)")
        if v != "standard" and ask == "central":
            raise InvalidParams("ask=central only for the standard variant (reflex central angle is ambiguous)")
        if not self._dc_ok(v, c, dc):
            raise InvalidParams("dc out of range (C too close to A/B, a chord through O, or a chord "
                                "crossing a radius too close to O)")
        if v == "same_arc":
            lim = min(50, 180 - c / 2 - 30)
            if abs(dd) > lim or abs(dd - dc) < 30:
                raise InvalidParams("same_arc: need |dd| <= min(50, 150 - c/2) and |dd - dc| >= 30")
        R = CA_R0
        f = Figure()
        f.circle(ORIGIN, R)
        A = f.pt("A", _pc(R, 270 - c / 2))
        B = f.pt("B", _pc(R, 270 + c / 2))
        extra = []
        if v in ("standard", "reflex"):
            O = f.pt("O", ORIGIN, dot=True)
            C = f.pt("C", _pc(R, 90 + dc) if v == "standard" else _pc(R, 270 + dc))
            f.seg("C", "A")
            f.seg("C", "B")
            f.seg("O", "A")
            f.seg("O", "B")
            extra.append(_pick(rng, CENTRE))
        else:
            C = f.pt("C", _pc(R, 90 + dc))
            D = f.pt("D", _pc(R, 90 + dd))
            f.seg("A", "B")
            for q in ("C", "D"):
                f.seg(q, "A")
                f.seg(q, "B")
            extra.append("{A}, {B}, {C} and {D} lie on the circle.")
        g = c // 2
        if v == "standard":
            if ask == "inscribed":
                f.angle("O", "A", "B", value=c)
                x = c / 2
                f.unknown_angle("C", "A", "B", x)
                measured = f.ang("A", "C", "B")
                sol = [
                    f"{{angle}}{{A}}{{O}}{{B}} = {c}{DG} is the angle at the centre and {{angle}}{{A}}{{C}}{{B}} is an angle "
                    f"at the circumference, both standing on the arc {{A}}{{B}}.",
                    "The angle at the centre is twice the angle at the circumference: "
                    "{angle}{A}{O}{B} = 2·{angle}{A}{C}{B}.",
                    f"So {c}{DG} = 2{{x}}, which gives {{x}} = {c}{DG} ÷ 2 = {_ca_n(x)}{DG}.",
                ]
            else:
                f.angle("C", "A", "B", value=g)
                x = 2 * g
                f.unknown_angle("O", "A", "B", x)
                measured = f.ang("A", "O", "B")
                sol = [
                    f"{{angle}}{{A}}{{C}}{{B}} = {g}{DG} is an angle at the circumference standing on the arc {{A}}{{B}}; "
                    f"{{x}} = {{angle}}{{A}}{{O}}{{B}} is the angle at the centre on the same arc.",
                    "The angle at the centre is twice the angle at the circumference.",
                    f"So {{x}} = 2 × {g}{DG} = {_ca_n(x)}{DG}.",
                ]
        elif v == "reflex":
            if given == "minor":
                f.angle("O", "A", "B", value=c)
            else:
                # arc drawn so the label is unmistakably the reflex angle
                f.angle("O", "A", "B", value=360 - c, reflex=True, arcs=1)
            x = 180 - c / 2
            f.unknown_angle("C", "A", "B", x)
            measured = f.ang("A", "C", "B")
            sol = [f"{{C}} lies on the minor arc {{A}}{{B}}, so {{angle}}{{A}}{{C}}{{B}} stands on the major arc {{A}}{{B}}; "
                   f"the matching angle at the centre is the reflex angle {{A}}{{O}}{{B}}."]
            if given == "minor":
                sol.append(f"Reflex {{angle}}{{A}}{{O}}{{B}} = 360{DG} − {c}{DG} = {360 - c}{DG}.")
            else:
                sol.append(f"The reflex angle {{A}}{{O}}{{B}} is given as {360 - c}{DG}.")
            sol += [
                "The angle at the centre is twice the angle at the circumference: "
                f"{360 - c}{DG} = 2{{x}}.",
                f"So {{x}} = {360 - c}{DG} ÷ 2 = {_ca_n(x)}{DG}.",
                f"Equivalently, {{x}} = 180{DG} − {c}{DG}/2 = {_ca_n(x)}{DG}.",
            ]
        else:
            f.angle("D", "A", "B", value=g)
            x = g
            f.unknown_angle("C", "A", "B", x)
            measured = f.ang("A", "C", "B")
            sol = [
                "{angle}{A}{C}{B} and {angle}{A}{D}{B} both stand on the chord {A}{B} and lie on the same side "
                "of it (in the same segment).",
                "Angles in the same segment are equal (each is half of the angle at the centre on arc "
                "{A}{B}).",
                f"So {{x}} = {{angle}}{{A}}{{D}}{{B}} = {g}{DG}.",
            ]
        prob = Problem(self.name, p, f, _pick(rng, Q_ANGLE), Answer(x, "deg"), difficulty="easy")
        prob.extra_text = extra
        prob.solution = sol
        prob.check("answer:formula_vs_coords", x, measured, 1e-6)
        _on_all(prob, [k for k in ("A", "B", "C", "D") if k in f.points], ORIGIN, R)
        prob.check("central:AOB", float(c), angle_at(A, ORIGIN, B), 1e-9)
        # arc position: C (and D) on the major arc for standard/same_arc, on the minor arc for reflex
        for q in [k for k in ("C", "D") if k in f.points]:
            off = ccw_angle(B - ORIGIN, f.P(q) - ORIGIN)       # measured CCW from B; A sits at 360 - c
            on_major = 0 < off < 360 - c
            prob.require(f"arc_side:{q}", on_major == (v != "reflex"), round(off, 6))
            prob.require(f"separation:{q}", min(off, abs(360 - c - off), 360 - off) >= 20 - 1e-9, round(off, 3))
        if v == "standard":
            dmin = min(dist_point_line(ORIGIN, C, A), dist_point_line(ORIGIN, C, B))
            prob.require("no_chord_through_O", dmin >= 0.08 * R, round(dmin, 4))
            cross = min([X.norm() for X in (seg_intersect(C, A, ORIGIN, B, strict=False),
                                            seg_intersect(C, B, ORIGIN, A, strict=False)) if X is not None]
                        or [math.inf])
            prob.require("crossing_far_from_O", cross >= self.CROSS_MIN * R - 1e-9, round(cross / R, 4))
        if v == "same_arc":
            prob.check("same_segment:ADB=ACB", f.ang("A", "D", "B"), f.ang("A", "C", "B"), 1e-9)
        return prob


# =============================================================================
# C2 thales
# =============================================================================
@register
class Thales(ProblemGenerator):
    name = "thales"
    summary = ("Angle in a semicircle (AB a diameter): find an angle, a Pythagorean length, "
               "or a shaded semicircle/circle area minus the triangle.")
    tags = ("circle", "angle", "length", "area", "easy")
    difficulty = "easy"
    PARAMS = (
        ParamSpec("variant", "choice", "angle", choices=("angle", "length", "shaded")),
        ParamSpec("a", "int", 35, 20, 70, help="angle variant: angle CAB"),
        ParamSpec("ask", "choice", "ABC", choices=("ABC", "OCB", "AOC", "hyp", "radius", "leg", "area"),
                  help="angle: ABC | OCB | AOC; length: hyp (AB) | radius | leg (BC); shaded: area"),
        ParamSpec("triple", "choice", "6-8-10", choices=tuple("-".join(map(str, t)) for t in TRIPLES),
                  help="Pythagorean triple m-n-h (legs, hypotenuse = diameter)"),
        ParamSpec("swap", "bool", False, help="swap the legs (AC = n, BC = m)"),
        ParamSpec("shade", "choice", "semicircle", choices=("semicircle", "circle"),
                  help="shaded: semicircle containing C, or the whole circle, minus the triangle"),
        ParamSpec("show_right", "bool", False, help="draw the right-angle mark at C"),
    )
    PRESETS = {
        "angle": dict(variant="angle", a=35, ask="ABC", show_right=False),
        "isosceles_radius": dict(variant="angle", a=25, ask="OCB", show_right=False),
        "pythagoras": dict(variant="length", triple="6-8-10", swap=False, ask="hyp", show_right=False),
        "radius": dict(variant="length", triple="5-12-13", swap=False, ask="radius", show_right=False),
        "shaded_semicircle": dict(variant="shaded", triple="6-8-10", swap=False, shade="semicircle", ask="area"),
        "shaded_circle": dict(variant="shaded", triple="3-4-5", swap=False, shade="circle", ask="area"),
    }
    _V = dict(variant="angle", a=35, ask="ABC", triple="6-8-10", swap=False, shade="semicircle", show_right=False)
    GOLDEN = [
        (dict(_V, a=35, ask="ABC"), 55.0),
        (dict(_V, a=50, ask="AOC"), 80.0),
        (dict(_V, a=25, ask="OCB"), 65.0),
        (dict(_V, variant="length", triple="5-12-13", ask="hyp"), 13.0),
        (dict(_V, variant="length", triple="6-8-10", ask="radius"), 5.0),
        (dict(_V, variant="length", triple="8-15-17", ask="leg"), 15.0),
        (dict(_V, variant="length", triple="8-15-17", swap=True, ask="leg"), 8.0),
        (dict(_V, variant="shaded", triple="6-8-10", ask="area", shade="semicircle"), 100 * math.pi / 8 - 24),
        (dict(_V, variant="shaded", triple="3-4-5", ask="area", shade="circle"), 25 * math.pi / 4 - 6),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["angle", "angle", "length", "shaded"]))
        pk("a", lambda: rng.randint(20, 70))
        opts = {"angle": ["ABC", "ABC", "OCB", "AOC"], "length": ["hyp", "hyp", "radius", "leg"],
                "shaded": ["area"]}[v]
        pk("ask", lambda: rng.choice(opts))
        pk("triple", lambda: rng.choice(self.spec("triple").choices))
        pk("swap", lambda: rng.random() < 0.5)
        pk("shade", lambda: rng.choice(["semicircle", "semicircle", "circle"]))
        pk("show_right", lambda: v == "length" and rng.random() < 0.3)
        return pk.values

    def build(self, p, rng):
        v, ask = p["variant"], p["ask"]
        valid = {"angle": ("ABC", "OCB", "AOC"), "length": ("hyp", "radius", "leg"), "shaded": ("area",)}
        if ask not in valid[v]:
            raise InvalidParams(f"ask={ask} is not valid for variant={v}")
        f = Figure()
        if v == "angle":
            return self._angle(p, f, rng)
        return self._metric(p, f, rng)

    def _angle(self, p, f, rng):
        a, ask = p["a"], p["ask"]
        if not (20 <= a <= 70):
            raise InvalidParams("a must be in [20, 70]")
        R = CA_R0
        f.circle(ORIGIN, R)
        A = f.pt("A", _pc(R, 180))
        B = f.pt("B", _pc(R, 0))
        C = f.pt("C", _pc(R, 2 * a))
        f.pt("O", ORIGIN, dot=True)
        f.seg("A", "B")
        f.seg("A", "C")
        f.seg("C", "B")
        f.angle("A", "C", "B", value=a)
        if p["show_right"]:
            f.right("C", "A", "B")
        if ask in ("OCB", "AOC"):
            f.seg("O", "C")
        if ask == "ABC":
            x = 90 - a
            f.unknown_angle("B", "A", "C", x)
            measured = f.ang("A", "B", "C")
            sol = [
                "{A}{B} is a diameter, so {angle}{A}{C}{B} = 90" + DG + " (the angle in a semicircle).",
                f"In {{tri}}{{A}}{{B}}{{C}}: {{x}} = 180{DG} − 90{DG} − {a}{DG}.",
                f"So {{x}} = {x}{DG}.",
            ]
        elif ask == "OCB":
            x = 90 - a
            f.unknown_angle("C", "O", "B", x)
            measured = f.ang("O", "C", "B")
            sol = [
                "{A}{B} is a diameter, so {angle}{A}{C}{B} = 90" + DG + " (the angle in a semicircle).",
                f"In {{tri}}{{A}}{{B}}{{C}}: {{angle}}{{A}}{{B}}{{C}} = 180{DG} − 90{DG} − {a}{DG} = {x}{DG}.",
                "{O}{C} = {O}{B} (radii), so {tri}{O}{B}{C} is isosceles and {angle}{O}{C}{B} = {angle}{O}{B}{C}.",
                f"So {{x}} = {x}{DG}.",
            ]
        else:
            x = 180 - 2 * a
            f.unknown_angle("O", "A", "C", x)
            measured = f.ang("A", "O", "C")
            sol = [
                "{O}{A} = {O}{C} (radii), so {tri}{A}{O}{C} is isosceles.",
                f"Hence {{angle}}{{O}}{{C}}{{A}} = {{angle}}{{O}}{{A}}{{C}} = {a}{DG}.",
                f"In {{tri}}{{A}}{{O}}{{C}}: {{x}} = 180{DG} − 2 × {a}{DG} = {x}{DG}.",
                f"(Equivalently, {{angle}}{{B}}{{O}}{{C}} = 2 × {a}{DG} = {2 * a}{DG} and {{x}} = 180{DG} − {2 * a}{DG}.)",
            ]
        prob = Problem(self.name, p, f, _pick(rng, Q_ANGLE), Answer(float(x), "deg"), difficulty="easy")
        prob.extra_text = ["{A}{B} is a diameter of the circle with centre {O}." if rng.random() < 0.5
                           else "{O} is the centre and {A}{B} is a diameter."]
        prob.solution = sol
        prob.check("answer:formula_vs_coords", x, measured, 1e-6)
        prob.check("thales:ACB=90", 90.0, f.ang("A", "C", "B"), 1e-9)
        prob.collinear("A", "B", "O")
        _on_all(prob, "ABC", ORIGIN, R)
        return prob

    def _metric(self, p, f, rng):
        v, ask = p["variant"], p["ask"]
        m, n, h = _triple(p["triple"])
        if p["swap"]:
            m, n = n, m
        r = h / 2
        A = f.pt("A", V(-r, 0.0))
        B = f.pt("B", V(r, 0.0))
        alpha = math.degrees(math.atan2(n, m))          # angle CAB: tan = BC/AC
        C = f.pt("C", A + vdir(alpha) * m)
        f.circle(ORIGIN, r)
        f.seg("A", "C")
        f.seg("C", "B")
        f.seg("A", "B")
        if p["show_right"]:
            f.right("C", "A", "B")
        diam = "{A}{B} is a diameter of the circle."
        if v == "length":
            if ask == "hyp":
                f.length("A", "C", value=m)
                f.length("C", "B", value=n)
                f.length("A", "B", "{x}", value=h, role="unknown")
                x, measured = float(h), f.dist("A", "B")
                sol = [
                    "{A}{B} is a diameter, so {angle}{A}{C}{B} = 90" + DG + " (the angle in a semicircle).",
                    f"By Pythagoras: {{x}}^{{2}} = {m}^{{2}} + {n}^{{2}} = {m * m} + {n * n} = {h * h}.",
                    f"So {{x}} = {{sq}}{h * h} = {h}.",
                ]
                exact = None
            elif ask == "radius":
                f.pt("O", ORIGIN, dot=True)
                f.length("A", "C", value=m)
                f.length("C", "B", value=n)
                f.length("O", "B", "{x}", value=r, role="unknown")
                x, measured = r, f.dist("O", "B")
                sol = [
                    "{A}{B} is a diameter, so {angle}{A}{C}{B} = 90" + DG + " (the angle in a semicircle).",
                    f"By Pythagoras: {{A}}{{B}}^{{2}} = {m}^{{2}} + {n}^{{2}} = {h * h}, so {{A}}{{B}} = {h}.",
                    f"The radius is half the diameter: {{x}} = {h} ÷ 2 = {_ca_n(r)}.",
                ]
                exact = Exact.q(Fraction(h, 2))
            else:
                f.length("A", "B", value=h)
                f.length("A", "C", value=m)
                f.length("C", "B", "{x}", value=n, role="unknown")
                x, measured = float(n), f.dist("C", "B")
                sol = [
                    "{A}{B} is a diameter, so {angle}{A}{C}{B} = 90" + DG + " (the angle in a semicircle).",
                    f"By Pythagoras: {{x}}^{{2}} = {h}^{{2}} − {m}^{{2}} = {h * h} − {m * m} = {n * n}.",
                    f"So {{x}} = {{sq}}{n * n} = {n}.",
                ]
                exact = None
            ans = Answer(x, "len", exact=exact, display=_ca_n(x))
            prob = Problem(self.name, p, f, _pick(rng, Q_LEN), ans, difficulty="easy")
            prob.extra_text = [diam if ask != "radius" else "{A}{B} is a diameter of the circle with centre {O}."]
            prob.check("answer:formula_vs_coords", x, measured, 1e-9, rel=True)
        else:
            semi = p["shade"] == "semicircle"
            tri = loop_polygon([A, C, B])
            outer = loop_segment(ORIGIN, r, 0.0, 180.0) if semi else loop_disk(ORIGIN, r)
            region = Region(outer, [tri])
            f.shade(region)
            f.length("A", "C", value=m)
            f.length("C", "B", value=n)
            k = 8 if semi else 4
            exact = Exact.pi(Fraction(h * h, k)) - Exact.q(Fraction(m * n, 2))
            x = exact.value
            whole = "semicircle" if semi else "circle"
            area_txt = (f"½ × {{pi}} × ({_ca_n(r)})^{{2}} = {Exact.pi(Fraction(h * h, 8)).display()}" if semi
                        else f"{{pi}} × ({_ca_n(r)})^{{2}} = {Exact.pi(Fraction(h * h, 4)).display()}")
            sol = [
                "{A}{B} is a diameter, so {angle}{A}{C}{B} = 90" + DG + " (the angle in a semicircle).",
                f"By Pythagoras: {{A}}{{B}}^{{2}} = {m}^{{2}} + {n}^{{2}} = {h * h}, so {{A}}{{B}} = {h} and the radius is {_ca_n(r)}.",
                f"Area of the {whole} = {area_txt}.",
                f"Area of {{tri}}{{A}}{{B}}{{C}} = ½ × {m} × {n} = {m * n // 2 if (m * n) % 2 == 0 else _ca_n(m * n / 2)}.",
                f"Shaded area = {exact.display()} ≈ {_ca_n(round(x, 2))}.",
            ]
            prob = Problem(self.name, p, f, "**Find the area of the shaded region**", Answer(x, "area", exact=exact),
                           difficulty="medium")
            prob.extra_text = [diam, "Give your answer in terms of {pi}."]
            prob.check("answer:area_formula_vs_green", x, region.area(), 1e-9, rel=True)
            prob.require("shade:C_on_semicircle", C.y > 0, round(C.y, 6))
        prob.solution = sol
        prob.check("thales:ACB=90", 90.0, f.ang("A", "C", "B"), 1e-9)
        prob.check("pythagoras", float(h * h), f.dist("A", "C") ** 2 + f.dist("C", "B") ** 2, 1e-9, rel=True)
        _on_all(prob, "ABC", ORIGIN, r)
        return prob


# =============================================================================
# C3 cyclic_quad
# =============================================================================
def _arcs_sample(rng, fixed):
    keys = ("a1", "a2", "a3", "a4")
    fx = {k: int(fixed[k]) for k in keys if k in fixed}
    free = [k for k in keys if k not in fx]
    for _ in range(400):
        vals = dict(fx)
        for k in free[:-1]:
            vals[k] = rng.randrange(50, 131, 2)
        if free:
            vals[free[-1]] = 360 - sum(vals[k] for k in keys if k != free[-1])
        arcs = [vals[k] for k in keys]
        if _arcs_ok(arcs):
            return arcs
        if not free:
            break
    return [fx.get(k, 90) for k in keys]


def _arcs_ok(arcs):
    return (sum(arcs) == 360 and all(a % 2 == 0 and 50 <= a <= 130 for a in arcs)
            and not (arcs[0] == arcs[2] and arcs[1] == arcs[3]))


def _alg_combos(A, Cang):
    out = []
    for pp in range(1, 6):
        for qq in range(1, 6):
            for x in range(3, 61):
                r = A - pp * x
                s = Cang - qq * x
                if -30 <= r <= 60 and -30 <= s <= 60 and not (pp == qq and r == s):
                    out.append((pp, qq, r, s, x))
    return out


@register
class CyclicQuad(ProblemGenerator):
    name = "cyclic_quad"
    summary = ("Cyclic quadrilateral ABCD: opposite angles are supplementary (basic), the exterior angle "
               "equals the interior opposite angle (exterior), or solve an algebraic pair (algebraic).")
    tags = ("circle", "polygon", "angle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "basic", choices=("basic", "exterior", "algebraic")),
        ParamSpec("a1", "int", 80, 50, 130, 2, help="arc AB (even)"),
        ParamSpec("a2", "int", 100, 50, 130, 2, help="arc BC (even)"),
        ParamSpec("a3", "int", 70, 50, 130, 2, help="arc CD (even)"),
        ParamSpec("a4", "int", 110, 50, 130, 2, help="arc DA (even; arcs sum to 360)"),
        ParamSpec("ask", "choice", "C", choices=("C", "D", "BCE", "DAB", "x"),
                  help="basic: C (angle BCD) | D (angle CDA); exterior: BCE (given DAB) | DAB (given BCE); algebraic: x"),
        ParamSpec("rot", "int", 200, 0, 359, help="direction of A from the centre (deg)"),
        ParamSpec("p", "int", 2, 1, 5, help="algebraic: angle A = (p x + r)"),
        ParamSpec("q", "int", 3, 1, 5, help="algebraic: angle C = (q x + s)"),
        ParamSpec("r", "int", 25, -30, 60, help="algebraic constant at A"),
        ParamSpec("s", "int", 5, -30, 60, help="algebraic constant at C"),
    )
    _G = dict(a1=80, a2=100, a3=70, a4=110, rot=200, p=2, q=3, r=25, s=5)
    PRESETS = {
        "basic": dict(_G, variant="basic", ask="C"),
        "exterior": dict(_G, variant="exterior", ask="BCE"),
        "algebraic": dict(_G, variant="algebraic", ask="x"),
    }
    GOLDEN = [
        (dict(_G, variant="basic", ask="C"), 95.0),
        (dict(_G, variant="basic", ask="D"), 90.0),
        (dict(_G, variant="exterior", ask="BCE"), 85.0),
        (dict(_G, variant="exterior", ask="DAB"), 85.0),
        (dict(_G, variant="algebraic", ask="x"), 30.0),
        (dict(_G, variant="basic", ask="C", a1=120, a2=60, a3=100, a4=80), 100.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["basic", "basic", "exterior", "algebraic"]))
        pk("ask", lambda: {"basic": rng.choice(["C", "D"]), "exterior": rng.choice(["BCE", "BCE", "DAB"]),
                           "algebraic": "x"}[v])
        arcs = _arcs_sample(rng, fixed)
        for k, a in zip(("a1", "a2", "a3", "a4"), arcs):
            pk(k, lambda a=a: a)
        pk("rot", lambda: rng.randrange(0, 360))
        combo = (1, 1, 0, 0)
        if v == "algebraic":
            A = (arcs[1] + arcs[2]) // 2
            Cang = (arcs[3] + arcs[0]) // 2
            cs = [c for c in _alg_combos(A, Cang)
                  if all(k not in fixed or int(fixed[k]) == val for k, val in zip("pqrs", c[:4]))]
            if cs:
                combo = rng.choice(cs)[:4]
        for k, val in zip("pqrs", combo):
            pk(k, lambda val=val: val)
        return pk.values

    def build(self, p, rng):
        v, ask = p["variant"], p["ask"]
        arcs = [p["a1"], p["a2"], p["a3"], p["a4"]]
        if not _arcs_ok(arcs):
            raise InvalidParams("arcs must be even in [50, 130], sum to 360 and not form a rectangle")
        valid = {"basic": ("C", "D"), "exterior": ("BCE", "DAB"), "algebraic": ("x",)}
        if ask not in valid[v]:
            raise InvalidParams(f"ask={ask} is not valid for variant={v}")
        a1, a2, a3, a4 = arcs
        angA, angB, angC, angD = (a2 + a3) // 2, (a3 + a4) // 2, (a4 + a1) // 2, (a1 + a2) // 2
        R = CA_R0
        th = p["rot"]
        f = Figure()
        f.circle(ORIGIN, R)
        A = f.pt("A", _pc(R, th))
        B = f.pt("B", _pc(R, th + a1))
        C = f.pt("C", _pc(R, th + a1 + a2))
        D = f.pt("D", _pc(R, th + a1 + a2 + a3))
        f.seg("A", "B")
        f.seg("B", "C")
        f.seg("D", "A")
        if v == "exterior":
            E = f.pt("E", C + (C - D).unit() * (0.6 * R))
            f.seg("D", "E")
        else:
            f.seg("C", "D")
        extra = ["{A}{B}{C}{D} is a cyclic quadrilateral." if rng.random() < 0.6
                 else "{A}, {B}, {C}, {D} lie on the circle."]
        qtext = _pick(rng, Q_ANGLE)
        unit = "deg"
        if v == "basic":
            f.angle("A", "D", "B", value=angA)
            f.angle("B", "A", "C", value=angB)
            if ask == "C":
                x, opp, opp_name = 180 - angA, angA, "{D}{A}{B}"
                f.unknown_angle("C", "B", "D", x)
                measured = f.ang("B", "C", "D")
                tgt = "{B}{C}{D}"
            else:
                x, opp, opp_name = 180 - angB, angB, "{A}{B}{C}"
                f.unknown_angle("D", "C", "A", x)
                measured = f.ang("C", "D", "A")
                tgt = "{C}{D}{A}"
            sol = [
                "{A}{B}{C}{D} is a cyclic quadrilateral, so its opposite angles add up to 180" + DG + ".",
                f"{{x}} = {{angle}}{tgt} is opposite {{angle}}{opp_name} = {opp}{DG} "
                f"(the other given angle is not needed).",
                f"So {{x}} = 180{DG} − {opp}{DG} = {x}{DG}.",
            ]
        elif v == "exterior":
            if ask == "BCE":
                f.angle("A", "D", "B", value=angA)
                x = angA
                f.unknown_angle("C", "B", "E", x)
                measured = f.ang("B", "C", "E")
                sol = [
                    f"Opposite angles of the cyclic quadrilateral are supplementary, and {{angle}}{{D}}{{A}}{{B}} = "
                    f"{angA}{DG}, so {{angle}}{{B}}{{C}}{{D}} = 180{DG} − {angA}{DG} = {180 - angA}{DG}.",
                    f"{{D}}{{C}}{{E}} is a straight line, so {{x}} = 180{DG} − {{angle}}{{B}}{{C}}{{D}} = 180{DG} − {180 - angA}{DG}.",
                    f"So {{x}} = {x}{DG} (the exterior angle equals the interior opposite angle).",
                ]
            else:
                f.angle("C", "B", "E", value=angA)
                x = angA
                f.unknown_angle("A", "D", "B", x)
                measured = f.ang("D", "A", "B")
                sol = [
                    f"{{D}}{{C}}{{E}} is a straight line, so {{angle}}{{B}}{{C}}{{D}} = 180{DG} − {angA}{DG} = {180 - angA}{DG}.",
                    "Opposite angles of the cyclic quadrilateral are supplementary.",
                    f"So {{x}} = 180{DG} − {180 - angA}{DG} = {x}{DG}.",
                ]
            extra.append("{D}{C} is extended to {E}.")
        else:
            pp, qq, rr, ss = p["p"], p["q"], p["r"], p["s"]
            num = 180 - rr - ss
            if num % (pp + qq):
                raise InvalidParams("algebraic: (180 - r - s) must be divisible by p + q")
            x = num // (pp + qq)
            if pp * x + rr != angA or qq * x + ss != angC or x <= 0:
                raise InvalidParams("algebraic expressions do not match the drawn angles")
            f.angle("A", "D", "B", text=_ang_expr(pp, rr), value=angA)
            f.angle("C", "B", "D", text=_ang_expr(qq, ss), value=angC)
            qtext = _pick(rng, Q_ALG)
            unit = "none"
            ea, ec = _ca_expr(pp, rr), _ca_expr(qq, ss)
            sol = [
                "{A}{B}{C}{D} is a cyclic quadrilateral, so {angle}{D}{A}{B} + {angle}{B}{C}{D} = 180" + DG + ".",
                f"({ea}) + ({ec}) = 180, i.e. {_ca_expr(pp + qq, rr + ss)} = 180.",
                f"{pp + qq}{{x}} = {num}, so {{x}} = {num} ÷ {pp + qq} = {x}.",
                f"Check: {{angle}}{{A}} = {angA}{DG} and {{angle}}{{C}} = {angC}{DG}, which add up to 180{DG}.",
            ]
            measured = None
        prob = Problem(self.name, p, f, qtext, Answer(float(x), unit),
                       difficulty="easy" if v == "basic" else "medium")
        prob.extra_text = extra
        prob.solution = sol
        if v == "algebraic":
            prob.check("answer:A_expr_vs_coords", float(p["p"] * x + p["r"]), f.ang("D", "A", "B"), 1e-6)
            prob.check("answer:C_expr_vs_coords", float(p["q"] * x + p["s"]), f.ang("B", "C", "D"), 1e-6)
        else:
            prob.check("answer:formula_vs_coords", float(x), measured, 1e-6)
        _on_all(prob, "ABCD", ORIGIN, R)
        prob.require("convex", is_convex([A, B, C, D]))
        prob.check("cyclic:A+C", 180.0, f.ang("D", "A", "B") + f.ang("B", "C", "D"), 1e-9)
        prob.check("cyclic:B+D", 180.0, f.ang("A", "B", "C") + f.ang("C", "D", "A"), 1e-9)
        prob.require("not_rectangle", abs(f.ang("D", "A", "B") - 90) > 1e-6 or abs(f.ang("A", "B", "C") - 90) > 1e-6)
        if v == "exterior":
            prob.collinear("D", "C", "E")
            prob.require("E_beyond_C", (E - D).dot(C - D) > 0 and E.dist(D) > C.dist(D))
        return prob


# =============================================================================
# C4 tangent_radius
# =============================================================================
TR_TRIPLES = tuple(f"{r}-{t}-{h}" for (a, b, h) in TRIPLES + ((12, 16, 20), (15, 20, 25))
                   for (r, t) in ((a, b), (b, a)) if 0.75 <= t / r <= 2.4)

# PQ = h - r must not be too short relative to OP (else the "x" label has no room)
TR_PQ_TRIPLES = tuple(s for s in TR_TRIPLES if (_triple(s)[2] - _triple(s)[0]) / _triple(s)[2] >= 0.3)


# The label at P (given 90-phi for ask TOP, "x" for ask OPT) sits between P and the circle; for
# small phi P is close to the circle and the label lands inside it next to the right angle at T.
# Measured over random orientations: ask TOP needs phi >= 52, ask OPT (short "x") phi >= 44.
PHI_MIN = {"TOP": 52, "OPT": 45}


@register
class TangentRadius(ProblemGenerator):
    name = "tangent_radius"
    summary = ("A tangent is perpendicular to the radius at the point of contact: find an angle in the "
               "right triangle OTP, or a length OP / PT / PQ by Pythagoras.")
    tags = ("circle", "angle", "length", "easy")
    difficulty = "easy"
    PARAMS = (
        ParamSpec("variant", "choice", "angle", choices=("angle", "length")),
        ParamSpec("phi", "int", 56, 35, 70, help="angle variant: angle TOP (>= 52 for ask TOP, >= 45 for ask OPT, "
                  "so the label at P fits between P and the circle)"),
        ParamSpec("ask", "choice", "TOP", choices=("TOP", "OPT", "OP", "PT", "PQ"),
                  help="angle: TOP (given OPT) | OPT (given TOP); length: OP | PT | PQ (Q = OP ∩ circle)"),
        ParamSpec("triple", "choice", "3-4-5", choices=TR_TRIPLES, help="length: r-t-h (radius, tangent, OP)"),
        ParamSpec("show_right", "bool", True, help="draw the right-angle mark at T (hidden = harder)"),
    )
    _D = dict(variant="angle", phi=56, ask="TOP", triple="3-4-5", show_right=True)
    PRESETS = {
        "angle": dict(_D),
        "angle_hard": dict(_D, show_right=False, ask="OPT", phi=62),
        "OP": dict(_D, variant="length", ask="OP", triple="3-4-5"),
        "PT": dict(_D, variant="length", ask="PT", triple="5-12-13"),
        "PQ": dict(_D, variant="length", ask="PQ", triple="8-15-17"),
    }
    GOLDEN = [
        (dict(_D, phi=58, ask="TOP"), 58.0),
        (dict(_D, phi=55, ask="OPT"), 35.0),
        (dict(_D, variant="length", ask="OP", triple="3-4-5"), 5.0),
        (dict(_D, variant="length", ask="PT", triple="5-12-13"), 12.0),
        (dict(_D, variant="length", ask="PQ", triple="8-15-17"), 9.0),
        (dict(_D, variant="length", ask="PQ", triple="6-8-10"), 4.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["angle", "length"]))
        ask = pk("ask", lambda: rng.choice(["TOP", "TOP", "OPT"] if v == "angle" else ["OP", "PT", "PQ"]))
        pk("phi", lambda: rng.randint(PHI_MIN.get(ask, 35), 70))
        pk("triple", lambda: rng.choice(TR_PQ_TRIPLES if ask == "PQ" else TR_TRIPLES))
        pk("show_right", lambda: rng.random() < 0.7)
        return pk.values

    def build(self, p, rng):
        v, ask = p["variant"], p["ask"]
        if ask not in {"angle": ("TOP", "OPT"), "length": ("OP", "PT", "PQ")}[v]:
            raise InvalidParams(f"ask={ask} is not valid for variant={v}")
        if v == "angle":
            phi = p["phi"]
            if not (PHI_MIN[ask] <= phi <= 70):
                raise InvalidParams(f"ask={ask} needs phi in [{PHI_MIN[ask]}, 70] (the label at P must fit "
                                    "outside the circle, else it reads as an angle at T)")
            R = CA_R0
            d = R / math.cos(math.radians(phi))
        else:
            r_, t_, h_ = _triple(p["triple"])
            if r_ * r_ + t_ * t_ != h_ * h_ or not (0.75 <= t_ / r_ <= 2.4):
                raise InvalidParams("bad triple")
            R, d = float(r_), float(h_)
            if ask == "PQ" and (h_ - r_) / h_ < 0.25:
                raise InvalidParams("PQ too short relative to OP for a legible label")
            phi = math.degrees(math.acos(R / d))
        f = Figure()
        f.circle(ORIGIN, R)
        O = f.pt("O", ORIGIN, dot=True)
        P = f.pt("P", V(d, 0.0))
        T = f.pt("T", _pc(R, phi))
        tlen = T.dist(P)
        f.pt("_E", T + (T - P).unit() * (0.45 * max(tlen, R)))
        f.seg("P", "_E")
        f.seg("O", "T")
        f.seg("O", "P")
        if p["show_right"]:
            f.right("T", "O", "P")
        extra = ["{P}{T} is a tangent to the circle at {T}." if rng.random() < 0.5
                 else "{P}{T} touches the circle at {T}.", _pick(rng, CENTRE)]
        perp = "A tangent is perpendicular to the radius at the point of contact, so {angle}{O}{T}{P} = 90" + DG + "."
        if v == "angle":
            if ask == "TOP":
                g = 90 - phi
                f.angle("P", "O", "T", value=g)
                x = float(phi)
                f.unknown_angle("O", "T", "P", x)
                measured = f.ang("T", "O", "P")
            else:
                g = phi
                f.angle("O", "T", "P", value=g)
                x = float(90 - phi)
                f.unknown_angle("P", "O", "T", x)
                measured = f.ang("O", "P", "T")
            sol = [perp,
                   f"The angles of {{tri}}{{O}}{{T}}{{P}} add up to 180{DG}: {{x}} + 90{DG} + {g}{DG} = 180{DG}.",
                   f"So {{x}} = 180{DG} − 90{DG} − {g}{DG} = {_ca_n(x)}{DG}."]
            ans = Answer(x, "deg")
            q = _pick(rng, Q_ANGLE)
            prob = Problem(self.name, p, f, q, ans, difficulty="easy")
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
        else:
            r_, t_, h_ = _triple(p["triple"])
            if ask == "OP":
                f.length("O", "T", value=r_)
                f.length("T", "P", value=t_)
                f.length("O", "P", "{x}", value=h_, role="unknown")
                x, measured = float(h_), f.dist("O", "P")
                sol = [perp,
                       f"By Pythagoras in {{tri}}{{O}}{{T}}{{P}}: {{x}}^{{2}} = {r_}^{{2}} + {t_}^{{2}} = {r_ * r_} + {t_ * t_} = {h_ * h_}.",
                       f"So {{x}} = {{sq}}{h_ * h_} = {h_}."]
            elif ask == "PT":
                f.length("O", "T", value=r_)
                f.length("O", "P", value=h_)
                f.length("T", "P", "{x}", value=t_, role="unknown")
                x, measured = float(t_), f.dist("T", "P")
                sol = [perp,
                       f"By Pythagoras in {{tri}}{{O}}{{T}}{{P}}: {{x}}^{{2}} = {h_}^{{2}} − {r_}^{{2}} = {h_ * h_} − {r_ * r_} = {t_ * t_}.",
                       f"So {{x}} = {{sq}}{t_ * t_} = {t_}."]
            else:
                Q = f.pt("Q", V(R, 0.0))
                f.length("O", "T", value=r_)
                f.length("T", "P", value=t_)
                f.length("Q", "P", "{x}", value=h_ - r_, role="unknown")
                x, measured = float(h_ - r_), f.dist("Q", "P")
                extra.append("{O}{P} meets the circle at {Q}.")
                # Q is a 4-way 90-degree crossing (radius line x circle); keep OP horizontal so the
                # quadrant bisectors stay diagonal and the axis-aligned letter box fits a quadrant.
                f.allow_rotation = False
                sol = [perp,
                       f"By Pythagoras: {{O}}{{P}}^{{2}} = {r_}^{{2}} + {t_}^{{2}} = {h_ * h_}, so {{O}}{{P}} = {h_}.",
                       f"{{O}}{{Q}} is a radius, so {{O}}{{Q}} = {{O}}{{T}} = {r_}.",
                       f"So {{x}} = {{O}}{{P}} − {{O}}{{Q}} = {h_} − {r_} = {h_ - r_}."]
            ans = Answer(x, "len")
            prob = Problem(self.name, p, f, _pick(rng, Q_LEN), ans, difficulty="easy")
            prob.check("answer:formula_vs_coords", x, measured, 1e-9, rel=True)
            if ask == "PQ":
                prob.on_circle("Q", ORIGIN, R)
                prob.collinear("O", "P", "Q")
        prob.extra_text = extra
        prob.solution = sol
        prob.on_circle("T", ORIGIN, R)
        prob.check("tangent:OT.TP", 0.0, (T - O).unit().dot((P - T).unit()), 1e-9)
        return prob


# =============================================================================
# C5 two_tangents
# =============================================================================
def _tt_alg_combos():
    out = []
    for x in range(2, 13):
        for k2 in range(1, 5):
            for k1 in range(k2 + 1, 7):
                for c1 in range(-10, 16):
                    c2 = (k1 - k2) * x + c1
                    L = k1 * x + c1
                    if c2 <= 40 and 6 <= L <= 60 and (c1, c2) != (0, 0):
                        out.append((k1, c1, k2, c2))
    return out


TT_ALG = tuple(_tt_alg_combos())


def _tt_dc_ok(pa, dc) -> bool:
    """C = P(180 + dc) on the major arc, >= 30 deg from A/B, and neither chord CA nor CB passes within
    ~0.1 R of the centre (C is 12+ deg away from the antipodes of A and B, at |dc| = 90 - p/2)."""
    half = pa / 2
    return abs(dc) <= min(50, 90 + half - 30) and abs(abs(dc) - (90 - half)) >= 12
# asks whose given label sits at P inside the curved triangle PA-PB-arc: need p <= 90 so that it fits
P_LABEL_ASKS = ("AOB", "PAB", "ACB")


@register
class TwoTangents(ProblemGenerator):
    name = "two_tangents"
    summary = ("Two tangents PA, PB from an external point: angle AOB, base angle PAB, inscribed ACB, "
               "angle OPA (from AOB), or the equal-tangent-lengths algebra problem.")
    tags = ("circle", "angle", "length", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "angle", choices=("angle", "algebra")),
        ParamSpec("p", "int", 60, 40, 100, 2, help="angle APB at the external point (even; <= 90 when labelled at P)"),
        ParamSpec("ask", "choice", "AOB", choices=("AOB", "PAB", "ACB", "OPA", "x"),
                  help="angle: AOB | PAB | ACB | OPA (given AOB); algebra: x"),
        ParamSpec("dc", "int", 0, -50, 50, help="ACB: offset of C from the far point of the circle"),
        ParamSpec("k1", "int", 3, 1, 6, help="algebra: PA = k1 x + c1"),
        ParamSpec("c1", "int", 2, -10, 15),
        ParamSpec("k2", "int", 1, 1, 6, help="algebra: PB = k2 x + c2"),
        ParamSpec("c2", "int", 12, -10, 40),
        ParamSpec("show_right", "bool", False, help="draw right-angle marks at A and B (when radii are drawn)"),
    )
    _D = dict(variant="angle", p=60, ask="AOB", dc=0, k1=3, c1=2, k2=1, c2=12, show_right=False)
    PRESETS = {
        "kite": dict(_D),
        "isosceles": dict(_D, ask="PAB", p=80),
        "inscribed": dict(_D, ask="ACB", p=50, dc=15),
        "half_angle": dict(_D, ask="OPA", p=70, show_right=True),
        "algebra": dict(_D, variant="algebra", ask="x"),
    }
    GOLDEN = [
        (dict(_D, p=60, ask="AOB"), 120.0),
        (dict(_D, p=80, ask="PAB"), 50.0),
        (dict(_D, p=50, ask="ACB", dc=0), 65.0),
        (dict(_D, p=70, ask="OPA"), 35.0),
        (dict(_D, variant="algebra", ask="x", p=60, k1=3, c1=2, k2=1, c2=12), 5.0),
        (dict(_D, variant="algebra", ask="x", p=44, k1=5, c1=-4, k2=2, c2=14), 6.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["angle", "angle", "angle", "algebra"]))
        ask = pk("ask", lambda: rng.choice(["AOB", "PAB", "ACB", "OPA"]) if v == "angle" else "x")
        pc = pk("p", lambda: rng.randrange(40, (91 if ask in P_LABEL_ASKS else 101), 2))
        dopts = [d for d in range(-50, 51) if _tt_dc_ok(pc, d)] or [0]
        pk("dc", lambda: rng.choice(dopts))
        cs = [c for c in TT_ALG if all(k not in fixed or int(fixed[k]) == val
                                       for k, val in zip(("k1", "c1", "k2", "c2"), c))] or [TT_ALG[0]]
        combo = rng.choice(cs)
        for k, val in zip(("k1", "c1", "k2", "c2"), combo):
            pk(k, lambda val=val: val)
        pk("show_right", lambda: ask in ("AOB", "OPA") and rng.random() < 0.5)
        return pk.values

    def build(self, p, rng):
        v, ask, pa = p["variant"], p["ask"], p["p"]
        if ask not in {"angle": ("AOB", "PAB", "ACB", "OPA"), "algebra": ("x",)}[v]:
            raise InvalidParams(f"ask={ask} is not valid for variant={v}")
        if pa % 2 or not (40 <= pa <= 100):
            raise InvalidParams("p must be even in [40, 100]")
        if ask in P_LABEL_ASKS and pa > 90:
            raise InvalidParams("p > 90 leaves no room for the angle label between P and the circle")
        half = pa / 2
        if v == "algebra":
            k1, c1, k2, c2 = p["k1"], p["c1"], p["k2"], p["c2"]
            if k1 == k2 or (c2 - c1) % (k1 - k2):
                raise InvalidParams("algebra: need k1 != k2 and an integer solution")
            xs = (c2 - c1) // (k1 - k2)
            L = k1 * xs + c1
            if xs <= 0 or L <= 0:
                raise InvalidParams("algebra: x and the tangent length must be positive")
            R = L * math.tan(math.radians(half))          # to scale: PA = L world units
        else:
            R = CA_R0
        d = R / math.sin(math.radians(half))
        f = Figure()
        f.circle(ORIGIN, R)
        if v == "angle":
            f.pt("O", ORIGIN, dot=True)
        P = f.pt("P", V(d, 0.0))
        A = f.pt("A", _pc(R, 90 - half))
        B = f.pt("B", _pc(R, -(90 - half)))
        f.seg("P", "A")
        f.seg("P", "B")
        tang = ("{P}{A} and {P}{B} are tangents to the circle at {A} and {B}." if rng.random() < 0.5
                else "{P}{A} and {P}{B} touch the circle at {A} and {B}.")
        extra = [tang]
        aob = 180 - pa
        base = (180 - pa) // 2
        qtext = _pick(rng, Q_ANGLE)
        unit = "deg"
        if v == "angle":
            extra.append(_pick(rng, CENTRE))
            if ask in ("AOB", "OPA"):
                f.seg("O", "A")
                f.seg("O", "B")
                if p["show_right"]:
                    f.right("A", "O", "P")
                    f.right("B", "O", "P")
            if ask == "AOB":
                f.angle("P", "A", "B", value=pa)
                x = float(aob)
                f.unknown_angle("O", "A", "B", x)
                measured = f.ang("A", "O", "B")
                sol = ["Each tangent is perpendicular to its radius: {angle}{O}{A}{P} = {angle}{O}{B}{P} = 90" + DG + ".",
                       f"The angles of quadrilateral {{O}}{{A}}{{P}}{{B}} add up to 360{DG}: "
                       f"{{x}} + 90{DG} + 90{DG} + {pa}{DG} = 360{DG}.",
                       f"So {{x}} = 180{DG} − {pa}{DG} = {aob}{DG}."]
            elif ask == "PAB":
                f.seg("A", "B")
                f.angle("P", "A", "B", value=pa)
                x = float(base)
                f.unknown_angle("A", "P", "B", x)
                measured = f.ang("P", "A", "B")
                sol = ["Tangents from an external point are equal: {P}{A} = {P}{B}.",
                       "So {tri}{P}{A}{B} is isosceles and {angle}{P}{A}{B} = {angle}{P}{B}{A}.",
                       f"{{x}} = (180{DG} − {pa}{DG}) ÷ 2 = {base}{DG}."]
            elif ask == "ACB":
                dc = p["dc"]
                if not _tt_dc_ok(pa, dc):
                    raise InvalidParams("dc out of range (C too close to A/B, or chord CA/CB through O)")
                f.pt("C", _pc(R, 180 + dc))
                f.seg("C", "A")
                f.seg("C", "B")
                f.angle("P", "A", "B", value=pa)
                x = float(base)
                f.unknown_angle("C", "A", "B", x)
                measured = f.ang("A", "C", "B")
                sol = ["Draw the radii {O}{A} and {O}{B}; each is perpendicular to its tangent, so "
                       "{angle}{O}{A}{P} = {angle}{O}{B}{P} = 90" + DG + ".",
                       f"In quadrilateral {{O}}{{A}}{{P}}{{B}}: {{angle}}{{A}}{{O}}{{B}} = 360{DG} − 90{DG} − 90{DG} − {pa}{DG} = {aob}{DG}.",
                       "{angle}{A}{C}{B} stands on the same arc {A}{B}, and the angle at the centre is twice the "
                       "angle at the circumference.",
                       f"So {{x}} = {aob}{DG} ÷ 2 = {base}{DG}."]
            else:
                f.seg("O", "P")
                # the bisector of AOB is the line OP, so its label is pushed off the line; the arc
                # (drawn from OA to OB across OP) shows that the given is the whole angle AOB
                f.angle("O", "A", "B", value=aob, arcs=1)
                x = float(pa // 2)
                f.unknown_angle("P", "O", "A", x)
                measured = f.ang("O", "P", "A")
                sol = ["Each tangent is perpendicular to its radius: {angle}{O}{A}{P} = {angle}{O}{B}{P} = 90" + DG + ".",
                       f"In quadrilateral {{O}}{{A}}{{P}}{{B}}: {{angle}}{{A}}{{P}}{{B}} = 360{DG} − 90{DG} − 90{DG} − {aob}{DG} = {pa}{DG}.",
                       "{tri}{O}{A}{P} and {tri}{O}{B}{P} are congruent (RHS), so {P}{O} bisects {angle}{A}{P}{B}.",
                       f"So {{x}} = {pa}{DG} ÷ 2 = {pa // 2}{DG}."]
        else:
            k1, c1, k2, c2 = p["k1"], p["c1"], p["k2"], p["c2"]
            xs = (c2 - c1) // (k1 - k2)
            L = k1 * xs + c1
            # algebraic labels: the figure is to scale (PA = PB = L) but labels are expressions -> value=None
            f.length("P", "A", _ca_expr(k1, c1), value=None)
            f.length("P", "B", _ca_expr(k2, c2), value=None)
            x = float(xs)
            qtext = _pick(rng, Q_ALG)
            unit = "none"
            dk, dc_ = k1 - k2, c2 - c1
            sol = ["Tangents drawn from an external point are equal in length: {P}{A} = {P}{B}.",
                   f"{_ca_expr(k1, c1)} = {_ca_expr(k2, c2)}",
                   f"{_ca_expr(dk, 0)} = {_sg(c2)} − {_par(c1)} = {dc_}",
                   f"{{x}} = {dc_} ÷ {dk} = {xs}" if dk != 1 else f"{{x}} = {xs}",
                   f"Check: {{P}}{{A}} = {{P}}{{B}} = {L}."]
            measured = None
        prob = Problem(self.name, p, f, qtext, Answer(x, unit),
                       difficulty="easy" if ask in ("AOB", "PAB") else "medium")
        prob.extra_text = extra
        prob.solution = sol
        if v == "algebra":
            k1, c1, k2, c2 = p["k1"], p["c1"], p["k2"], p["c2"]
            prob.check("answer:x_from_PA", x, (f.dist("P", "A") - c1) / k1, 1e-9, rel=True)
            prob.check("answer:x_from_PB", x, (f.dist("P", "B") - c2) / k2, 1e-9, rel=True)
        else:
            prob.check("answer:formula_vs_coords", x, measured, 1e-6)
        _on_all(prob, [k for k in ("A", "B", "C") if k in f.points], ORIGIN, R)
        prob.check("tangent:OA.AP", 0.0, A.unit().dot((P - A).unit()), 1e-9)
        prob.check("tangent:OB.BP", 0.0, B.unit().dot((P - B).unit()), 1e-9)
        prob.check("given:APB", float(pa), f.ang("A", "P", "B"), 1e-9)
        prob.check("equal_tangents", f.dist("P", "A"), f.dist("P", "B"), 1e-9, rel=True)
        if "C" in f.points:
            off = ccw_angle(A, f.P("C"))       # A -> C -> B counter-clockwise along the major arc
            prob.require("C_on_major_arc", 25 <= off <= (360 - aob) - 25, round(off, 4))
            dch = min(dist_point_line(ORIGIN, f.P("C"), A), dist_point_line(ORIGIN, f.P("C"), B))
            prob.require("no_chord_through_O", dch >= 0.1 * R, round(dch / R, 4))
        return prob


# =============================================================================
# C6 tangent_chord
# =============================================================================
@register
class TangentChord(ProblemGenerator):
    name = "tangent_chord"
    summary = ("Alternate segment theorem: tangent ST at A and chord AB; find the inscribed angle ACB, "
               "the central angle AOB, angle BAC from two givens, or angle SAC.")
    tags = ("circle", "angle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("ask", "choice", "ACB", choices=("ACB", "AOB", "CAB_from_two", "SAC"),
                  help="ACB / AOB from t = angle TAB; CAB_from_two: x = BAC from t and b = ABC; SAC from b"),
        ParamSpec("t", "int", 40, 25, 75, help="tangent-chord angle TAB"),
        ParamSpec("b", "int", 50, 30, 125, help="angle ABC (CAB_from_two, SAC); needs b <= 150 - t"),
        ParamSpec("dc", "int", 0, -45, 45, help="ACB: offset of C from the middle of the major arc"),
    )
    _D = dict(ask="ACB", t=40, b=50, dc=0)
    PRESETS = {
        "alternate_segment": dict(_D),
        "central": dict(_D, ask="AOB", t=35),
        "two_givens": dict(_D, ask="CAB_from_two", t=40, b=30),
        "other_side": dict(_D, ask="SAC", t=40, b=50),
    }
    GOLDEN = [
        (dict(_D, ask="CAB_from_two", t=40, b=30), 110.0),
        (dict(_D, ask="ACB", t=40, dc=0), 40.0),
        (dict(_D, ask="ACB", t=65, dc=-30), 65.0),
        (dict(_D, ask="AOB", t=35), 70.0),
        (dict(_D, ask="SAC", t=40, b=50), 50.0),
        (dict(_D, ask="CAB_from_two", t=70, b=45), 65.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        pk("ask", lambda: rng.choice(["ACB", "ACB", "AOB", "CAB_from_two", "CAB_from_two", "SAC"]))
        t = pk("t", lambda: rng.randint(25, 75))
        pk("b", lambda: rng.randint(30, max(30, 150 - t)))
        lim = int(min(45, 150 - t))
        pk("dc", lambda: rng.randint(-lim, lim))
        return pk.values

    def build(self, p, rng):
        ask, t, b, dc = p["ask"], p["t"], p["b"], p["dc"]
        if not (25 <= t <= 75):
            raise InvalidParams("t must be in [25, 75]")
        R = CA_R0
        f = Figure()
        f.circle(ORIGIN, R)
        A = f.pt("A", _pc(R, 270))
        L = 1.3 * R
        f.pt("S", A + V(-L, 0.0))
        f.pt("T", A + V(L, 0.0))
        f.seg("S", "T")
        B = f.pt("B", _pc(R, 270 + 2 * t))
        f.seg("A", "B")
        extra = ["{S}{T} is a tangent to the circle at {A}." if rng.random() < 0.5
                 else "{S}{T} touches the circle at {A}."]
        if ask == "ACB":
            if abs(dc) > min(45, 150 - t):
                raise InvalidParams("dc out of range")
            f.pt("C", _pc(R, 90 + t + dc))
        elif ask in ("CAB_from_two", "SAC"):
            if not (30 <= b <= 150 - t):
                raise InvalidParams("need 30 <= b <= 150 - t")
            f.pt("C", _pc(R, 270 - 2 * b))          # derived from b: angle ABC = b
        if "C" in f.points:
            f.seg("A", "C")
            f.seg("C", "B")
        if ask == "ACB":
            f.angle("A", "T", "B", value=t)
            x = float(t)
            f.unknown_angle("C", "A", "B", x)
            measured = f.ang("A", "C", "B")
            sol = ["{A}{B} is a chord and {S}{T} is the tangent at {A}.",
                   "Alternate segment theorem: the angle between a tangent and a chord equals the angle in the "
                   "alternate segment, so {angle}{A}{C}{B} = {angle}{T}{A}{B}.",
                   f"(Reason: if {{AUX1}} is the centre, {{angle}}{{AUX1}}{{A}}{{T}} = 90{DG}, so {{angle}}{{AUX1}}{{A}}{{B}} = "
                   f"{90 - t}{DG}; {{tri}}{{AUX1}}{{A}}{{B}} is isosceles, so {{angle}}{{A}}{{AUX1}}{{B}} = "
                   f"180{DG} − 2 × {90 - t}{DG} = {2 * t}{DG}, and {{angle}}{{A}}{{C}}{{B}} is half of it.)",
                   f"So {{x}} = {t}{DG}."]
        elif ask == "AOB":
            f.pt("O", ORIGIN, dot=True)
            f.seg("O", "A")
            f.seg("O", "B")
            extra.append(_pick(rng, CENTRE))
            f.angle("A", "T", "B", value=t)
            x = float(2 * t)
            f.unknown_angle("O", "A", "B", x)
            measured = f.ang("A", "O", "B")
            sol = ["The radius is perpendicular to the tangent: {angle}{O}{A}{T} = 90" + DG + ".",
                   f"So {{angle}}{{O}}{{A}}{{B}} = 90{DG} − {t}{DG} = {90 - t}{DG}.",
                   f"{{O}}{{A}} = {{O}}{{B}} (radii), so {{angle}}{{O}}{{B}}{{A}} = {90 - t}{DG} as well.",
                   f"So {{x}} = 180{DG} − 2 × {90 - t}{DG} = {2 * t}{DG}."]
        elif ask == "CAB_from_two":
            f.angle("A", "T", "B", value=t)
            f.angle("B", "A", "C", value=b)
            x = float(180 - t - b)
            f.unknown_angle("A", "B", "C", x)
            measured = f.ang("B", "A", "C")
            sol = ["Alternate segment theorem: {angle}{A}{C}{B} = {angle}{T}{A}{B} = " + f"{t}{DG}.",
                   f"The angles of {{tri}}{{A}}{{B}}{{C}} add up to 180{DG}: {{x}} + {t}{DG} + {b}{DG} = 180{DG}.",
                   f"So {{x}} = 180{DG} − {t}{DG} − {b}{DG} = {180 - t - b}{DG}."]
        else:
            f.angle("B", "A", "C", value=b)
            x = float(b)
            f.unknown_angle("A", "S", "C", x)
            measured = f.ang("S", "A", "C")
            sol = ["{A}{C} is a chord and {S}{T} is the tangent at {A}; {B} lies in the alternate segment "
                   "for the angle {S}{A}{C}.",
                   "Alternate segment theorem: {angle}{S}{A}{C} = {angle}{A}{B}{C}.",
                   f"So {{x}} = {b}{DG}."]
        prob = Problem(self.name, p, f, _pick(rng, Q_ANGLE), Answer(x, "deg"),
                       difficulty="easy" if ask in ("ACB", "SAC") else "medium")
        prob.extra_text = extra
        prob.solution = sol
        prob.check("answer:formula_vs_coords", x, measured, 1e-6)
        prob.check("tangent:OA.ST", 0.0, A.unit().dot(V(1.0, 0.0)), 1e-12)
        prob.check("tangent_chord:TAB", float(t), f.ang("T", "A", "B"), 1e-9)
        prob.collinear("S", "T", "A")
        _on_all(prob, [k for k in ("A", "B", "C") if k in f.points], ORIGIN, R)
        if "C" in f.points:
            # C must be on the arc AB not adjacent to the tangent ray AT (the alternate segment)
            off = ccw_angle(B, f.P("C"))                  # from B counter-clockwise to C
            prob.require("C_in_alternate_segment", 30 - 1e-9 <= off <= 360 - 2 * t - 30 + 1e-9, round(off, 4))
            prob.check("alt_segment:ACB=TAB", f.ang("T", "A", "B"), f.ang("A", "C", "B"), 1e-9)
            if ask in ("CAB_from_two", "SAC"):
                prob.check("given:ABC", float(b), f.ang("A", "B", "C"), 1e-9)
                prob.check("alt_segment:SAC=ABC", f.ang("S", "A", "C"), f.ang("A", "B", "C"), 1e-9)
        return prob


# =============================================================================
# 10d. Families: circles (chords, secants, power, sectors, chase)
# =============================================================================
# fam_circles_b.py -- circle problem families C7..C11 for math_simulator.py
#
#     chords_angle      C7  two chords meeting inside a circle: angle = (arc + arc)/2
#     external_angles   C8  secant-secant / secant-tangent from an external point: angle = (far - near)/2
#     power_of_point    C9  intersecting chords, two secants, tangent-secant (power of a point)
#     chord_arc_sector  C10 chord distance, arc length, sector / segment area, chord from angle
#     circle_chase      C11 inscribed / central / tangent-chord angle chase with 4-5 points
#
# Every figure is constructed from its parameters; answers are computed by the
# theorem route and compared with coordinate measurements (checks named answer:*).
import math
import random
from fractions import Fraction

CB_R0 = 5.0                              # world radius for figures without stated lengths


# =============================================================================
# helpers
# =============================================================================
def _cb_t(_tpl: str, **kw) -> str:
    """Markup template: '°' -> {deg}, <name> -> value (numbers via fmt_num)."""
    out = _tpl.replace("°", "{deg}")
    for k, v in kw.items():
        out = out.replace("<" + k + ">", v if isinstance(v, str) else fmt_num(v))
    return out


def _ccw_arc(O: V, P: V, Q: V) -> float:
    """Counter-clockwise arc measure (degrees) from P to Q on a circle centred O."""
    return ((Q - O).ang() - (P - O).ang()) % 360.0


def _arc_label(f: Figure, O: V, R: float, start: float, sweep: float, text: str, role: str = "given",
               inside: bool = False, ref: Optional[str] = None) -> None:
    """Arc-measure label at the arc midpoint, offset outward (or inward with inside=True).
    `ref` names the quantity (e.g. "arc {A}{B}") so it can be stated in text instead."""
    mid = start + sweep / 2.0
    f.label(O + vdir(mid) * R, text, dir=vdir(mid) * (-1.0 if inside else 1.0), role=role, ref=ref)


def _crossing_label(f: Figure, pid: str, rays, R: float, avoid=(), avoid_pts=()) -> None:
    """Letter for a point where several segments cross (e.g. chords meeting at E).

    Core vertex-label candidates reach at most ~0.8 cm from the point, which cannot clear two
    diagonal rays of a 90 degree wedge; so the letter is placed as a free label (bold italic,
    vertex size) inside the widest wedge that holds no angle label, far enough to clear both rays.
    `avoid` lists (p, q) pairs of angle wedges at the point that carry labels; wedges whose free
    would put the letter near one of `avoid_pts` (approximate positions of other labels: points, or
    (P0, P1) segments covering the possible positions of an angle label) are skipped.
    Raises InvalidParams when no wedge has room (the generator then resamples)."""
    V0 = f.P(pid)
    dirs = sorted((f.P(r) - V0).ang() for r in rays)
    avoid_bis = []
    for a, b in avoid:
        u1, u2 = (f.P(a) - V0).unit(), (f.P(b) - V0).unit()
        avoid_bis.append((u1 + u2).unit())
    s_min = 9.5 / (2.0 * R)                       # canvas cm per world unit (lower bound, default Style)
    box_w = 0.45 / s_min                          # world half-size of the letter box (generous)
    best = None
    for i, d0 in enumerate(dirs):
        gap = (dirs[(i + 1) % len(dirs)] - d0) % 360.0 or 360.0
        bis = vdir(d0 + gap / 2)
        if any(bis.dot(ab) > math.cos(math.radians(gap / 2 - 1e-6)) for ab in avoid_bis):
            continue
        dist = 0.72 / math.sin(math.radians(min(gap, 179.0) / 2)) / s_min
        # free room along the bisector before another stroke (segments not through V0, circles)
        room = 1e9
        for sg in f.segments:
            a, b = f.P(sg.a), f.P(sg.b)
            if dist_point_line(V0, a, b) < 1e-9:
                continue
            r = line_params(V0, bis, a, b - a)
            if r and r[0] > 0 and -0.05 <= r[1] <= 1.05:
                room = min(room, r[0])
        for c in f.circles:
            hits = [t for t, _ in circle_line(c.c, c.r, V0, bis) if t > 1e-9]
            if hits:
                room = min(room, hits[0])
        slack = room - dist - box_w
        pos = V0 + bis * dist
        busy = any((dist_point_segment(pos, q[0], q[1]) if isinstance(q, tuple) else q.dist(pos)) < 0.95 / s_min
                   for q in avoid_pts)
        if busy or slack <= 0:
            continue
        if best is None or gap > best[0]:
            best = (gap, pos)
    if best is None:
        raise InvalidParams(f"no room for the letter of crossing point {pid}")
    f.points[pid].show = False
    f.label(best[1], "*{" + pid + "}*", dir=None, size="vertex")


def _even(rng: random.Random, lo: int, hi: int) -> int:
    lo += lo % 2
    hi -= hi % 2
    if hi < lo:
        return lo
    return rng.randrange(lo, hi + 1, 2)


def _frac_txt(q) -> str:
    q = Fraction(q)
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _pi_x_coef(k: Fraction) -> str:
    """k·π·x as unambiguous markup: 'πx', '4πx', '4πx/3', 'πx/6' (never '4/3πx')."""
    num = "" if k.numerator == 1 else str(k.numerator)
    return num + "{pi}{x}" + ("" if k.denominator == 1 else "/" + str(k.denominator))


def _exact_len(q) -> Exact:
    return Exact.q(Fraction(q))


def _between(P: V, A: V, B: V) -> bool:
    """A strictly between P and B on segment PB."""
    t = proj_t(A, P, B)
    return 1e-6 < t < 1 - 1e-6 and dist_point_line(A, P, B) < 1e-9 * max(1.0, P.dist(B))


QUESTIONS_X = ("**Find *{x}***", "**Solve for *{x}***", "**Find the value of *{x}***")


# =============================================================================
# C7  chords_angle
# =============================================================================
@register
class ChordsAngle(ProblemGenerator):
    name = "chords_angle"
    summary = ("Chords AC and BD meet at E inside the circle: angle AEB = (arc AB + arc CD)/2 "
               "(arc or inscribed-angle givens).")
    tags = ("circle", "angle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "arcs", choices=("arcs", "inscribed"),
                  help="arcs: arc measures given; inscribed: angles ACB and CAD given"),
        ParamSpec("ask", "choice", "angle", choices=("angle", "supplement", "reverse"),
                  help="angle: x = AEB; supplement: x = BEC; reverse: arc CD (arcs) / angle CAD (inscribed) from AEB"),
        ParamSpec("m", "int", 100, 40, 160, 2, help="arc AB in degrees (even)"),
        ParamSpec("n", "int", 60, 40, 160, 2, help="arc CD in degrees (even); m + n <= 280"),
        ParamSpec("u", "int", 100, 40, 280, 2, help="arc BC (even, >= 40); arc DA = 360 - m - n - u >= 40"),
        ParamSpec("rot", "int", 200, 0, 359, help="polar angle of A on the circle"),
        ParamSpec("show_centre", "bool", False, help="draw the centre O"),
    )
    PRESETS = {
        "classic": dict(variant="arcs", ask="angle", m=100, n=60, u=100, rot=200, show_centre=False),
        "textbook_85": dict(variant="arcs", ask="angle", m=110, n=60, u=90, rot=210),
        "supplement": dict(variant="arcs", ask="supplement", m=80, n=70, u=110, rot=190),
        "find_arc": dict(variant="arcs", ask="reverse", m=100, n=60, u=100, rot=200),
        "inscribed": dict(variant="inscribed", ask="angle", m=100, n=70, u=100, rot=200),
    }
    GOLDEN = [
        (dict(variant="arcs", ask="angle", m=100, n=60, u=100, rot=200, show_centre=False), 80.0),
        (dict(variant="arcs", ask="supplement", m=100, n=60, u=100, rot=200, show_centre=False), 100.0),
        (dict(variant="arcs", ask="reverse", m=100, n=60, u=100, rot=200, show_centre=False), 60.0),
        (dict(variant="inscribed", ask="angle", m=100, n=70, u=100, rot=200, show_centre=False), 85.0),
        (dict(variant="inscribed", ask="reverse", m=100, n=70, u=100, rot=200, show_centre=False), 35.0),
        (dict(variant="inscribed", ask="supplement", m=80, n=60, u=160, rot=30, show_centre=True), 110.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        pk("variant", lambda: rng.choice(["arcs", "arcs", "inscribed"]))
        pk("ask", lambda: rng.choice(["angle", "angle", "supplement", "reverse"]))
        sc = pk("show_centre", lambda: rng.random() < 0.25)
        for _ in range(60):
            m = pk("m", lambda: _even(rng, 40, 160))
            n = pk("n", lambda: _even(rng, 40, min(160, 280 - m)))
            u = pk("u", lambda: _even(rng, 40, 320 - m - n))
            if not (m + n <= 280 and 40 <= u <= 320 - m - n):
                continue
            if pk.values["variant"] == "inscribed" and (min(m, n) < 50 or min(u, 360 - m - n - u) < 60):
                continue                           # keep triangles EBC / EAD roomy for the labels
            # E = AC x BD must stay clear of the centre when O is drawn
            A, B = vdir(0), vdir(m)
            C, D = vdir(m + u), vdir(m + u + n)
            E = seg_intersect(A, C, B, D)
            if E is not None and (not sc or E.norm() >= 0.3):
                break
        pk("rot", lambda: rng.randrange(0, 360))
        return pk.values

    def build(self, p, rng):
        variant, ask = p["variant"], p["ask"]
        m, n, u = int(p["m"]), int(p["n"]), int(p["u"])
        v = 360 - m - n - u
        if min(m, n) < 30 or min(u, v) < 30 or m % 2 or n % 2:
            raise InvalidParams("need even m, n >= 30 and arcs BC, DA >= 30")
        rot = float(p["rot"])
        O = ORIGIN
        R = CB_R0
        f = Figure()
        tA, tB = rot, rot + m
        tC, tD = tB + u, tB + u + n
        A = f.pt("A", point_on_circle(O, R, tA))
        B = f.pt("B", point_on_circle(O, R, tB))
        C = f.pt("C", point_on_circle(O, R, tC))
        D = f.pt("D", point_on_circle(O, R, tD))
        E = seg_intersect(A, C, B, D, strict=True)
        if E is None:
            raise GeometryError("chords do not cross")
        f.pt("E", E)
        f.circle(O, R)
        f.seg("A", "C")
        f.seg("B", "D")
        if p["show_centre"]:
            f.pt("O", O, dot=True)
        x_aeb = (m + n) / 2.0
        q = random.Random(rng.random())
        question = q.choice(QUESTIONS_X)
        extra = []
        if p["show_centre"]:
            extra.append("{O} is the centre of the circle.")
        steps = []
        a, b = m / 2.0, n / 2.0
        if variant == "arcs":
            extra.append(label_note("Arc measures are shown outside the circle."))
            _arc_label(f, O, R, tA, m, deg_text(m), ref="arc {A}{B}")
            if ask == "angle":
                f.unknown_angle("E", "A", "B", x_aeb)
                ans, measured = x_aeb, f.ang("A", "E", "B")
                steps = [
                    _cb_t("Join {B}{C}. By the inscribed angle theorem {angle}{A}{C}{B} = ½·{arc}{A}{B} = ½·<m>° = <a>°.", m=m, a=a),
                    _cb_t("Likewise {angle}{D}{B}{C} = ½·{arc}{C}{D} = ½·<n>° = <b>°.", n=n, b=b),
                    _cb_t("{angle}{A}{E}{B} is an exterior angle of {tri}{E}{B}{C}, so it equals the sum of the remote interior angles."),
                    _cb_t("{x} = <a>° + <b>° = <x>°  (= ½(<m>° + <n>°)).", a=a, b=b, x=x_aeb, m=m, n=n),
                ]
                _arc_label(f, O, R, tC, n, deg_text(n), ref="arc {C}{D}")
            elif ask == "supplement":
                f.unknown_angle("E", "B", "C", 180.0 - x_aeb)
                ans, measured = 180.0 - x_aeb, f.ang("B", "E", "C")
                _arc_label(f, O, R, tC, n, deg_text(n), ref="arc {C}{D}")
                steps = [
                    _cb_t("Chords {A}{C} and {B}{D} meet inside the circle, so {angle}{A}{E}{B} = ½({arc}{A}{B} + {arc}{C}{D})."),
                    _cb_t("{angle}{A}{E}{B} = ½(<m>° + <n>°) = <y>°.", m=m, n=n, y=x_aeb),
                    _cb_t("{angle}{A}{E}{B} and {angle}{B}{E}{C} form a linear pair on {A}{C}."),
                    _cb_t("{x} = 180° − <y>° = <x>°.", y=x_aeb, x=ans),
                ]
            elif ask == "reverse":
                f.angle("E", "A", "B", value=x_aeb)
                _arc_label(f, O, R, tC, n, "{x}", role="unknown", ref="arc {C}{D}")
                ans = 2 * x_aeb - m
                measured = _ccw_arc(O, C, D)
                steps = [
                    _cb_t("Chords {A}{C} and {B}{D} meet at {E} inside the circle, so {angle}{A}{E}{B} = ½({arc}{A}{B} + {arc}{C}{D})."),
                    _cb_t("<y>° = ½(<m>° + {x})", y=x_aeb, m=m),
                    _cb_t("<y2>° = <m>° + {x}", y2=2 * x_aeb, m=m),
                    _cb_t("{x} = <y2>° − <m>° = <x>°.", y2=2 * x_aeb, m=m, x=ans),
                ]
            else:
                raise InvalidParams(f"unknown ask {ask!r}")
        elif variant == "inscribed":
            f.seg("B", "C")
            f.seg("A", "D")
            if ask == "angle":
                f.angle("C", "A", "B", value=a)
                f.angle("A", "C", "D", value=b)
                f.unknown_angle("E", "A", "B", a + b)
                ans, measured = a + b, f.ang("A", "E", "B")
                steps = [
                    _cb_t("{angle}{A}{D}{B} and {angle}{A}{C}{B} stand on the same arc {A}{B}, so {angle}{A}{D}{B} = <a>°.", a=a),
                    _cb_t("In {tri}{A}{E}{D}, {angle}{E}{A}{D} = {angle}{C}{A}{D} = <b>° and {angle}{E}{D}{A} = <a>°.", a=a, b=b),
                    _cb_t("{angle}{A}{E}{B} is the exterior angle of {tri}{A}{E}{D} at {E}."),
                    _cb_t("{x} = <b>° + <a>° = <x>°.", a=a, b=b, x=a + b),
                ]
            elif ask == "supplement":
                f.angle("C", "A", "B", value=a)
                f.angle("A", "C", "D", value=b)
                f.unknown_angle("E", "B", "C", 180.0 - a - b)
                ans, measured = 180.0 - a - b, f.ang("B", "E", "C")
                steps = [
                    _cb_t("{angle}{D}{B}{C} and {angle}{D}{A}{C} stand on the same arc {C}{D}, so {angle}{D}{B}{C} = <b>°.", b=b),
                    _cb_t("In {tri}{E}{B}{C}: {angle}{E}{C}{B} = {angle}{A}{C}{B} = <a>° and {angle}{E}{B}{C} = <b>°.", a=a, b=b),
                    _cb_t("Angle sum in {tri}{E}{B}{C}: {x} = 180° − <a>° − <b>° = <x>°.", a=a, b=b, x=ans),
                ]
            elif ask == "reverse":
                f.angle("C", "A", "B", value=a)
                f.angle("E", "A", "B", value=a + b)
                f.unknown_angle("A", "C", "D", b)
                ans, measured = b, f.ang("C", "A", "D")
                steps = [
                    _cb_t("{angle}{A}{D}{B} and {angle}{A}{C}{B} stand on the same arc {A}{B}, so {angle}{A}{D}{B} = <a>°.", a=a),
                    _cb_t("{angle}{A}{E}{B} is the exterior angle of {tri}{A}{E}{D} at {E}: {angle}{A}{E}{B} = {angle}{E}{A}{D} + {angle}{E}{D}{A}."),
                    _cb_t("<y>° = {x} + <a>°", y=a + b, a=a),
                    _cb_t("{x} = <y>° − <a>° = <x>°.", y=a + b, a=a, x=b),
                ]
            else:
                raise InvalidParams(f"unknown ask {ask!r}")
        else:
            raise InvalidParams(f"unknown variant {variant!r}")
        s_min = 9.5 / (2.0 * R)
        others = []
        for m_ in f.angles:                        # where the core may put the other angle labels
            if m_.v == "E":
                continue
            v_, bis_ = f.P(m_.v), bisector_dir(f.P(m_.v), f.P(m_.p), f.P(m_.q))
            th_ = f.ang(m_.p, m_.v, m_.q)
            d_est = max(0.45, 0.42 / math.sin(math.radians(th_ / 2))) / s_min
            reach = min(2.6 * d_est, 0.9 * min(f.dist(m_.v, m_.p), f.dist(m_.v, m_.q)))
            others.append((v_ + bis_ * (0.3 * d_est), v_ + bis_ * max(reach, 0.3 * d_est)))
        _crossing_label(f, "E", "ABCD", R, [(m_.p, m_.q) for m_ in f.angles if m_.v == "E"], others)
        prob = Problem(self.name, p, f, question, Answer(ans, "deg"), difficulty=self.difficulty)
        prob.extra_text = extra
        prob.solution = steps
        prob.check("answer:formula_vs_coords", ans, measured, 1e-6)
        for pid in "ABCD":
            prob.on_circle(pid, O, R)
        prob.collinear("A", "C", "E")
        prob.collinear("B", "D", "E")
        prob.check("arc:AB", m, _ccw_arc(O, A, B), 1e-6)
        prob.check("arc:CD", n, _ccw_arc(O, C, D), 1e-6)
        prob.check("theorem:AEB=(m+n)/2", x_aeb, f.ang("A", "E", "B"), 1e-6)
        prob.require("E_inside", E.norm() < R - 1e-6)
        prob.require("legible:E_separation", min(E.dist(f.P(k_)) for k_ in "ABCD") >= 0.07 * 2 * R)
        if p["show_centre"]:
            prob.require("legible:E_far_from_O", E.norm() >= 0.3 * R, round(E.norm() / R, 3))
        return prob


# =============================================================================
# C8  external_angles
# =============================================================================
def _c8_points(variant: str, m: int, n: int, q: int, asym: int, R: float = CB_R0):
    """Canonical construction (before rotation).  Returns dict of points or raises GeometryError."""
    if variant == "secants":
        A = point_on_circle(ORIGIN, R, n / 2 + asym)
        C = point_on_circle(ORIGIN, R, -n / 2 + asym)
        B = point_on_circle(ORIGIN, R, 180 - m / 2)
        D = point_on_circle(ORIGIN, R, 180 + m / 2)
        P = lines_meet(A, B, C, D)
        if not (_between(P, A, B) and _between(P, C, D)):
            raise GeometryError("near points not between P and far points")
        return {"P": P, "A": A, "B": B, "C": C, "D": D}
    T = point_on_circle(ORIGIN, R, n / 2)
    A = point_on_circle(ORIGIN, R, -n / 2)
    B = point_on_circle(ORIGIN, R, -n / 2 - q)
    P = line_intersect(T, T.perp(), A, B - A)
    if not _between(P, A, B):
        raise GeometryError("A not between P and B")
    return {"P": P, "T": T, "A": A, "B": B}


@register
class ExternalAngles(ProblemGenerator):
    name = "external_angles"
    summary = ("Two secants (or a secant and a tangent) from an external point P: "
               "angle P = (far arc - near arc)/2; also find either arc from the angle.")
    tags = ("circle", "angle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "secants", choices=("secants", "tangent"),
                  help="secants: P-A-B and P-C-D; tangent: tangent PT and secant P-A-B"),
        ParamSpec("ask", "choice", "angle", choices=("angle", "far_arc", "near_arc"),
                  help="angle: x = angle P; far_arc / near_arc: x = that arc from angle P and the other arc"),
        ParamSpec("far", "int", 160, 100, 280, 2, help="far arc (BD for secants, TB for tangent), even"),
        ParamSpec("near", "int", 50, 20, 120, 2, help="near arc (AC for secants, TA for tangent), even; far - near >= 40"),
        ParamSpec("q", "int", 100, 30, 200, 2, help="tangent variant: arc AB (= 360 - far - near)"),
        ParamSpec("asym", "int", 0, -60, 60, 2, help="secants: shift of the near arc (side arcs 180-(far+near)/2 -/+ asym >= 30)"),
        ParamSpec("rot", "int", 0, 0, 359, help="rotation of the whole figure (degrees)"),
    )
    PRESETS = {
        "classic": dict(variant="secants", ask="angle", far=160, near=50, asym=0, rot=0),
        "textbook_secants": dict(variant="secants", ask="angle", far=140, near=40, asym=10, rot=0),
        "tangent": dict(variant="tangent", ask="angle", far=200, near=60, q=100, rot=0),
        "find_far_arc": dict(variant="secants", ask="far_arc", far=150, near=50, asym=-6, rot=0),
    }
    GOLDEN = [
        (dict(variant="secants", ask="angle", far=160, near=50, asym=0, q=150, rot=0), 55.0),
        (dict(variant="secants", ask="far_arc", far=160, near=50, asym=0, q=150, rot=0), 160.0),
        (dict(variant="secants", ask="near_arc", far=160, near=50, asym=0, q=150, rot=0), 50.0),
        (dict(variant="tangent", ask="angle", far=200, near=60, q=100, asym=0, rot=0), 70.0),
        (dict(variant="tangent", ask="angle", far=160, near=80, q=120, asym=0, rot=30), 40.0),
    ]

    @staticmethod
    def _valid(variant, m, n, q, asym) -> bool:
        if m - n < 40 or n < 20 or m - n > 140:
            return False
        if variant == "secants":
            s1, s2 = 180 - (m + n) / 2 - asym, 180 - (m + n) / 2 + asym
            if min(s1, s2) < 30:
                return False
        else:
            if q < 30 or m + n + q != 360:
                return False
        try:
            pts = _c8_points(variant, m, n, q, asym)
        except GeometryError:
            return False
        lo = 1.3 if variant == "secants" else 1.4
        return lo * CB_R0 <= pts["P"].norm() <= 2.6 * CB_R0

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        variant = pk("variant", lambda: rng.choice(["secants", "secants", "tangent"]))
        pk("ask", lambda: rng.choice(["angle", "angle", "far_arc", "near_arc"]))
        for _ in range(60):
            if variant == "secants":
                n = pk("near", lambda: _even(rng, 36, 100))
                m = pk("far", lambda: _even(rng, max(120, n + 40), min(220, 300 - n)))
                slack = int(180 - (m + n) / 2 - 30)
                asym = pk("asym", lambda: _even(rng, -slack, slack) if slack >= 0 else 0)
                q = pk("q", lambda: int(180 - (m + n) / 2 - asym))
            else:
                n = pk("near", lambda: _even(rng, 36, 110))
                if "far" in fixed:
                    m = pk("far", lambda: 0)
                    q = pk("q", lambda: 360 - n - m)
                else:
                    q = pk("q", lambda: _even(rng, 40, min(160, 320 - 2 * n)))
                    m = pk("far", lambda: 360 - n - q)
                asym = pk("asym", lambda: 0)
            if self._valid(variant, m, n, q, asym):
                break
        pk("rot", lambda: rng.randrange(0, 360))
        return pk.values

    def build(self, p, rng):
        variant, ask = p["variant"], p["ask"]
        m, n, q, asym = int(p["far"]), int(p["near"]), int(p["q"]), int(p["asym"])
        if variant == "tangent" and "q" in p and m + n + q != 360:
            q = 360 - m - n
        if m % 2 or n % 2:
            raise InvalidParams("arcs must be even")
        if not self._valid(variant, m, n, q, asym):
            raise InvalidParams("invalid arcs / |OP|/R outside [1.3 (1.4 tangent), 2.6] / far - near outside [40, 140]")
        rot = float(p["rot"])
        O, R = ORIGIN, CB_R0
        pts = {k: v.rot(rot) for k, v in _c8_points(variant, m, n, q, asym, R).items()}
        f = Figure()
        for k in (["P", "A", "B", "C", "D"] if variant == "secants" else ["P", "T", "A", "B"]):
            f.pt(k, pts[k])
        f.circle(O, R)
        x = (m - n) / 2.0
        P = pts["P"]
        second = "C" if variant == "secants" else "T"
        f.seg("P", "B")
        if variant == "secants":
            f.seg("P", "D")
            far_start, far_pt = (pts["B"] - O).ang(), "D"
            near_start = (pts["C"] - O).ang()
        else:
            T = pts["T"]
            f.pt("_X", T + (T - P).unit() * (0.45 * R))
            f.seg("P", "_X")
            far_start = (T - O).ang()
            near_start = (pts["A"] - O).ang()
        extra = []
        if variant == "tangent":
            extra.append("{P}{T} is tangent to the circle at {T}.")
        extra.append(label_note("Arc measures are marked next to their arcs."))
        question = random.Random(rng.random()).choice(QUESTIONS_X)
        fa = "{arc}{B}{D}" if variant == "secants" else "{arc}{T}{B}"
        na = "{arc}{A}{C}" if variant == "secants" else "{arc}{T}{A}"
        fa_ref, na_ref = fa.replace("{arc}", "arc "), na.replace("{arc}", "arc ")
        if ask == "angle":
            _arc_label(f, O, R, far_start, m, deg_text(m), ref=fa_ref)
            _arc_label(f, O, R, near_start, n, deg_text(n), inside=True, ref=na_ref)
            f.unknown_angle("P", "A", second, x)
            ans, measured = x, f.ang("A", "P", second)
        elif ask == "far_arc":
            f.angle("P", "A", second, value=x)
            _arc_label(f, O, R, far_start, m, "{x}", role="unknown", ref=fa_ref)
            _arc_label(f, O, R, near_start, n, deg_text(n), inside=True, ref=na_ref)
            ans = 2 * x + n
            measured = _ccw_arc(O, pts["B"], pts[far_pt]) if variant == "secants" else _ccw_arc(O, pts["T"], pts["B"])
        elif ask == "near_arc":
            f.angle("P", "A", second, value=x)
            _arc_label(f, O, R, far_start, m, deg_text(m), ref=fa_ref)
            _arc_label(f, O, R, near_start, n, "{x}", role="unknown", inside=True, ref=na_ref)
            ans = m - 2 * x
            measured = _ccw_arc(O, pts["C"], pts["A"]) if variant == "secants" else _ccw_arc(O, pts["A"], pts["T"])
        else:
            raise InvalidParams(f"unknown ask {ask!r}")
        # worked solution
        if variant == "secants":
            s1 = _cb_t("Join {A}{D}. Inscribed angles: {angle}{B}{A}{D} = ½·" + fa + " and {angle}{A}{D}{C} = ½·" + na + ".")
            s2 = _cb_t("{angle}{B}{A}{D} is the exterior angle of {tri}{P}{A}{D} at {A}, so {angle}{B}{A}{D} = {angle}{A}{P}{C} + {angle}{A}{D}{P}.")
        else:
            s1 = _cb_t("Join {T}{A}. Inscribed angle: {angle}{T}{A}{B} = ½·" + fa + "; tangent–chord angle: {angle}{P}{T}{A} = ½·" + na + ".")
            s2 = _cb_t("{angle}{T}{A}{B} is the exterior angle of {tri}{P}{T}{A} at {A}, so {angle}{T}{A}{B} = {angle}{A}{P}{T} + {angle}{P}{T}{A}.")
        s3 = _cb_t("Hence {angle}{P} = ½(" + fa + " − " + na + ").")
        if ask == "angle":
            steps = [s1, s2, s3, _cb_t("{x} = ½(<m>° − <n>°) = ½·<d>° = <x>°.", m=m, n=n, d=m - n, x=x)]
        elif ask == "far_arc":
            steps = [s1, s2, s3, _cb_t("<y>° = ½({x} − <n>°), so {x} − <n>° = <y2>°.", y=x, n=n, y2=2 * x),
                     _cb_t("{x} = <y2>° + <n>° = <a>°.", y2=2 * x, n=n, a=ans)]
        else:
            steps = [s1, s2, s3, _cb_t("<y>° = ½(<m>° − {x}), so <m>° − {x} = <y2>°.", y=x, m=m, y2=2 * x),
                     _cb_t("{x} = <m>° − <y2>° = <a>°.", m=m, y2=2 * x, a=ans)]
        prob = Problem(self.name, p, f, question, Answer(ans, "deg"), difficulty=self.difficulty)
        prob.extra_text = extra
        prob.solution = steps
        prob.check("answer:formula_vs_coords", ans, measured, 1e-6)
        prob.check("theorem:angle_P", x, f.ang("A", "P", second), 1e-6)
        for pid in (["A", "B", "C", "D"] if variant == "secants" else ["A", "B", "T"]):
            prob.on_circle(pid, O, R)
        prob.collinear("P", "A", "B")
        prob.require("A_between_P_B", _between(P, pts["A"], pts["B"]))
        if variant == "secants":
            prob.collinear("P", "C", "D")
            prob.require("C_between_P_D", _between(P, pts["C"], pts["D"]))
            prob.check("arc:far", m, _ccw_arc(O, pts["B"], pts["D"]), 1e-6)
            prob.check("arc:near", n, _ccw_arc(O, pts["C"], pts["A"]), 1e-6)
        else:
            prob.check("tangent:OT.PT", 0.0, (pts["T"] - O).unit().dot((P - pts["T"]).unit()), 1e-9)
            prob.check("arc:far", m, _ccw_arc(O, pts["T"], pts["B"]), 1e-6)
            prob.check("arc:near", n, _ccw_arc(O, pts["A"], pts["T"]), 1e-6)
        prob.require("P_outside_bound", R + 1e-6 < P.dist(O) <= 2.6 * R + 1e-9, round(P.dist(O) / R, 4))
        return prob


# =============================================================================
# C9  power_of_point
# =============================================================================
def _tangent_table():
    out = []
    for t in range(3, 17):
        for a in range(2, t):
            if (t * t) % a == 0 and 1.2 <= t / a <= 2.5:
                out.append((t, a))
    return out


def _secant_table():
    out = []
    for a in range(2, 11):
        for b in range(2, 13):
            N = a * (a + b)
            for c in range(2, a + b + 1):
                if c == a or N % c or c * c >= N:
                    continue
                d = N // c
                if d - c < 1 or d > 26 or (a + b) / a > 5 or d / c > 5:
                    continue
                out.append((a, b, c, d))
    return out


def _chord_table():
    out = []
    for a in range(2, 13):
        for b in range(2, 13):
            N = a * b
            for c in range(2, 13):
                if c in (a, b) or N % c:
                    continue
                d = N // c
                if d > 16 or not (0.25 <= a / b <= 4 and 0.25 <= c / d <= 4):
                    continue
                out.append((a, b, c, d))
    return out


TANGENT_TABLE = _tangent_table()
SECANT_TABLE = _secant_table()
CHORD_TABLE = _chord_table()


@register
class PowerOfPoint(ProblemGenerator):
    name = "power_of_point"
    summary = ("Power of a point: intersecting chords (AE·EC = BE·ED), two secants (PA·PB = PC·PD), "
               "tangent-secant (PT² = PA·PB); segment, whole, algebraic and quadratic asks.")
    tags = ("circle", "length", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "chords", choices=("chords", "secants", "tangent")),
        ParamSpec("ask", "choice", "segment", choices=("segment", "whole", "algebra", "quadratic", "tangent"),
                  help="chords: segment|whole|algebra; secants: segment|whole|quadratic; "
                       "tangent: segment|whole|tangent|quadratic"),
        ParamSpec("a", "int", 4, 1, 30, help="chords: AE; secants/tangent: PA"),
        ParamSpec("b", "int", 6, 1, 40, help="chords: EC; secants/tangent: AB"),
        ParamSpec("c", "int", 3, 1, 30, help="chords: BE; secants: PC (ignored for tangent)"),
        ParamSpec("t", "int", 6, 1, 30, help="tangent: PT"),
        ParamSpec("phi", "int", 60, 20, 90, help="crossing angle of the chords / angle at P between the lines"),
        ParamSpec("rot", "int", 0, 0, 359, help="rotation of the figure"),
    )
    PRESETS = {
        "chords": dict(variant="chords", ask="segment", a=4, b=6, c=3, phi=45, rot=10),
        "secants": dict(variant="secants", ask="whole", a=4, b=5, c=3, phi=50, rot=0),
        "tangent": dict(variant="tangent", ask="whole", t=6, a=4, phi=40, rot=0),
        "chords_algebra": dict(variant="chords", ask="algebra", a=4, b=6, c=3, phi=45),
        "secant_quadratic": dict(variant="secants", ask="quadratic", a=4, b=5, c=3, phi=50),
    }
    GOLDEN = [
        (dict(variant="chords", ask="segment", a=4, b=6, c=3, t=6, phi=45, rot=10), 8.0),
        (dict(variant="chords", ask="whole", a=4, b=6, c=3, t=6, phi=45, rot=10), 11.0),
        (dict(variant="chords", ask="algebra", a=4, b=6, c=3, t=6, phi=45, rot=10), 4.0),
        (dict(variant="secants", ask="whole", a=4, b=5, c=3, t=6, phi=50, rot=0), 12.0),
        (dict(variant="secants", ask="segment", a=4, b=5, c=3, t=6, phi=50, rot=0), 9.0),
        (dict(variant="secants", ask="quadratic", a=4, b=5, c=3, t=6, phi=50, rot=0), 3.0),
        (dict(variant="tangent", ask="whole", t=6, a=4, b=5, c=3, phi=40, rot=0), 9.0),
        (dict(variant="tangent", ask="segment", t=6, a=4, b=5, c=3, phi=40, rot=0), 5.0),
        (dict(variant="tangent", ask="tangent", t=6, a=4, b=5, c=3, phi=40, rot=0), 6.0),
        (dict(variant="tangent", ask="quadratic", t=6, a=4, b=5, c=3, phi=40, rot=0), 4.0),
        (dict(variant="tangent", ask="tangent", t=6, a=3, b=5, c=3, phi=40, rot=0), math.sqrt(24)),
    ]
    ASKS = {"chords": ("segment", "segment", "whole", "algebra"),
            "secants": ("segment", "segment", "whole", "quadratic"),
            "tangent": ("segment", "whole", "tangent", "quadratic")}

    def _sample_once(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        variant = pk("variant", lambda: rng.choice(["chords", "secants", "tangent"]))
        ask = pk("ask", lambda: rng.choice(self.ASKS.get(variant, ("segment",))))
        if variant == "chords":
            a, b, c, d = rng.choice(CHORD_TABLE)
            pk("a", lambda: a)
            pk("b", lambda: b)
            pk("c", lambda: c)
            pk("t", lambda: 0)
            pk("phi", lambda: rng.randrange(45, 91))
        elif variant == "secants":
            a, b, c, d = rng.choice(SECANT_TABLE)
            pk("a", lambda: a)
            pk("b", lambda: b)
            pk("c", lambda: c)
            pk("t", lambda: 0)
            pk("phi", lambda: rng.randrange(28, 56))
        else:
            if ask == "tangent" and rng.random() < 0.5:
                a, b = rng.randrange(2, 9), rng.randrange(2, 12)
                t = 0
            else:
                t, a = rng.choice(TANGENT_TABLE)
                b = t * t // a - a if (t * t) % a == 0 else 0
            t = pk("t", lambda: t)
            a = pk("a", lambda: a)
            pk("b", lambda: b)
            pk("c", lambda: 0)
            if ask in ("segment", "whole") and a > 0 and (t * t) % a == 0:
                pk.values["b"] = t * t // a - a          # derived (ignored by build); keep the record consistent
            pk("phi", lambda: rng.randrange(30, 61))
        pk("rot", lambda: rng.randrange(0, 360))
        return pk.values

    def sample(self, rng, fixed):
        """Resample (dependent) values until the geometry passes the build constraints."""
        vals = None
        for _ in range(40):
            vals = self._sample_once(rng, fixed)
            try:
                prob = self.build(dict(vals), random.Random(0))
                if not verify_problem(prob, Style()):
                    return vals
            except (InvalidParams, GeometryError, ZeroDivisionError, ValueError):
                continue
        return vals

    # ---- build ----------------------------------------------------------------
    def build(self, p, rng):
        variant, ask = p["variant"], p["ask"]
        if ask not in self.ASKS.get(variant, ()):
            raise InvalidParams(f"ask {ask!r} not available for variant {variant!r}")
        phi, rot = float(p["phi"]), float(p["rot"])
        question_x = random.Random(rng.random()).choice(QUESTIONS_X)
        if variant == "chords":
            prob = self._chords(p, ask, phi, rot, question_x)
        elif variant == "secants":
            prob = self._secants(p, ask, phi, rot, question_x)
        else:
            prob = self._tangent(p, ask, phi, rot, question_x)
        return prob

    def _chords(self, p, ask, phi, rot, qx):
        a, b, c = int(p["a"]), int(p["b"]), int(p["c"])
        if min(a, b, c) < 1 or phi < 35 or phi > 90:
            raise InvalidParams("chords need positive lengths and crossing angle in [35, 90]")
        d = Fraction(a * b, c)
        if not (0.25 <= a / b <= 4 and 0.25 <= c / float(d) <= 4):
            raise InvalidParams("segment ratios outside [1/4, 4]")
        if ask == "algebra" and (d == a or d < 0.4 * max(a, b, c)):
            raise InvalidParams("algebra needs ED != AE and ED long enough for its 'x ± k' label")
        u, w = vdir(rot), vdir(rot + phi)
        E = ORIGIN
        f = Figure()
        A = f.pt("A", E + u * a)
        C = f.pt("C", E - u * b)
        B = f.pt("B", E + w * c)
        D = f.pt("D", E - w * float(d))
        f.pt("E", E)
        O = circumcenter(A, B, C)
        R = O.dist(A)
        if min(dist_point_line(O, A, C), dist_point_line(O, B, D)) < 0.15 * R:
            raise InvalidParams("chord too close to a diameter (crowded vertex labels)")
        f.circle(O, R)
        f.seg("A", "C")
        f.seg("B", "D")
        # labels in the four distinct wedges at E (right side of each outward segment)
        dv = float(d)
        if ask == "segment":
            f.length("E", "A", value=a, side=-1)
            f.length("E", "C", value=b, side=-1)
            f.length("E", "B", value=c, side=-1)
            f.length("E", "D", "{x}", value=dv, role="unknown", side=-1)
            ans_q, measured, q = d, f.dist("E", "D"), qx
            steps = [
                _cb_t("By the intersecting chords theorem, {A}{E}·{E}{C} = {B}{E}·{E}{D}."),
                _cb_t("<a> × <b> = <c> × {x}, so <c>{x} = <N>.", a=a, b=b, c=c, N=a * b),
                _cb_t("{x} = <N>/<c> = <d>.", N=a * b, c=c, d=_frac_txt(d)),
            ]
        elif ask == "whole":
            f.length("E", "A", value=a, side=-1)
            f.length("E", "C", value=b, side=-1)
            f.length("E", "B", value=c, side=-1)
            ans_q, measured, q = c + d, f.dist("B", "D"), "**Find the length of {B}{D}**"
            steps = [
                _cb_t("By the intersecting chords theorem, {A}{E}·{E}{C} = {B}{E}·{E}{D}."),
                _cb_t("<a> × <b> = <c> × {E}{D}, so {E}{D} = <N>/<c> = <d>.", a=a, b=b, c=c, N=a * b, d=_frac_txt(d)),
                _cb_t("{B}{D} = {B}{E} + {E}{D} = <c> + <d> = <s>.", c=c, d=_frac_txt(d), s=_frac_txt(c + d)),
            ]
        else:  # algebra: AE = x, ED = x + k (or x - k)
            if d.denominator != 1:
                raise InvalidParams("algebra variant needs integer ED")
            k = int(d) - a
            sgn = "+" if k > 0 else "−"
            f.length("E", "A", "{x}", value=a, role="unknown", side=-1)
            f.length("E", "C", value=b, side=-1)
            f.length("E", "B", value=c, side=-1)
            f.length("E", "D", f"{{x}} {sgn} {abs(k)}", value=dv, side=-1)
            ans_q, measured, q = Fraction(a), f.dist("E", "A"), qx
            steps = [
                _cb_t("By the intersecting chords theorem, {A}{E}·{E}{C} = {B}{E}·{E}{D}."),
                _cb_t("<b>{x} = <c>({x} " + sgn + " <k>) = <c>{x} " + sgn + " <ck>.", b=b, c=c, k=abs(k), ck=abs(c * k)),
                _cb_t("<bc>{x} = <ck2>, so {x} = <x>.", bc=b - c, ck2=c * k, x=a),
                _cb_t("Check: <x> × <b> = <p1> and <c> × <e> = <p1>.", x=a, b=b, c=c, e=int(d), p1=a * b),
            ]
        s_min = 9.5 / (2.0 * R)
        anchors = []
        for lm in f.lengths:
            a_, b_ = f.P(lm.a), f.P(lm.b)
            t_ = (b_ - a_).unit()
            anchors.append(a_.lerp(b_, 0.5) + t_.perp() * (lm.side * 0.35 / s_min))
        _crossing_label(f, "E", "ABCD", R, (), anchors)
        ans = float(ans_q)
        prob = Problem(self.name, p, f, q, Answer(ans, "len", exact=_exact_len(ans_q)),
                       difficulty=self.difficulty)
        prob.solution = steps
        prob.extra_text = ["Chords {A}{C} and {B}{D} intersect at {E}."]
        prob.check("answer:formula_vs_coords", ans, measured, 1e-9, rel=True)
        for pid in "ABCD":
            prob.on_circle(pid, O, R)
        pw = R * R - O.dist(E) ** 2
        prob.check("power:AE.EC", pw, f.dist("A", "E") * f.dist("E", "C"), 1e-9, rel=True)
        prob.check("power:BE.ED", pw, f.dist("B", "E") * f.dist("E", "D"), 1e-9, rel=True)
        prob.require("crossing_angle>=35", f.ang("A", "E", "B") >= 35 - 1e-9 and f.ang("B", "E", "C") >= 35 - 1e-9)
        return prob

    def _secants(self, p, ask, phi, rot, qx):
        a, b, c = int(p["a"]), int(p["b"]), int(p["c"])
        if min(a, b, c) < 1 or not (25 <= phi <= 70):
            raise InvalidParams("secants need positive lengths and angle at P in [25, 70]")
        N = a * (a + b)
        d = Fraction(N, c)
        if c * c >= N or c == a:
            raise InvalidParams("need PC < PD and PC != PA")
        e = d - c
        if e < Fraction(4, 5) or e < d / 5 or Fraction(b, a + b) < Fraction(1, 5):
            raise InvalidParams("CD or AB too short to label")
        u, w = vdir(rot), vdir(rot + phi)
        P = ORIGIN
        f = Figure()
        f.pt("P", P)
        A = f.pt("A", P + u * a)
        f.pt("B", P + u * (a + b))
        C = f.pt("C", P + w * c)
        f.pt("D", P + w * float(d))
        O = circumcenter(A, f.P("B"), C)
        R = O.dist(A)
        if O.dist(P) > 2.6 * R:
            raise InvalidParams("P too far from the circle (d/R > 2.6)")
        if min(dist_point_line(O, P, A), dist_point_line(O, P, C)) < 0.3 * R:
            raise InvalidParams("secant too close to a diameter (crowded vertex labels)")
        f.circle(O, R)
        f.seg("P", "B")
        f.seg("P", "D")
        # side=0: the core puts each label on the side away from the drawing's centroid, which lies
        # inside the angle at P, i.e. on the OUTER side of both lines.  (A forced side=+-1 is read in
        # canvas coordinates and flips under --reflect, which moved every label into the narrow
        # angle at P where PA / PC labels became ambiguous.)
        s1, s2 = 0, 0
        steps0 = _cb_t("Secant–secant theorem: {P}{A}·{P}{B} = {P}{C}·{P}{D}.")
        if ask == "segment":
            f.length("P", "A", value=a, side=s1)
            f.length("A", "B", value=b, side=s1)
            f.length("P", "C", value=c, side=s2)
            f.length("C", "D", "{x}", value=float(e), role="unknown", side=s2)
            ans_q, measured, q = e, f.dist("C", "D"), qx
            steps = [steps0,
                     _cb_t("{P}{B} = <a> + <b> = <ab>, so <a> × <ab> = <c>·{P}{D}, i.e. {P}{D} = <N>/<c> = <d>.",
                        a=a, b=b, ab=a + b, c=c, N=N, d=_frac_txt(d)),
                     _cb_t("{x} = {C}{D} = {P}{D} − {P}{C} = <d> − <c> = <e>.", d=_frac_txt(d), c=c, e=_frac_txt(e))]
        elif ask == "whole":
            f.length("P", "A", value=a, side=s1)
            f.length("A", "B", value=b, side=s1)
            f.length("P", "C", value=c, side=s2)
            ans_q, measured, q = d, f.dist("P", "D"), "**Find the length of {P}{D}**"
            steps = [steps0,
                     _cb_t("{P}{B} = {P}{A} + {A}{B} = <a> + <b> = <ab>.", a=a, b=b, ab=a + b),
                     _cb_t("<a> × <ab> = <c> × {P}{D}, so {P}{D} = <N>/<c> = <d>.", a=a, ab=a + b, c=c, N=N, d=_frac_txt(d))]
        else:  # quadratic: PC = x, CD = e given
            if d.denominator != 1:
                raise InvalidParams("quadratic ask needs integer PD")
            e_i = int(e)
            f.length("P", "A", value=a, side=s1)
            f.length("A", "B", value=b, side=s1)
            f.length("P", "C", "{x}", value=c, role="unknown", side=s2)
            f.length("C", "D", value=e_i, side=s2)
            ans_q, measured, q = Fraction(c), f.dist("P", "C"), qx
            steps = [steps0,
                     _cb_t("{x}({x} + <e>) = <a> × <ab> = <N>.", e=e_i, a=a, ab=a + b, N=N),
                     _cb_t("{x}^{2} + <e>{x} − <N> = 0, i.e. ({x} − <c>)({x} + <d>) = 0.", e=e_i, N=N, c=c, d=int(d)),
                     _cb_t("Lengths are positive, so {x} = <c>.", c=c)]
        ans = float(ans_q)
        prob = Problem(self.name, p, f, q, Answer(ans, "len", exact=_exact_len(ans_q)),
                       difficulty=self.difficulty)
        prob.solution = steps
        prob.check("answer:formula_vs_coords", ans, measured, 1e-9, rel=True)
        for pid in "ABCD":
            prob.on_circle(pid, O, R)
        pw = O.dist(P) ** 2 - R * R
        prob.check("power:PA.PB", pw, f.dist("P", "A") * f.dist("P", "B"), 1e-9, rel=True)
        prob.check("power:PC.PD", pw, f.dist("P", "C") * f.dist("P", "D"), 1e-9, rel=True)
        prob.require("angle_P>=25", f.ang("A", "P", "C") >= 25 - 1e-9)
        prob.require("A_between", _between(P, A, f.P("B")) and _between(P, C, f.P("D")))
        return prob

    def _tangent(self, p, ask, phi, rot, qx):
        if not (25 <= phi <= 70):
            raise InvalidParams("angle at P must be in [25, 70]")
        t_i, a_i, b_i = int(p["t"]), int(p["a"]), int(p["b"])
        if ask in ("segment", "whole"):
            if t_i < 2 or a_i < 1 or a_i >= t_i:
                raise InvalidParams("need 0 < PA < PT")
            t, a = Fraction(t_i), Fraction(a_i)
            pb = t * t / a
        elif ask == "tangent":
            if a_i < 1 or b_i < 1:
                raise InvalidParams("need PA, AB > 0")
            a, pb = Fraction(a_i), Fraction(a_i + b_i)
            t = None
        else:  # quadratic: PT = t, AB = b given -> PA
            if t_i < 2 or b_i < 1:
                raise InvalidParams("need PT, AB > 0")
            disc = b_i * b_i + 4 * t_i * t_i
            r = math.isqrt(disc)
            if r * r != disc or (r - b_i) % 2:
                raise InvalidParams("quadratic ask needs an integer root")
            a = Fraction(r - b_i, 2)
            pb = a + b_i
            t = Fraction(t_i)
        ab = pb - a
        if ab <= 0 or float(pb / a) > 7 or ab < pb / 4:
            raise InvalidParams("bad secant proportions (AB must be at least PB/4)")
        N = a * pb                          # power = PT^2
        t_val = math.sqrt(float(N))
        u, w = vdir(rot), vdir(rot + phi)
        P = ORIGIN
        f = Figure()
        f.pt("P", P)
        A = f.pt("A", P + u * float(a))
        B = f.pt("B", P + u * float(pb))
        T = f.pt("T", P + w * t_val)
        O = circumcenter(A, B, T)
        R = O.dist(A)
        if O.dist(P) > 2.6 * R:
            raise InvalidParams("P too far from the circle (d/R > 2.6)")
        if dist_point_line(O, P, A) < 0.3 * R:
            raise InvalidParams("secant too close to a diameter (crowded vertex labels)")
        f.pt("_X", T + w * (0.3 * t_val))
        f.circle(O, R)
        f.seg("P", "B")
        f.seg("P", "_X")
        s1, s2 = 0, 0           # outer sides via the core default (reflection-safe; see _secants)
        th = _cb_t("Tangent–secant theorem: {P}{T}^{2} = {P}{A}·{P}{B}.")
        extra = ["{P}{T} is tangent to the circle at {T}."]
        if ask == "segment":
            f.length("P", "T", value=float(t), side=s2)
            f.length("P", "A", value=float(a), side=s1)
            f.length("A", "B", "{x}", value=float(ab), role="unknown", side=s1)
            ans, measured, q, ex = float(ab), f.dist("A", "B"), qx, _exact_len(ab)
            steps = [th, _cb_t("<t>^{2} = <a>·{P}{B}, so {P}{B} = <N>/<a> = <pb>.", t=int(t), a=_frac_txt(a), N=_frac_txt(N), pb=_frac_txt(pb)),
                     _cb_t("{x} = {A}{B} = {P}{B} − {P}{A} = <pb> − <a> = <ab>.", pb=_frac_txt(pb), a=_frac_txt(a), ab=_frac_txt(ab))]
        elif ask == "whole":
            f.length("P", "T", value=float(t), side=s2)
            f.length("P", "A", value=float(a), side=s1)
            ans, measured, q, ex = float(pb), f.dist("P", "B"), "**Find the length of {P}{B}**", _exact_len(pb)
            steps = [th, _cb_t("<t>^{2} = <a> × {P}{B}", t=int(t), a=_frac_txt(a)),
                     _cb_t("{P}{B} = <N>/<a> = <pb>.", N=_frac_txt(N), a=_frac_txt(a), pb=_frac_txt(pb))]
        elif ask == "tangent":
            f.length("P", "T", "{x}", value=t_val, role="unknown", side=s2)
            f.length("P", "A", value=float(a), side=s1)
            f.length("A", "B", value=float(ab), side=s1)
            if N.denominator != 1:
                raise InvalidParams("need integer power")
            ex = Exact.sqrt(int(N))
            ans, measured, q = ex.value, f.dist("P", "T"), qx
            steps = [th, _cb_t("{P}{B} = <a> + <b> = <pb>.", a=_frac_txt(a), b=_frac_txt(ab), pb=_frac_txt(pb)),
                     _cb_t("{x}^{2} = <a> × <pb> = <N>.", a=_frac_txt(a), pb=_frac_txt(pb), N=_frac_txt(N)),
                     _cb_t("{x} = {sq}<N> = <r>.", N=_frac_txt(N), r=ex.display())]
        else:
            f.length("P", "T", value=float(t), side=s2)
            f.length("P", "A", "{x}", value=float(a), role="unknown", side=s1)
            f.length("A", "B", value=b_i, side=s1)
            ans, measured, q, ex = float(a), f.dist("P", "A"), qx, _exact_len(a)
            steps = [th, _cb_t("<t>^{2} = {x}({x} + <b>), i.e. {x}^{2} + <b>{x} − <N> = 0.", t=int(t), b=b_i, N=_frac_txt(N)),
                     _cb_t("({x} − <a>)({x} + <pb>) = 0.", a=_frac_txt(a), pb=_frac_txt(pb)),
                     _cb_t("Lengths are positive, so {x} = <a>.", a=_frac_txt(a))]
        prob = Problem(self.name, p, f, q, Answer(ans, "len", exact=ex), difficulty=self.difficulty)
        prob.solution = steps
        prob.extra_text = extra
        prob.check("answer:formula_vs_coords", ans, measured, 1e-9, rel=True)
        for pid in "ABT":
            prob.on_circle(pid, O, R)
        prob.check("tangent:OT.PT", 0.0, (T - O).unit().dot(w), 1e-9)
        pw = O.dist(P) ** 2 - R * R
        prob.check("power:PT^2", pw, f.dist("P", "T") ** 2, 1e-9, rel=True)
        prob.check("power:PA.PB", pw, f.dist("P", "A") * f.dist("P", "B"), 1e-9, rel=True)
        prob.require("A_between", _between(P, A, B))
        return prob


# =============================================================================
# C10 chord_arc_sector
# =============================================================================
CHORD_TRIPLES = ((5, 3, 4), (5, 4, 3), (10, 6, 8), (10, 8, 6), (13, 5, 12), (17, 8, 15), (25, 7, 24),
                 (15, 9, 12), (26, 10, 24), (29, 20, 21), (29, 21, 20), (25, 15, 20), (25, 20, 15),
                 (37, 12, 35), (41, 9, 40), (20, 12, 16), (13, 12, 5))
NICE_THETA = (30, 45, 60, 72, 90, 120, 135, 150)


def _sin_exact(theta: int) -> Exact:
    """sin(theta) for theta in {30,45,60,90,120,135,150} as an Exact."""
    tab = {30: Exact.q(Fraction(1, 2)), 150: Exact.q(Fraction(1, 2)), 45: Exact.sqrt(2, Fraction(1, 2)),
           135: Exact.sqrt(2, Fraction(1, 2)), 60: Exact.sqrt(3, Fraction(1, 2)), 120: Exact.sqrt(3, Fraction(1, 2)),
           90: Exact.q(1)}
    if theta not in tab:
        raise InvalidParams(f"no exact sine for {theta}")
    return tab[theta]


def _chord_exact(r: int, theta: int) -> Exact:
    """2 r sin(theta/2) exactly."""
    tab = {60: Exact.q(r), 90: Exact.sqrt(2, r), 120: Exact.sqrt(3, r), 180: Exact.q(2 * r),
           30: Exact.sqrt(6, Fraction(r, 2)) - Exact.sqrt(2, Fraction(r, 2)),
           150: Exact.sqrt(6, Fraction(r, 2)) + Exact.sqrt(2, Fraction(r, 2))}
    if theta not in tab:
        raise InvalidParams(f"no exact chord for {theta}")
    return tab[theta]


@register
class ChordArcSector(ProblemGenerator):
    name = "chord_arc_sector"
    summary = ("Chord / arc / sector measurement: chord distance from the centre, arc length, sector area, "
               "segment area and chord from the central angle (exact answers).")
    tags = ("circle", "length", "area", "easy")
    difficulty = "easy"
    MODE_ASKS = {
        "chord_distance": ("chord", "radius", "distance"),
        "arc_length": ("length", "length", "angle", "radius"),
        "sector_area": ("area", "area", "angle", "radius"),
        "segment_area": ("area", "area", "major"),
        "chord_from_angle": ("chord", "chord", "radius"),
    }
    PARAMS = (
        ParamSpec("mode", "choice", "chord_distance",
                  choices=("chord_distance", "arc_length", "sector_area", "segment_area", "chord_from_angle")),
        ParamSpec("ask", "choice", "chord",
                  choices=("chord", "radius", "distance", "length", "angle", "area", "major"),
                  help="chord_distance: chord|radius|distance; arc_length: length|angle|radius; "
                       "sector_area: area|angle|radius; segment_area: area|major; chord_from_angle: chord|radius"),
        ParamSpec("r", "int", 5, 2, 50, help="radius (ignored when it is the unknown of chord_distance)"),
        ParamSpec("d", "int", 3, 1, 45, help="chord_distance: distance OM from the centre to the chord"),
        ParamSpec("chord", "int", 8, 2, 90, help="chord length AB (chord_distance / chord_from_angle radius ask)"),
        ParamSpec("theta", "int", 120, 20, 330, help="central angle AOB in degrees (> 180: major sector)"),
        ParamSpec("nice", "bool", True, help="chord_distance: use Pythagorean triples (integer answers)"),
        ParamSpec("show_circle", "bool", True, help="arc/sector modes: draw the rest of the circle dashed"),
        ParamSpec("rot", "int", 0, 0, 359, help="orientation of the figure"),
    )
    PRESETS = {
        "chord_5_3": dict(mode="chord_distance", ask="chord", r=5, d=3, chord=8, rot=0),
        "radius_24_5": dict(mode="chord_distance", ask="radius", r=13, d=5, chord=24, rot=0),
        "arc_120_6": dict(mode="arc_length", ask="length", r=6, theta=120, rot=0),
        "sector_90_4": dict(mode="sector_area", ask="area", r=4, theta=90, rot=0),
        "segment_90_4": dict(mode="segment_area", ask="area", r=4, theta=90, rot=0),
        "chord_120_4": dict(mode="chord_from_angle", ask="chord", r=4, theta=120, rot=0),
    }
    GOLDEN = [
        (dict(mode="chord_distance", ask="chord", r=5, d=3, chord=0, theta=90, nice=True, show_circle=True, rot=0), 8.0),
        (dict(mode="chord_distance", ask="radius", r=0, d=5, chord=24, theta=90, nice=True, show_circle=True, rot=0), 13.0),
        (dict(mode="chord_distance", ask="distance", r=17, d=0, chord=30, theta=90, nice=True, show_circle=True, rot=0), 8.0),
        (dict(mode="chord_distance", ask="chord", r=6, d=4, chord=0, theta=90, nice=False, show_circle=True, rot=0), 4 * math.sqrt(5)),
        (dict(mode="arc_length", ask="length", r=6, d=1, chord=2, theta=120, nice=True, show_circle=True, rot=0), 4 * math.pi),
        (dict(mode="arc_length", ask="angle", r=6, d=1, chord=2, theta=120, nice=True, show_circle=True, rot=0), 120.0),
        (dict(mode="arc_length", ask="radius", r=6, d=1, chord=2, theta=120, nice=True, show_circle=True, rot=0), 6.0),
        (dict(mode="sector_area", ask="area", r=4, d=1, chord=2, theta=90, nice=True, show_circle=True, rot=0), 4 * math.pi),
        (dict(mode="sector_area", ask="area", r=6, d=1, chord=2, theta=240, nice=True, show_circle=True, rot=0), 24 * math.pi),
        (dict(mode="segment_area", ask="area", r=4, d=1, chord=2, theta=90, nice=True, show_circle=True, rot=0), 4 * math.pi - 8),
        (dict(mode="segment_area", ask="area", r=6, d=1, chord=2, theta=60, nice=True, show_circle=True, rot=0), 6 * math.pi - 9 * math.sqrt(3)),
        (dict(mode="segment_area", ask="major", r=4, d=1, chord=2, theta=90, nice=True, show_circle=True, rot=0), 12 * math.pi + 8),
        (dict(mode="chord_from_angle", ask="chord", r=4, d=1, chord=2, theta=120, nice=True, show_circle=True, rot=0), 4 * math.sqrt(3)),
        (dict(mode="chord_from_angle", ask="chord", r=4, d=1, chord=2, theta=30, nice=True, show_circle=True, rot=0), 2 * (math.sqrt(6) - math.sqrt(2))),
        (dict(mode="chord_from_angle", ask="radius", r=1, d=1, chord=10, theta=90, nice=True, show_circle=True, rot=0), 5 * math.sqrt(2)),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        mode = pk("mode", lambda: rng.choice(list(self.MODE_ASKS)))
        ask = pk("ask", lambda: rng.choice(self.MODE_ASKS.get(mode, ("chord",))))
        nice = pk("nice", lambda: rng.random() < 0.75)
        pk("show_circle", lambda: rng.random() < 0.7)
        pk("rot", lambda: rng.choice([0, 0, 0, 90, 180, 270, rng.randrange(0, 360)]))
        if mode == "chord_distance":
            if nice:
                R, Dd, H = rng.choice([t for t in CHORD_TRIPLES if 0.2 <= t[1] / t[0] <= 0.75])
                k = rng.choice([1, 1, 2]) if R <= 15 else 1
                r, d, L = R * k, Dd * k, 2 * H * k
            else:
                if ask == "radius":
                    L = _even(rng, 4, 24)
                    d = rng.randrange(max(1, L // 6), max(2, L // 2 + 1))
                    r = 0
                elif ask == "distance":
                    r = rng.randrange(4, 16)
                    L = _even(rng, max(2, int(1.35 * r)), int(1.9 * r))
                    d = 0
                else:
                    r = rng.randrange(4, 16)
                    d = rng.randrange(max(1, math.ceil(0.2 * r)), int(0.75 * r) + 1)
                    L = 0
            pk("r", lambda: r)
            pk("d", lambda: d)
            pk("chord", lambda: L)
            pk("theta", lambda: 90)
        else:
            if mode == "segment_area":
                th = rng.choice([60, 90, 120, 120, 150, 135])
            elif mode == "chord_from_angle":
                th = rng.choice([60, 90, 120]) if ask == "radius" else rng.choice([30, 60, 90, 120, 150])
            else:
                u = rng.random()
                th = rng.choice(NICE_THETA) if u < 0.75 else (rng.choice([210, 225, 240, 270, 300]) if u < 0.87
                                                             else rng.randrange(20, 170, 5))
            pk("theta", lambda: th)
            pk("r", lambda: rng.randrange(2, 16))
            pk("d", lambda: 0)
            pk("chord", lambda: rng.randrange(2, 21) if mode == "chord_from_angle" else 0)
        return pk.values

    def build(self, p, rng):
        mode, ask = p["mode"], p["ask"]
        if ask not in self.MODE_ASKS.get(mode, ()):
            raise InvalidParams(f"ask {ask!r} not available for mode {mode!r}")
        if mode == "chord_distance":
            return self._chord_distance(p, ask, rng)
        return self._sector_like(p, mode, ask, rng)

    # ---- chord distance -------------------------------------------------------
    def _chord_distance(self, p, ask, rng):
        r, d, L = int(p["r"]), int(p["d"]), int(p["chord"])
        # the asked quantity is derived from the other two (its parameter is ignored)
        if ask == "chord":
            if not (0 < d < r):
                raise InvalidParams("need 0 < d < r")
            h2 = Fraction(r * r - d * d)
            ex = Exact.sqrt(int(4 * h2))
            rr, dd = float(r), float(d)
        elif ask == "radius":
            if L < 2 or L % 2 or d < 1:
                raise InvalidParams("need even chord and d >= 1")
            h2 = Fraction(L * L, 4)
            ex = Exact.sqrt(int(h2 + d * d))
            rr, dd = ex.value, float(d)
        else:
            if L < 2 or L % 2 or not (L < 2 * r):
                raise InvalidParams("need even chord < 2r")
            h2 = Fraction(L * L, 4)
            ex = Exact.sqrt(int(r * r - h2))
            rr, dd = float(r), ex.value
        h = math.sqrt(float(h2))
        if not (0.15 <= dd / rr <= 0.75):
            raise InvalidParams("d/r outside [0.15, 0.75]")
        rot = float(p["rot"])
        f = Figure()
        O = f.pt("O", ORIGIN, dot=True)
        A = f.pt("A", V(-h, -dd).rot(rot))
        B = f.pt("B", V(h, -dd).rot(rot))
        M = f.pt("M", V(0, -dd).rot(rot))
        f.circle(O, rr)
        f.seg("A", "B")
        f.seg("O", "M")
        f.seg("O", "B")
        f.right("M", "O", "B")
        chord_val = 2 * h
        q = random.Random(rng.random()).choice(QUESTIONS_X)
        extra = ["{O} is the centre of the circle."]
        if ask == "chord":
            f.length("O", "B", value=r)
            f.length("O", "M", value=d)
            # a length label on AB would sit on M's letter; the chord is named in the question
            q = random.Random(rng.random()).choice(("**Find the length of chord {A}{B}**", "**Find {A}{B}**"))
            ans, measured = ex.value, f.dist("A", "B")
            steps = [
                _cb_t("The perpendicular from the centre bisects the chord, so {A}{M} = {M}{B} = ½·{A}{B}."),
                _cb_t("In right {tri}{O}{M}{B}: {M}{B}^{2} = {O}{B}^{2} − {O}{M}^{2} = <r2> − <d2> = <h2>.",
                   r2=r * r, d2=d * d, h2=_frac_txt(h2)),
                _cb_t("{M}{B} = {sq}<h2> = <hb>.", h2=_frac_txt(h2), hb=Exact.sqrt(int(h2)).display()),
                _cb_t("{A}{B} = 2·{M}{B} = <x>.", x=ex.display()),
            ]
        elif ask == "radius":
            f.length("O", "B", "{x}", value=rr, role="unknown")
            f.length("O", "M", value=d)
            f.length("A", "B", value=float(L), side=+1)      # drawn toward O, clear of M
            ans, measured = ex.value, f.dist("O", "B")
            steps = [
                _cb_t("The perpendicular from the centre bisects the chord: {M}{B} = <L>/2 = <h>.", L=L, h=L // 2),
                _cb_t("In right {tri}{O}{M}{B}: {x}^{2} = {O}{M}^{2} + {M}{B}^{2} = <d2> + <h2> = <s>.",
                   d2=d * d, h2=_frac_txt(h2), s=_frac_txt(h2 + d * d)),
                _cb_t("{x} = {sq}<s> = <x>.", s=_frac_txt(h2 + d * d), x=ex.display()),
            ]
        else:
            f.length("O", "B", value=r)
            f.length("O", "M", "{x}", value=dd, role="unknown")
            f.length("A", "B", value=float(L), side=+1)      # drawn toward O, clear of M
            ans, measured = ex.value, f.dist("O", "M")
            steps = [
                _cb_t("The perpendicular from the centre bisects the chord: {M}{B} = <L>/2 = <h>.", L=L, h=L // 2),
                _cb_t("In right {tri}{O}{M}{B}: {x}^{2} = {O}{B}^{2} − {M}{B}^{2} = <r2> − <h2> = <s>.",
                   r2=r * r, h2=_frac_txt(h2), s=_frac_txt(r * r - h2)),
                _cb_t("{x} = {sq}<s> = <x>.", s=_frac_txt(r * r - h2), x=ex.display()),
            ]
        prob = Problem(self.name, p, f, q, Answer(ans, "len", exact=ex), difficulty=self.difficulty)
        prob.extra_text = extra
        prob.solution = steps
        prob.check("answer:formula_vs_coords", ans, measured, 1e-9, rel=True)
        prob.on_circle("A", O, rr)
        prob.on_circle("B", O, rr)
        prob.check("M_midpoint", 0.0, M.dist(A.lerp(B, 0.5)), 1e-9)
        prob.check("OM_perp_AB", 0.0, (M - O).unit().dot((B - A).unit()), 1e-9)
        return prob

    # ---- arc length / sector / segment / chord from angle -----------------------
    def _sector_like(self, p, mode, ask, rng):
        theta, rot = int(p["theta"]), float(p["rot"])
        r_i, L_i = int(p["r"]), int(p["chord"])
        if not (20 <= theta <= 330) or theta == 180:
            raise InvalidParams("theta must be in [20, 330] and != 180")
        if mode in ("segment_area", "chord_from_angle") and theta > 180:
            raise InvalidParams("segment / chord modes need theta < 180")
        if mode == "chord_from_angle" and ask == "radius":
            if theta not in (60, 90, 120) or L_i < 2:
                raise InvalidParams("radius from chord needs theta in {60, 90, 120}")
            rex = {60: Exact.q(L_i), 90: Exact.sqrt(2, Fraction(L_i, 2)), 120: Exact.sqrt(3, Fraction(L_i, 3))}[theta]
            r = rex.value
        else:
            if r_i < 1:
                raise InvalidParams("radius must be positive")
            r = float(r_i)
        th_rad = math.radians(theta)
        start = 90.0 - theta / 2.0 + rot
        O = ORIGIN
        f = Figure()
        f.pt("O", O, dot=True)
        A = f.pt("A", point_on_circle(O, r, start))
        B = f.pt("B", point_on_circle(O, r, start + theta))
        f.seg("O", "A")
        f.seg("O", "B")
        reflex = theta > 180
        q = random.Random(rng.random()).choice(QUESTIONS_X)
        extra = ["{O} is the centre of the circle."]
        steps: list = []
        measured = None
        if mode in ("arc_length", "sector_area"):
            f.arc(O, r, start, theta)
            if p["show_circle"]:
                f.arc(O, r, start + theta, 360 - theta, style="dashed")
            arc_len = Exact.pi(Fraction(theta * r_i, 180)) if r_i >= 1 else None
            area = Exact.pi(Fraction(theta * r_i * r_i, 360))
            sector = Region(loop_sector(O, r, start, theta))
            if mode == "sector_area":
                f.shade(sector)
            kind = "major sector" if reflex else "sector"
            if ask == "angle":
                f.unknown_angle("O", "A", "B", float(theta), reflex=reflex)
            else:
                f.angle("O", "A", "B", value=float(theta), reflex=reflex)
            if ask == "radius":
                f.length("O", "A", "{x}", value=r, role="unknown")
            else:
                f.length("O", "A", value=r)
            if mode == "arc_length":
                if ask == "length":
                    _arc_label(f, O, r, start, theta, "{x}", role="unknown", ref="the length of arc {A}{B}")
                    q = random.Random(rng.random()).choice(QUESTIONS_X + ("**Find the arc length *{x}***",))
                    ans, ex, unit = arc_len.value, arc_len, "len"
                    measured = r * math.radians(_ccw_arc(O, A, B))
                    steps = [_cb_t("Arc length = (θ/360°) × 2{pi}r."),
                             _cb_t("{x} = (<th>/360) × 2{pi} × <r> = <v>.", th=theta, r=r_i, v=arc_len.display()),
                             _cb_t("{x} ≈ <a>.", a=fmt_num(arc_len.value))]
                    extra.append("Leave your answer in terms of {pi}.")
                else:
                    _arc_label(f, O, r, start, theta, arc_len.display(), ref="the length of arc {A}{B}")
                    extra.append(label_note("The arc {A}{B} is marked with its length."))
                    if ask == "angle":
                        ans, ex, unit = float(theta), None, "deg"
                        measured = _ccw_arc(O, A, B)
                        steps = [_cb_t("Arc length = ({x}/360°) × 2{pi}r."),
                                 _cb_t("<L> = ({x}/360) × 2{pi} × <r> = <c>{pi}·{x}/360.", L=arc_len.display(), r=r_i, c=2 * r_i),
                                 _cb_t("{x} = 360 × <L> / (<c>{pi}) = <x>°.", L=arc_len.display(), c=2 * r_i, x=theta)]
                    else:
                        ans, ex, unit = r, None, "len"
                        measured = f.dist("O", "A")
                        steps = [_cb_t("Arc length = (θ/360°) × 2{pi}{x}."),
                                 _cb_t("<L> = (<th>/360) × 2{pi}{x} = <k>.", L=arc_len.display(), th=theta,
                                    k=_pi_x_coef(Fraction(theta, 180))),
                                 _cb_t("{x} = <r>.", r=r_i)]
            else:
                if ask == "area":
                    q = random.Random(rng.random()).choice(("**Find the area of the shaded " + kind + "**",
                                                            "**Find the shaded area**"))
                    ans, ex, unit = area.value, area, "area"
                    measured = sector.area()
                    steps = [_cb_t("Sector area = (θ/360°) × {pi}r^{2}."),
                             _cb_t("Area = (<th>/360) × {pi} × <r>^{2} = <v>.", th=theta, r=r_i, v=area.display()),
                             _cb_t("Area ≈ <a>.", a=fmt_num(area.value))]
                    extra.append("Leave your answer in terms of {pi}.")
                else:
                    mid_ang = start + theta / 2.0
                    f.label(O + vdir(mid_ang) * (0.55 * r), "Area = " + area.display(), dir=None,
                            ref="the area of the shaded " + kind)
                    if ask == "angle":
                        ans, ex, unit = float(theta), None, "deg"
                        measured = sector.area() * 360.0 / (math.pi * r * r)
                        steps = [_cb_t("Sector area = ({x}/360°) × {pi}r^{2}."),
                                 _cb_t("<A> = ({x}/360) × {pi} × <r2>.", A=area.display(), r2=r_i * r_i),
                                 _cb_t("{x} = 360 × <A> / (<r2>{pi}) = <x>°.", A=area.display(), r2=r_i * r_i, x=theta)]
                    else:
                        ans, ex, unit = r, None, "len"
                        measured = math.sqrt(sector.area() * 360.0 / (math.pi * theta))
                        steps = [_cb_t("Sector area = (θ/360°) × {pi}{x}^{2}."),
                                 _cb_t("<A> = (<th>/360) × {pi}{x}^{2}, so {x}^{2} = <r2>.", A=area.display(), th=theta, r2=r_i * r_i),
                                 _cb_t("{x} = <r>.", r=r_i)]
                prob_area_check = (area.value, sector.area())
        elif mode == "segment_area":
            f.circle(O, r)
            f.seg("A", "B")
            f.angle("O", "A", "B", value=float(theta))
            f.length("O", "A", value=r)
            sin_t = _sin_exact(theta)
            minor = Exact.pi(Fraction(theta * r_i * r_i, 360)) - sin_t * Fraction(r_i * r_i, 2)
            tri = sin_t * Fraction(r_i * r_i, 2)
            sector_ex = Exact.pi(Fraction(theta * r_i * r_i, 360))
            if ask == "area":
                reg = Region(loop_segment(O, r, start, theta))
                ex = minor
                steps = [_cb_t("Shaded segment = sector {O}{A}{B} − {tri}{O}{A}{B}."),
                         _cb_t("Sector = (<th>/360) × {pi} × <r>^{2} = <s>.", th=theta, r=r_i, s=sector_ex.display()),
                         _cb_t("{tri}{O}{A}{B} = ½ × <r> × <r> × sin <th>° = <t>.", r=r_i, th=theta, t=tri.display()),
                         _cb_t("Shaded area = <v> ≈ <a>.", v=minor.display(), a=fmt_num(minor.value))]
            else:
                reg = Region(loop_segment(O, r, start + theta, 360 - theta))
                ex = Exact.pi(r_i * r_i) - minor
                steps = [_cb_t("Minor segment = sector {O}{A}{B} − {tri}{O}{A}{B} = <s> − <t>.",
                            s=sector_ex.display(), t=tri.display()),
                         _cb_t("Circle area = {pi} × <r>^{2} = <c>.", r=r_i, c=Exact.pi(r_i * r_i).display()),
                         _cb_t("Shaded (major) segment = <c> − (<m>) = <v><a>.", c=Exact.pi(r_i * r_i).display(),
                            m=minor.display(), v=ex.display(), a=("" if ex.is_rational() else " ≈ " + fmt_num(ex.value)))]
            f.shade(reg)
            q = random.Random(rng.random()).choice(("**Find the area of the shaded segment**", "**Find the shaded area**"))
            extra.append("Leave your answer in exact form.")
            ans, unit = ex.value, "area"
            measured = reg.area()
            prob_area_check = (ex.value, reg.area())
        else:  # chord_from_angle
            f.circle(O, r)
            f.seg("A", "B")
            f.angle("O", "A", "B", value=float(theta))
            if ask == "chord":
                ex = _chord_exact(r_i, theta)
                f.length("O", "A", value=r)
                f.length("A", "B", "{x}", value=ex.value, role="unknown")
                ans, unit = ex.value, "len"
                measured = f.dist("A", "B")
                steps = [_cb_t("{tri}{O}{A}{B} is isosceles ({O}{A} = {O}{B} = <r>); drop the perpendicular {O}{AUX1} to {A}{B}.", r=r_i),
                         _cb_t("{O}{AUX1} bisects {angle}{A}{O}{B} and {A}{B}: {A}{AUX1} = <r> sin <h>°.", r=r_i, h=fmt_num(theta / 2)),
                         _cb_t("{x} = 2 × <r> × sin <h>° = <v><a>.", r=r_i, h=fmt_num(theta / 2), v=ex.display(), a=("" if ex.is_rational() else " ≈ " + fmt_num(ex.value)))]
            else:
                ex = rex
                f.length("O", "A", "{x}", value=r, role="unknown")
                f.length("A", "B", value=L_i)
                ans, unit = ex.value, "len"
                measured = f.dist("O", "A")
                steps = [_cb_t("{tri}{O}{A}{B} is isosceles with {O}{A} = {O}{B} = {x}; the perpendicular from {O} bisects {A}{B}."),
                         _cb_t("½ × <L> = {x} sin <h>°.", L=L_i, h=fmt_num(theta / 2)),
                         _cb_t("{x} = <L> / (2 sin <h>°) = <v><a>.", L=L_i, h=fmt_num(theta / 2), v=ex.display(), a=("" if ex.is_rational() else " ≈ " + fmt_num(ex.value)))]
            prob_area_check = None
        prob = Problem(self.name, p, f, q, Answer(ans, unit, exact=ex), difficulty=self.difficulty)
        prob.extra_text = extra
        prob.solution = steps
        prob.check("answer:formula_vs_coords", ans, measured, 1e-9, rel=True)
        prob.on_circle("A", O, r)
        prob.on_circle("B", O, r)
        prob.check("central_angle", float(theta), _ccw_arc(O, A, B), 1e-6)
        if mode in ("sector_area", "segment_area") and prob_area_check:
            prob.check("area:formula_vs_green", prob_area_check[0], prob_area_check[1], 1e-9, rel=True)
        return prob


# =============================================================================
# C11 circle_chase
# =============================================================================
IDS5 = "ABCDE"


class _Cand:
    __slots__ = ("code", "kind", "v", "p", "q", "S", "coef", "vec", "value", "segs")

    def __init__(self, code, kind, v, p, q, S, coef, arcs):
        k = len(arcs)
        self.code, self.kind, self.v, self.p, self.q, self.S, self.coef = code, kind, v, p, q, S, coef
        self.vec = tuple(coef if i in S else Fraction(0) for i in range(k))
        self.value = coef * sum(arcs[i] for i in S)
        if kind == "inscribed":
            self.segs = {tuple(sorted((v, p))), tuple(sorted((v, q)))}
        elif kind == "central":
            self.segs = {tuple(sorted(("O", p))), tuple(sorted(("O", q)))}
        elif kind == "tangent":
            self.segs = {("R", "T"), tuple(sorted((v, q)))}
        else:
            self.segs = set()


def _ccw_idx(i: int, j: int, k: int) -> list:
    return [(i + s) % k for s in range((j - i) % k)]


def _c11_candidates(arcs, tangent_idx, centre, arc_givens, exclude_tangent_arcs=False):
    k = len(arcs)
    ids = IDS5[:k]
    half, one = Fraction(1, 2), Fraction(1)
    out = []
    for v in range(k):
        others = [i for i in range(k) if i != v]
        for x in range(len(others)):
            for y in range(x + 1, len(others)):
                i, j = others[x], others[y]
                S = _ccw_idx(i, j, k)
                if (v - i) % k < (j - i) % k:
                    S = _ccw_idx(j, i, k)
                out.append(_Cand(ids[i] + ids[v] + ids[j], "inscribed", ids[v], ids[i], ids[j], S, half, arcs))
    if tangent_idx is not None:
        t = tangent_idx
        for i in range(k):
            if i == t:
                continue
            out.append(_Cand("T" + ids[t] + ids[i], "tangent", ids[t], "T", ids[i], _ccw_idx(t, i, k), half, arcs))
            out.append(_Cand("R" + ids[t] + ids[i], "tangent", ids[t], "R", ids[i], _ccw_idx(i, t, k), half, arcs))
    if centre:
        for i in range(k):
            for j in range(i + 1, k):
                S = _ccw_idx(i, j, k)
                s = sum(arcs[a] for a in S)
                if s == 180:
                    continue
                if s > 180:
                    S = _ccw_idx(j, i, k)
                out.append(_Cand(ids[i] + "O" + ids[j], "central", "O", ids[i], ids[j], S, one, arcs))
    if arc_givens:
        for i in range(k):
            if exclude_tangent_arcs and tangent_idx is not None and tangent_idx in (i, (i + 1) % k):
                continue
            out.append(_Cand("arc" + ids[i] + ids[(i + 1) % k], "arc", None, ids[i], ids[(i + 1) % k], [i], one, arcs))
    return out


def _gs_resid(basis, u) -> float:
    B = []
    for w in basis:
        w = [float(x) for x in w]
        for b in B:
            d = sum(x * y for x, y in zip(w, b))
            w = [x - d * y for x, y in zip(w, b)]
        nrm = math.sqrt(sum(x * x for x in w))
        if nrm > 1e-9:
            B.append([x / nrm for x in w])
    r = [float(x) for x in u]
    for b in B:
        d = sum(x * y for x, y in zip(r, b))
        r = [x - d * y for x, y in zip(r, b)]
    return math.sqrt(sum(x * x for x in r))


def _c11_determined(g1, g2, u) -> bool:
    """u in span{g1, g2, 1} but not in span{g1, 1} nor span{g2, 1}."""
    one = tuple(Fraction(1) for _ in u)
    return (_gs_resid([g1, g2, one], u) < 1e-9 and _gs_resid([g1, one], u) > 1e-6
            and _gs_resid([g2, one], u) > 1e-6)


def _solve_exact(cols, target):
    """Solve sum_j c_j cols[j] = target exactly (Fractions); None if inconsistent."""
    n, m = len(target), len(cols)
    M = [[Fraction(cols[j][i]) for j in range(m)] + [Fraction(target[i])] for i in range(n)]
    piv, row = [], 0
    for col in range(m):
        pr = next((r for r in range(row, n) if M[r][col] != 0), None)
        if pr is None:
            continue
        M[row], M[pr] = M[pr], M[row]
        pv = M[row][col]
        M[row] = [x / pv for x in M[row]]
        for r in range(n):
            if r != row and M[r][col] != 0:
                fct = M[r][col]
                M[r] = [x - fct * y for x, y in zip(M[r], M[row])]
        piv.append(col)
        row += 1
    for r in range(row, n):
        if M[r][m] != 0:
            return None
    sol = [Fraction(0)] * m
    for r, col in enumerate(piv):
        sol[col] = M[r][m]
    return sol


def _c11_points(arcs, rot, tangent_idx, R=CB_R0):
    k = len(arcs)
    pts = {}
    th = float(rot)
    angs = []
    for i in range(k):
        angs.append(th)
        pts[IDS5[i]] = point_on_circle(ORIGIN, R, th)
        th += arcs[i]
    pts["O"] = ORIGIN
    if tangent_idx is not None:
        Pt = pts[IDS5[tangent_idx]]
        tdir = vdir(angs[tangent_idx] + 90.0)          # counter-clockwise tangent direction
        pts["T"] = Pt + tdir * (0.95 * R)
        pts["R"] = Pt - tdir * (0.95 * R)
    return pts, angs


def _c11_layout_ok(marks, pts) -> bool:
    """No drawn segment from a mark's vertex lies strictly inside the marked wedge."""
    segs = set()
    for c in marks:
        segs |= c.segs
    if len(segs) > 7:
        return False
    # no stroke may graze a point that is not its endpoint (e.g. chord BD through O next to radius OD),
    # and strokes sharing an endpoint must be clearly apart
    shown = {a for sg in segs for a in sg} | {c.v for c in marks if c.v} | set(IDS5[:sum(1 for k in pts if k in IDS5)])
    for a, b in segs:
        for q in shown:
            if q in (a, b) or q not in pts:
                continue
            if (a, b) == ("R", "T") and dist_point_segment(pts[q], pts["R"], pts["T"]) < 1e-9:
                continue                               # the tangency point lies on TR
            if dist_point_segment(pts[q], pts[a], pts[b]) < 0.12 * CB_R0:
                return False
    seg_list = sorted(segs)
    for i, (a, b) in enumerate(seg_list):
        for c2, d2 in seg_list[i + 1:]:
            common = {a, b} & {c2, d2}
            if len(common) == 1:
                v = common.pop()
                p1 = pts[b if a == v else a]
                p2 = pts[d2 if c2 == v else c2]
                if angle_at(p1, pts[v], p2) < 12.0:
                    return False
    for c in marks:
        if c.kind == "arc":
            continue
        V0, Pp, Qq = pts[c.v], pts[c.p], pts[c.q]
        full = angle_at(Pp, V0, Qq)
        dirs = []
        for a, b in segs:
            if a == c.v:
                dirs.append(pts[b])
            elif b == c.v:
                dirs.append(pts[a])
            elif (a, b) == ("R", "T") and c.v not in ("R", "T") and dist_point_segment(V0, pts["R"], pts["T"]) < 1e-9:
                dirs += [pts["R"], pts["T"]]
        for X in dirs:
            a1, a2 = angle_at(Pp, V0, X), angle_at(X, V0, Qq)
            if a1 > 1.0 and a2 > 1.0 and abs(a1 + a2 - full) < 1e-6:
                return False
    return True


def _c11_diam(pts, R=CB_R0) -> float:
    """Upper bound of the drawing's extent in any rotation (points + circle)."""
    P = list(pts.values())
    d = 2.0 * R
    for i, a in enumerate(P):
        d = max(d, a.norm() + R)
        for b in P[i + 1:]:
            d = max(d, a.dist(b))
    return d


def _tc_label_pos(V0: V, P1: V, Q: V, R: float, seg_pts, text: str, diam: float, has_O: bool):
    """World position for the label of a tangent-chord angle (tangent ray V0->P1, chord V0->Q),
    INSIDE the circular segment cut off by the chord (between chord and arc), or None if it does not fit.

    The core would otherwise often push such a label outside the circle next to the intercepted arc,
    where it reads as an arc measure ("41°" beside arc AB).  The text box is modelled as a disc of its
    half-diagonal (orientation-free) at the smallest possible canvas scale 9.5 cm / diam."""
    st = Style()
    s_lb = min(st.fig_w_cm, st.fig_h_cm) / diam            # cm per world unit, lower bound
    tw, th = text_size(parse_rich(text, "x", st.degree, st.angle_bold), st.angle_pt)
    rad = (0.5 * math.hypot(tw, th) + 0.12) / s_lb
    ut, uq = (P1 - V0).unit(), (Q - V0).unit()
    theta = angle_at(P1, V0, Q)
    r_arc = st.arc_r_cm * (1 + max(0.0, 40.0 - theta) / 40.0) / s_lb     # angle-arc mark (arc styles)
    best = None
    for frac in (0.5, 0.42, 0.58, 0.34, 0.66, 0.26, 0.74):
        d = rotate_toward(ut, uq, frac * theta)
        t = rad
        while t < 2.0 * R:
            c = V0 + d * t
            if (c.norm() <= R - rad and t >= rad + 0.5 * r_arc
                    and all(dist_point_segment(c, a, b) >= rad for a, b in seg_pts)
                    and (not has_O or c.norm() >= rad)):
                cost = t / R + 0.6 * abs(frac - 0.5)
                if best is None or cost < best[0]:
                    best = (cost, c)
                break
            t += 0.02 * R
    return None if best is None else best[1]


def _c11_tc_fit(marks, pts, u_code, has_O) -> dict:
    """Label positions for every tangent-chord mark; raises InvalidParams when one does not fit."""
    segs = set()
    for c in marks:
        segs |= c.segs
    seg_pts = [(pts[a], pts[b]) for a, b in segs]
    diam = _c11_diam({k_: v_ for k_, v_ in pts.items() if k_ != "O" or has_O})
    out = {}
    for c in marks:
        if c.kind != "tangent":
            continue
        text = "{x}" if c.code == u_code else deg_text(float(c.value))
        pos = _tc_label_pos(pts[c.v], pts[c.p], pts[c.q], CB_R0, seg_pts, text, diam, has_O)
        if pos is None:
            raise InvalidParams(f"no room for the tangent-chord label of {c.code} inside the circle")
        out[c.code] = pos
    return out


def _parse_arcs(s: str):
    try:
        return [int(x) for x in str(s).replace(" ", "").split(",") if x != ""]
    except ValueError:
        return []


def _c11_search(rng, arcs, tangent_idx, centre, arc_givens, fixed_codes, lo=30.0, hi=156.0, max_pairs=1500):
    """Pick (g1, g2, u) codes satisfying the determinacy rule and layout sanity.  Returns codes or None."""
    cands = _c11_candidates(arcs, tangent_idx, centre, arc_givens, exclude_tangent_arcs=True)
    by_code = {c.code: c for c in _c11_candidates(arcs, tangent_idx, centre, True)}
    pts, _ = _c11_points(arcs, 0.0, tangent_idx)
    ok_val = [c for c in cands if lo <= float(c.value) <= hi]
    unknowns = [c for c in ok_val if c.kind != "arc"]
    f1, f2, fu = fixed_codes
    g1s = [by_code[f1]] if f1 else ok_val
    g2s = [by_code[f2]] if f2 else ok_val
    if (f1 and f1 not in by_code) or (f2 and f2 not in by_code) or (fu and fu not in by_code):
        return None
    us = [by_code[fu]] if fu else unknowns
    pairs = [(a, b) for a in g1s for b in g2s if a.code < b.code or (f1 and f2) or ((f1 or f2) and a.code != b.code)]
    rng.shuffle(pairs)
    one = tuple(Fraction(1) for _ in arcs)
    for g1, g2 in pairs[:max_pairs]:
        if g1.code == g2.code:
            continue
        if _gs_resid([g1.vec, one], g2.vec) < 1e-6:
            continue
        uu = list(us)
        rng.shuffle(uu)
        for u in uu:
            if u.code in (g1.code, g2.code):
                continue
            if not _c11_determined(g1.vec, g2.vec, u.vec):
                continue
            marks = [g1, g2, u]
            if tangent_idx is not None and not any(c.kind == "tangent" for c in marks):
                continue
            if centre and not any(c.kind == "central" for c in marks):
                continue
            if arc_givens and not any(c.kind == "arc" for c in (g1, g2)):
                continue
            if not _c11_layout_ok(marks, pts):
                continue
            has_O = centre or any("O" in sg for c in marks for sg in c.segs)
            try:
                _c11_tc_fit(marks, pts, u.code, has_O)
            except InvalidParams:
                continue
            return g1.code, g2.code, u.code
    return None


@register
class CircleChase(ProblemGenerator):
    name = "circle_chase"
    summary = ("Angle chase on 4-5 concyclic points with inscribed, central and tangent-chord angles "
               "(and arc measures); the unknown needs both givens.")
    tags = ("circle", "angle", "hard")
    difficulty = "hard"
    PARAMS = (
        ParamSpec("n_points", "int", 4, 4, 5, help="number of points on the circle"),
        ParamSpec("arcs", "str", "", help="comma-separated arcs AB,BC,... (even, 40..140, sum 360); '' = random"),
        ParamSpec("tangent", "choice", "none", choices=("none", "A", "B", "C", "D", "E"),
                  help="tangent line TR at this point (T on the counter-clockwise side)"),
        ParamSpec("centre", "bool", False, help="show the centre O and use a central angle"),
        ParamSpec("arc_givens", "bool", False, help="one given is an arc measure"),
        ParamSpec("given1", "str", "", help="code of the first given: 'ACB' inscribed, 'AOB' central, 'TCA' tangent-chord, 'arcAB'"),
        ParamSpec("given2", "str", "", help="code of the second given"),
        ParamSpec("unknown", "str", "", help="code of the unknown angle"),
        ParamSpec("rot", "int", 0, 0, 359, help="polar angle of A"),
    )
    PRESETS = {
        "cyclic_quad": dict(n_points=4, arcs="80,100,70,110", tangent="none", centre=False, arc_givens=False,
                            given1="ACB", given2="BAC", unknown="ADC", rot=200),
        "tangent_chase": dict(n_points=4, arcs="70,110,90,90", tangent="A", centre=False, arc_givens=False, rot=250),
        "five_points": dict(n_points=5, tangent="none", centre=True, arc_givens=False),
    }
    GOLDEN = [
        (dict(n_points=4, arcs="80,100,70,110", tangent="none", centre=False, arc_givens=False,
              given1="ACB", given2="BAC", unknown="ADC", rot=200), 90.0),
        (dict(n_points=4, arcs="80,100,110,70", tangent="none", centre=False, arc_givens=False,
              given1="ACB", given2="BAC", unknown="ADC", rot=200), 90.0),
        # TAB = 50 (a 35 degree tangent-chord angle has no room for its label inside the circle)
        (dict(n_points=4, arcs="100,80,90,90", tangent="A", centre=False, arc_givens=False,
              given1="TAB", given2="ADC", unknown="BAC", rot=250), 40.0),
        (dict(n_points=5, arcs="60,80,70,90,60", tangent="none", centre=True, arc_givens=False,
              given1="AOB", given2="BEC", unknown="ADC", rot=200), 70.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        k = pk("n_points", lambda: rng.choice([4, 4, 5]))
        arcs = _parse_arcs(fixed.get("arcs", "")) if fixed.get("arcs") else None
        if not arcs:
            for _ in range(200):
                a = [_even(rng, 40, 140) for _ in range(k - 1)]
                last = 360 - sum(a)
                if 40 <= last <= 140 and last % 2 == 0:
                    arcs = a + [last]
                    break
            else:
                arcs = [90, 90, 90, 90] if k == 4 else [72, 72, 72, 72, 72]
        pk.values["arcs"] = ",".join(str(x) for x in arcs)
        tg = pk("tangent", lambda: "none" if rng.random() < 0.55 else rng.choice(IDS5[:len(arcs)]))
        cen = pk("centre", lambda: rng.random() < 0.35)
        ag = pk("arc_givens", lambda: rng.random() < 0.25)
        tidx = IDS5.index(tg) if tg != "none" and tg in IDS5[:len(arcs)] else None
        fx = tuple(str(fixed.get(n) or "") for n in ("given1", "given2", "unknown"))
        found = None
        if len(arcs) == k and sum(arcs) == 360:
            found = _c11_search(rng, arcs, tidx, cen, ag, fx)
        for n, v in zip(("given1", "given2", "unknown"), found or fx):
            pk.values[n] = v
        pk("rot", lambda: rng.randrange(0, 360))
        return pk.values

    def build(self, p, rng):
        arcs = _parse_arcs(p["arcs"])
        k = int(p["n_points"])
        if len(arcs) != k or sum(arcs) != 360 or any(a % 2 or not 30 <= a <= 160 for a in arcs):
            raise InvalidParams("arcs must be k even values in [30, 160] summing to 360")
        tg = p["tangent"]
        tidx = IDS5.index(tg) if tg != "none" else None
        if tidx is not None and tidx >= k:
            raise InvalidParams("tangent point does not exist")
        cands = _c11_candidates(arcs, tidx, bool(p["centre"]), True)
        by = {c.code: c for c in cands}
        codes = (p["given1"], p["given2"], p["unknown"])
        if not all(codes) or any(c not in by for c in codes):
            raise InvalidParams(f"no valid given/unknown codes {codes}")
        g1, g2, u = (by[c] for c in codes)
        if u.kind == "arc":
            raise InvalidParams("the unknown must be an angle")
        # ---- determinacy (the core of the family) -----------------------------
        if not _c11_determined(g1.vec, g2.vec, u.vec):
            raise InvalidParams("unknown not determined by the two givens (or determined by one alone)")
        one = tuple(Fraction(1) for _ in arcs)
        coef = _solve_exact([g1.vec, g2.vec, one], u.vec)
        if coef is None:
            raise InvalidParams("inconsistent system")
        x_exact = coef[0] * g1.value + coef[1] * g2.value + coef[2] * 360
        x = float(x_exact)
        rot = float(p["rot"])
        pts, angs = _c11_points(arcs, rot, tidx)
        marks = [g1, g2, u]
        if not _c11_layout_ok(marks, pts):
            raise InvalidParams("ambiguous angle marks (a drawn chord lies inside a marked angle)")
        for c in marks:
            if c.kind != "arc" and float(c.value) < 15:
                raise InvalidParams("angle too small to label")
        f = Figure()
        O = ORIGIN
        segs = set()
        for c in marks:
            segs |= c.segs
        ends = {a_ for sg in segs for a_ in sg}
        for i in range(k):
            # a point no chord ends at would otherwise be a floating letter: mark its position with a dot
            f.pt(IDS5[i], pts[IDS5[i]], dot=IDS5[i] not in ends)
        f.circle(O, CB_R0)
        uses_o = any("O" in s for s in segs)
        has_O = bool(uses_o or p["centre"])
        tc_pos = _c11_tc_fit(marks, pts, u.code, has_O)     # tangent-chord labels inside the circle
        if has_O:
            f.pt("O", O, dot=True)
        if ("R", "T") in segs:
            f.pt("T", pts["T"])
            f.pt("R", pts["R"])
        for a, b in sorted(segs):
            f.seg(a, b)
        # tangent-chord marks: the value stays on an (unlabelled) AngleMark so it is verified, while the
        # text is a free label inside the circular segment (see _tc_label_pos); placed first.
        for c in (g1, g2, u):
            if c.kind == "tangent":
                unk = c is u
                f.label(tc_pos[c.code], "{x}" if unk else deg_text(float(c.value)), dir=None,
                        role="unknown" if unk else "given", size="angle",
                        ref="{angle}{%s}{%s}{%s}" % (c.p, c.v, c.q))
        for c in (g1, g2):
            if c.kind == "arc":
                i = IDS5.index(c.p)
                near_t = tidx is not None and tidx in (i, (i + 1) % k)
                _arc_label(f, O, CB_R0, angs[i], arcs[i], deg_text(float(c.value)), inside=near_t,
                           ref="arc {%s}{%s}" % (c.p, c.q))
            elif c.kind == "tangent":
                f.angle(c.v, c.p, c.q, text="", value=float(c.value))
            else:
                f.angle(c.v, c.p, c.q, value=float(c.value))
        if u.kind == "tangent":
            f.unknown_angle(u.v, u.p, u.q, x, text="")
        else:
            f.unknown_angle(u.v, u.p, u.q, x)
        question = random.Random(rng.random()).choice(QUESTIONS_X)
        extra = []
        if "O" in f.points:
            extra.append("{O} is the centre of the circle.")
        if "T" in f.points:
            extra.append(_cb_t("{T}{R} is tangent to the circle at {<P>}.", P=IDS5[tidx]))
        if any(c.kind == "arc" for c in marks):
            extra.append(label_note("Arc measures are marked next to their arcs."))
        prob = Problem(self.name, p, f, question, Answer(x, "deg"), difficulty=self.difficulty)
        prob.extra_text = extra
        prob.solution = self._solution(arcs, g1, g2, u, x)
        # ---- checks --------------------------------------------------------------
        prob.check("answer:linear_solve_vs_coords", x, f.ang(u.p, u.v, u.q), 1e-6)
        prob.check("answer:linear_solve_vs_theorem", float(u.value), x, 1e-9)
        for c in (g1, g2):
            if c.kind == "arc":
                i = IDS5.index(c.p)
                prob.check(f"arc:{c.code}", float(c.value), _ccw_arc(O, pts[c.p], pts[c.q]), 1e-6)
        for i in range(k):
            prob.on_circle(IDS5[i], O, CB_R0)
        if "T" in f.points:
            Pt = pts[IDS5[tidx]]
            prob.check("tangent:OP.TR", 0.0, (Pt - O).unit().dot((pts["T"] - pts["R"]).unit()), 1e-9)
            prob.collinear("T", IDS5[tidx], "R")
        return prob

    @staticmethod
    def _arc_name(S, k) -> str:
        i = S[0]
        j = (S[-1] + 1) % k
        if len(S) == 1:
            return "{arc}{" + IDS5[i] + "}{" + IDS5[j] + "}"
        return "{arc}{" + IDS5[i] + "}{" + IDS5[(i + 1) % k] + "}{" + IDS5[j] + "}"

    @classmethod
    def _given_step(cls, c, k) -> str:
        an = cls._arc_name(c.S, k)
        val = float(c.value)
        arcv = float(c.value / c.coef)
        ang = "{angle}{" + c.p + "}{" + (c.v or "") + "}{" + c.q + "}"
        if c.kind == "inscribed":
            return _cb_t(ang + " = <v>° is an inscribed angle on " + an + ", so " + an + " = 2 × <v>° = <a>°.", v=val, a=arcv)
        if c.kind == "tangent":
            return _cb_t("Tangent–chord angle " + ang + " = <v>° intercepts " + an + ", so " + an + " = 2 × <v>° = <a>°.", v=val, a=arcv)
        if c.kind == "central":
            return _cb_t("Central angle " + ang + " = <v>°, so " + an + " = <a>°.", v=val, a=arcv)
        return _cb_t(an + " = <a>° (given).", a=arcv)

    @classmethod
    def _solution(cls, arcs, g1, g2, u, x):
        k = len(arcs)
        steps = [cls._given_step(g1, k), cls._given_step(g2, k)]
        m1 = [1 if i in g1.S else 0 for i in range(k)]
        m2 = [1 if i in g2.S else 0 for i in range(k)]
        mu = [1 if i in u.S else 0 for i in range(k)]
        co = _solve_exact([m1, m2, [1] * k], mu)
        a1v, a2v = float(g1.value / g1.coef), float(g2.value / g2.coef)
        muv = float(u.value / u.coef)
        n1, n2, nu = cls._arc_name(g1.S, k), cls._arc_name(g2.S, k), cls._arc_name(u.S, k)
        sym, num = [], []
        terms = [(co[2], "360°", 360.0), (co[0], n1, a1v), (co[1], n2, a2v)]
        terms.sort(key=lambda t_: t_[0] < 0)          # positive terms first: 'A + B − 360°', not '−360° + A + B'
        for cf, s, v in terms:
            if cf == 0:
                continue
            sg = "−" if cf < 0 else "+"
            mag = abs(cf)
            pre = "" if mag == 1 else _frac_txt(mag) + "·"
            sym.append((sg, pre + s))
            num.append((sg, pre + fmt_num(v) + "°"))

        def join(terms):
            out = ""
            for i, (sg, t) in enumerate(terms):
                out += (("−" if sg == "−" else "") + t) if i == 0 else f" {sg} {t}"
            return out
        if co[2] != 0:
            steps.append(_cb_t("The arcs of the whole circle add up to 360°."))
        steps.append(_cb_t(nu + " = " + join(sym) + " = " + join(num) + " = <m>°.", m=muv))
        ang = "{angle}{" + u.p + "}{" + u.v + "}{" + u.q + "}"
        if u.kind == "central":
            steps.append(_cb_t("{x} = " + ang + " is the central angle on " + nu + ", so {x} = <x>°.", x=x))
        elif u.kind == "tangent":
            steps.append(_cb_t("{x} = " + ang + " is a tangent–chord angle on " + nu + ", so {x} = ½ × <m>° = <x>°.", m=muv, x=x))
        else:
            steps.append(_cb_t("{x} = " + ang + " is inscribed on " + nu + ", so {x} = ½ × <m>° = <x>°.", m=muv, x=x))
        return steps


def _c11_counterexample_selfcheck() -> None:
    """Design-spec C11: arcs (80,100,70,110) vs (80,100,110,70) give identical givens ACB = 40 and
    BDC = 50 but different BAD (85 vs 105), so BAD must be rejected; ADC (= 90 in both) is accepted."""
    for arcs in ((80, 100, 70, 110), (80, 100, 110, 70)):
        by = {c.code: c for c in _c11_candidates(list(arcs), None, False, True)}
        g1, g2 = by["ACB"], by["BDC"]
        assert (g1.value, g2.value) == (40, 50)
        assert not _c11_determined(g1.vec, g2.vec, by["BAD"].vec), "counterexample BAD accepted"
        assert _c11_determined(g1.vec, g2.vec, by["ADC"].vec) and by["ADC"].value == 90
    b1 = {c.code: c for c in _c11_candidates([80, 100, 70, 110], None, False, False)}["BAD"].value
    b2 = {c.code: c for c in _c11_candidates([80, 100, 110, 70], None, False, False)}["BAD"].value
    assert (b1, b2) == (85, 105)


_c11_counterexample_selfcheck()


# =============================================================================
# 10e. Families: measurement (areas & lengths)
# =============================================================================
# Measurement families (areas and lengths) for math_simulator.py.
#
# M1 square_circle_shaded   shaded regions in a square with circles / arcs (+ Norman window)
# M2 semicircle_lunes       semicircles on the sides of a right triangle, Hippocrates' lunes
# M3 pythagorean            hypotenuse / leg / surd / altitude-on-hypotenuse / stacked triangles
# M4 similar_triangles      DE || BC, side-splitter, hourglass, algebraic side-splitter
# M5 quad_area              rectangle, parallelogram, trapezoid, right trapezoid, rhombus, L-shape
# M6 triangle_area          two Pythagorean triangles glued along an altitude; second altitude
#
# Every figure is built to scale in world units == stated units; answers come from the
# formula route and are checked against Region.area() (exact Green), a flattened-polygon
# area, and coordinate distances.
import math
import random
from fractions import Fraction
from string import Template
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# helpers
# =============================================================================
def _ms_n(v) -> str:
    """Number -> text (ints plain, terminating fractions as decimals, else a/b)."""
    if isinstance(v, Fraction):
        return _qs(v)
    if isinstance(v, Exact):
        return v.display()
    return fmt_num(float(v), 4)


def _qs(fr) -> str:
    fr = Fraction(fr)
    if fr.denominator == 1:
        return str(fr.numerator)
    d = fr.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1 and fr.denominator <= 1000:
        return fmt_num(float(fr), 4)
    return f"{fr.numerator}/{fr.denominator}"


def fm(_tpl: str, **kw) -> str:
    """Template substitution with $name (markup braces {A} are left untouched)."""
    return Template(_tpl).substitute(**{k: (v if isinstance(v, str) else _ms_n(v)) for k, v in kw.items()})


def _approx(v: float, nd: int = 2) -> str:
    return fmt_num(v, nd)


def _sq_text(n: int) -> str:
    """sqrt(n) simplified as text, e.g. 52 -> '2√13', 49 -> '7'."""
    return Exact.sqrt(n).display()


def _exq(fr) -> Exact:
    return Exact.q(Fraction(fr))


def _is_sq(n: int) -> bool:
    if n < 0:
        return False
    r = math.isqrt(n)
    return r * r == n


def _arc_toward(c: V, p: V, q: V, d: V):
    """Arc op on the circle centred c from p to q whose midpoint lies in direction d."""
    r = c.dist(p)
    a0, a1 = (p - c).ang(), (q - c).ang()
    sw = (a1 - a0) % 360.0
    if sw < 1e-9:
        sw = 360.0
    best = max((sw, sw - 360.0), key=lambda s: vdir(a0 + s / 2.0).dot(d))
    return ("A", c, r, a0, best)


def _draw_arc_op(fig: Figure, op, style: str = "main") -> None:
    _, c, r, st, sw = op
    fig.arc(c, r, st, sw, style)


def _flat_area(regions: Sequence[Region], step: float = 0.2) -> float:
    """Independent area estimate: shoelace on finely flattened loops."""
    tot = 0.0
    for rg in regions:
        for i, loop in enumerate(rg.loops()):
            a = 0.0
            for poly in flatten_ops(loop, step):
                pts = poly[:-1] if len(poly) > 2 and poly[0].dist(poly[-1]) < 1e-12 else poly
                a += abs(signed_area(pts))
            tot += a if i == 0 else -a
    return tot


def _scale_est(fig: Figure, style_w: float = 14.0, style_h: float = 9.5) -> float:
    pts = fig.all_world_points()
    w = max(p.x for p in pts) - min(p.x for p in pts)
    h = max(p.y for p in pts) - min(p.y for p in pts)
    diag = math.hypot(w, h)
    # conservative (rotation may shrink the scale down to ~ min(W,H)/diag)
    return min(style_w / max(w, 1e-9), style_h / max(h, 1e-9), max(style_w, style_h) / max(diag, 1e-9))


def _far_vertex_label(fig: Figure, pid: str, d: V, cm: float = 0.75) -> None:
    """Hide the automatic letter of `pid` and place it as a free label further out along d
    (for vertices whose surroundings are crowded by tangent arcs)."""
    pt = fig.points[pid]
    pt.show = False
    sc = _scale_est(fig)
    fig.label(pt.p + d.unit() * (cm / sc), "*{" + pid + "}*", dir=d, size="vertex")


def _side_toward(a: V, b: V, target: V) -> int:
    """LengthMark side (+1 left of a->b, -1 right) that points toward `target`."""
    return 1 if (b - a).cross(target - a) > 0 else -1


_UNIT_WORDS = {"cm": "centimetres", "m": "metres", "in": "inches", "ft": "feet"}


def _units_sfx(units: str, power: int = 1) -> str:
    if not units:
        return ""
    return f" {units}" + ("²" if power == 2 else "")


def _pi314(ex: Exact) -> float:
    return float(ex.terms.get("1", 0)) + float(ex.terms.get("pi", 0)) * 3.14 + \
        sum(float(v) * Exact._basis_value(k) for k, v in ex.terms.items() if k.startswith("sqrt"))


# names of the semicircle areas in semicircle_lunes (a: on BC, b: on AC, c: on AB)
_SEMI_REF = {"a": "the area of the semicircle on {B}{C}", "b": "the area of the semicircle on {A}{C}",
             "c": "the area of the semicircle on {A}{B}"}


def _area_answer(ex: Exact, style: str = "exact", sfx: str = "", symbol: str = "Area") -> Answer:
    val = ex.value
    if style == "pi314" and "pi" in ex.terms:
        disp = _approx(_pi314(ex), 2) + sfx
    elif style == "tenth" and not ex.is_rational():
        disp = f"{val:.1f}" + sfx
    elif ex.is_rational():
        disp = _qs(ex.terms.get("1", Fraction(0))) + sfx
    else:
        disp = f"{ex.display()}{sfx} ≈ {_approx(val, 2)}{sfx}"
    return Answer(val, "area", exact=ex, symbol=symbol, display=disp)


def _len_answer(fr_or_ex, sfx: str = "", symbol: str = "x") -> Answer:
    if isinstance(fr_or_ex, Exact):
        ex = fr_or_ex
    else:
        ex = _exq(fr_or_ex)
    val = ex.value
    if ex.is_rational():
        fr = ex.terms.get("1", Fraction(0))
        s = _qs(fr)
        if "/" in s:
            s = f"{s} ≈ {_approx(val, 2)}"
        disp = s + sfx
    else:
        disp = f"{ex.display()}{sfx} ≈ {_approx(val, 2)}{sfx}"
    return Answer(val, "len", exact=ex, symbol=symbol, display=disp)


def _style_lines(style: str) -> List[str]:
    if style == "pi314":
        return ["Use {pi} = 3.14."]
    if style == "tenth":
        return ["Round your answer to the nearest tenth."]
    return ["Give an exact answer in terms of {pi}."]


def _final_lines(label: str, ex: Exact, style: str, sfx: str = "") -> List[str]:
    if ex.is_rational():
        return [f"{label} = {_qs(ex.terms.get('1', Fraction(0)))}{sfx}."]
    out = f"{label} = {ex.display()}{sfx} ≈ {_approx(ex.value, 3)}{sfx}."
    if style == "pi314" and "pi" in ex.terms:
        return [out, f"With {{pi}} = 3.14: {label.lower()} = {_approx(_pi314(ex), 2)}{sfx}."]
    if style == "tenth":
        return [out, f"To the nearest tenth: {ex.value:.1f}{sfx}."]
    return [out]


def _pi_expr(coef) -> str:
    return Exact.pi(Fraction(coef)).display()


def _check_regions(prob: Problem, regions: Sequence[Region], ex: Exact, inside: Sequence[V] = (),
                   outside: Sequence[V] = ()) -> None:
    got = sum(rg.area() for rg in regions)
    prob.check("answer:region_area", ex.value, got, 1e-9, rel=True)
    prob.check("answer:flattened_area", ex.value, _flat_area(regions), 3e-4, rel=True)
    for i, p in enumerate(inside):
        prob.require(f"region:inside_probe{i}", any(rg.contains(p) for rg in regions))
    for i, p in enumerate(outside):
        prob.require(f"region:outside_probe{i}", not any(rg.contains(p) for rg in regions))


# =============================================================================
# M1 square_circle_shaded
# =============================================================================
_M1_VARIANTS = ("inscribed", "corner_quarters", "quarter_A", "lens", "circumcircle", "flower", "window")


@register
class SquareCircleShaded(ProblemGenerator):
    name = "square_circle_shaded"
    summary = ("Shaded regions in a square with circles / arcs: inscribed circle, corner quarter "
               "circles, quarter circle at A, lens, circumcircle, 4-petal flower; Norman window.")
    tags = ("area", "circle", "polygon", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "inscribed", choices=_M1_VARIANTS,
                  help="(a) inscribed circle | (b) corner_quarters | (c) quarter_A | (d) lens | "
                       "(e) circumcircle | (f) flower | (g) window"),
        ParamSpec("s", "int", 8, 2, 14, 2, help="side of the square (even)"),
        ParamSpec("w", "int", 8, 2, 14, 2, help="window width (even)"),
        ParamSpec("h", "int", 6, 2, 14, help="window: height of the rectangle"),
        ParamSpec("invert", "bool", False,
                  help="shade the complementary part of the square (not for circumcircle/window)"),
        ParamSpec("ask", "choice", "area", choices=("area", "perimeter"),
                  help="perimeter only for the window"),
        ParamSpec("answer_style", "choice", "exact", choices=("exact", "pi314", "tenth"),
                  help="exact (in terms of pi) | use pi = 3.14 | nearest tenth"),
        ParamSpec("show_letters", "bool", True, help="label the vertices of the square/rectangle"),
    )
    PRESETS = {
        "inscribed_circle": dict(variant="inscribed", s=4, invert=False, answer_style="exact"),
        "four_quarters": dict(variant="corner_quarters", s=8, invert=False),
        "quarter_circle": dict(variant="quarter_A", s=10, invert=False),
        "lens": dict(variant="lens", s=4, invert=False, answer_style="exact"),
        "flower": dict(variant="flower", s=10, invert=False),
        "circumcircle": dict(variant="circumcircle", s=6, invert=False),
        "norman_window": dict(variant="window", w=8, h=6, ask="area"),
    }
    GOLDEN = [
        (dict(variant="inscribed", s=4, invert=False, answer_style="exact"), 16 - 4 * math.pi),
        (dict(variant="lens", s=4, invert=False, answer_style="exact"), 8 * math.pi - 16),
        (dict(variant="flower", s=4, invert=False), 8 * math.pi - 16),
        (dict(variant="flower", s=4, invert=True), 32 - 8 * math.pi),
        (dict(variant="corner_quarters", s=6, invert=False), 36 - 9 * math.pi),
        (dict(variant="quarter_A", s=4, invert=True), 4 * math.pi),
        (dict(variant="lens", s=10, invert=True), 200 - 50 * math.pi),
        (dict(variant="circumcircle", s=2, invert=False), 2 * math.pi - 4),
        (dict(variant="window", w=4, h=6, ask="area"), 24 + 2 * math.pi),
        (dict(variant="window", w=4, h=6, ask="perimeter"), 16 + 2 * math.pi),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(_M1_VARIANTS))
        pk("s", lambda: rng.randrange(2, 15, 2))
        pk("w", lambda: rng.randrange(4, 15, 2))
        w = pk.values["w"]
        pk("h", lambda: rng.randint(max(2, w // 2), min(14, w + 4)))
        pk("invert", lambda: v not in ("circumcircle", "window") and rng.random() < 0.3)
        pk("ask", lambda: rng.choice(["area", "area", "perimeter"]) if v == "window" else "area")
        pk("answer_style", lambda: rng.choice(["exact", "exact", "pi314", "tenth"]))
        pk("show_letters", lambda: rng.random() < (0.5 if v == "window" else 0.8))
        return pk.values

    def build(self, p, rng):
        v, st = p["variant"], p["answer_style"]
        if p["invert"] and v in ("circumcircle", "window"):
            raise InvalidParams("invert is not available for circumcircle / window")
        if p["ask"] == "perimeter" and v != "window":
            raise InvalidParams("perimeter is only asked for the window")
        if v == "window":
            return self._window(p, rng)
        s = int(p["s"])
        if s <= 0 or s % 2:
            raise InvalidParams("s must be a positive even integer")
        S2 = Fraction(s * s)
        f = Figure()
        letters = bool(p["show_letters"])
        A, B, C, D = V(0, 0), V(s, 0), V(s, s), V(0, s)
        for pid, P in zip("ABCD", (A, B, C, D)):
            f.pt(pid, P, show=letters)
        O = V(s / 2, s / 2)
        f.poly(["A", "B", "C", "D"])
        f.length("A", "B", value=s, side=-1)
        sq = "{A}{B}{C}{D} is a square." if letters else "The outer quadrilateral is a square."
        regions: List[Region] = []
        inside: List[V] = []
        outside: List[V] = []
        inv = bool(p["invert"])
        r = Fraction(s, 2)
        rf = float(r)
        steps: List[str] = []
        extra: List[str] = []
        if v == "inscribed":
            f.pt("O", O, show=letters, dot=True)
            f.circle(O, rf)
            if inv:
                regions = [Region(loop_disk(O, rf))]
                ex = Exact.pi(r * r)
                inside, outside = [O], [V(0.03 * s, 0.03 * s)]
            else:
                regions = [Region(loop_polygon([A, B, C, D]), [loop_disk(O, rf)])]
                ex = Exact.q(S2) - Exact.pi(r * r)
                inside, outside = [V(0.03 * s, 0.03 * s), V(0.97 * s, 0.97 * s)], [O]
            extra = [sq, "A circle is inscribed in the square." if not letters else
                     "The circle with centre {O} touches all four sides."]
            steps = [
                fm("The circle touches all four sides, so its diameter equals the side $s: radius r = $r.", s=s, r=r),
                fm("Area of the square = $s^{2} = $s2.", s=s, s2=S2),
                fm("Area of the circle = {pi}r^{2} = {pi}·$r^{2} = $pa.", r=r, pa=_pi_expr(r * r)),
            ]
            steps.append(fm("The shaded region is the circle, so its area is $pa.", pa=_pi_expr(r * r)) if inv else
                         fm("Shaded area = square − circle = $s2 − $pa.", s2=S2, pa=_pi_expr(r * r)))
        elif v == "corner_quarters":
            arcs = [(A, 0.0), (B, 90.0), (C, 180.0), (D, 270.0)]
            for c, a0 in arcs:
                f.arc(c, rf, a0, 90.0)
            if inv:
                regions = [Region(loop_sector(c, rf, a0, 90.0)) for c, a0 in arcs]
                ex = Exact.pi(r * r)
                inside, outside = [V(0.05 * s, 0.05 * s), V(0.95 * s, 0.95 * s)], [O]
            else:
                ops = [("M", V(s / 2, 0)), ("A", B, rf, 180.0, -90.0), ("A", C, rf, 270.0, -90.0),
                       ("A", D, rf, 0.0, -90.0), ("A", A, rf, 90.0, -90.0), ("Z",)]
                regions = [Region(ops)]
                ex = Exact.q(S2) - Exact.pi(r * r)
                inside, outside = [O], [V(0.05 * s, 0.05 * s), V(0.95 * s, 0.05 * s)]
            extra = [sq, "Quarter circles centred at {A}, {B}, {C} and {D} meet at the midpoints of the sides." if letters
                     else "Each corner is the centre of a quarter circle; the arcs meet at the midpoints of the sides."]
            steps = [
                fm("Each quarter circle has radius $r (half the side $s), and the four arcs meet at the midpoints of the sides.", r=r, s=s),
                fm("The four quarter circles together make one full circle: area {pi}·$r^{2} = $pa.", r=r, pa=_pi_expr(r * r)),
                fm("Area of the square = $s^{2} = $s2.", s=s, s2=S2),
            ]
            steps.append("The shaded region is the four quarter circles, so its area is " + _pi_expr(r * r) + "." if inv else
                         fm("Shaded area = square − four quarter circles = $s2 − $pa.", s2=S2, pa=_pi_expr(r * r)))
        elif v == "quarter_A":
            f.arc(A, float(s), 0.0, 90.0)
            q = Fraction(s * s, 4)
            if inv:
                regions = [Region(loop_sector(A, float(s), 0.0, 90.0))]
                ex = Exact.pi(q)
                inside, outside = [V(0.3 * s, 0.3 * s)], [V(0.97 * s, 0.97 * s)]
            else:
                regions = [Region([("M", B), ("L", C), ("L", D), ("A", A, float(s), 90.0, -90.0), ("Z",)])]
                ex = Exact.q(S2) - Exact.pi(q)
                inside, outside = [V(0.97 * s, 0.97 * s)], [V(0.3 * s, 0.3 * s)]
            extra = [sq, "Arc {B}{D} is a quarter circle centred at {A}." if letters else
                     "The arc is a quarter circle centred at a corner."]
            steps = [
                fm("The arc is centred at a corner and passes through the two adjacent corners, so its radius is the side $s.", s=s),
                fm("Area of the quarter circle = ¼·{pi}·$s^{2} = $pa.", s=s, pa=_pi_expr(q)),
                fm("Area of the square = $s^{2} = $s2.", s=s, s2=S2),
            ]
            steps.append(fm("The shaded region is the quarter circle: $pa.", pa=_pi_expr(q)) if inv else
                         fm("Shaded area = square − quarter circle = $s2 − $pa.", s2=S2, pa=_pi_expr(q)))
        elif v == "lens":
            sf = float(s)
            f.arc(A, sf, 0.0, 90.0)
            f.arc(C, sf, 180.0, 90.0)
            q = Fraction(s * s, 4)
            half = Fraction(s * s, 2)
            if inv:
                regions = [Region([("M", A), ("L", B), ("A", C, sf, 270.0, -90.0), ("Z",)]),
                           Region([("M", C), ("L", D), ("A", A, sf, 90.0, -90.0), ("Z",)])]
                ex = Exact.q(2 * S2) - Exact.pi(2 * q)
                inside, outside = [V(0.05 * s, 0.05 * s), V(0.95 * s, 0.95 * s)], [O]
            else:
                regions = [Region([("M", B), ("A", A, sf, 0.0, 90.0), ("A", C, sf, 180.0, 90.0), ("Z",)])]
                ex = Exact.pi(2 * q) - Exact.q(S2)
                inside, outside = [O], [V(0.05 * s, 0.05 * s), V(0.95 * s, 0.95 * s)]
            extra = [sq, "Arcs {B}{D} are quarter circles centred at {A} and {C}." if letters else
                     "Each arc is a quarter circle centred at a corner."]
            seg = Exact.pi(q) - Exact.q(half)
            steps = [
                fm("Both arcs have radius $s. Draw the diagonal {B}{D}: it splits the lens into two equal circular segments.", s=s),
                fm("One segment = quarter circle − right triangle = ¼·{pi}·$s^{2} − ½·$s^{2} = $seg.", s=s, seg=seg.display()),
                fm("Lens = 2 × ($seg) = $lens.", seg=seg.display(), lens=(seg * 2).display()),
            ]
            if inv:
                steps.append(fm("Shaded area = square − lens = $s2 − ($lens).", s2=S2, lens=(seg * 2).display()))
        elif v == "circumcircle":
            f.pt("O", O, show=letters, dot=True)
            R2 = Fraction(s * s, 2)
            f.circle(O, math.sqrt(float(R2)))
            regions = [Region(loop_disk(O, math.sqrt(float(R2))), [loop_polygon([A, B, C, D])])]
            ex = Exact.pi(R2) - Exact.q(S2)
            inside, outside = [V(s / 2, -0.1 * s), V(-0.1 * s, s / 2)], [O]
            extra = [sq, "The square is inscribed in the circle with centre {O}." if letters else
                     "The square is inscribed in the circle."]
            steps = [
                fm("The diagonal of the square is a diameter: d = $s√2, so r^{2} = (d/2)^{2} = $r2.", s=s, r2=R2),
                fm("Area of the circle = {pi}r^{2} = $pa.", pa=_pi_expr(R2)),
                fm("Area of the square = $s^{2} = $s2.", s=s, s2=S2),
                fm("Shaded area = circle − square = $pa − $s2.", pa=_pi_expr(R2), s2=S2),
            ]
        elif v == "flower":
            mids = [V(s / 2, 0), V(s, s / 2), V(s / 2, s), V(0, s / 2)]
            for k, m in enumerate(mids):
                f.arc(m, rf, 90.0 * k, 180.0)
            if inv:
                for k in range(4):
                    Pk = rotate_about(A, O, 90 * k)
                    Qk = rotate_about(B, O, 90 * k)
                    ops = [("M", Pk), ("L", Qk), ("A", mids[(k + 1) % 4], rf, 270.0 + 90 * k, -90.0),
                           ("A", mids[(k + 3) % 4], rf, 0.0 + 90 * k, -90.0), ("Z",)]
                    regions.append(Region(ops))
                ex = Exact.q(2 * S2) - Exact.pi(S2 / 2)
                inside, outside = [V(s / 2, 0.05 * s)], [V(0.7 * s, 0.7 * s)]
            else:
                for k in range(4):
                    Pk = rotate_about(B, O, 90 * k)
                    ops = [("M", Pk), ("A", mids[k], rf, 0.0 + 90 * k, 90.0),
                           ("A", mids[(k + 1) % 4], rf, 180.0 + 90 * k, 90.0), ("Z",)]
                    regions.append(Region(ops))
                ex = Exact.pi(S2 / 2) - Exact.q(S2)
                inside, outside = [V(0.7 * s, 0.7 * s)], [V(s / 2, 0.05 * s)]
            extra = [sq, "Each side of the square is a diameter of a semicircle."]
            steps = [
                fm("Each semicircle has radius $r; the four semicircles all pass through the centre of the square.", r=r),
                fm("Total area of the four semicircles = 4 × ½·{pi}·$r^{2} = $pa.", r=r, pa=_pi_expr(r * r * 2)),
                fm("The semicircles cover the square once, and cover each petal twice: 4 semicircles = square + petals, so petals = $pa − $s2.",
                   pa=_pi_expr(r * r * 2), s2=S2),
            ]
            if inv:
                steps.append(fm("Shaded area = square − petals = $s2 − ($pet).", s2=S2,
                                pet=(Exact.pi(S2 / 2) - Exact.q(S2)).display()))
        else:
            raise InvalidParams(f"unknown variant {v}")
        for rg in regions:
            f.shade(rg)
        f.orientation_hint = 0.0
        ans = _area_answer(ex, st)
        q = rng.choice(["**Find the shaded area**", "**Find the area of the shaded region**",
                        "**What is the shaded area?**"])
        prob = Problem(self.name, p, f, q, ans, difficulty=self.difficulty)
        if not letters and any("square" in e for e in extra[1:]):
            extra = extra[1:]          # the variant sentence already says "square"
        prob.extra_text = [e for e in extra if e] + [_style_lines(st)[0]]
        steps = steps + _final_lines("Shaded area", ex, st)
        prob.solution = steps
        _check_regions(prob, regions, ex, inside, outside)
        prob.check("square:side", s, A.dist(B), 1e-12)
        prob.check("square:right_angle", 90.0, f.ang("A", "B", "C"), 1e-9)
        if v == "lens":
            prob.on_circle("D", A, s)
            prob.on_circle("B", C, s)
        if v == "circumcircle":
            for pid in "ABCD":
                prob.on_circle(pid, O, math.sqrt(s * s / 2))
        if v == "flower":
            for k, m in enumerate(mids):
                prob.check(f"flower:centre_on_semicircle{k}", rf, O.dist(m), 1e-12)
        return prob

    def _window(self, p, rng):
        w, h, st = int(p["w"]), int(p["h"]), p["answer_style"]
        if w <= 0 or w % 2 or h <= 0:
            raise InvalidParams("window needs even w > 0 and h > 0")
        letters = bool(p["show_letters"])
        f = Figure()
        A, B, C, D = V(0, 0), V(w, 0), V(w, h), V(0, h)
        for pid, P in zip("ABCD", (A, B, C, D)):
            f.pt(pid, P, show=letters)
        M = V(w / 2, h)
        r = Fraction(w, 2)
        f.seg("D", "A")
        f.seg("A", "B")
        f.seg("B", "C")
        f.seg("C", "D", style="dashed")
        f.arc(M, float(r), 0.0, 180.0)
        f.length("A", "B", value=w, side=-1)
        f.length("B", "C", value=h, side=-1)
        f.right("A", "B", "D")
        f.right("B", "C", "A")
        f.allow_rotation = False
        f.orientation_hint = 0.0
        region = Region([("M", A), ("L", B), ("L", C), ("A", M, float(r), 0.0, 180.0), ("Z",)])
        extra = ["The window is a rectangle topped by a semicircle."]
        if letters:
            extra = ["{A}{B}{C}{D} is a rectangle with a semicircle on {D}{C}."]
        if p["ask"] == "area":
            f.shade(region)
            ex = Exact.q(w * h) + Exact.pi(r * r / 2)
            ans = _area_answer(ex, st)
            q = rng.choice(["**Find the area of the window**", "**Find the area of the shape**",
                            "**Find the shaded area**"])
            steps = [
                fm("Rectangle: $w × $h = $a.", w=w, h=h, a=w * h),
                fm("The semicircle has diameter $w, so radius $r.", w=w, r=r),
                fm("Semicircle: ½·{pi}·$r^{2} = $pa.", r=r, pa=_pi_expr(r * r / 2)),
                fm("Total area = $a + $pa.", a=w * h, pa=_pi_expr(r * r / 2)),
            ] + _final_lines("Area", ex, st)
            prob = Problem(self.name, p, f, q, ans, difficulty="easy")
            _check_regions(prob, [region], ex, [V(w / 2, h / 2), V(w / 2, h + 0.9 * float(r))],
                           [V(0.02 * w, h + 0.9 * float(r))])
        else:
            ex = Exact.q(w + 2 * h) + Exact.pi(r)
            ans = _area_answer(ex, st, symbol="Perimeter")
            ans = Answer(ans.value, "len", exact=ex, symbol="Perimeter", display=ans.display)
            q = rng.choice(["**Find the perimeter of the window**", "**Find the perimeter of the shape**"])
            extra.append("The dashed line is not part of the perimeter.")
            steps = [
                fm("The straight edges are $w + $h + $h = $t.", w=w, h=h, t=w + 2 * h),
                fm("The semicircle has diameter $w; its arc length is ½·{pi}·$w = $pa.", w=w, pa=_pi_expr(r)),
                fm("Perimeter = $t + $pa.", t=w + 2 * h, pa=_pi_expr(r)),
            ] + _final_lines("Perimeter", ex, st)
            prob = Problem(self.name, p, f, q, ans, difficulty="easy")
            # independent measurement: flattened boundary length
            pts = flatten_ops([("M", D), ("L", A), ("L", B), ("L", C), ("A", M, float(r), 0.0, 180.0)], 0.2)[0]
            L = sum(pts[i].dist(pts[i + 1]) for i in range(len(pts) - 1))
            prob.check("answer:boundary_length", ex.value, L, 2e-5, rel=True)
            prob.check("answer:parts", ex.value, A.dist(B) + B.dist(C) + D.dist(A) + math.pi * M.dist(C), 1e-9, rel=True)
        prob.on_circle("C", M, float(r))
        prob.on_circle("D", M, float(r))
        prob.extra_text = extra + [_style_lines(st)[0]]
        prob.solution = steps
        return prob


# =============================================================================
# M2 semicircle_lunes
# =============================================================================
_TRIPLES = ((3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29), (9, 40, 41), (12, 35, 37), (6, 8, 10))


def _right_tri_on_hyp(a, b) -> Tuple[V, V, V, float]:
    """A=(0,0), B=(c,0) hypotenuse; C above with BC = a, AC = b, angle C = 90."""
    c = math.sqrt(a * a + b * b)
    return V(0, 0), V(c, 0), V(b * b / c, a * b / c), c


@register
class SemicircleLunes(ProblemGenerator):
    name = "semicircle_lunes"
    summary = ("Semicircles on the sides of a right triangle: area relation S_a + S_b = S_c, "
               "Hippocrates' lunes (= triangle area), leg from semicircle areas.")
    tags = ("area", "circle", "triangle", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("variant", "choice", "lunes", choices=("areas", "sides", "leg", "lunes"),
                  help="areas: two semicircle areas given, find the third | sides: legs given, find the "
                       "hypotenuse semicircle area | leg: semicircle areas on AB and BC given, find AC | "
                       "lunes: total area of Hippocrates' lunes"),
        ParamSpec("a", "int", 3, 1, 40, help="leg BC"),
        ParamSpec("b", "int", 4, 1, 40, help="leg AC"),
        ParamSpec("ask", "choice", "hyp", choices=("hyp", "leg"),
                  help="areas variant: unknown semicircle on the hypotenuse or on leg BC"),
    )
    PRESETS = {
        "hippocrates_345": dict(variant="lunes", a=3, b=4),
        "hippocrates_6_8": dict(variant="lunes", a=6, b=8),
        "areas_6_8": dict(variant="areas", a=6, b=8, ask="hyp"),
        "leg_5_12": dict(variant="leg", a=5, b=12),
    }
    GOLDEN = [
        (dict(variant="lunes", a=3, b=4), 6.0),
        (dict(variant="lunes", a=5, b=12), 30.0),
        (dict(variant="areas", a=6, b=8, ask="hyp"), 12.5 * math.pi),
        (dict(variant="areas", a=6, b=8, ask="leg"), 4.5 * math.pi),
        (dict(variant="sides", a=3, b=4), 25 * math.pi / 8),
        (dict(variant="leg", a=5, b=12), 12.0),
        (dict(variant="leg", a=2, b=3), math.sqrt(9)),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["areas", "sides", "leg", "lunes", "lunes"]))
        trip = [t for t in _TRIPLES if t[0] * 3 >= t[1]]   # avoid very thin triangles
        a0, b0, _ = rng.choice(trip)
        k = rng.choice([1, 2, 4]) if a0 * 4 <= 40 and b0 * 4 <= 40 else 1
        if rng.random() < 0.5:
            a0, b0 = b0, a0
        if v in ("areas", "sides", "lunes") and rng.random() < 0.3:
            a0, b0, k = rng.randint(2, 9), rng.randint(2, 9), rng.choice([1, 2])
            if a0 * 3 < b0 or b0 * 3 < a0:
                a0 = b0
        pk("a", lambda: a0 * k)
        pk("b", lambda: b0 * k)
        pk("ask", lambda: rng.choice(["hyp", "hyp", "leg"]))
        return pk.values

    def build(self, p, rng):
        v, a, b = p["variant"], int(p["a"]), int(p["b"])
        if a <= 0 or b <= 0:
            raise InvalidParams("legs must be positive")
        if max(a, b) > 3.5 * min(a, b):
            raise InvalidParams("triangle too thin")
        A, B, C, c = _right_tri_on_hyp(a, b)
        c2 = a * a + b * b
        f = Figure()
        f.pt("A", A)
        f.pt("B", B)
        f.pt("C", C)
        f.poly(["A", "B", "C"])
        f.right("C", "A", "B")
        Na, Nb, M = B.lerp(C, 0.5), A.lerp(C, 0.5), A.lerp(B, 0.5)
        out_a = (Na - A).unit()          # away from the triangle for the semicircle on BC
        out_b = (Nb - B).unit()
        # semicircle ops
        arc_a = _arc_toward(Na, B, C, out_a)
        arc_b = _arc_toward(Nb, A, C, out_b)
        _draw_arc_op(f, arc_a)
        _draw_arc_op(f, arc_b)
        Sa, Sb, Sc = Fraction(a * a, 8), Fraction(b * b, 8), Fraction(c2, 8)   # pi coefficients
        f.orientation_hint = 0.0
        prob_q = "**Find *{x}***"
        extra: List[str] = []
        steps: List[str] = []
        regions: List[Region] = []

        def cen(N, d, r):   # centroid of a semicircle region
            return N + d * (4 * r / (3 * math.pi))

        if v == "lunes":
            arc_c = ("A", M, c / 2, 0.0, 180.0)      # semicircle on AB through C
            _draw_arc_op(f, arc_c)
            lune_a = Region([("M", B), arc_a, _arc_toward(M, C, B, out_a), ("Z",)])
            lune_b = Region([("M", A), arc_b, _arc_toward(M, C, A, out_b), ("Z",)])
            regions = [lune_a, lune_b]
            for rg in regions:
                f.shade(rg)
            f.length("B", "C", value=a, side=_side_toward(B, C, A))
            f.length("A", "C", value=b, side=_side_toward(A, C, B))
            ex = _exq(Fraction(a * b, 2))
            ans = _area_answer(ex, "exact")
            prob_q = rng.choice(["**Find the shaded area**", "**Find the total shaded area**"])
            extra = ["Semicircles are drawn on {A}{C}, {B}{C} and {A}{B}.",
                     "The semicircle on {A}{B} passes through {C}."]
            steps = [
                "Let S_{a}, S_{b}, S_{c} be the semicircles on {B}{C}, {A}{C}, {A}{B} and T the area of {tri}{A}{B}{C}.",
                "The shaded lunes = S_{a} + S_{b} + T − S_{c} (the big semicircle covers T and the two circular segments).",
                fm("S = {pi}d^{2}/8 for diameter d, and $a^{2} + $b^{2} = {A}{B}^{2} = $c2, so S_{a} + S_{b} = S_{c}.", a=a, b=b, c2=c2),
                fm("Shaded area = T = ½·$a·$b = $t.", a=a, b=b, t=Fraction(a * b, 2)),
            ]
            prob = Problem(self.name, p, f, prob_q, ans, difficulty="hard")
            _check_regions(prob, regions, ex, [Na + out_a * (0.97 * a / 2), Nb + out_b * (0.97 * b / 2)],
                           [C.lerp(M, 0.5)])
            prob.check("answer:triangle_area", ex.value, polygon_area([A, B, C]), 1e-9, rel=True)
            prob.on_circle("C", M, c / 2)
        else:
            arc_c = _arc_toward(M, A, B, V(0, -1))
            _draw_arc_op(f, arc_c)
            semi = {"a": Region([("M", B), arc_a, ("Z",)]), "b": Region([("M", A), arc_b, ("Z",)]),
                    "c": Region([("M", A), arc_c, ("Z",)])}
            pos = {"a": cen(Na, out_a, a / 2), "b": cen(Nb, out_b, b / 2), "c": cen(M, V(0, -1), c / 2)}
            if v == "areas":
                unk = "c" if p["ask"] == "hyp" else "a"
                coef = {"a": Sa, "b": Sb, "c": Sc}
                for k in "abc":
                    if k == unk:
                        f.label(pos[k], "{x}", role="unknown", ref=_SEMI_REF[k])
                    else:
                        f.label(pos[k], _pi_expr(coef[k]), ref=_SEMI_REF[k])
                f.shade(semi[unk])
                ex = Exact.pi(coef[unk])
                ans = _area_answer(ex, "exact", symbol="x")
                extra = ["Semicircles are drawn on the sides of right {tri}{A}{B}{C}.",
                         label_note("The labels are the areas of the semicircles.")]
                steps = [
                    "A semicircle on a side of length d has area ½·{pi}(d/2)^{2} = {pi}d^{2}/8.",
                    "By Pythagoras {B}{C}^{2} + {A}{C}^{2} = {A}{B}^{2}; multiplying by {pi}/8 gives S({B}{C}) + S({A}{C}) = S({A}{B}).",
                ]
                if unk == "c":
                    steps.append(fm("{x} = $p + $q = $r.", p=_pi_expr(Sa), q=_pi_expr(Sb), r=_pi_expr(Sc)))
                else:
                    steps.append(fm("{x} = $r − $q = $p.", p=_pi_expr(Sa), q=_pi_expr(Sb), r=_pi_expr(Sc)))
                prob = Problem(self.name, p, f, prob_q, ans, difficulty="medium")
                _check_regions(prob, [semi[unk]], ex, [pos[unk]], [C.lerp(M, 0.5)])
                prob.check("answer:area_relation", semi["a"].area() + semi["b"].area(), semi["c"].area(), 1e-9, rel=True)
            elif v == "sides":
                f.length("B", "C", value=a, side=_side_toward(B, C, A))
                f.length("A", "C", value=b, side=_side_toward(A, C, B))
                f.label(pos["c"], "{x}", role="unknown", ref=_SEMI_REF["c"])
                f.shade(semi["c"])
                ex = Exact.pi(Sc)
                ans = _area_answer(ex, "exact", symbol="x")
                extra = ["Semicircles are drawn on the sides of right {tri}{A}{B}{C}.",
                         "{x} is the area of the semicircle on {A}{B}."]
                steps = [
                    fm("By Pythagoras {A}{B}^{2} = $a^{2} + $b^{2} = $c2.", a=a, b=b, c2=c2),
                    "A semicircle on a side of length d has area ½·{pi}(d/2)^{2} = {pi}d^{2}/8.",
                    fm("{x} = {pi}·$c2/8 = $r.", c2=c2, r=_pi_expr(Sc)),
                ]
                prob = Problem(self.name, p, f, prob_q, ans, difficulty="easy")
                _check_regions(prob, [semi["c"]], ex, [pos["c"]], [C.lerp(M, 0.5)])
            elif v == "leg":
                f.label(pos["a"], _pi_expr(Sa), ref=_SEMI_REF["a"])
                f.label(pos["c"], _pi_expr(Sc), ref=_SEMI_REF["c"])
                f.length("A", "C", "{x}", value=b, role="unknown", side=_side_toward(A, C, B))
                bex = Exact.sqrt(b * b)
                ans = _len_answer(bex)
                extra = ["Semicircles are drawn on the sides of right {tri}{A}{B}{C}.",
                         label_note("The labels with {pi} are areas of semicircles."),
                         "{x} is the length of {A}{C}."]
                steps = [
                    "A semicircle on diameter d has area {pi}d^{2}/8, so d^{2} = 8·(area)/{pi}.",
                    fm("{A}{B}^{2} = 8·($sc)/{pi} = $c2 and {B}{C}^{2} = 8·($sa)/{pi} = $a2.",
                       sc=_pi_expr(Sc), c2=c2, sa=_pi_expr(Sa), a2=a * a),
                    fm("By Pythagoras {x}^{2} = $c2 − $a2 = $b2.", c2=c2, a2=a * a, b2=b * b),
                    fm("{x} = $x.", x=bex.display()),
                ]
                prob = Problem(self.name, p, f, prob_q, ans, difficulty="medium")
                prob.check("answer:leg_length", bex.value, A.dist(C), 1e-9, rel=True)
                prob.check("answer:semicircle_areas", Sc * 1.0 * math.pi - Sa * 1.0 * math.pi,
                           semi["c"].area() - semi["a"].area(), 1e-9, rel=True)
            else:
                raise InvalidParams(f"unknown variant {v}")
        _far_vertex_label(f, "C", (C - A).unit() + (C - B).unit(), 0.55)
        prob.extra_text = extra
        prob.solution = steps
        prob.check("right_angle:C", 90.0, f.ang("A", "C", "B"), 1e-9)
        prob.check("leg:BC", a, B.dist(C), 1e-9, rel=True)
        prob.check("leg:AC", b, A.dist(C), 1e-9, rel=True)
        return prob


# =============================================================================
# M3 pythagorean
# =============================================================================
_M3_TRIPLES = ((3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25), (20, 21, 29), (9, 40, 41), (12, 35, 37))


def _sqrt_ex(n: int) -> Exact:
    return Exact.sqrt(n)


@register
class Pythagorean(ProblemGenerator):
    name = "pythagorean"
    summary = ("Pythagorean theorem: hypotenuse, leg, surd answers, altitude on the hypotenuse "
               "(h = ab/c, AH = b^2/c, geometric mean), stacked right triangles.")
    tags = ("triangle", "length", "easy")
    difficulty = "easy"
    PARAMS = (
        ParamSpec("variant", "choice", "hypotenuse", choices=("hypotenuse", "leg", "surd", "altitude", "stacked"),
                  help="hypotenuse / leg: integer triples; surd: exact p√q answers; altitude: altitude to the "
                       "hypotenuse; stacked: 2-3 right triangles sharing hypotenuses"),
        ParamSpec("a", "int", 3, 1, 45, help="leg BC (stacked: AB)"),
        ParamSpec("b", "int", 4, 1, 45, help="leg AC (stacked: BC)"),
        ParamSpec("c", "int", 5, 2, 45, help="hypotenuse AB (leg asks)"),
        ParamSpec("ask", "choice", "hyp", choices=("hyp", "leg", "altitude", "segment", "geo_mean"),
                  help="surd: hyp|leg; altitude: altitude (CH from legs) | segment (AH from AC, AB) | "
                       "geo_mean (CH from AH, HB)"),
        ParamSpec("p", "int", 16, 1, 30, help="geo_mean: AH"),
        ParamSpec("q", "int", 9, 1, 30, help="geo_mean: HB"),
        ParamSpec("n_stack", "int", 2, 2, 3, help="stacked: number of right triangles"),
        ParamSpec("d1", "int", 12, 1, 20, help="stacked: leg CD"),
        ParamSpec("d2", "int", 4, 1, 20, help="stacked: leg DE (n_stack = 3)"),
        ParamSpec("rot", "int", 0, 0, 345, 15, help="drawing orientation (degrees)"),
    )
    PRESETS = {
        "3-4-5": dict(variant="hypotenuse", a=3, b=4, rot=0),
        "5-12-13_leg": dict(variant="leg", a=5, c=13, rot=0),
        "altitude_15_20_25": dict(variant="altitude", a=15, b=20, ask="altitude"),
        "altitude_segment_15_20_25": dict(variant="altitude", a=15, b=20, ask="segment"),
        "geometric_mean_16_9": dict(variant="altitude", ask="geo_mean", p=16, q=9),
        "stacked_3_4_12": dict(variant="stacked", n_stack=2, a=3, b=4, d1=12),
        "surd_2_3": dict(variant="surd", ask="hyp", a=2, b=3),
    }
    GOLDEN = [
        (dict(variant="altitude", a=15, b=20, ask="altitude"), 12.0),
        (dict(variant="altitude", a=15, b=20, ask="segment"), 16.0),
        (dict(variant="altitude", ask="geo_mean", p=16, q=9), 12.0),
        (dict(variant="altitude", a=2, b=3, ask="altitude"), 6 / math.sqrt(13)),
        (dict(variant="hypotenuse", a=5, b=12), 13.0),
        (dict(variant="leg", a=8, c=17), 15.0),
        (dict(variant="surd", ask="hyp", a=2, b=3), math.sqrt(13)),
        (dict(variant="surd", ask="leg", a=4, c=8), 4 * math.sqrt(3)),
        (dict(variant="stacked", n_stack=2, a=3, b=4, d1=12), 13.0),
        (dict(variant="stacked", n_stack=3, a=1, b=2, d1=2, d2=4), 5.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        v = pk("variant", lambda: rng.choice(["hypotenuse", "leg", "surd", "surd", "altitude", "altitude", "stacked"]))
        trip = [t for t in _M3_TRIPLES if t[0] * 4 >= t[1]]
        t = rng.choice(trip)
        k = rng.choice([kk for kk in (1, 2, 3) if kk * t[2] <= 45])
        a0, b0, c0 = t[0] * k, t[1] * k, t[2] * k
        if rng.random() < 0.5:
            a0, b0 = b0, a0
        if v == "surd":
            ask = pk("ask", lambda: rng.choice(["hyp", "leg"]))
            for _ in range(100):
                x, y = rng.randint(1, 12), rng.randint(1, 12)
                if ask == "hyp" and not _is_sq(x * x + y * y) and max(x, y) <= 3 * min(x, y):
                    a0, b0 = x, y
                    break
                if ask == "leg":
                    cc = rng.randint(3, 15)
                    aa = rng.randint(1, cc - 1)
                    if not _is_sq(cc * cc - aa * aa) and aa * 4 >= cc and cc * cc - aa * aa >= (cc * cc) // 16:
                        a0, c0 = aa, cc
                        break
        elif v == "altitude":
            pk("ask", lambda: rng.choice(["altitude", "altitude", "segment", "geo_mean"]))
            if pk.values["ask"] == "segment":
                # AH = AC^2/AB must be a legible part of AB (20 %..80 %)
                ok = [(tt[0] * kk, tt[1] * kk) for tt in trip for kk in (1, 2, 3) if kk * tt[2] <= 45
                      if 0.2 <= tt[1] ** 2 / tt[2] ** 2 <= 0.8]
                a0, b0 = rng.choice(ok)
                if rng.random() < 0.5:
                    a0, b0 = b0, a0
            if pk.values["ask"] in ("altitude", "segment") and rng.random() < 0.35:
                a0, b0 = rng.choice([(15, 20), (20, 15)])
            elif rng.random() < 0.25 and pk.values["ask"] == "altitude":
                a0, b0 = rng.randint(2, 12), rng.randint(2, 12)
                if max(a0, b0) > 3 * min(a0, b0):
                    a0 = b0
        elif v == "hypotenuse":
            pk("ask", lambda: "hyp")
        elif v == "leg":
            pk("ask", lambda: "leg")
        else:
            pk("ask", lambda: "hyp")
        pk("a", lambda: a0)
        pk("b", lambda: b0)
        pk("c", lambda: c0)
        # geometric mean: prefer perfect-square products
        pq = [(16, 9), (4, 9), (1, 4), (2, 8), (4, 16), (9, 4), (3, 12), (8, 18), (5, 20), (4, 25), (9, 16),
              (6, 24), (12, 3), (18, 8), (2, 18), (8, 2)]
        pp, qq = rng.choice(pq) if rng.random() < 0.75 else (rng.randint(2, 15), rng.randint(2, 15))
        pk("p", lambda: pp)
        pk("q", lambda: qq)
        n = pk("n_stack", lambda: rng.choice([2, 2, 3]))
        best = None
        for _ in range(300):
            xs = [rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 12), rng.randint(1, 12)]
            tot = xs[0] ** 2 + xs[1] ** 2 + xs[2] ** 2 + (xs[3] ** 2 if n == 3 else 0)
            if max(xs[:2]) > 3 * min(xs[:2]):
                continue
            h1 = math.hypot(xs[0], xs[1])
            h2 = math.hypot(h1, xs[2])
            if xs[2] < 0.2 * h1 or (n == 3 and xs[3] < 0.2 * h2):
                continue
            best = xs
            if _is_sq(tot) or rng.random() < 0.05:
                break
        pk("d1", lambda: best[2])
        pk("d2", lambda: best[3])
        if v == "stacked" and "a" not in fixed and "b" not in fixed:
            pk.values["a"], pk.values["b"] = best[0], best[1]
        if v == "altitude":
            pk("rot", lambda: rng.choice([0, 0, 0, 180, 15, 345]))
        else:
            pk("rot", lambda: rng.choice([0, 0, 0, 90, 180, 270, 15, 30, 330, 345, 195, 210]))
        return pk.values

    # ---------------------------------------------------------------------
    def build(self, p, rng):
        v = p["variant"]
        if v in ("hypotenuse", "leg", "surd"):
            prob = self._basic(p, rng)
        elif v == "altitude":
            prob = self._altitude(p, rng)
        elif v == "stacked":
            prob = self._stacked(p, rng)
        else:
            raise InvalidParams(v)
        prob.figure.orientation_hint = float(p.get("rot", 0))
        return prob

    def _basic(self, p, rng):
        v = p["variant"]
        ask = {"hypotenuse": "hyp", "leg": "leg"}.get(v, p["ask"])
        if ask not in ("hyp", "leg"):
            raise InvalidParams("surd asks hyp or leg")
        a = int(p["a"])
        f = Figure()
        if ask == "hyp":
            b = int(p["b"])
            n2 = a * a + b * b
            xe = _sqrt_ex(n2)
            bl = float(b)
        else:
            c = int(p["c"])
            if c <= a:
                raise InvalidParams("hypotenuse must exceed the leg")
            n2 = c * c - a * a
            xe = _sqrt_ex(n2)
            bl = math.sqrt(n2)
        if v == "surd" and xe.is_rational():
            raise InvalidParams("surd variant needs an irrational answer")
        if v != "surd" and not xe.is_rational():
            raise InvalidParams("hypotenuse/leg variants use Pythagorean triples")
        if max(a, bl) > 4 * min(a, bl):
            raise InvalidParams("triangle too thin")
        C, B, A = f.pt("C", V(0, 0)), f.pt("B", V(a, 0)), f.pt("A", V(0, bl))
        f.poly(["A", "B", "C"])
        f.right("C", "A", "B")
        f.length("C", "B", value=a)
        if ask == "hyp":
            f.length("C", "A", value=b)
            f.length("A", "B", "{x}", value=xe.value, role="unknown")
            steps = [
                "{tri}{A}{B}{C} has a right angle at {C}, so {A}{B} is the hypotenuse.",
                fm("By Pythagoras: {x}^{2} = $a^{2} + $b^{2} = $a2 + $b2 = $n.", a=a, b=b, a2=a * a, b2=b * b, n=n2),
                fm("{x} = √$n = $x.", n=n2, x=xe.display()) if xe.display() != f"√{n2}" else fm("{x} = √$n.", n=n2),
            ]
            measured = A.dist(B)
        else:
            f.length("A", "B", value=c)
            f.length("C", "A", "{x}", value=bl, role="unknown")
            steps = [
                "{tri}{A}{B}{C} has a right angle at {C}, so {A}{B} is the hypotenuse.",
                fm("By Pythagoras: {x}^{2} + $a^{2} = $c^{2}.", a=a, c=c),
                fm("{x}^{2} = $c2 − $a2 = $n.", c2=c * c, a2=a * a, n=n2),
                fm("{x} = √$n = $x.", n=n2, x=xe.display()) if xe.display() != f"√{n2}" else fm("{x} = √$n.", n=n2),
            ]
            measured = A.dist(C)
        if not xe.is_rational():
            steps.append(fm("{x} ≈ $v.", v=_approx(xe.value, 3)))
        ans = _len_answer(xe)
        q = rng.choice(["**Find *{x}***", "**Solve for *{x}***", "**Find the value of *{x}***"])
        prob = Problem(self.name, p, f, q, ans, difficulty="easy" if v != "surd" else "medium")
        if v == "surd":
            prob.extra_text = ["Give your answer in simplest radical form."]
        prob.solution = steps
        prob.check("answer:pythagoras_vs_coords", xe.value, measured, 1e-9, rel=True)
        prob.check("right_angle:C", 90.0, f.ang("A", "C", "B"), 1e-9)
        return prob

    def _altitude(self, p, rng):
        ask = p["ask"]
        f = Figure()
        if ask == "geo_mean":
            pp, qq = int(p["p"]), int(p["q"])
            if pp <= 0 or qq <= 0 or max(pp, qq) > 6 * min(pp, qq):
                raise InvalidParams("AH, HB positive and not too different")
            h = math.sqrt(pp * qq)
            A, H, B, C = V(0, 0), V(pp, 0), V(pp + qq, 0), V(pp, h)
        else:
            a, b = int(p["a"]), int(p["b"])
            if max(a, b) > 3.5 * min(a, b):
                raise InvalidParams("triangle too thin")
            A, B, C, c = _right_tri_on_hyp(a, b)
            H = V(C.x, 0)
            c2 = a * a + b * b
        f.pt("A", A)
        f.pt("B", B)
        f.pt("C", C)
        f.pt("H", H)
        f.poly(["A", "B", "C"])
        f.seg("C", "H")
        f.right("C", "A", "B")
        f.right("H", "C", "B")
        extra = ["{C}{H} {perp} {A}{B}."]
        if ask == "altitude":
            f.length("B", "C", value=a)
            f.length("A", "C", value=b)
            xe = Exact.sqrt(c2, Fraction(a * b, c2))
            f.length("C", "H", "{x}", value=xe.value, role="unknown", side=_side_toward(C, H, B))
            ce = Exact.sqrt(c2)
            steps = [
                fm("Hypotenuse: {A}{B} = √($a^{2} + $b^{2}) = √$c2 = $c.", a=a, b=b, c2=c2, c=ce.display()),
                fm("Area of {tri}{A}{B}{C} = ½·{A}{C}·{B}{C} = ½·$b·$a = $t.", a=a, b=b, t=Fraction(a * b, 2)),
                "The same area is ½·{A}{B}·{C}{H}, so {C}{H} = {A}{C}·{B}{C} / {A}{B}.",
                fm("{x} = $a·$b / $c = $x.", a=a, b=b, c=ce.display(), x=xe.display()),
            ]
            measured = C.dist(H)
            prob_diff = "medium"
        elif ask == "segment":
            ce = Exact.sqrt(c2)
            f.length("A", "C", value=b)
            f.length("B", "C", value=a)
            xe = Exact.sqrt(c2, Fraction(b * b, c2))
            if not (0.2 <= b * b / c2 <= 0.8):
                raise InvalidParams("AH too short (or HB too short) to label legibly")
            f.length("A", "H", "{x}", value=xe.value, role="unknown", side=-_side_toward(A, H, C))
            steps = [
                fm("Hypotenuse: {A}{B} = √($a^{2} + $b^{2}) = √$c2 = $c.", a=a, b=b, c2=c2, c=ce.display()),
                "{tri}{A}{H}{C} and {tri}{A}{C}{B} share {angle}{A} and both have a right angle, so they are similar.",
                "Hence {A}{H} / {A}{C} = {A}{C} / {A}{B}, i.e. {A}{H} = {A}{C}^{2} / {A}{B}.",
                fm("{x} = $b^{2} / $c = $b2 / $c", b=b, b2=b * b, c=ce.display()) +
                ("." if f"{b * b}/{ce.display()}" == xe.display() else fm(" = $x.", x=xe.display())),
            ]
            measured = A.dist(H)
            prob_diff = "medium"
        elif ask == "geo_mean":
            f.length("A", "H", value=pp, side=-1)
            f.length("H", "B", value=qq, side=-1)
            xe = Exact.sqrt(pp * qq)
            f.length("C", "H", "{x}", value=xe.value, role="unknown", side=_side_toward(C, H, B))
            steps = [
                "In right {tri}{A}{C}{B}, {angle}{A}{C}{H} = 90{deg} − {angle}{H}{C}{B} = {angle}{C}{B}{H}.",
                "So {tri}{A}{H}{C} ∼ {tri}{C}{H}{B}, giving {A}{H} / {C}{H} = {C}{H} / {H}{B}.",
                fm("{x}^{2} = {A}{H}·{H}{B} = $p·$q = $pq.", p=pp, q=qq, pq=pp * qq),
                fm("{x} = √$pq = $x.", pq=pp * qq, x=xe.display()),
            ]
            measured = C.dist(H)
            prob_diff = "medium"
            extra.append("{angle}{A}{C}{B} is a right angle.")
        else:
            raise InvalidParams("altitude variant asks altitude|segment|geo_mean")
        ans = _len_answer(xe)
        q = rng.choice(["**Find *{x}***", "**Solve for *{x}***"])
        prob = Problem(self.name, p, f, q, ans, difficulty=prob_diff)
        prob.extra_text = extra
        prob.solution = steps
        prob.check("answer:formula_vs_coords", xe.value, measured, 1e-9, rel=True)
        prob.check("right_angle:C", 90.0, f.ang("A", "C", "B"), 1e-9)
        prob.check("right_angle:H", 90.0, f.ang("C", "H", "B"), 1e-9)
        prob.collinear("A", "B", "H")
        prob.require("foot_on_hypotenuse", 0 < proj_t(H, A, B) < 1)
        return prob

    def _stacked(self, p, rng):
        n = int(p["n_stack"])
        a, b, d1, d2 = int(p["a"]), int(p["b"]), int(p["d1"]), int(p["d2"])
        if min(a, b, d1, d2) <= 0:
            raise InvalidParams("legs must be positive")
        f = Figure()
        A, B, C = f.pt("A", V(0, 0)), f.pt("B", V(a, 0)), f.pt("C", V(a, b))
        f.poly(["A", "B", "C"])
        f.right("B", "A", "C")
        f.length("A", "B", value=a)
        f.length("B", "C", value=b)
        pts = [A, B, C]
        ids = ["B", "C"]
        legs = [d1] + ([d2] if n == 3 else [])
        new_ids = ["D", "E"][:n - 1]
        for pid, d in zip(new_ids, legs):
            prev, last = f.P(ids[-2]), f.P(ids[-1])
            u = (last - A).unit()
            sgn = -1 if (last - A).cross(prev - A) > 0 else 1
            P_ = last + u.perp() * (sgn * d)
            f.pt(pid, P_)
            f.seg(ids[-1], pid)
            f.seg("A", pid)
            f.right(ids[-1], "A", pid)
            f.length(ids[-1], pid, value=d)
            ids.append(pid)
        last = ids[-1]
        tot = a * a + b * b + sum(d * d for d in legs)
        xe = Exact.sqrt(tot)
        # the final hypotenuse carries x; replace nothing else
        f.length("A", last, "{x}", value=xe.value, role="unknown")
        # total turning angle at A must stay well below 180 (no overlap)
        tot_ang = sum(f.ang(ids[i], "A", ids[i + 1]) for i in range(len(ids) - 1))
        if tot_ang > 165:
            raise InvalidParams("stacked triangles wrap around")
        if min(f.ang(ids[i], "A", ids[i + 1]) for i in range(len(ids) - 1)) < 6:
            raise InvalidParams("sliver triangle")
        ac2 = a * a + b * b
        steps = [fm("In {tri}{A}{B}{C}: {A}{C}^{2} = $a^{2} + $b^{2} = $ac2.", a=a, b=b, ac2=ac2)]
        run = ac2
        prev = "C"
        for pid, d in zip(new_ids, legs):
            nxt = run + d * d
            steps.append(fm("In {tri}{A}$P$Q: {A}$Q^{2} = {A}$P^{2} + $d^{2} = $r + $dd = $n.",
                            P="{" + prev + "}", Q="{" + pid + "}", d=d, r=run, dd=d * d, n=nxt))
            run, prev = nxt, pid
        steps.append(fm("{x} = √$n = $x.", n=tot, x=xe.display()))
        ans = _len_answer(xe)
        q = rng.choice(["**Find *{x}***", "**Solve for *{x}***"])
        prob = Problem(self.name, p, f, q, ans, difficulty="medium")
        prob.solution = steps
        if not xe.is_rational():
            prob.extra_text = ["Give your answer in simplest radical form."]
        prob.check("answer:formula_vs_coords", xe.value, A.dist(f.P(last)), 1e-9, rel=True)
        for i in range(len(ids) - 1):
            prob.check(f"right_angle:{ids[i]}", 90.0, f.ang("A", ids[i], ids[i + 1]), 1e-9)
        # no overlap: new vertices lie outside the earlier triangles
        for pid in new_ids:
            P_ = f.P(pid)
            prob.require(f"no_overlap:{pid}", not Region(loop_polygon([A, B, C])).contains(P_))
        return prob


# =============================================================================
# M4 similar_triangles
# =============================================================================
_M4_ASKS = {"de_bc": ("BC", "DE", "DB"), "side_splitter": ("EC", "AE", "DB", "AD"),
            "hourglass": ("BD", "EB"), "algebraic": ("x",)}


def _to_base(A: V, B: V, C: V, others: Sequence[V]) -> List[V]:
    """Similarity (rotation + translation, reflection if needed) taking B to the origin,
    C onto the +x axis and A above it."""
    ang = (C - B).ang()
    out = [(P - B).rot(-ang) for P in (A, B, C) + tuple(others)]
    if out[0].y < 0:
        out = [V(P.x, -P.y) for P in out]
    return out


@register
class SimilarTriangles(ProblemGenerator):
    name = "similar_triangles"
    summary = ("Similar triangles: DE || BC (AD/AB = DE/BC), side-splitter theorem, hourglass "
               "(AC || BD), algebraic side-splitter with x and x + d.")
    tags = ("triangle", "length", "lines", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("mode", "choice", "de_bc", choices=("de_bc", "side_splitter", "hourglass", "algebraic")),
        ParamSpec("p", "int", 4, 1, 20, help="de_bc/side_splitter: AD; hourglass: EA; algebraic: x (= AD or AE)"),
        ParamSpec("q", "int", 2, 1, 20, help="de_bc/side_splitter: DB; hourglass: EB; algebraic: d"),
        ParamSpec("m", "int", 6, 1, 40, help="de_bc: DE; side_splitter: AE; hourglass: AC; algebraic: AE (or AD)"),
        ParamSpec("n", "int", 9, 1, 60, help="de_bc: BC; side_splitter: EC; hourglass: BD (derived when asked)"),
        ParamSpec("angle", "int", 60, 25, 140,
                  help="de_bc: angle B; side_splitter/algebraic: angle A; hourglass: angle AEC"),
        ParamSpec("ask", "choice", "BC", choices=("BC", "DE", "DB", "EC", "AE", "AD", "BD", "EB", "x"),
                  help="the unknown segment (its param value is derived)"),
        ParamSpec("form", "choice", "ab", choices=("ab", "ac"),
                  help="algebraic: x on side AB (AD = x, DB = x + d) or on AC"),
    )
    PRESETS = {
        "de_bc_4_2_6": dict(mode="de_bc", p=4, q=2, m=6, ask="BC", angle=65),
        "side_splitter_3_6_4": dict(mode="side_splitter", p=3, q=6, m=4, ask="EC", angle=60),
        "hourglass_4_6_6": dict(mode="hourglass", p=4, q=6, m=6, ask="BD", angle=80),
        "algebraic_4_2_6": dict(mode="algebraic", p=4, q=2, m=6, form="ab", angle=60),
    }
    GOLDEN = [
        (dict(mode="de_bc", p=4, q=2, m=6, ask="BC", angle=65), 9.0),
        (dict(mode="de_bc", p=3, q=2, n=10, ask="DE", angle=60), 6.0),
        (dict(mode="de_bc", p=4, m=6, n=9, ask="DB", angle=65), 2.0),
        (dict(mode="de_bc", p=3, q=4, m=5, ask="BC", angle=60), 35 / 3),
        (dict(mode="side_splitter", p=3, q=6, m=4, ask="EC", angle=60), 8.0),
        (dict(mode="side_splitter", q=6, m=4, n=8, ask="AD", angle=60), 3.0),
        (dict(mode="hourglass", p=4, q=6, m=6, ask="BD", angle=80), 9.0),
        (dict(mode="hourglass", p=4, m=6, n=9, ask="EB", angle=80), 6.0),
        (dict(mode="algebraic", p=4, q=2, m=6, form="ab", angle=60), 4.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        mode = pk("mode", lambda: rng.choice(["de_bc", "de_bc", "side_splitter", "hourglass", "algebraic"]))
        ask = pk("ask", lambda: rng.choice(_M4_ASKS[mode]))
        pk("form", lambda: rng.choice(["ab", "ac"]))
        want_int = rng.random() < 0.8
        vals = None
        for _ in range(200):
            if mode == "de_bc":
                p, q = rng.randint(2, 8), rng.randint(1, 8)
                m = rng.randint(max(2, round(0.5 * p)), max(3, round(1.6 * p)))
                n = Fraction(m * (p + q), p)
                if ask == "DE":
                    n = Fraction(rng.randint(max(3, round(0.6 * (p + q))), round(1.6 * (p + q)) + 1))
                    m = n * p / (p + q)
                if ask == "DB":
                    n = Fraction(m * (p + q), p)
                    if n.denominator != 1:
                        continue
                    q = Fraction(p) * (n - m) / m
                unknown = {"BC": n, "DE": m, "DB": q}[ask]
                givens = [p] + [x for k, x in (("BC", n), ("DE", m), ("DB", q)) if k != ask]
                vals = dict(p=p, q=q, m=m, n=n)
            elif mode == "side_splitter":
                p, q = rng.randint(2, 9), rng.randint(2, 9)
                m = rng.randint(2, 10)
                n = Fraction(q * m, p)
                if rng.random() < 0.3:
                    p, q = rng.choice([(3, 6), (4, 6), (2, 5), (6, 4), (5, 3)])
                    m = rng.randint(2, 10)
                    n = Fraction(q * m, p)
                vals = dict(p=p, q=q, m=m, n=n)
                if ask != "EC":
                    if n.denominator != 1:
                        continue
                uk = {"EC": "n", "AE": "m", "DB": "q", "AD": "p"}[ask]
                unknown = vals[uk]
                givens = [vals[k] for k in "pqmn" if k != uk]
            elif mode == "hourglass":
                p = rng.randint(3, 10)
                q = rng.randint(max(2, math.ceil(0.6 * p)), max(3, math.floor(1.8 * p)))
                m = rng.randint(max(3, math.ceil(0.7 * p)), math.floor(1.5 * p) + 2)
                n = Fraction(m * q, p)
                if ask == "EB" and n.denominator != 1:
                    continue
                vals = dict(p=p, q=q, m=m, n=n)
                unknown = n if ask == "BD" else Fraction(q)
                givens = [p, m] + ([q] if ask == "BD" else [n])
            else:
                x, d = rng.randint(2, 9), rng.randint(1, 6)
                m = rng.randint(2, 10)
                v = Fraction(m * (x + d), x)
                if v.denominator != 1:
                    continue
                vals = dict(p=x, q=d, m=m, n=v)
                unknown, givens = Fraction(x), [m, v]
            ok = all(Fraction(g).denominator == 1 for g in givens)
            if not ok:
                continue
            # the answer must not simply repeat a given length (congruent / symmetric
            # configurations make x guessable without the theorem)
            if any(Fraction(g) == Fraction(unknown) for g in givens):
                continue
            if Fraction(unknown).denominator == 1 or not want_int:
                break
        for k in "pqmn":
            val = vals[k]
            pk(k, lambda val=val: int(val) if Fraction(val).denominator == 1 else 0)
        lo, hi = {"de_bc": (45, 80), "side_splitter": (40, 100), "hourglass": (50, 130),
                  "algebraic": (40, 100)}[mode]
        pk("angle", lambda: rng.randint(lo, hi))
        return pk.values

    # ------------------------------------------------------------------
    def build(self, p, rng):
        mode, ask = p["mode"], p["ask"]
        if ask not in _M4_ASKS[mode]:
            raise InvalidParams(f"mode {mode} asks one of {_M4_ASKS[mode]}")
        return getattr(self, "_" + mode)(p, rng)

    def _tri_common(self, f: Figure, A, B, C, D, E) -> None:
        for pid, P in zip("ABCDE", (A, B, C, D, E)):
            f.pt(pid, P)
        f.poly(["A", "B", "C"])
        f.seg("D", "E")
        f.parallel("D", "E", 1)
        f.parallel("B", "C", 1)
        f.allow_rotation = False
        f.orientation_hint = 0.0

    def _tri_checks(self, prob: Problem, lo=25.0, hi=120.0) -> None:
        f = prob.figure
        prob.parallel_check("D", "E", "B", "C")
        prob.collinear("A", "D", "B")
        prob.collinear("A", "E", "C")
        prob.require("D_on_AB", 0 < proj_t(f.P("D"), f.P("A"), f.P("B")) < 1)
        prob.require("E_on_AC", 0 < proj_t(f.P("E"), f.P("A"), f.P("C")) < 1)
        for v, a, b in (("A", "B", "C"), ("B", "A", "C"), ("C", "A", "B")):
            ang = f.ang(a, v, b)
            if not (lo <= ang <= hi):
                raise InvalidParams(f"angle {v} = {ang:.1f} outside [{lo}, {hi}]")
        prob.check("similarity_ratio", f.dist("A", "D") / f.dist("A", "B"), f.dist("D", "E") / f.dist("B", "C"), 1e-9)

    def _de_bc(self, p, rng):
        ask = p["ask"]
        P_, Q_, M_, N_ = (Fraction(int(p[k])) for k in "pqmn")
        if ask == "BC":
            N_ = M_ * (P_ + Q_) / P_
            unk = N_
        elif ask == "DE":
            M_ = N_ * P_ / (P_ + Q_)
            unk = M_
        else:
            if N_ <= M_:
                raise InvalidParams("BC must exceed DE")
            Q_ = P_ * (N_ - M_) / M_
            unk = Q_
        if min(P_, Q_, M_, N_) <= 0:
            raise InvalidParams("lengths must be positive")
        s = P_ + Q_
        B, C = V(0, 0), V(float(N_), 0)
        A = vdir(p["angle"]) * float(s)
        t = float(P_ / s)
        D, E = A.lerp(B, t), A.lerp(C, t)
        f = Figure()
        self._tri_common(f, A, B, C, D, E)
        labels = {"AD": ("A", "D", P_), "DB": ("D", "B", Q_), "DE": ("D", "E", M_), "BC": ("B", "C", N_)}
        for key, (a, b, val) in labels.items():
            if key == ask:
                f.length(a, b, "{x}", value=float(val), role="unknown")
            else:
                f.length(a, b, value=float(val))
        st = [
            "{D}{E} {par} {B}{C}, so {angle}{A}{D}{E} = {angle}{A}{B}{C} and {angle}{A}{E}{D} = {angle}{A}{C}{B} (corresponding angles).",
            "Hence {tri}{A}{D}{E} ∼ {tri}{A}{B}{C} and {A}{D} / {A}{B} = {D}{E} / {B}{C}.",
        ]
        if ask == "BC":
            st += [fm("{A}{B} = $p + $q = $s.", p=P_, q=Q_, s=s),
                   fm("$p / $s = $m / {x}, so {x} = $m·$s / $p = $x.", p=P_, s=s, m=M_, x=unk)]
        elif ask == "DE":
            st += [fm("{A}{B} = $p + $q = $s.", p=P_, q=Q_, s=s),
                   fm("$p / $s = {x} / $n, so {x} = $n·$p / $s = $x.", p=P_, s=s, n=N_, x=unk)]
        else:
            st += [fm("$p / ($p + {x}) = $m / $n, so $p + {x} = $p·$n / $m = $ab.", p=P_, m=M_, n=N_, ab=P_ * N_ / M_),
                   fm("{x} = $ab − $p = $x.", ab=P_ * N_ / M_, p=P_, x=unk)]
        prob = Problem(self.name, p, f, rng.choice(["**Find *{x}***", "**Solve for *{x}***"]), _len_answer(unk))
        prob.extra_text = ["{D}{E} {par} {B}{C}."]
        prob.solution = st
        prob.check("answer:formula_vs_coords", float(unk), f.dist(*{"BC": "BC", "DE": "DE", "DB": "DB"}[ask]), 1e-9, rel=True)
        self._tri_checks(prob)
        return prob

    def _split_geometry(self, ang, AB, AC):
        a0 = rng_free = 270.0 - ang / 2.0
        A = V(0, 0)
        B = vdir(a0) * AB
        C = vdir(a0 + ang) * AC
        return A, B, C

    def _side_splitter(self, p, rng):
        ask = p["ask"]
        P_, Q_, M_, N_ = (Fraction(int(p[k])) for k in "pqmn")
        # p/q = m/n
        if ask == "EC":
            N_ = Q_ * M_ / P_
            unk = N_
        elif ask == "AE":
            M_ = P_ * N_ / Q_
            unk = M_
        elif ask == "DB":
            Q_ = P_ * N_ / M_
            unk = Q_
        else:
            P_ = Q_ * M_ / N_
            unk = P_
        if min(P_, Q_, M_, N_) <= 0:
            raise InvalidParams("lengths must be positive")
        A, B, C = self._split_geometry(p["angle"], float(P_ + Q_), float(M_ + N_))
        D = A.lerp(B, float(P_ / (P_ + Q_)))
        E = A.lerp(C, float(M_ / (M_ + N_)))
        A, B, C, D, E = _to_base(A, B, C, [D, E])
        f = Figure()
        self._tri_common(f, A, B, C, D, E)
        labels = {"AD": ("A", "D", P_), "DB": ("D", "B", Q_), "AE": ("A", "E", M_), "EC": ("E", "C", N_)}
        for key, (a, b, val) in labels.items():
            if key == ask:
                f.length(a, b, "{x}", value=float(val), role="unknown")
            else:
                f.length(a, b, value=float(val))
        vals = {"AD": P_, "DB": Q_, "AE": M_, "EC": N_}
        sym = {k: ("{x}" if k == ask else _ms_n(v)) for k, v in vals.items()}
        st = [
            "{D}{E} {par} {B}{C}, so {tri}{A}{D}{E} ∼ {tri}{A}{B}{C} and the side-splitter theorem gives {A}{D} / {D}{B} = {A}{E} / {E}{C}.",
            fm("$ad / $db = $ae / $ec.", ad=sym["AD"], db=sym["DB"], ae=sym["AE"], ec=sym["EC"]),
        ]
        if ask == "EC":
            st.append(fm("{x} = $db·$ae / $ad = $x.", db=Q_, ae=M_, ad=P_, x=unk))
        elif ask == "AE":
            st.append(fm("{x} = $ad·$ec / $db = $x.", db=Q_, ec=N_, ad=P_, x=unk))
        elif ask == "DB":
            st.append(fm("{x} = $ad·$ec / $ae = $x.", ae=M_, ec=N_, ad=P_, x=unk))
        else:
            st.append(fm("{x} = $db·$ae / $ec = $x.", db=Q_, ae=M_, ec=N_, x=unk))
        prob = Problem(self.name, p, f, rng.choice(["**Find *{x}***", "**Solve for *{x}***"]), _len_answer(unk))
        prob.extra_text = ["{D}{E} {par} {B}{C}."]
        prob.solution = st
        a, b = {"AD": "AD", "DB": "DB", "AE": "AE", "EC": "EC"}[ask]
        prob.check("answer:formula_vs_coords", float(unk), f.dist(a, b), 1e-9, rel=True)
        self._tri_checks(prob)
        return prob

    def _algebraic(self, p, rng):
        x, d, m = Fraction(int(p["p"])), Fraction(int(p["q"])), Fraction(int(p["m"]))
        v = m * (x + d) / x
        if v.denominator != 1:
            raise InvalidParams("algebraic: EC must be an integer")
        if min(x, d, m) <= 0:
            raise InvalidParams("positive lengths")
        form = p["form"]
        if form == "ab":
            AD, DB, AE, EC = x, x + d, m, v
        else:
            AD, DB, AE, EC = m, v, x, x + d
        A, B, C = self._split_geometry(p["angle"], float(AD + DB), float(AE + EC))
        D = A.lerp(B, float(AD / (AD + DB)))
        E = A.lerp(C, float(AE / (AE + EC)))
        A, B, C, D, E = _to_base(A, B, C, [D, E])
        f = Figure()
        self._tri_common(f, A, B, C, D, E)
        dd = _ms_n(d)
        if form == "ab":
            f.length("A", "D", "{x}", value=float(AD), role="unknown")
            f.length("D", "B", "{x} + " + dd, value=float(DB))
            f.length("A", "E", value=float(AE))
            f.length("E", "C", value=float(EC))
            ratio = fm("{x} / ({x} + $d) = $m / $v", d=d, m=m, v=v)
            measured = f.dist("A", "D")
            s1, s2 = m, v
        else:
            f.length("A", "D", value=float(AD))
            f.length("D", "B", value=float(DB))
            f.length("A", "E", "{x}", value=float(AE), role="unknown")
            f.length("E", "C", "{x} + " + dd, value=float(EC))
            ratio = fm("$m / $v = {x} / ({x} + $d)", d=d, m=m, v=v)
            measured = f.dist("A", "E")
            s1, s2 = m, v
        st = [
            "{D}{E} {par} {B}{C}, so by the side-splitter theorem {A}{D} / {D}{B} = {A}{E} / {E}{C}.",
            ratio + ".",
            fm("Cross-multiplying: $v{x} = $m{x} + $md, so $vm{x} = $md.", v=v, m=m, md=m * d, vm=v - m),
            fm("{x} = $md / $vm = $x.", md=m * d, vm=v - m, x=x),
            fm("Check: {x} + $d = $s and $x / $s = $m / $v.", d=d, s=x + d, x=x, m=m, v=v),
        ]
        prob = Problem(self.name, p, f, rng.choice(["**Solve for *{x}***", "**Find *{x}***"]), _len_answer(x))
        prob.extra_text = ["{D}{E} {par} {B}{C}."]
        prob.solution = st
        prob.check("answer:formula_vs_coords", float(m * d / (v - m)), measured, 1e-9, rel=True)
        self._tri_checks(prob)
        return prob

    def _hourglass(self, p, rng):
        ask = p["ask"]
        P_, Q_, M_, N_ = (Fraction(int(p[k])) for k in "pqmn")
        if ask == "BD":
            N_ = M_ * Q_ / P_
            unk = N_
        else:
            Q_ = N_ * P_ / M_
            unk = Q_
        if min(P_, Q_, M_, N_) <= 0:
            raise InvalidParams("lengths must be positive")
        th = math.radians(p["angle"])
        pf, mf = float(P_), float(M_)
        disc = mf * mf - (pf * math.sin(th)) ** 2
        if disc <= 0:
            raise InvalidParams("no triangle with these EA, AC and angle AEC")
        r = pf * math.cos(th) + math.sqrt(disc)
        if not (0.5 * pf <= r <= 2.0 * pf) or not (0.5 <= float(Q_ / P_) <= 2.2):
            raise InvalidParams("EC out of range")
        E = V(0, 0)
        A = vdir(180.0 - p["angle"] / 2.0) * pf
        C = vdir(180.0 + p["angle"] / 2.0) * r
        rot = 90.0 - (A - C).ang()
        A, C = A.rot(rot), C.rot(rot)
        k = float(Q_ / P_)
        B, D = A * (-k), C * (-k)
        f = Figure()
        for pid, P in zip("ABCDE", (A, B, C, D, E)):
            f.pt(pid, P)
        f.segs("AC", "BD", "AB", "CD")
        f.parallel("A", "C", 1)
        f.parallel("D", "B", 1)     # D->B has the same direction as A->C
        f.allow_rotation = False
        f.orientation_hint = 0.0
        sEA, sAC = -_side_toward(E, A, C), -_side_toward(A, C, E)
        sEB, sBD = -_side_toward(E, B, D), -_side_toward(B, D, E)
        f.length("E", "A", value=float(P_), side=sEA)
        f.length("A", "C", value=float(M_), side=sAC)
        if ask == "BD":
            f.length("E", "B", value=float(Q_), side=sEB)
            f.length("B", "D", "{x}", value=float(N_), role="unknown", side=sBD)
        else:
            f.length("E", "B", "{x}", value=float(Q_), role="unknown", side=sEB)
            f.length("B", "D", value=float(N_), side=sBD)
        st = [
            "{A}{C} {par} {B}{D}, so {angle}{E}{A}{C} = {angle}{E}{B}{D} and {angle}{E}{C}{A} = {angle}{E}{D}{B} (alternate angles).",
            "Hence {tri}{E}{A}{C} ∼ {tri}{E}{B}{D}, so {E}{B} / {E}{A} = {B}{D} / {A}{C}.",
        ]
        if ask == "BD":
            st.append(fm("$q / $p = {x} / $m, so {x} = $m·$q / $p = $x.", q=Q_, p=P_, m=M_, x=unk))
        else:
            st.append(fm("{x} / $p = $n / $m, so {x} = $p·$n / $m = $x.", n=N_, p=P_, m=M_, x=unk))
        prob = Problem(self.name, p, f, rng.choice(["**Find *{x}***", "**Solve for *{x}***"]), _len_answer(unk))
        prob.extra_text = ["{A}{C} {par} {B}{D}; {A}{B} and {C}{D} meet at {E}."]
        prob.solution = st
        prob.check("answer:formula_vs_coords", float(unk), f.dist("B", "D") if ask == "BD" else f.dist("E", "B"), 1e-9, rel=True)
        prob.parallel_check("A", "C", "B", "D")
        prob.collinear("A", "E", "B")
        prob.collinear("C", "E", "D")
        prob.check("hourglass:AC", float(M_), f.dist("A", "C"), 1e-9, rel=True)
        prob.check("hourglass:angle", float(p["angle"]), f.ang("A", "E", "C"), 1e-7)
        for v_, a_, b_ in (("A", "E", "C"), ("C", "E", "A")):
            if f.ang(a_, v_, b_) < 20:
                raise InvalidParams("hourglass triangle too thin")
        return prob


# =============================================================================
# M5 quad_area
# =============================================================================
_HO_PAIRS = {12: (5, 9, 16), 8: (6, 15), 6: (8,), 4: (3,), 3: (4,), 5: (12,), 15: (8, 20)}
_RHOMBI = ((6, 8), (8, 6), (12, 16), (16, 12), (10, 24), (24, 10), (18, 24), (24, 18), (16, 30), (30, 16))
_M5_SHAPES = ("rectangle", "parallelogram", "trapezoid", "right_trapezoid", "rhombus", "l_shape")
_M5_ASKS = {"rectangle": ("area", "height", "perimeter"), "parallelogram": ("area", "height", "perimeter"),
            "trapezoid": ("area", "height", "perimeter"), "right_trapezoid": ("area", "height", "perimeter"),
            "rhombus": ("area", "height", "perimeter"), "l_shape": ("area", "perimeter")}
_NAMES = {"rectangle": "rectangle", "parallelogram": "parallelogram", "trapezoid": "trapezoid",
          "right_trapezoid": "trapezoid", "rhombus": "rhombus", "l_shape": "shape"}


def _hyp_ex(x, y) -> Exact:
    return Exact.sqrt(int(x) * int(x) + int(y) * int(y))


@register
class QuadArea(ProblemGenerator):
    name = "quad_area"
    summary = ("Areas / heights / perimeters of rectangles, parallelograms, trapezoids, right "
               "trapezoids, rhombi (diagonals) and L-shapes.")
    tags = ("polygon", "area", "length", "easy")
    difficulty = "easy"
    PARAMS = (
        ParamSpec("shape", "choice", "trapezoid", choices=_M5_SHAPES),
        ParamSpec("ask", "choice", "area", choices=("area", "height", "perimeter"),
                  help="area | height (x from a given area; rhombus: half diagonal) | perimeter "
                       "(not height for l_shape; trapezoid perimeter needs o1 = o2)"),
        ParamSpec("b", "int", 14, 2, 40,
                  help="base AB (rectangle width, trapezoid bottom base, rhombus diagonal AC, L-shape width)"),
        ParamSpec("h", "int", 12, 2, 30, help="height (rhombus: diagonal BD; L-shape: total height)"),
        ParamSpec("o1", "int", 5, 0, 30,
                  help="parallelogram/trapezoid: horizontal offset AH of the top-left vertex; L-shape: notch width"),
        ParamSpec("o2", "int", 5, 0, 30,
                  help="trapezoid/right trapezoid: offset of C behind B; L-shape: notch height"),
        ParamSpec("distractor", "bool", False, help="also label the slanted side (area asks)"),
        ParamSpec("units", "choice", "", choices=("", "cm", "m", "in", "ft"), help="length unit shown in the text"),
    )
    PRESETS = {
        "trapezoid_14_5_5_12": dict(shape="trapezoid", ask="area", b=14, o1=5, o2=5, h=12),
        "parallelogram_10_6": dict(shape="parallelogram", ask="area", b=10, h=6, o1=8, distractor=True),
        "rhombus_12_16": dict(shape="rhombus", ask="area", b=12, h=16),
        "l_shape": dict(shape="l_shape", ask="area", b=10, h=8, o1=4, o2=3),
    }
    GOLDEN = [
        (dict(shape="trapezoid", ask="area", b=14, o1=5, o2=5, h=12), 108.0),
        (dict(shape="trapezoid", ask="perimeter", b=14, o1=5, o2=5, h=12), 44.0),
        (dict(shape="trapezoid", ask="height", b=14, o1=5, o2=5, h=12), 12.0),
        (dict(shape="rectangle", ask="area", b=8, h=5), 40.0),
        (dict(shape="rectangle", ask="perimeter", b=8, h=5), 26.0),
        (dict(shape="parallelogram", ask="area", b=10, h=6, o1=8), 60.0),
        (dict(shape="parallelogram", ask="perimeter", b=10, h=6, o1=8), 40.0),
        (dict(shape="right_trapezoid", ask="perimeter", b=14, o2=5, h=12), 48.0),
        (dict(shape="right_trapezoid", ask="area", b=14, o2=5, h=12), 138.0),
        (dict(shape="rhombus", ask="area", b=12, h=16), 96.0),
        (dict(shape="rhombus", ask="perimeter", b=12, h=16), 40.0),
        (dict(shape="rhombus", ask="height", b=12, h=16), 8.0),
        (dict(shape="l_shape", ask="area", b=10, h=8, o1=4, o2=3), 68.0),
        (dict(shape="l_shape", ask="perimeter", b=10, h=8, o1=4, o2=3), 36.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        shape = pk("shape", lambda: rng.choice(_M5_SHAPES))
        ask = pk("ask", lambda: rng.choice(_M5_ASKS[shape]))
        h, o = rng.choice([(hh, oo) for hh, os_ in _HO_PAIRS.items() for oo in os_])
        b = o1 = o2 = 0
        if shape == "rectangle":
            b = rng.randint(4, 20)
            h = rng.randint(max(2, math.ceil(b / 3.5)), min(16, b * 2))
            if h == b and ask == "height":
                h = b - 1 if b > 4 else b + 1      # a square would make x = AB guessable
        elif shape == "parallelogram":
            if ask != "perimeter" and rng.random() < 0.5:
                h, o = rng.randint(3, 12), rng.randint(2, 8)
            b = rng.randint(max(o + 2, 5), max(o + 3, min(20, int(3.4 * h) - o)))
            o1 = o
        elif shape == "trapezoid":
            o1 = o
            os_ = _HO_PAIRS[h]
            o2 = o if (ask == "perimeter" or rng.random() < 0.4) else rng.choice(os_)
            t = rng.randint(3, max(3, min(14, int(3.4 * h) - o1 - o2)))
            b = t + o1 + o2
        elif shape == "right_trapezoid":
            o2 = o
            t = rng.randint(3, max(3, min(14, int(3.4 * h) - o2)))
            b = t + o2
        elif shape == "rhombus":
            b, h = rng.choice(_RHOMBI) if (ask == "perimeter" or rng.random() < 0.6) else \
                (2 * rng.randint(3, 10), 2 * rng.randint(3, 10))
        else:
            b, h = rng.randint(8, 20), rng.randint(6, 16)
            o1, o2 = rng.randint(2, max(2, b - 4)), rng.randint(2, max(2, h - 3))
        pk("b", lambda: b)
        pk("h", lambda: h)
        pk("o1", lambda: o1)
        pk("o2", lambda: o2)
        pk("distractor", lambda: rng.random() < 0.4)
        pk("units", lambda: rng.choice(["", "", "cm", "m", "in"]))
        return pk.values

    def build(self, p, rng):
        shape, ask = p["shape"], p["ask"]
        if ask not in _M5_ASKS[shape]:
            raise InvalidParams(f"{shape} does not support ask={ask}")
        b, h, o1, o2 = (int(p[k]) for k in ("b", "h", "o1", "o2"))
        if b <= 0 or h <= 0:
            raise InvalidParams("b, h must be positive")
        u = p["units"]
        L1, L2 = _units_sfx(u, 1), _units_sfx(u, 2)
        f = Figure()
        f.allow_rotation = False
        f.orientation_hint = 0.0
        nm = _NAMES[shape]
        extra: List[str] = []
        steps: List[str] = []
        per_sides: List[Tuple[str, str]] = []
        H_id = None
        if shape == "rectangle":
            pts = [V(0, 0), V(b, 0), V(b, h), V(0, h)]
            ids = ["A", "B", "C", "D"]
            area = Fraction(b * h)
            for i, P in zip(ids, pts):
                f.pt(i, P)
            f.poly(ids)
            f.right("A", "B", "D")
            f.right("C", "D", "B")
            f.length("A", "B", value=b, side=-1)
            extra.append("{A}{B}{C}{D} is a rectangle.")
            per = Exact.q(2 * (b + h))
            per_sides = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]
            if ask == "height":
                f.length("B", "C", "{x}", value=h, role="unknown", side=-1)
                f.label(centroid([f.P(i) for i in ("A", "B", "C", "D")]), fm("Area = $A$u", A=area, u=L2),
                        dir=None, ref="the area of {A}{B}{C}{D}")
                xe = _exq(h)
                steps = [fm("Area = length × width, so $A = $b × {x}.", A=area, b=b),
                         fm("{x} = $A / $b = $h.", A=area, b=b, h=h)]
                x_seg = ("B", "C")
            else:
                f.length("B", "C", value=h, side=-1)
                if ask == "area":
                    steps = [fm("Area of a rectangle = length × width = $b × $h = $A.", b=b, h=h, A=area)]
                else:
                    steps = [fm("Opposite sides are equal, so the perimeter is 2($b + $h) = $P.", b=b, h=h, P=per)]
        elif shape in ("parallelogram", "trapezoid", "right_trapezoid"):
            if shape == "parallelogram":
                if not (0 < o1 < b):
                    raise InvalidParams("parallelogram needs 0 < o1 < b (foot of the height on the base)")
                t = b
                pts = [V(0, 0), V(b, 0), V(b + o1, h), V(o1, h)]
                area = Fraction(b * h)
            else:
                if shape == "right_trapezoid":
                    o1 = 0
                t = b - o1 - o2
                if t <= 0 or o1 < 0 or o2 <= 0 or (shape == "trapezoid" and o1 <= 0):
                    raise InvalidParams("trapezoid offsets must be positive and leave a top base")
                pts = [V(0, 0), V(b, 0), V(o1 + t, h), V(o1, h)]
                area = Fraction((b + t) * h, 2)
            ids = ["A", "B", "C", "D"]
            for i, P in zip(ids, pts):
                f.pt(i, P)
            f.poly(ids)
            if shape == "right_trapezoid":
                f.right("A", "B", "D")
                f.right("D", "A", "C")
                hseg = ("D", "A")
            else:
                H_id = "H"
                f.pt("H", V(o1, 0), show=(ask == "perimeter"))
                f.seg("D", "H", style="dashed")
                f.right("H", "D", "B")
                hseg = ("D", "H")
            hs = _side_toward(f.P(hseg[0]), f.P(hseg[1]), f.P("B"))
            if shape == "right_trapezoid":
                hs = -hs
            slant_l = _hyp_ex(o1, h)
            slant_r = _hyp_ex(o2 if shape != "parallelogram" else o1, h)
            if shape == "parallelogram":
                extra.append("{A}{B}{C}{D} is a parallelogram.")
                per = Exact.q(2 * b) + slant_l * 2
            elif shape == "trapezoid":
                extra.append("{A}{B} {par} {D}{C}.")
                per = Exact.q(b + t) + slant_l + slant_r
            else:
                extra.append("{A}{B} {par} {D}{C}.")
                per = Exact.q(b + t + h) + slant_r
            per_sides = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]
            base_name = "base" if shape == "parallelogram" else "bases"
            if ask == "perimeter":
                if shape == "trapezoid" and o1 != o2:
                    raise InvalidParams("trapezoid perimeter needs an isosceles trapezoid (o1 = o2)")
                if shape == "parallelogram":
                    f.length("D", "C", value=b, side=+1)
                    f.length("A", "H", value=o1, side=-1)
                    f.length("D", "H", value=h, side=hs)
                    steps = [
                        fm("In right {tri}{A}{H}{D}: {A}{D} = √($o^{2} + $h^{2}) = √$s = $ad.", o=o1, h=h, s=o1 * o1 + h * h, ad=slant_l.display()),
                        fm("Opposite sides of a parallelogram are equal: {A}{B} = {D}{C} = $b, {B}{C} = {A}{D} = $ad.", b=b, ad=slant_l.display()),
                        fm("Perimeter = 2($b + $ad) = $P.", b=b, ad=slant_l.display(), P=per.display()),
                    ]
                elif shape == "trapezoid":
                    f.length("A", "B", value=b, side=-1)
                    f.length("D", "C", value=t, side=+1)
                    f.length("D", "H", value=h, side=hs)
                    f.tick("A", "D")
                    f.tick("B", "C")
                    extra.append("{A}{D} = {B}{C}.")
                    steps = [
                        fm("The trapezoid is isosceles, so {A}{H} = ($b − $t) / 2 = $o.", b=b, t=t, o=o1),
                        fm("In right {tri}{A}{H}{D}: {A}{D} = √($o^{2} + $h^{2}) = $ad = {B}{C}.", o=o1, h=h, ad=slant_l.display()),
                        fm("Perimeter = $b + $t + 2·$ad = $P.", b=b, t=t, ad=slant_l.display(), P=per.display()),
                    ]
                else:
                    f.length("A", "B", value=b, side=-1)
                    f.length("D", "C", value=t, side=+1)
                    f.length("D", "A", value=h, side=hs)
                    steps = [
                        fm("Drop the perpendicular from {C} to {A}{B}; it has length $h and cuts off $b − $t = $o.", h=h, b=b, t=t, o=o2),
                        fm("So {B}{C} = √($o^{2} + $h^{2}) = $bc.", o=o2, h=h, bc=slant_r.display()),
                        fm("Perimeter = $b + $t + $h + $bc = $P.", b=b, t=t, h=h, bc=slant_r.display(), P=per.display()),
                    ]
            else:
                f.length("A", "B", value=b, side=-1)
                if shape != "parallelogram":
                    f.length("D", "C", value=t, side=+1)
                if ask == "height":
                    f.length(hseg[0], hseg[1], "{x}", value=h, role="unknown", side=hs)
                    xe = _exq(h)
                    x_seg = hseg
                    f.label(centroid([f.P(i) for i in ("A", "B", "C", "D")]), fm("Area = $A$u", A=area, u=L2),
                        dir=None, ref="the area of {A}{B}{C}{D}")
                    if shape == "parallelogram":
                        steps = [fm("Area = base × height, so $A = $b·{x}.", A=area, b=b),
                                 fm("{x} = $A / $b = $h.", A=area, b=b, h=h)]
                    else:
                        steps = [fm("Area = ½(sum of parallel sides) × height, so $A = ½($b + $t)·{x} = $s{x}.",
                                    A=area, b=b, t=t, s=Fraction(b + t, 2)),
                                 fm("{x} = $A / $s = $h.", A=area, s=Fraction(b + t, 2), h=h)]
                else:
                    f.length(hseg[0], hseg[1], value=h, side=hs)
                    if p["distractor"] and shape != "right_trapezoid" and slant_l.is_rational() and o1 > 0:
                        f.length("A", "D", value=slant_l.value, side=-_side_toward(f.P("A"), f.P("D"), f.P("B")))
                    if shape == "parallelogram":
                        steps = [fm("Area of a parallelogram = base × perpendicular height = $b × $h = $A.", b=b, h=h, A=area)]
                        if p["distractor"] and slant_l.is_rational():
                            steps.insert(0, fm("The slanted side $s is not the height; use the perpendicular height $h.",
                                               s=slant_l.display(), h=h))
                    else:
                        steps = [fm("Area of a trapezoid = ½({A}{B} + {D}{C}) × height.", ),
                                 fm("= ½($b + $t) × $h = $s × $h = $A.", b=b, t=t, h=h, s=Fraction(b + t, 2), A=area)]
            if H_id:
                pass
        elif shape == "rhombus":
            if b % 2 or h % 2:
                raise InvalidParams("rhombus diagonals must be even (half diagonals are labelled)")
            e1, e2 = b // 2, h // 2
            pts = [V(-e1, 0), V(0, -e2), V(e1, 0), V(0, e2)]
            ids = ["A", "B", "C", "D"]
            for i, P in zip(ids, pts):
                f.pt(i, P)
            f.pt("E", V(0, 0))
            f.poly(ids)
            f.seg("A", "C", style="dashed")
            f.seg("B", "D", style="dashed")
            f.right("E", "C", "D")
            area = Fraction(b * h, 2)
            side = _hyp_ex(e1, e2)
            per = side * 4
            per_sides = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]
            extra.append("{A}{B}{C}{D} is a rhombus; its diagonals meet at {E}.")
            f.length("A", "E", value=e1, side=+1)
            if ask == "height":
                f.length("E", "D", "{x}", value=e2, role="unknown", side=-1)
                xe = _exq(e2)
                x_seg = ("E", "D")
                f.label(centroid([f.P(i) for i in ("A", "B", "C", "D")]), fm("Area = $A$u", A=area, u=L2),
                        dir=None, ref="the area of {A}{B}{C}{D}")
                steps = [
                    "The diagonals of a rhombus bisect each other at right angles.",
                    fm("{A}{C} = 2·$e = $d and {B}{D} = 2{x}; area = ½·{A}{C}·{B}{D} = ½·$d·2{x} = $d{x}.", e=e1, d=b),
                    fm("$d{x} = $A, so {x} = $A / $d = $x.", d=b, A=area, x=e2),
                ]
            else:
                f.length("E", "D", value=e2, side=-1)
                if ask == "area":
                    steps = [
                        "The diagonals of a rhombus bisect each other at right angles.",
                        fm("{A}{C} = 2·$e1 = $d1 and {B}{D} = 2·$e2 = $d2.", e1=e1, e2=e2, d1=b, d2=h),
                        fm("Area = ½·{A}{C}·{B}{D} = ½·$d1·$d2 = $A.", d1=b, d2=h, A=area),
                    ]
                else:
                    steps = [
                        "The diagonals of a rhombus bisect each other at right angles, so {tri}{A}{E}{D} is right-angled at {E}.",
                        fm("{A}{D} = √($e1^{2} + $e2^{2}) = √$s = $ad.", e1=e1, e2=e2, s=e1 * e1 + e2 * e2, ad=side.display()),
                        fm("All four sides are equal: perimeter = 4·$ad = $P.", ad=side.display(), P=per.display()),
                    ]
        else:   # l_shape
            W, Hh, wn, hn = b, h, o1, o2
            if not (0 < wn < W and 0 < hn < Hh):
                raise InvalidParams("notch must be inside the rectangle")
            pts = [V(0, 0), V(W, 0), V(W, Hh - hn), V(W - wn, Hh - hn), V(W - wn, Hh), V(0, Hh)]
            ids = ["A", "B", "C", "D", "E", "F"]
            for i, P in zip(ids, pts):
                f.pt(i, P, show=False)
            f.poly(ids)
            f.length("A", "B", value=W, side=-1)
            f.length("F", "A", value=Hh, side=-1)
            f.length("C", "D", value=wn, side=+1 if False else _side_toward(f.P("C"), f.P("D"), V(W, Hh)))
            f.length("D", "E", value=hn, side=_side_toward(f.P("D"), f.P("E"), V(W, Hh)))
            area = Fraction(W * Hh - wn * hn)
            per = Exact.q(2 * (W + Hh))
            per_sides = [(ids[i], ids[(i + 1) % 6]) for i in range(6)]
            extra.append("All corners are right angles.")
            if ask == "area":
                steps = [
                    fm("Complete the $W × $H rectangle: area $R.", W=W, H=Hh, R=W * Hh),
                    fm("The missing corner is a $wn × $hn rectangle: area $N.", wn=wn, hn=hn, N=wn * hn),
                    fm("Area = $R − $N = $A.", R=W * Hh, N=wn * hn, A=area),
                ]
            else:
                steps = [
                    fm("The two unlabelled edges are $W − $wn = $a and $H − $hn = $c.", W=W, wn=wn, a=W - wn, H=Hh, hn=hn, c=Hh - hn),
                    fm("Perimeter = $W + $c + $wn + $hn + $a + $H = $P.", W=W, c=Hh - hn, wn=wn, hn=hn, a=W - wn, H=Hh, P=per),
                    "(Equivalently, the horizontal edges add to 2×width and the vertical edges to 2×height.)",
                ]
        if u:
            extra.append(f"All lengths are in {_UNIT_WORDS.get(u, u)}.")
        region = Region(loop_polygon([f.P(i) for i in ids]))
        if ask == "area":
            f.shade(region)
            ex = _exq(area)
            ans = _area_answer(ex, "exact", L2)
            q = rng.choice([f"**Find the area of the {nm}**", "**Find the area**", "**Find the shaded area**"])
        elif ask == "perimeter":
            ex = per
            ans = _len_answer(ex, L1, symbol="Perimeter")
            q = rng.choice([f"**Find the perimeter of the {nm}**", "**Find the perimeter**"])
        else:
            ex = xe
            ans = _len_answer(ex, L1)
            q = rng.choice(["**Find *{x}***", "**Solve for *{x}***"])
        prob = Problem(self.name, p, f, q, ans, difficulty=self.difficulty)
        prob.extra_text = extra
        prob.solution = steps + ([] if ask == "height" else
                                 [f"{'Area' if ask == 'area' else 'Perimeter'} = {ans.display}."])
        # checks
        prob.check("area:green_vs_shoelace", float(area), region.area(), 1e-9, rel=True)
        prob.check("area:polygon", float(area), polygon_area([f.P(i) for i in ids]), 1e-9, rel=True)
        if ask == "area":
            prob.check("answer:area_formula_vs_coords", ex.value, region.area(), 1e-9, rel=True)
        elif ask == "perimeter":
            prob.check("answer:perimeter_vs_coords", ex.value, sum(f.dist(a_, b_) for a_, b_ in per_sides), 1e-9, rel=True)
        else:
            prob.check("answer:height_vs_coords", ex.value, f.dist(*x_seg), 1e-9, rel=True)
            prob.check("height:area_consistency", float(area), region.area(), 1e-9, rel=True)
        if shape in ("parallelogram", "trapezoid", "right_trapezoid"):
            prob.parallel_check("A", "B", "D", "C")
            if shape == "parallelogram":
                prob.parallel_check("A", "D", "B", "C")
            if H_id:
                prob.require("height_foot_on_base", 0 < proj_t(f.P("H"), f.P("A"), f.P("B")) < 1)
                prob.check("height_perpendicular", 90.0, f.ang("D", "H", "B"), 1e-9)
        if shape == "rhombus":
            for a_, b_ in per_sides:
                prob.check(f"rhombus_side:{a_}{b_}", side.value, f.dist(a_, b_), 1e-9, rel=True)
        return prob


# =============================================================================
# M6 triangle_area
# =============================================================================
_M6_PAIRS = {12: (5, 9, 16, 35), 8: (6, 15), 24: (7, 10, 18, 32), 15: (8, 20), 16: (12, 30), 20: (15, 21),
             3: (4,), 4: (3,), 6: (8,)}


@register
class TriangleArea(ProblemGenerator):
    name = "triangle_area"
    summary = ("Triangle made of two Pythagorean right triangles glued along the altitude AH: area from "
               "three sides, the altitude, or a second altitude (foot possibly on an extension).")
    tags = ("triangle", "area", "length", "medium")
    difficulty = "medium"
    PARAMS = (
        ParamSpec("config", "choice", "foot_inside", choices=("foot_inside", "obtuse"),
                  help="foot_inside: BC = p + q; obtuse: H beyond C, BC = p − q"),
        ParamSpec("h", "int", 12, 3, 24, help="altitude AH (12, 8, 24, 15, 16, 20; 3, 4, 6 only foot_inside)"),
        ParamSpec("p", "int", 5, 3, 35, help="BH (with h: AB = sqrt(p^2 + h^2) integer)"),
        ParamSpec("q", "int", 9, 3, 35, help="CH (with h: AC integer)"),
        ParamSpec("ask", "choice", "area", choices=("area", "altitude", "second_altitude"),
                  help="area from the three sides | altitude AH | altitude from B or C to the opposite side"),
        ParamSpec("alt_from", "choice", "B", choices=("B", "C"), help="second_altitude: from B (to AC) or C (to AB)"),
        ParamSpec("units", "choice", "", choices=("", "cm", "m", "in")),
    )
    PRESETS = {
        "13_14_15": dict(config="foot_inside", h=12, p=5, q=9, ask="area"),
        "13_14_15_altitude_B": dict(config="foot_inside", h=12, p=5, q=9, ask="second_altitude", alt_from="B"),
        "obtuse_20_13_11": dict(config="obtuse", h=12, p=16, q=5, ask="area"),
        "extension_foot": dict(config="foot_inside", h=12, p=16, q=35, ask="second_altitude", alt_from="B"),
    }
    GOLDEN = [
        (dict(config="foot_inside", h=12, p=5, q=9, ask="area"), 84.0),
        (dict(config="foot_inside", h=12, p=5, q=9, ask="altitude"), 12.0),
        (dict(config="foot_inside", h=12, p=5, q=9, ask="second_altitude", alt_from="B"), 11.2),
        (dict(config="foot_inside", h=12, p=5, q=9, ask="second_altitude", alt_from="C"), 168 / 13),
        (dict(config="obtuse", h=12, p=16, q=5, ask="area"), 66.0),
        (dict(config="foot_inside", h=12, p=16, q=35, ask="second_altitude", alt_from="B"), 612 / 37),
        (dict(config="foot_inside", h=4, p=3, q=3, ask="area"), 12.0),
    ]

    def sample(self, rng, fixed):
        pk = Picker(self, rng, fixed)
        cfg = pk("config", lambda: rng.choice(["foot_inside", "foot_inside", "obtuse"]))
        hs = [12, 12, 8, 24, 15, 16, 20] + ([3, 4, 6] if cfg == "foot_inside" else [])
        h = pk("h", lambda: rng.choice(hs))
        offs = _M6_PAIRS.get(h, (h,))
        for _ in range(50):
            a, b = rng.choice(offs), rng.choice(offs)
            if cfg == "obtuse":
                if a == b:
                    continue
                a, b = max(a, b), min(a, b)
                if a - b < 0.25 * h or a > 3.2 * h:
                    continue
            else:
                if a + b > 3.8 * h:
                    continue
            break
        if rng.random() < 0.5 and cfg == "foot_inside":
            a, b = b, a
        pk("p", lambda: a)
        pk("q", lambda: b)
        pk("ask", lambda: rng.choice(["area", "area", "altitude", "second_altitude"]))
        pk("alt_from", lambda: rng.choice(["B", "C"]))
        pk("units", lambda: rng.choice(["", "", "cm", "m"]))
        return pk.values

    def build(self, p, rng):
        cfg, h, pp, qq, ask = p["config"], int(p["h"]), int(p["p"]), int(p["q"]), p["ask"]
        if min(h, pp, qq) <= 0:
            raise InvalidParams("positive lengths")
        ab2, ac2 = pp * pp + h * h, qq * qq + h * h
        if not (_is_sq(ab2) and _is_sq(ac2)):
            raise InvalidParams("AB and AC must be integers (Pythagorean pairs with h)")
        AB, AC = math.isqrt(ab2), math.isqrt(ac2)
        if cfg == "foot_inside":
            BC = pp + qq
            Bp, Cp = V(-pp, 0), V(qq, 0)
        else:
            if pp <= qq:
                raise InvalidParams("obtuse config needs p > q")
            BC = pp - qq
            Bp, Cp = V(-pp, 0), V(-qq, 0)
        Hp, Ap = V(0, 0), V(0, h)
        area = Fraction(BC * h, 2)
        u = p["units"]
        L1, L2 = _units_sfx(u, 1), _units_sfx(u, 2)
        f = Figure()
        f.allow_rotation = False
        f.orientation_hint = 0.0
        f.pt("A", Ap)
        f.pt("B", Bp)
        f.pt("C", Cp)
        f.poly(["A", "B", "C"])
        f.length("A", "B", value=AB)
        f.length("A", "C", value=AC)
        f.length("B", "C", value=BC, side=-1)
        extra: List[str] = []
        # solution: locate the foot of the altitude from A by the two Pythagoras equations
        ft = "{H}" if ask == "altitude" else "{AUX1}"
        if cfg == "foot_inside":
            y = Fraction(ab2 - ac2 + BC * BC, 2 * BC)        # = BH
            core = [
                fm("Let $F be the foot of the altitude from {A}, with {B}$F = y and $F{C} = $bc − y.", F=ft, bc=BC),
                fm("{A}$F^{2} = $ab^{2} − y^{2} = $ac^{2} − ($bc − y)^{2}, so $ab2 − y^{2} = $ac2 − $bc2 + ${bc2y}y − y^{2}.",
                   F=ft, ab=AB, ac=AC, bc=BC, ab2=ab2, ac2=ac2, bc2=BC * BC, bc2y=2 * BC),
                fm("$k y = $r, so y = $y and {A}$F = √($ab2 − $y2) = $h.", k=2 * BC, r=ab2 - ac2 + BC * BC, y=y,
                   F=ft, ab2=ab2, y2=y * y, h=h),
            ]
        else:
            y = Fraction(ab2 - ac2 - BC * BC, 2 * BC)        # = CH (beyond C)
            core = [
                fm("{angle}{C} is obtuse, so the foot $F of the altitude from {A} lies on {B}{C} extended beyond {C}; let {C}$F = y.", F=ft),
                fm("{A}$F^{2} = $ac^{2} − y^{2} = $ab^{2} − ($bc + y)^{2}, so $ac2 − y^{2} = $ab2 − $bc2 − ${bc2y}y − y^{2}.",
                   F=ft, ab=AB, ac=AC, bc=BC, ab2=ab2, ac2=ac2, bc2=BC * BC, bc2y=2 * BC),
                fm("$k y = $r, so y = $y and {A}$F = √($ac2 − $y2) = $h.", k=2 * BC, r=ab2 - ac2 - BC * BC, y=y,
                   F=ft, ac2=ac2, y2=y * y, h=h),
            ]
        if ask == "altitude":
            f.pt("H", Hp)
            f.seg("A", "H", style="dashed")
            if cfg == "obtuse":
                f.seg("C", "H", style="dashed")
            f.right("H", "A", "B")
            f.length("A", "H", "{x}", value=h, role="unknown", side=_side_toward(Ap, Hp, Cp) if cfg == "foot_inside" else -_side_toward(Ap, Hp, Bp))
            xe = _exq(h)
            ans = _len_answer(xe, L1)
            q = rng.choice(["**Find *{x}***", "**Find the height *{x}***"])
            extra.append("{A}{H} {perp} {B}{C}." if cfg == "foot_inside" else "{A}{H} {perp} {B}{H}.")
            steps = core[:2] + [core[2]] + [fm("So {x} = $h.", h=h)]
            measured = f.dist("A", "H")
        elif ask == "area":
            f.shade(Region(loop_polygon([Ap, Bp, Cp])))
            xe = _exq(area)
            ans = _area_answer(xe, "exact", L2)
            q = rng.choice(["**Find the area of {tri}{A}{B}{C}**", "**Find the area of the triangle**"])
            steps = core + [fm("Area = ½·{B}{C}·{A}$F = ½·$bc·$h = $A.", F=ft, bc=BC, h=h, A=area),
                            fm("(Check with Heron: s = $s, √(s(s−a)(s−b)(s−c)) = $A.)", s=Fraction(AB + AC + BC, 2), A=area)]
            measured = polygon_area([Ap, Bp, Cp])
        else:
            src = p["alt_from"]
            if src == "B":
                P0, S0, S1, side_len, sname = Bp, Ap, Cp, AC, ("A", "C")
            else:
                P0, S0, S1, side_len, sname = Cp, Ap, Bp, AB, ("A", "B")
            K = foot(P0, S0, S1)
            tK = proj_t(K, S0, S1)
            if min(K.dist(S0), K.dist(S1)) < 0.08 * side_len:
                raise InvalidParams("second altitude foot too close to a vertex (right angle)")
            f.pt("K", K)
            f.seg(src, "K", style="dashed")
            ext = None
            if tK > 1 + 1e-9:
                ext = sname[1]
            elif tK < -1e-9:
                ext = sname[0]
            if ext is not None:
                f.seg(ext, "K", style="dashed")
            ref = sname[0] if f.P(sname[0]).dist(K) > 1e-6 else sname[1]
            f.right("K", src, ref)
            xe = _exq(Fraction(2) * area / side_len)
            f.length(src, "K", "{x}", value=xe.value, role="unknown",
                     side=_side_toward(P0, K, f.P(ref)) * -1)
            ans = _len_answer(xe, L1)
            q = rng.choice(["**Find *{x}***", "**Find the length *{x}***"])
            extra.append(fm("{$S}{K} {perp} {$a}{$b}$e.", S=src, a=sname[0], b=sname[1],
                            e="" if ext is None else " (extended)"))
            steps = core + [
                fm("Area of {tri}{A}{B}{C} = ½·$bc·$h = $A.", bc=BC, h=h, A=area),
                fm("The same area is ½·{$a}{$b}·{$S}{K} = ½·$L·{x}.", a=sname[0], b=sname[1], S=src, L=side_len),
                fm("{x} = 2·$A / $L = $x.", A=area, L=side_len, x=xe.display() if not xe.is_rational() else _qs(xe.terms.get('1', Fraction(0)))),
            ]
            if ext is not None:
                steps.insert(len(core), fm("(The foot {K} lies on the extension of {$a}{$b}; the area formula still applies.)",
                                           a=sname[0], b=sname[1]))
            measured = dist_point_line(P0, S0, S1)
        if u:
            extra.append(f"All lengths are in {_UNIT_WORDS.get(u, u)}.")
        prob = Problem(self.name, p, f, q, ans, difficulty="medium")
        prob.extra_text = extra
        prob.solution = steps
        prob.check("answer:formula_vs_coords", xe.value, measured, 1e-9, rel=True)
        prob.check("area:heron", float(area), _heron(AB, AC, BC), 1e-9, rel=True)
        prob.check("area:shoelace", float(area), polygon_area([Ap, Bp, Cp]), 1e-9, rel=True)
        prob.check("foot_offset", float(y), float(pp) if cfg == "foot_inside" else float(qq), 1e-12)
        if ask == "second_altitude":
            prob.collinear(sname[0], sname[1], "K")
            prob.check("second_altitude:perp", 90.0, f.ang(p["alt_from"], "K", ref), 1e-9)
            prob.check("answer:K_distance", xe.value, f.dist(p["alt_from"], "K"), 1e-9, rel=True)
        # triangle must not be too thin to read
        for v_, a_, b_ in (("A", "B", "C"), ("B", "A", "C"), ("C", "A", "B")):
            if f.ang(a_, v_, b_) < 10:
                raise InvalidParams("triangle too thin")
        return prob


def _heron(a, b, c) -> float:
    s = (a + b + c) / 2
    return math.sqrt(max(0.0, s * (s - a) * (s - b) * (s - c)))


# =============================================================================
# 11. Layout engine  (world -> canvas cm, label placement)
# =============================================================================
@dataclass
class StrokeP:
    ops: list
    width_pt: float
    color: str = "#000000"
    dash: Optional[Tuple[float, float]] = None     # (on_cm, off_cm)
    z: int = 2


@dataclass
class FillP:
    loops: list
    color: str
    alpha: float = 1.0
    z: int = 0


@dataclass
class TextP:
    pos: V                       # centre of the text box (canvas cm)
    runs: List[Run]
    size_pt: float
    color: str = "#000000"
    z: int = 5
    role: str = ""
    w: float = 0.0               # estimated box size (cm)
    h: float = 0.0
    unknown: bool = False        # label of the unknown (replaced by the value in answer images)
    ref: str = ""                # figure element: point:<id> | angle:<v>,<p>,<q>[,reflex] | length:<a>,<b> | free:<i>


@dataclass
class DrawList:
    w_cm: float
    h_cm: float
    items: list
    bg: str = "#ffffff"
    font: str = "Times New Roman"
    meta: Dict[str, Any] = field(default_factory=dict)


class Sim:
    """Similarity world -> canvas: optional x-mirror, rotation, uniform scale, offset."""

    def __init__(self, rot: float = 0.0, reflect: bool = False, scale: float = 1.0, off: V = ORIGIN):
        self.rot, self.reflect, self.scale, self.off = rot, reflect, scale, off

    def __call__(self, p: V) -> V:
        q = V(-p.x, p.y) if self.reflect else p
        return q.rot(self.rot) * self.scale + self.off

    def angle(self, deg: float) -> float:
        return (180.0 - deg if self.reflect else deg) + self.rot

    def sweep(self, sw: float) -> float:
        return -sw if self.reflect else sw

    def ops(self, ops) -> list:
        out = []
        for op in ops:
            k = op[0]
            if k in ("M", "L"):
                out.append((k, self(op[1])))
            elif k == "A":
                _, c, r, st, sw = op
                out.append(("A", self(c), r * self.scale, self.angle(st), self.sweep(sw)))
            else:
                out.append(op)
        return out


def shift_ops(ops, d: V) -> list:
    out = []
    for op in ops:
        k = op[0]
        if k in ("M", "L"):
            out.append((k, op[1] + d))
        elif k == "A":
            out.append(("A", op[1] + d, op[2], op[3], op[4]))
        else:
            out.append(op)
    return out


# ---- text metrics (deterministic, backend independent) ----------------------
_EM: Dict[str, float] = {}
for _c in "ABCDEFGHKLNOPRTUVXYZ":
    _EM[_c] = 0.72
_EM.update({"M": 0.89, "W": 0.94, "I": 0.39, "J": 0.5, "Q": 0.72, "S": 0.56})
for _c in "abcdeghknopquvxyz":
    _EM[_c] = 0.5
_EM.update({"i": 0.28, "j": 0.28, "l": 0.28, "f": 0.33, "t": 0.33, "r": 0.39, "s": 0.39, "m": 0.78, "w": 0.72})
for _c in "0123456789":
    _EM[_c] = 0.5
_EM.update({" ": 0.25, " ": 0.25, "°": 0.4, "+": 0.57, "−": 0.57, "-": 0.33, "=": 0.57, "(": 0.33, ")": 0.33,
            "/": 0.28, ".": 0.25, ",": 0.25, "π": 0.55, "√": 0.55, "∠": 0.7, "△": 0.7, "∥": 0.4, "⊥": 0.66,
            "≈": 0.57, "·": 0.25, ":": 0.28, "?": 0.44, "'": 0.2, "×": 0.57, "⌒": 0.6, "≅": 0.57, "∼": 0.57})


def text_size(runs: Sequence[Run], size_pt: float) -> Tuple[float, float]:
    """Estimated (width, height) in cm of a text box."""
    size_cm = size_pt * PT_CM
    w = 0.0
    tall = False
    has_sup = False
    for r in runs:
        k = 0.62 if r.sup else 1.0
        has_sup |= r.sup
        w += sum(_EM.get(ch, 0.6) for ch in r.text) * size_cm * k * (1.08 if r.bold else 1.0)
        if any(ch in "gjpqy(),/" for ch in r.text):
            tall = True
    h = size_cm * (0.95 if tall else 0.72)
    if has_sup:
        h = max(h, size_cm * 0.85)
    return w * 1.04 + 0.06, h + 0.06


@dataclass
class Box:
    cx: float
    cy: float
    w: float
    h: float

    def dist_point(self, p: V) -> float:
        dx = max(abs(p.x - self.cx) - self.w / 2, 0.0)
        dy = max(abs(p.y - self.cy) - self.h / 2, 0.0)
        return math.hypot(dx, dy)

    def overlaps(self, o: "Box", pad: float = 0.0) -> bool:
        return (abs(self.cx - o.cx) * 2 < self.w + o.w + 2 * pad and
                abs(self.cy - o.cy) * 2 < self.h + o.h + 2 * pad)

    def corners(self) -> List[V]:
        hw, hh = self.w / 2, self.h / 2
        return [V(self.cx - hw, self.cy - hh), V(self.cx + hw, self.cy - hh),
                V(self.cx + hw, self.cy + hh), V(self.cx - hw, self.cy + hh)]

    def bounds(self) -> Tuple[float, float, float, float]:
        return self.cx - self.w / 2, self.cy - self.h / 2, self.cx + self.w / 2, self.cy + self.h / 2


def seg_box_dist(a: V, b: V, box: Box) -> float:
    """Distance between segment AB and an axis-aligned box (0 if they intersect)."""
    x0, y0, x1, y1 = box.bounds()
    # Liang-Barsky clipping: does the segment enter the box?
    dx, dy = b.x - a.x, b.y - a.y
    t0, t1 = 0.0, 1.0
    hit = True
    for p_, q_ in ((-dx, a.x - x0), (dx, x1 - a.x), (-dy, a.y - y0), (dy, y1 - a.y)):
        if abs(p_) < 1e-15:
            if q_ < 0:
                hit = False
                break
        else:
            t = q_ / p_
            if p_ < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                hit = False
                break
    if hit:
        return 0.0
    return min(box.dist_point(a), box.dist_point(b), *(dist_point_segment(c, a, b) for c in box.corners()))


class Obstacles:
    """Flattened stroke segments with half widths, for label clearance tests."""

    def __init__(self):
        self.segs: List[Tuple[V, V, float, float, float, float, float]] = []
        self.fig_segs: List[Tuple[V, V, float, float, float, float, float]] = []   # without marks

    def add_polyline(self, poly: Sequence[V], hw: float, mark: bool = False) -> None:
        for i in range(len(poly) - 1):
            a, b = poly[i], poly[i + 1]
            t = (a, b, hw, min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y))
            self.segs.append(t)
            if not mark:
                self.fig_segs.append(t)

    def clearance(self, box: Box, limit: float = 0.5) -> float:
        """Minimum distance from box to any stroke edge (stroke centre minus half width)."""
        x0, y0, x1, y1 = box.bounds()
        best = limit
        for a, b, hw, sx0, sy0, sx1, sy1 in self.segs:
            m = best + hw
            if sx1 < x0 - m or sx0 > x1 + m or sy1 < y0 - m or sy0 > y1 + m:
                continue
            d = seg_box_dist(a, b, box) - hw
            if d < best:
                best = d
        return best

    def directions_at(self, p: V, tol: float = 0.03) -> List[float]:
        out = []
        for a, b, hw, *_ in self.segs:
            if dist_point_segment(p, a, b) > tol:
                continue
            if p.dist(a) < tol:
                if b.dist(p) > 1e-6:
                    out.append((b - p).ang())
            elif p.dist(b) < tol:
                if a.dist(p) > 1e-6:
                    out.append((a - p).ang())
            else:
                out.append((b - a).ang())
                out.append((a - b).ang())
        return out


def _supp(n: V, w: float, h: float) -> float:
    return (abs(n.x) * w + abs(n.y) * h) / 2.0


ARC_SPACING_CM = 0.09       # gap between concentric arcs of one angle mark
ARC_SEP_CM = 0.40           # radius difference between arcs of adjacent angles at one vertex
LABEL_FINAL_CLEAR_CM = 0.03 # final check: every label at least this far from every line / arc
def _wedge_sweep(u1: V, u2: V, reflex: bool) -> Tuple[float, float]:
    """(start, sweep) of the arc from u1 to u2 the short way (the long way if reflex)."""
    sw = ccw_angle(u1, u2)
    if (sw > 180.0) != reflex:
        return u2.ang(), 360.0 - sw
    return u1.ang(), sw


LENGTH_LABEL_EXTRA_CM = 0.08   # extra gap between a side-length label and its side
LENGTH_CONTACT_CLEAR_CM = 0.2  # keep length labels this far (along the side) from contact points


def _side_contacts(a: V, b: V, obst: "Obstacles") -> List[float]:
    """Distances along side AB (from a) of points where other strokes cross, touch or end on
    it (e.g. a circle tangent to the side), excluding the side's own ends."""
    L = a.dist(b)
    if L < 1e-9:
        return []
    out: List[float] = []
    for p, q, hw, *_ in obst.fig_segs:
        if dist_point_line(p, a, b) < 0.02 and dist_point_line(q, a, b) < 0.02:
            continue                         # the side itself (or collinear with it)
        x = seg_intersect(a, b, p, q, strict=False)
        hits = [x] if x is not None else []
        hits += [e for e in (p, q) if dist_point_segment(e, a, b) < 0.06]
        for h in hits:
            tpos = proj_t(h, a, b) * L
            if 0.04 * L < tpos < 0.96 * L:
                out.append(tpos)
    return out


def _sightline_penalty(v: V, c: V, obst: "Obstacles", shown: Sequence[V]) -> float:
    """Angle-label heuristic: the straight line from the vertex to the label
    must not cross another stroke (it would read as a different angle), and the
    label should be closer to its own vertex than to any other lettered point."""
    pen = 0.0
    lx0, ly0, lx1, ly1 = min(v.x, c.x), min(v.y, c.y), max(v.x, c.x), max(v.y, c.y)
    for a, b, hw, sx0, sy0, sx1, sy1 in obst.fig_segs:
        if sx1 < lx0 or sx0 > lx1 or sy1 < ly0 or sy0 > ly1:
            continue
        if dist_point_segment(v, a, b) < 0.03:
            continue                      # strokes through the vertex (the rays)
        if seg_intersect(v, c, a, b, strict=False) is not None:
            pen = 60.0
            break
    dv = v.dist(c)
    for q in shown:
        if q.dist(v) > 1e-6 and q.dist(c) < dv * 0.9:
            pen += 8.0
            break
    return pen


class _Placer:
    """Greedy label placement with scored candidates."""
    CLEAR = 0.07

    def __init__(self, obst: Obstacles, style: Style):
        self.obst, self.style = obst, style
        self.placed: List[Box] = []
        self.worst = 0.0

    def penalty(self, box: Box) -> float:
        pen = 0.0
        cl = self.obst.clearance(box, 0.4)
        if cl < self.CLEAR:
            pen += 50.0 + 200.0 * (self.CLEAR - cl)
        for o in self.placed:
            if box.overlaps(o, 0.04):
                pen += 200.0
        return pen

    def choose(self, cands: List[Tuple[float, Box]]) -> Box:
        best, best_cost, best_pen = None, 1e18, 0.0
        for pref, box in cands:
            pen = self.penalty(box)
            c = pref + pen
            if c < best_cost:
                best, best_cost, best_pen = box, c, pen
        if best is None:
            raise LayoutError("no label candidates")
        self.worst = max(self.worst, best_pen)
        self.placed.append(best)
        return best


def _resolve_orientation(fig: Figure, style: Style, seed: int) -> Tuple[float, bool]:
    rng = random.Random(seed ^ 0xA11)
    o = style.orientation
    if o == "hint":
        rot = fig.orientation_hint if fig.orientation_hint is not None else 0.0
    elif o == "canonical":
        rot = 0.0
    elif o == "random":
        rot = rng.uniform(0, 360) if fig.allow_rotation else (fig.orientation_hint or 0.0)
    else:
        rot = float(o)
    refl = {"no": False, "yes": True}.get(style.reflect, None)
    if refl is None:
        refl = rng.random() < 0.5
    if not getattr(fig, "allow_reflection", True):
        refl = False
    return rot, refl


def layout(prob: Problem, style: Style, strict: bool = True, show_answer: bool = False,
           title: bool = True, _arcs_fixed: bool = False) -> DrawList:
    fig = prob.figure
    rot, refl = _resolve_orientation(fig, style, prob.seed)
    s0 = Sim(rot, refl)
    wpts = [s0(p) for p in fig.all_world_points()]
    minx, maxx = min(p.x for p in wpts), max(p.x for p in wpts)
    miny, maxy = min(p.y for p in wpts), max(p.y for p in wpts)
    w, h = max(maxx - minx, 1e-9), max(maxy - miny, 1e-9)
    scale = min(style.fig_w_cm / w, style.fig_h_cm / h)
    sim = Sim(rot, refl, scale, V(-minx * scale, -miny * scale))
    P = {pid: sim(pt.p) for pid, pt in fig.points.items()}
    items: list = []
    obst = Obstacles()
    lw = {"main": style.lw_main_pt, "aux": style.lw_aux_pt, "dashed": style.lw_aux_pt, "thin": style.lw_mark_pt}
    ink = style.color

    def stroke(ops, kind="main", z=2, color=None):
        dash = (0.22, 0.14) if kind == "dashed" else None
        wpt = lw.get(kind, style.lw_main_pt)
        items.append(StrokeP(ops, wpt, color or ink, dash, z))
        for poly in flatten_ops(ops, 3.0):
            obst.add_polyline(poly, wpt * PT_CM / 2, mark=z >= 3)

    # shaded regions
    for sh in fig.shades:
        loops = [sim.ops(l) for l in sh.region.loops()]
        items.append(FillP(loops, sh.color or style.shade_color, sh.alpha, 0))
    # segments, circles, arcs
    for sg in fig.segments:
        stroke([("M", P[sg.a]), ("L", P[sg.b])], sg.style)
    for c in fig.circles:
        cc = sim(c.c)
        stroke([("M", cc + V(c.r * scale, 0)), ("A", cc, c.r * scale, 0.0, 360.0)], c.style)
    for a in fig.arcs:
        ops = sim.ops([("M", arc_point(a.c, a.r, a.start)), arc_op(a.c, a.r, a.start, a.sweep)])
        stroke(ops, a.style)
    # dots
    for pid, pt in fig.points.items():
        if pt.dot:
            items.append(FillP([loop_disk(P[pid], style.dot_r_cm)], ink, 1.0, 3))
    # tick marks / parallel arrows
    for tk in fig.ticks:
        a, b = P[tk.a], P[tk.b]
        t = (b - a).unit()
        n = t.perp()
        m = a.lerp(b, 0.5)
        for i in range(tk.n):
            c = m + t * ((i - (tk.n - 1) / 2) * style.tick_gap_cm)
            stroke([("M", c - n * (style.tick_len_cm / 2)), ("L", c + n * (style.tick_len_cm / 2))], "thin", 3)
    for pm in fig.parallels:
        a, b = P[pm.a], P[pm.b]
        t = (b - a).unit()
        n = t.perp()
        m = a.lerp(b, 0.5)
        L = 0.16
        for i in range(pm.n):
            c = m + t * ((i - (pm.n - 1) / 2) * 0.16 + 0.08)
            stroke([("M", c - t * L + n * L * 0.8), ("L", c), ("L", c - t * L - n * L * 0.8)], "thin", 3)
    # angle marks (arcs / right squares); remember geometry for labels
    ang_geo = []
    arcs_at: Dict[str, List[Tuple[float, float, float]]] = {}

    def _touch(st1: float, sw1: float, st2: float, sw2: float) -> bool:
        def inside(a, st, sw):
            d = (a - st) % 360.0
            return d <= sw + 1.0 or d >= 359.0
        return (inside(st2, st1, sw1) or inside(st2 + sw2, st1, sw1)
                or inside(st1, st2, sw2) or inside(st1 + sw1, st2, sw2))

    def free_radius(vid: str, r: float, st: float, sw: float, r_max: Optional[float] = None,
                    outward: bool = False) -> float:
        """r, or the nearest radius at which this arc is clearly separate from arcs of
        adjacent/overlapping angles at the same vertex (otherwise they merge into one curve)."""
        order = ((r, r + ARC_SEP_CM, r - ARC_SEP_CM, r + 2 * ARC_SEP_CM, r - 2 * ARC_SEP_CM) if outward else
                 (r, r - ARC_SEP_CM, r + ARC_SEP_CM, r - 2 * ARC_SEP_CM, r + 2 * ARC_SEP_CM))
        for cand in order:
            if cand < 0.3 or (r_max is not None and cand > r_max + 1e-9):
                continue
            if all(not (_touch(st, sw, s2, w2) and abs(cand - r2) < ARC_SEP_CM * 0.8)
                   for r2, s2, w2 in arcs_at.get(vid, [])):
                return cand
        return r

    def register_arc(vid: str, r: float, st: float, sw: float) -> None:
        arcs_at.setdefault(vid, []).append((r, st, sw))

    for m in fig.angles:
        v, p, q = P[m.v], P[m.p], P[m.q]
        u1, u2 = (p - v).unit(), (q - v).unit()
        theta = angle_at(p, v, q)
        if m.reflex:
            theta = 360.0 - theta
        ray_len = min(v.dist(p), v.dist(q))
        r_arc = 0.0
        if m.right:
            s = min(style.right_sq_cm, 0.35 * ray_len)
            stroke([("M", v + u1 * s), ("L", v + u1 * s + u2 * s), ("L", v + u2 * s)], "thin", 3)
            r_arc = s * 1.42
        else:
            n_arcs = m.arcs
            if n_arcs == 0 and (style.angle_arcs == "all" or (style.angle_arcs == "unknown" and m.role == "unknown")):
                n_arcs = 1
            if n_arcs:
                if getattr(m, "arc_r", None):
                    base = min(m.arc_r, 0.6 * ray_len)
                else:
                    base = min(style.arc_r_cm * (1 + max(0.0, 40.0 - theta) / 40.0), 0.45 * ray_len)
                st, sw = _wedge_sweep(u1, u2, m.reflex)
                # arcs planned from the label positions of a first pass move outward on conflict,
                # so their labels (placed after, just outside the arc) stay next to them
                base = free_radius(m.v, base, st, sw, r_max=0.75 * ray_len,
                                   outward=bool(getattr(m, "arc_r", None)) and m.text is not None)
                for k in range(n_arcs):
                    r = base + k * ARC_SPACING_CM
                    stroke([("M", arc_point(v, r, st)), ("A", v, r, st, sw)], "thin", 3)
                    register_arc(m.v, r, st, sw)
                r_arc = base + (n_arcs - 1) * ARC_SPACING_CM
        ang_geo.append((m, v, u1, u2, theta, r_arc, ray_len))

    placer = _Placer(obst, style)
    g = style.label_gap_cm
    label_arcs: Dict[int, float] = {}       # angle index -> radius of an arc drawn to its label
    # centroid of the drawing (for "away from centre" preferences)
    allp = [P[k] for k, pt in fig.points.items() if fig._used(k)]
    ctr = centroid(allp) if allp else V(0, 0)
    sym = prob.answer.symbol
    deg = style.degree

    def runs_for(text, bold, italic, color=None):
        return parse_rich(prob.text(text), sym, deg, bold, italic, color)

    texts: List[TextP] = []
    shown_pts = [P[k] for k, pt in fig.points.items() if pt.show]

    # ---- vertex labels ------------------------------------------------------
    for pid, pt in fig.points.items():
        if not pt.show:
            continue
        p = P[pid]
        letter = prob.letters.get(pid, display_id(pid))
        runs = [Run(letter, style.vertex_bold, style.vertex_italic)]
        tw, th = text_size(runs, style.vertex_pt)
        occ = obst.directions_at(p)
        for (m, v, u1, u2, theta, r_arc, rl) in ang_geo:
            if m.v == pid and (m.text or m.right or m.arcs):
                b = (u1 + u2)
                bd = b.unit() if b.norm() > 1e-6 else u1.perp()
                if m.reflex:
                    bd = -bd
                occ.append(bd.ang())
                if r_arc > 0 and theta > 60:
                    # a drawn arc occupies its whole span, not just the bisector
                    for frac in (-0.35, 0.35):
                        occ.append(bd.rot(frac * theta).ang())
        away = (p - ctr)
        away = away.unit() if away.norm() > 1e-6 else V(0, 1)
        if occ:
            occ_s = sorted(a % 360 for a in occ)
            gaps = [((occ_s[(i + 1) % len(occ_s)] - occ_s[i]) % 360 or 360, occ_s[i]) for i in range(len(occ_s))]
            gap, start = max(gaps)
            base_ang = start + gap / 2
        else:
            base_ang = away.ang()
        cands = []
        for dth in (0, 12, -12, 25, -25, 40, -40, 55, -55, 75, -75, 100, -100, 130, -130, 180):
            d = vdir(base_ang + dth)
            for k in (1.0, 1.35, 1.8, 2.4, 3.2):
                if k <= 1.8:
                    dist = (g + 0.04 + style.lw_main_pt * PT_CM / 2) * k + _supp(d, tw, th)
                else:   # reach out of tight corners (4 lines crossing, tangent cusps)
                    dist = (g + 0.04 + style.lw_main_pt * PT_CM / 2 + _supp(d, tw, th)) * (k - 0.8)
                c = p + d * dist
                pref = abs(dth) / 90.0 + 0.5 * (k - 1) + 0.25 * (1 - d.dot(away)) + (1.5 if k > 1.8 else 0.0)
                cands.append((pref, Box(c.x, c.y, tw, th)))
        box = placer.choose(cands)
        texts.append(TextP(V(box.cx, box.cy), runs, style.vertex_pt, ink, 5, "vertex", tw, th, ref=f"point:{pid}"))

    # ---- angle labels (unknown first) ---------------------------------------
    order = sorted(ang_geo, key=lambda t: 0 if t[0].role == "unknown" else 1)
    for (m, v, u1, u2, theta, r_arc, ray_len) in order:
        if not m.text:
            continue
        is_unknown = m.role == "unknown"
        text = m.text
        color = ink
        if show_answer and is_unknown:
            text = deg_text(prob.answer.value) if prob.answer.unit == "deg" else prob.answer.display
            color = style.answer_color
        runs = runs_for(text, style.angle_bold, False, color if color != ink else None)
        tw, th = text_size(runs, style.angle_pt)
        bsum = u1 + u2
        bis = bsum.unit() if bsum.norm() > 1e-6 else u1.perp() * (1 if u1.cross(u2) >= 0 else -1)
        if bsum.norm() <= 1e-6 and m.reflex:
            bis = -bis
        if m.reflex:
            bis = -bis
        half = theta / 2.0
        n1 = u1.perp() if u1.perp().dot(bis) > 0 else -u1.perp()
        n2 = u2.perp() if u2.perp().dot(bis) > 0 else -u2.perp()
        cands = []
        gg = g + style.lw_main_pt * PT_CM / 2
        for frac in (0.0, 0.2, -0.2, 0.4, -0.4, 0.6, -0.6):
            d = bis.rot(frac * half)
            if not m.reflex and theta < 180 - 1e-6:
                dots = [n1.dot(d), n2.dot(d)]
                if min(dots) <= 0.02:
                    continue
                dmin = max((gg + _supp(n1, tw, th)) / dots[0], (gg + _supp(n2, tw, th)) / dots[1])
            else:
                dmin = gg + _supp(d, tw, th)
            dmin = max(dmin, style.angle_label_min_cm + _supp(d, tw, th) * 0.5, r_arc + g + _supp(d, tw, th))
            for k in (1.0, 1.15, 1.35, 1.6, 2.0, 2.6):
                dist = dmin * k
                c = v + d * dist
                pref = 0.6 * (k - 1) + 0.8 * abs(frac)
                if dist > 0.85 * ray_len:
                    pref += 3.0
                pref += _sightline_penalty(v, c, obst, shown_pts)
                cands.append((pref, Box(c.x, c.y, tw, th)))
        if not cands:
            c = v + bis * (0.8 + _supp(bis, tw, th))
            cands.append((5.0, Box(c.x, c.y, tw, th)))
        box = placer.choose(cands)
        c = V(box.cx, box.cy)
        if _sightline_penalty(v, c, obst, []) >= 60.0:
            # the label only fits beyond another line: it would read as a different angle
            placer.worst = max(placer.worst, 60.0)
        dist_c = v.dist(c)
        nearer_other = any(q.dist(v) > 1e-6 and q.dist(c) < dist_c * 0.9 for q in shown_pts)
        if not r_arc and not m.right and (getattr(m, "arc_to_label", False) or (
                style.angle_arcs != "never" and getattr(fig, "auto_arcs", True)
                and (dist_c > style.auto_arc_cm or nearer_other))):
            # far from its vertex: draw an arc just inside the label so the angle is unambiguous
            dvec = (c - v).unit()
            r = max(0.3, dist_c - _supp(dvec, tw, th) - 0.1)
            label_arcs[next(i for i, mm in enumerate(fig.angles) if mm is m)] = r
            st, sw = _wedge_sweep(u1, u2, m.reflex)
            r = free_radius(m.v, r, st, sw, r_max=r)       # may only move inward (away from the label)
            stroke([("M", arc_point(v, r, st)), ("A", v, r, st, sw)], "thin", 3)
            register_arc(m.v, r, st, sw)
        texts.append(TextP(c, runs, style.angle_pt, color, 5, "angle", tw, th, unknown=is_unknown,
                           ref=f"angle:{m.v},{m.p},{m.q}" + (",reflex" if m.reflex else "")))

    # ---- length labels --------------------------------------------------------
    for lm in fig.lengths:
        a, b = P[lm.a], P[lm.b]
        is_unknown = lm.role == "unknown"
        text, color = lm.text, ink
        if show_answer and is_unknown:
            text, color = prob.answer.display, style.answer_color
        runs = runs_for(text, style.angle_bold, False, color if color != ink else None)
        tw, th = text_size(runs, style.length_pt)
        t = (b - a).unit()
        n = t.perp()
        mid = a.lerp(b, 0.5)
        if lm.side:
            pref_side = -lm.side if refl else lm.side     # side is given in world coordinates
        else:
            pref_side = 1 if n.dot(mid - ctr) >= 0 else -1
        L = a.dist(b)
        contacts = _side_contacts(a, b, obst)
        half_along = _supp(t, tw, th)
        cands = []
        for side in (pref_side, -pref_side):
            nn = n * side
            for sh in (0.0, 0.12, -0.12, 0.25, -0.25, 0.35, -0.35):
                for k in (1.0, 1.4, 1.9):
                    dist = (g + LENGTH_LABEL_EXTRA_CM + style.lw_main_pt * PT_CM / 2) * k + _supp(nn, tw, th)
                    c = mid + t * (sh * L) + nn * dist
                    pref = (0.0 if side == pref_side else 1.5) + abs(sh) * 2.0 + 0.4 * (k - 1)
                    along = (c - a).dot(t)
                    if any(abs(along - ct) < half_along + LENGTH_CONTACT_CLEAR_CM for ct in contacts):
                        pref += 3.0     # would sit on a point where a line/circle meets the side
                    cands.append((pref, Box(c.x, c.y, tw, th)))
        box = placer.choose(cands)
        texts.append(TextP(V(box.cx, box.cy), runs, style.length_pt, color, 5, "length", tw, th,
                           unknown=is_unknown, ref=f"length:{lm.a},{lm.b}"))

    # ---- free labels (arc measures, region names, ...) -------------------------
    for fl_i, fl in enumerate(fig.labels):
        if not fl.text:
            continue
        pos = sim(fl.pos)
        is_unknown = fl.role == "unknown"
        text, color = fl.text, ink
        if show_answer and is_unknown:
            text, color = prob.answer.display, style.answer_color
        size = {"angle": style.angle_pt, "length": style.length_pt, "vertex": style.vertex_pt}[fl.size]
        if fl.size == "vertex" and "*" not in text:
            runs = runs_for(text, style.vertex_bold, style.vertex_italic, color if color != ink else None)
        else:
            runs = runs_for(text, style.angle_bold, False, color if color != ink else None)
        tw, th = text_size(runs, size)
        if fl.dir is not None:
            dref = (sim(fl.pos + fl.dir) - pos)
            dref = dref.unit() if dref.norm() > 1e-9 else V(0, 1)
        else:
            dref = None
        cands = []
        if dref is None:
            cands.append((0.0, Box(pos.x, pos.y, tw, th)))
            for dth in range(0, 360, 30):
                d = vdir(dth)
                for k in (1.0, 1.6):
                    c = pos + d * (g * k + _supp(d, tw, th))
                    cands.append((0.5 + 0.3 * k, Box(c.x, c.y, tw, th)))
        else:
            for dth in (0, 15, -15, 30, -30, 50, -50, 80, -80):
                d = dref.rot(dth)
                for k in (1.0, 1.4, 2.0):
                    c = pos + d * (g * k + _supp(d, tw, th))
                    cands.append((abs(dth) / 60 + 0.4 * (k - 1), Box(c.x, c.y, tw, th)))
        box = placer.choose(cands)
        texts.append(TextP(V(box.cx, box.cy), runs, size, color, 5, "free", tw, th, unknown=is_unknown,
                           ref=f"free:{fl_i}"))

    if label_arcs and not _arcs_fixed:
        # second pass: draw those arcs first (staggered where adjacent arcs would merge) and
        # place every label just outside its own arc
        p2 = copy.copy(prob)
        p2.figure = copy.copy(fig)
        p2.figure.angles = [dataclasses.replace(mm, arcs=max(mm.arcs, 1), arc_r=label_arcs[i], arc_to_label=False)
                            if i in label_arcs else mm for i, mm in enumerate(fig.angles)]
        return layout(p2, style, strict, show_answer, title, _arcs_fixed=True)
    if strict and placer.worst >= 50.0:
        raise LayoutError(f"label placement collision (penalty {placer.worst:.0f})")
    if strict:
        # arcs drawn after a label was placed (label-following / automatic arcs) are checked
        # here too: no label may touch any line, arc or mark, or overlap another label
        boxes = [Box(t.pos.x, t.pos.y, t.w, t.h) for t in texts]
        for i, (t, b) in enumerate(zip(texts, boxes)):
            if obst.clearance(b, 0.3) < LABEL_FINAL_CLEAR_CM:
                raise LayoutError(f"label {''.join(r.text for r in t.runs)!r} touches a line or arc")
            for t2, b2 in zip(texts[i + 1:], boxes[i + 1:]):
                if b.overlaps(b2):
                    raise LayoutError(f"labels {''.join(r.text for r in t.runs)!r} and "
                                      f"{''.join(r.text for r in t2.runs)!r} overlap")

    # ---- canvas: content bbox + title block ------------------------------------
    xs0, ys0, xs1, ys1 = [], [], [], []
    for it in items:
        if isinstance(it, StrokeP):
            hw = it.width_pt * PT_CM / 2
            for poly in flatten_ops(it.ops, 5.0):
                for p in poly:
                    xs0.append(p.x - hw); xs1.append(p.x + hw); ys0.append(p.y - hw); ys1.append(p.y + hw)
        elif isinstance(it, FillP):
            for loop in it.loops:
                for poly in flatten_ops(loop, 5.0):
                    for p in poly:
                        xs0.append(p.x); xs1.append(p.x); ys0.append(p.y); ys1.append(p.y)
    for tp in texts:
        xs0.append(tp.pos.x - tp.w / 2); xs1.append(tp.pos.x + tp.w / 2)
        ys0.append(tp.pos.y - tp.h / 2); ys1.append(tp.pos.y + tp.h / 2)
    cx0, cy0, cx1, cy1 = min(xs0), min(ys0), max(xs1), max(ys1)
    cw, ch = cx1 - cx0, cy1 - cy0

    title_lines: List[Tuple[List[Run], float]] = []
    if title:
        qruns = runs_for(prob.question, False, False)
        if style.title_bold:
            for r in qruns:
                r.bold = True
        title_lines.append((qruns, style.title_pt))
        for et in prob.extra_text:
            title_lines.append((runs_for(et, False, False), style.extra_pt))
    if show_answer:
        ans_text = f"**Answer: *{{x}}* = {prob.answer.display}**"
        title_lines.append((parse_rich(ans_text, sym, "symbol", False, False, style.answer_color), style.extra_pt))
    tsizes = [text_size(r, sz) for r, sz in title_lines]
    title_h = sum(th * 1.25 for _, th in tsizes)
    title_w = max((tw for tw, _ in tsizes), default=0.0)
    M = style.margin_cm
    W = max(cw, title_w) + 2 * M
    H = ch + title_h + (style.title_gap_cm if tsizes else 0.0) + 2 * M
    shift = V(M + (W - 2 * M - cw) / 2 - cx0, M - cy0)
    out_items: list = []
    for it in items:
        if isinstance(it, StrokeP):
            out_items.append(StrokeP(shift_ops(it.ops, shift), it.width_pt, it.color, it.dash, it.z))
        elif isinstance(it, FillP):
            out_items.append(FillP([shift_ops(l, shift) for l in it.loops], it.color, it.alpha, it.z))
    for tp in texts:
        out_items.append(dataclasses.replace(tp, pos=tp.pos + shift))
    y = H - M
    for (runs, sz), (tw, th) in zip(title_lines, tsizes):
        y -= th * 1.25 / 2
        out_items.append(TextP(V(W / 2, y), runs, sz, style.color, 6, "title", tw, th))
        y -= th * 1.25 / 2
    out_items.sort(key=lambda it: it.z)
    dl = DrawList(W, H, out_items, style.bg, style.font,
                  meta={"id": prob.id, "rotation": rot, "reflect": refl, "scale_cm_per_unit": scale,
                        "label_penalty": placer.worst})
    return dl


def answer_drawlist(prob: Problem, dl: DrawList, style: Style) -> DrawList:
    """The problem's drawlist with the unknown's label replaced by its value (red)
    and an answer line added at the bottom -- every other item stays in place."""
    sym = prob.answer.symbol
    red = style.answer_color
    if prob.answer.unit == "deg":
        val_text = deg_text(prob.answer.value) if prob.answer.exact is None or prob.answer.exact.is_rational() \
            else prob.answer.display
    else:
        val_text = prob.answer.display
    line_runs = parse_rich(f"**Answer: *{{x}}* = {prob.answer.display}**", sym, "symbol", False, False, red)
    lw, lh = text_size(line_runs, style.extra_pt)
    band = lh * 1.25 + 0.25
    shift = V(0.0, band)
    W = max(dl.w_cm, lw + 2 * style.margin_cm)
    dx = V((W - dl.w_cm) / 2, 0.0)
    items: list = []
    for it in dl.items:
        if isinstance(it, StrokeP):
            items.append(StrokeP(shift_ops(it.ops, shift + dx), it.width_pt, it.color, it.dash, it.z))
        elif isinstance(it, FillP):
            items.append(FillP([shift_ops(l, shift + dx) for l in it.loops], it.color, it.alpha, it.z))
        elif isinstance(it, TextP):
            if it.unknown:
                runs = parse_rich(prob.text(val_text), sym, style.degree, style.angle_bold, False, red)
                w, h = text_size(runs, it.size_pt)
                if w > max(it.w * 1.6, 0.9):      # too wide for the label's spot: keep the symbol, in red
                    runs = [dataclasses.replace(r, color=red) for r in it.runs]
                    w, h = it.w, it.h
                items.append(TextP(it.pos + shift + dx, runs, it.size_pt, red, it.z, "answer", w, h))
            else:
                items.append(dataclasses.replace(it, pos=it.pos + shift + dx))
    items.append(TextP(V(W / 2, style.margin_cm * 0.5 + lh * 0.625), line_runs, style.extra_pt, red, 6,
                       "answer_line", lw, lh))
    items.sort(key=lambda it: it.z)
    return DrawList(W, dl.h_cm + band, items, dl.bg, dl.font, dict(dl.meta, answer=True))


def validate_drawlist(dl: DrawList) -> List[str]:
    """Final sanity checks: every item inside the canvas, no text overlaps."""
    errs = []
    texts = [it for it in dl.items if isinstance(it, TextP)]
    for t in texts:
        if t.pos.x - t.w / 2 < -1e-6 or t.pos.x + t.w / 2 > dl.w_cm + 1e-6 or \
                t.pos.y - t.h / 2 < -1e-6 or t.pos.y + t.h / 2 > dl.h_cm + 1e-6:
            errs.append(f"text outside canvas: {''.join(r.text for r in t.runs)}")
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            if Box(a.pos.x, a.pos.y, a.w, a.h).overlaps(Box(b.pos.x, b.pos.y, b.w, b.h)):
                errs.append(f"text overlap: {''.join(r.text for r in a.runs)} / {''.join(r.text for r in b.runs)}")
    return errs


# =============================================================================
# 12. Renderers
# =============================================================================
BACKENDS: Dict[str, type] = {}


def register_backend(cls):
    BACKENDS[cls.name] = cls
    return cls


class Renderer:
    name = ""
    _avail: Optional[Tuple[bool, str]] = None

    @classmethod
    def available(cls) -> Tuple[bool, str]:
        """(ok, message/hint)."""
        return False, "not implemented"

    def render(self, dl: DrawList, out_png: str, dpi: int = 200, keep_src: Optional[str] = None) -> None:
        raise NotImplementedError

    def render_many(self, jobs: List[Tuple[DrawList, str]], dpi: int = 200,
                    keep_src_dir: Optional[str] = None) -> List[Optional[str]]:
        """Render several drawlists; returns an error string (or None) per job."""
        errs: List[Optional[str]] = []
        for dl, png in jobs:
            try:
                src = os.path.join(keep_src_dir, os.path.splitext(os.path.basename(png))[0]) if keep_src_dir else None
                self.render(dl, png, dpi, src)
                errs.append(None)
            except Exception as e:  # noqa: BLE001 -- report per job
                errs.append(f"{type(e).__name__}: {e}")
        return errs


FONT_FALLBACKS = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]


@register_backend
class MatplotlibRenderer(Renderer):
    name = "matplotlib"

    @classmethod
    def available(cls):
        if cls._avail is None:
            try:
                import matplotlib  # noqa: F401
                cls._avail = (True, f"matplotlib {matplotlib.__version__}")
            except Exception as e:  # noqa: BLE001
                cls._avail = (False, f"pip install matplotlib ({e})")
        return cls._avail

    def render(self, dl: DrawList, out_png: str, dpi: int = 200, keep_src: Optional[str] = None) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.path import Path as MPath
        from matplotlib.patches import PathPatch

        fig = plt.figure(figsize=(dl.w_cm / 2.54, dl.h_cm / 2.54), dpi=dpi)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, dl.w_cm)
        ax.set_ylim(0, dl.h_cm)
        ax.axis("off")
        fig.patch.set_facecolor(dl.bg)
        fonts = [dl.font] + [f for f in FONT_FALLBACKS if f != dl.font]
        renderer = fig.canvas.get_renderer()
        px_per_cm = dpi / 2.54

        def mpath(ops, closed_fill=False):
            verts, codes = [], []
            for poly in flatten_ops(ops, 1.0):
                closed = len(poly) > 2 and poly[0].dist(poly[-1]) < 1e-9
                for i, p in enumerate(poly):
                    verts.append((p.x, p.y))
                    codes.append(MPath.MOVETO if i == 0 else MPath.LINETO)
                if closed and closed_fill:
                    verts.append((poly[0].x, poly[0].y))
                    codes.append(MPath.CLOSEPOLY)
            return verts, codes

        for it in dl.items:
            if isinstance(it, FillP):
                verts, codes = [], []
                for i, loop in enumerate(it.loops):
                    # orient: outer CCW, holes CW (nonzero fill)
                    area = ops_green_area(loop)
                    v, c = mpath(loop, True)
                    if (i == 0 and area < 0) or (i > 0 and area > 0):
                        pts = v[:-1][::-1]
                        v = pts + [pts[0]]
                    verts += v
                    codes += c
                if verts:
                    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=it.color, edgecolor="none",
                                           alpha=it.alpha, lw=0, zorder=it.z))
            elif isinstance(it, StrokeP):
                verts, codes = mpath(it.ops)
                if not verts:
                    continue
                ls = "-"
                if it.dash:
                    on, off = it.dash[0] * 72 / 2.54 / it.width_pt, it.dash[1] * 72 / 2.54 / it.width_pt
                    ls = (0, (on, off))
                ax.add_patch(PathPatch(MPath(verts, codes), fill=False, edgecolor=it.color, lw=it.width_pt,
                                       capstyle="round", joinstyle="round", linestyle=ls, zorder=it.z))
            elif isinstance(it, TextP):
                size_cm = it.size_pt * PT_CM
                arts, widths = [], []
                for r in it.runs:
                    fs = it.size_pt * (0.62 if r.sup else 1.0)
                    t = ax.text(0, 0, r.text.replace(" ", " "), fontsize=fs,
                                fontweight="bold" if r.bold else "normal",
                                fontstyle="italic" if r.italic else "normal",
                                family=fonts, color=r.color or it.color, va="baseline", ha="left", zorder=it.z)
                    arts.append(t)
                    widths.append(t.get_window_extent(renderer).width / px_per_cm)
                total = sum(widths)
                x = it.pos.x - total / 2
                base = it.pos.y - 0.33 * size_cm
                for t, wdt, r in zip(arts, widths, it.runs):
                    t.set_position((x, base + (0.40 * size_cm if r.sup else 0.0)))
                    x += wdt
        os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
        fig.savefig(out_png, dpi=dpi, facecolor=dl.bg)
        plt.close(fig)
        try:  # 3-channel PNG like the other backends
            from PIL import Image
            with Image.open(out_png) as im:
                if im.mode != "RGB":
                    im.convert("RGB").save(out_png)
        except Exception:  # noqa: BLE001
            pass



# =============================================================================
# 12b. TikZ renderer
# =============================================================================
# TikZ rendering backend for math_simulator.py.
#
# DrawList -> standalone TikZ document -> PDF (tectonic / lualatex / xelatex / pdflatex)
# -> PNG (PyMuPDF / pypdfium2 / pdftoppm / magick / gs / sips).
#
# Usage:  python math_simulator.py --plugin parts/render_tikz.py --backend tikz ...
#
# Conventions (match MatplotlibRenderer, the reference):
#   * canvas is w_cm x h_cm, origin bottom-left, y up; `x=1cm,y=1cm`.
#   * line widths / font sizes are in big points (1/72 in), like matplotlib points.
#   * a TextP is centred horizontally on pos.x with its baseline at pos.y - 0.33*size
#     (exactly the matplotlib placement); sup runs are 0.62x size raised 0.40*size.
#   * fills use the even-odd rule over all loops (loop 0 outer, others holes).
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

TEX_PT_PER_BP = 72.27 / 72.0
BATCH_MAX = 50
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)


# -----------------------------------------------------------------------------
# small helpers
# -----------------------------------------------------------------------------
def _f(v: float) -> str:
    if not math.isfinite(v):
        raise RenderError(f"non-finite coordinate/size {v!r} in DrawList")
    s = f"{v:.4f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pt(p: V) -> str:
    return f"({_f(p.x)},{_f(p.y)})"


_tikz_NAMED = {"black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0), "green": (0, 128, 0),
          "blue": (0, 0, 255), "gray": (128, 128, 128), "grey": (128, 128, 128),
          "orange": (255, 165, 0), "none": (255, 255, 255)}


def _rgb(c: Optional[str]) -> Tuple[int, int, int]:
    if not c:
        return (0, 0, 0)
    if isinstance(c, (tuple, list)):
        vals = [float(x) for x in c[:3]]
        if all(v <= 1.0 for v in vals):
            vals = [v * 255 for v in vals]
        return tuple(max(0, min(255, int(round(v)))) for v in vals)  # type: ignore[return-value]
    s = str(c).strip().lower()
    if s.startswith("#"):
        h = s[1:]
        if len(h) in (3, 4):
            h = "".join(ch * 2 for ch in h[:3])
        if len(h) >= 6:
            try:
                return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            except ValueError:
                pass
    if s in _tikz_NAMED:
        return _tikz_NAMED[s]
    try:  # optional: matplotlib knows every CSS name
        from matplotlib.colors import to_rgb
        return tuple(int(round(v * 255)) for v in to_rgb(s))  # type: ignore[return-value]
    except Exception:  # noqa: BLE001
        return (0, 0, 0)


def _tcol(c: Optional[str]) -> str:
    """TikZ colour expression."""
    r, g, b = _rgb(c)
    return f"{{rgb,255:red,{r};green,{g};blue,{b}}}"


def _xcol(c: Optional[str]) -> str:
    """xcolor \\color argument."""
    r, g, b = _rgb(c)
    return f"[RGB]{{{r},{g},{b}}}"


# -----------------------------------------------------------------------------
# text escaping
# -----------------------------------------------------------------------------
# glyphs missing from TeX Gyre Termes that TeX Gyre Termes Math has
_MSYM_CHARS = set("∠△∥⊥≅∼⌢∡∢≡≃⊙⊾∦∟⟂")
_MSYM_MAP = {"⌒": "⌢", "⟂": "⊥"}
_SUBS = {c: str(i) for i, c in enumerate("₀₁₂₃₄₅₆₇₈₉")}
_SUPS = {c: str(i) for i, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")}
_ASCII_ESC = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
              "#": r"\#", "%": r"\%", '"': r"\textquotedbl{}", "_": r"\_", "~": r"\textasciitilde{}",
              "^": r"\textasciicircum{}", "-": "-{}", "`": r"{`}", "'": r"{'}",
              "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
              " ": r"\ ", " ": "~", " ": r"\,", "\t": r"\ ", "\n": r"\ "}
# 8-bit engines (pdflatex + newtx): unicode -> LaTeX commands
_LEGACY = {"∠": r"\ensuremath{\angle}", "△": r"\ensuremath{\triangle}", "∥": r"\ensuremath{\parallel}",
           "⊥": r"\ensuremath{\perp}", "π": r"\ensuremath{\uppi}", "√": r"\ensuremath{\surd}",
           "≈": r"\ensuremath{\approx}", "−": r"\ensuremath{-}", "·": r"\ensuremath{\cdot}",
           "×": r"\ensuremath{\times}", "°": r"\textdegree{}", "⌒": r"\ensuremath{\frown}",
           "⌢": r"\ensuremath{\frown}", "≅": r"\ensuremath{\cong}", "∼": r"\ensuremath{\sim}",
           "≤": r"\ensuremath{\le}", "≥": r"\ensuremath{\ge}", "≠": r"\ensuremath{\neq}",
           "±": r"\ensuremath{\pm}", "∞": r"\ensuremath{\infty}", "θ": r"\ensuremath{\theta}",
           "α": r"\ensuremath{\alpha}", "β": r"\ensuremath{\beta}", "γ": r"\ensuremath{\gamma}",
           "–": "--", "—": "---", "’": "'", "‘": "`", "…": r"\ldots{}", "≡": r"\ensuremath{\equiv}",
           "⊙": r"\ensuremath{\odot}"}


def _script(d: str, size_bp: float, raise_frac: float) -> str:
    s = 0.62 * size_bp * TEX_PT_PER_BP
    return (rf"\raisebox{{{_f(raise_frac * size_bp)}bp}}{{\fontsize{{{_f(s)}}}{{{_f(1.2 * s)}}}"
            rf"\selectfont {d}}}")


def tex_escape(text: str, unicode_engine: bool = True, size_bp: float = 12.0, bold: bool = False) -> str:
    """Escape a plain run for LaTeX.  `unicode_engine`: XeTeX/LuaTeX with fontspec."""
    out: List[str] = []
    for ch in text:
        if unicode_engine and ch in "-`'<>|\"":
            out.append(ch)          # Ligatures=TeXOff: typeset literally, like matplotlib
        elif ch in _ASCII_ESC:
            out.append(_ASCII_ESC[ch])
        elif ch in _SUBS:
            out.append(_script(_SUBS[ch], size_bp, -0.12))
        elif ch in _SUPS:
            out.append(_script(_SUPS[ch], size_bp, 0.40))
        elif unicode_engine:
            g = _MSYM_MAP.get(ch, ch)
            if g in _MSYM_CHARS:   # math-font glyph (fake-bolded inside bold runs)
                out.append(rf"{{\msymb {g}}}" if bold else rf"{{\msym {g}}}")
            else:
                out.append(ch)
        elif ch in _LEGACY:
            out.append(_LEGACY[ch])
        elif ord(ch) < 128:
            out.append(ch)
        else:
            out.append(ch)   # utf8 inputenc handles Latin-1; others error -> bisected
    return "".join(out)


def runs_to_tex(runs: Sequence[Run], size_bp: float, color: str, unicode_engine: bool = True) -> str:
    parts: List[str] = []
    base_col = _rgb(color)
    for r in runs:
        body = tex_escape(r.text, unicode_engine, size_bp, r.bold)
        sw = ""
        if r.bold:
            sw += r"\bfseries"
        if r.italic:
            sw += r"\itshape"
        if r.color and _rgb(r.color) != base_col:
            sw += rf"\color{_xcol(r.color)}"
        if r.sup:
            s = 0.62 * size_bp * TEX_PT_PER_BP
            inner = rf"{{{sw}\fontsize{{{_f(s)}}}{{{_f(1.2 * s)}}}\selectfont {body}}}"
            parts.append(rf"\raisebox{{{_f(0.40 * size_bp)}bp}}{inner}")
        else:
            parts.append(rf"{{{sw}{{}}{body}}}" if sw else body)
    return "".join(parts)


# -----------------------------------------------------------------------------
# paths
# -----------------------------------------------------------------------------
def ops_to_tikz(ops, close_all: bool = False) -> str:
    """Path ops -> TikZ path body.  `close_all`: close every subpath (fills)."""
    out: List[str] = []
    cur: Optional[V] = None
    start: Optional[V] = None
    open_sub = False

    def close():
        nonlocal open_sub, cur
        if open_sub:
            out.append("-- cycle")
            cur = start
        open_sub = False

    for op in ops:
        k = op[0]
        if k == "M":
            if close_all:
                close()
            p = op[1]
            out.append(_pt(p))
            cur = start = p
            open_sub = True
        elif k == "L":
            p = op[1]
            if cur is None:
                out.append(_pt(p))
                start = p
                open_sub = True
            else:
                out.append("-- " + _pt(p))
            cur = p
        elif k == "A":
            _, c, r, st, sw = op
            if abs(sw) < 1e-12 or r <= 0:
                continue
            p0 = c + V(math.cos(math.radians(st)), math.sin(math.radians(st))) * r
            if cur is None:
                if close_all:
                    close()
                out.append(_pt(p0))
                start = p0
                open_sub = True
            elif cur.dist(p0) > 1e-7:
                out.append("-- " + _pt(p0))
            out.append(f"arc[start angle={_f(st)}, end angle={_f(st + sw)}, radius={_f(r)}]")
            cur = c + V(math.cos(math.radians(st + sw)), math.sin(math.radians(st + sw))) * r
        elif k == "Z":
            if open_sub:
                out.append("-- cycle")
            open_sub = False
            cur = None  # next op starts a new subpath
    if close_all:
        close()
    return " ".join(out)


# -----------------------------------------------------------------------------
# document generation
# -----------------------------------------------------------------------------
_FONT_FAMILIES = [  # (substring in DrawList.font, TeX Gyre family file prefix)
    (("helvetica", "arial", "sans", "heros"), "texgyreheros"),
    (("palatino", "pagella", "book antiqua"), "texgyrepagella"),
    (("courier", "mono", "cursor"), "texgyrecursor"),
    (("century", "schoolbook", "schola"), "texgyreschola"),
]


def _font_prefix(font: str) -> str:
    f = (font or "").lower()
    for keys, pref in _FONT_FAMILIES:
        if any(k in f for k in keys):
            return pref
    return "texgyretermes"


def preamble(engine: str, font: str = "Times New Roman") -> str:
    lines = [r"\documentclass[tikz,border=0pt]{standalone}"]
    if engine in ("tectonic", "xelatex", "lualatex"):
        pref = _font_prefix(font)
        lines += [r"\usepackage{fontspec}",
                  rf"\setmainfont{{{pref}}}[Extension=.otf,Ligatures=TeXOff,UprightFont=*-regular,BoldFont=*-bold,"
                  r"ItalicFont=*-italic,BoldItalicFont=*-bolditalic]",
                  r"\newfontfamily\msym{texgyretermes-math.otf}",
                  r"\newfontfamily\msymb{texgyretermes-math.otf}[FakeBold=2.5]"]
    else:
        lines += [r"\usepackage[utf8]{inputenc}", r"\usepackage[T1]{fontenc}",
                  r"\usepackage{newtxtext,newtxmath}", r"\usepackage{textcomp}"]
    lines += [r"\pagestyle{empty}", r"\begin{document}"]
    return "\n".join(lines) + "\n"


def picture_tex(dl: DrawList, unicode_engine: bool = True) -> str:
    W, H = dl.w_cm, dl.h_cm
    L: List[str] = [r"\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,line join=round,inner sep=0pt,outer sep=0pt]",
                    rf"\path[use as bounding box] (0,0) rectangle ({_f(W)},{_f(H)});",
                    rf"\fill[fill={_tcol(dl.bg)}] (0,0) rectangle ({_f(W)},{_f(H)});",
                    rf"\begin{{scope}}"]
    # clip to the canvas so nothing can grow the page
    L.append(rf"\clip (0,0) rectangle ({_f(W)},{_f(H)});")
    for it in dl.items:
        if isinstance(it, FillP):
            body = " ".join(ops_to_tikz(loop, close_all=True) for loop in it.loops)
            if not body.strip():
                continue
            opts = [f"fill={_tcol(it.color)}", "even odd rule"]
            if it.alpha is not None and it.alpha < 1.0:
                opts.append(f"fill opacity={_f(max(0.0, it.alpha))}")
            L.append(rf"\fill[{', '.join(opts)}] {body};")
        elif isinstance(it, StrokeP):
            body = ops_to_tikz(it.ops)
            if not body.strip():
                continue
            opts = [f"draw={_tcol(it.color)}", f"line width={_f(it.width_pt)}bp"]
            if it.dash:
                on, off = it.dash
                opts.append(f"dash pattern=on {_f(on)}cm off {_f(off)}cm")
            L.append(rf"\draw[{', '.join(opts)}] {body};")
        elif isinstance(it, TextP):
            size = it.size_pt
            s_pt = size * TEX_PT_PER_BP
            txt = runs_to_tex(it.runs, size, it.color, unicode_engine)
            base = V(it.pos.x, it.pos.y - 0.33 * size * PT_CM)
            L.append(rf"\node[anchor=base,inner sep=0pt,outer sep=0pt,text={_tcol(it.color)}] at {_pt(base)} "
                     rf"{{\fontsize{{{_f(s_pt)}}}{{{_f(1.2 * s_pt)}}}\selectfont {txt}}};")
    L.append(r"\end{scope}")
    L.append(r"\end{tikzpicture}")
    return "\n".join(L) + "\n"


def is_unicode_engine(engine: str) -> bool:
    return engine in ("tectonic", "xelatex", "lualatex")


def wrap_document(pictures: Sequence[str], engine: str = "tectonic", font: str = "Times New Roman") -> str:
    body = "".join(f"% page {i + 1}\n" + pic for i, pic in enumerate(pictures))
    return preamble(engine, font) + body + r"\end{document}" + "\n"


def document_tex(dls: Sequence[DrawList], engine: str = "tectonic") -> str:
    uni = is_unicode_engine(engine)
    font = dls[0].font if dls else "Times New Roman"
    return wrap_document([picture_tex(dl, uni) for dl in dls], engine, font)


# -----------------------------------------------------------------------------
# engines and rasterisers
# -----------------------------------------------------------------------------
def _which_tectonic() -> Optional[str]:
    cands = [os.path.join(_PROJECT, ".env", "bin", "tectonic"),
             os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "tectonic")]
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return shutil.which("tectonic")


def find_engine() -> Optional[Tuple[str, str]]:
    t = _which_tectonic()
    if t:
        return "tectonic", t
    for e in ("lualatex", "xelatex", "pdflatex"):
        p = shutil.which(e)
        if p:
            return e, p
    return None


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:  # noqa: BLE001
        return False


def find_rasteriser() -> Optional[str]:
    if _has_module("pymupdf") or _has_module("fitz"):
        return "pymupdf"
    if _has_module("pypdfium2"):
        return "pypdfium2"
    for tool in ("pdftoppm", "magick", "gs", "sips"):
        if shutil.which(tool):
            return tool
    return None


def _tail(text: str, n: int = 30) -> str:
    """Last n log lines; if a TeX error ('! ...') is present, start the excerpt there."""
    lines = [l for l in text.splitlines() if l.strip()]
    bang = next((i for i, l in enumerate(lines) if l.startswith("!")), None)
    if bang is not None:
        return "\n".join(lines[bang:bang + n])
    return "\n".join(lines[-n:])


def compile_tex(tex_path: str, outdir: str, timeout: int = 300) -> str:
    """Compile tex_path into outdir; returns the pdf path or raises RenderError."""
    eng = find_engine()
    if eng is None:
        raise RenderError("no TeX engine found (tectonic/lualatex/xelatex/pdflatex)")
    name, exe = eng
    if name == "tectonic":
        cmd = [exe, "--chatter", "minimal", "--keep-logs", "-r", "0", "--outdir", outdir, tex_path]
    else:
        cmd = [exe, "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={outdir}", tex_path]
    try:
        cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                            cwd=outdir, text=True, errors="replace")
    except subprocess.TimeoutExpired:
        raise RenderError(f"{name} timed out after {timeout}s on {tex_path}")
    stem = os.path.splitext(os.path.basename(tex_path))[0]
    pdf = os.path.join(outdir, stem + ".pdf")
    if cp.returncode != 0 or not os.path.exists(pdf):
        log = ""
        lp = os.path.join(outdir, stem + ".log")
        if os.path.exists(lp):
            with open(lp, errors="replace") as fh:
                log = fh.read()
        raise RenderError(f"{name} failed (exit {cp.returncode}):\n" + _tail(log or cp.stdout))
    return pdf


def _target_px(w_cm: float, h_cm: float, dpi: int) -> Tuple[int, int]:
    # same as matplotlib/Agg (int() truncation) so every backend gives identical PNG sizes
    return max(1, int(w_cm / 2.54 * dpi + 1e-6)), max(1, int(h_cm / 2.54 * dpi + 1e-6))


def pdf_to_png(pdf: str, png: str, dpi: int, page: int = 0, size: Optional[Tuple[int, int]] = None,
               doc=None) -> None:
    """Rasterise one page of `pdf` to `png` (white background, exact `size` if given)."""
    os.makedirs(os.path.dirname(os.path.abspath(png)) or ".", exist_ok=True)
    errs = []
    try:
        try:
            import pymupdf as fitz  # type: ignore
        except ImportError:
            import fitz  # type: ignore
        d = doc or fitz.open(pdf)
        pg = d[page]
        if size:
            m = fitz.Matrix(size[0] / pg.rect.width, size[1] / pg.rect.height)
            pix = pg.get_pixmap(matrix=m, alpha=False)
        else:
            pix = pg.get_pixmap(dpi=dpi, alpha=False)
        pix.save(png)
        if doc is None:
            d.close()
        return
    except ImportError as e:
        errs.append(f"pymupdf: {e}")
    except Exception as e:  # noqa: BLE001
        errs.append(f"pymupdf: {e}")
    try:
        import pypdfium2 as pdfium  # type: ignore
        d = pdfium.PdfDocument(pdf)
        img = d[page].render(scale=dpi / 72.0).to_pil()
        if size and img.size != size:
            img = img.resize(size)
        img.convert("RGB").save(png)
        return
    except Exception as e:  # noqa: BLE001
        errs.append(f"pypdfium2: {e}")
    tmpd = tempfile.mkdtemp(prefix="ms_rast_")
    try:
        if shutil.which("pdftoppm"):
            base = os.path.join(tmpd, "p")
            cp = subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-f", str(page + 1), "-l", str(page + 1),
                                 "-singlefile", pdf, base], capture_output=True)
            if cp.returncode == 0 and os.path.exists(base + ".png"):
                shutil.move(base + ".png", png)
                return
            errs.append("pdftoppm failed")
        if shutil.which("magick"):
            cp = subprocess.run(["magick", "-density", str(dpi), f"{pdf}[{page}]", "-background", "white",
                                 "-flatten", png], capture_output=True)
            if cp.returncode == 0 and os.path.exists(png):
                return
            errs.append("magick failed")
        if shutil.which("gs"):
            cp = subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=png16m", f"-r{dpi}",
                                 f"-dFirstPage={page + 1}", f"-dLastPage={page + 1}", f"-sOutputFile={png}", pdf],
                                capture_output=True)
            if cp.returncode == 0 and os.path.exists(png):
                return
            errs.append("gs failed")
        if shutil.which("sips") and page == 0:
            cp = subprocess.run(["sips", "-s", "format", "png", pdf, "--out", png], capture_output=True)
            if cp.returncode == 0 and os.path.exists(png):
                print("warning: sips rasterisation ignores dpi (72 dpi output)", file=sys.stderr)
                return
            errs.append("sips failed")
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
    raise RenderError("no PDF rasteriser succeeded: " + "; ".join(errs))


# -----------------------------------------------------------------------------
# the backend
# -----------------------------------------------------------------------------
@register_backend
class TikZRenderer(Renderer):
    name = "tikz"
    _avail = None

    @classmethod
    def available(cls):
        if cls._avail is None:
            try:
                eng = find_engine()
                ras = find_rasteriser()
                if eng and ras:
                    cls._avail = (True, f"{eng[0]} ({eng[1]}) + {ras}")
                elif not eng:
                    cls._avail = (False, "no TeX engine: install tectonic (conda-forge) or TeX Live")
                else:
                    cls._avail = (False, "no PDF rasteriser: pip install pymupdf")
            except Exception as e:  # noqa: BLE001
                cls._avail = (False, f"tikz probe failed: {e}")
        return cls._avail

    @staticmethod
    def _engine_name() -> str:
        eng = find_engine()
        return eng[0] if eng else "tectonic"

    def tex_source(self, dls: Sequence[DrawList]) -> str:
        return document_tex(dls, self._engine_name())

    def render(self, dl: DrawList, out_png: str, dpi: int = 200, keep_src: Optional[str] = None) -> None:
        if getattr(self, "record_dir", None):        # keep the PDF record: go through the batch path
            err = self.render_many([(dl, out_png)], dpi, None)[0]
            if err:
                raise RenderError(err)
            return
        tex = self.tex_source([dl])
        if os.environ.get("MS_TEX_ONLY"):
            dst = (keep_src or os.path.splitext(out_png)[0]) + ".tex"
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            with open(dst, "w", encoding="utf-8") as fh:
                fh.write(tex)
            return
        if keep_src:
            os.makedirs(os.path.dirname(os.path.abspath(keep_src)), exist_ok=True)
            with open(keep_src + ".tex", "w", encoding="utf-8") as fh:
                fh.write(tex)
        tmpd = tempfile.mkdtemp(prefix="ms_tikz_")
        try:
            tp = os.path.join(tmpd, "fig.tex")
            with open(tp, "w", encoding="utf-8") as fh:
                fh.write(tex)
            pdf = compile_tex(tp, tmpd)
            pdf_to_png(pdf, out_png, dpi, 0, _target_px(dl.w_cm, dl.h_cm, dpi))
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)

    def render_many(self, jobs, dpi: int = 200, keep_src_dir: Optional[str] = None) -> List[Optional[str]]:
        """Batch up to BATCH_MAX drawlists per multi-page document (one tikzpicture per
        page), compile once, rasterise page i to job i; bisect on compile errors."""
        jobs = list(jobs)
        errs: List[Optional[str]] = [None] * len(jobs)
        engine = self._engine_name()
        uni = is_unicode_engine(engine)
        tex_only = bool(os.environ.get("MS_TEX_ONLY"))
        pics: List[Optional[str]] = []
        for i, (dl, png) in enumerate(jobs):
            try:
                pics.append(picture_tex(dl, uni))
            except Exception as e:  # noqa: BLE001
                pics.append(None)
                errs[i] = f"{type(e).__name__}: {e}"
                continue
            if keep_src_dir or tex_only:
                stem = os.path.splitext(os.path.basename(png))[0]
                base = os.path.join(keep_src_dir, stem) if keep_src_dir else os.path.splitext(png)[0]
                os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
                with open(base + ".tex", "w", encoding="utf-8") as fh:
                    fh.write(wrap_document([pics[-1]], engine, dl.font))
        if tex_only:
            return errs
        # group by font so each document has a single preamble
        groups: Dict[str, List[int]] = {}
        for i, (dl, _) in enumerate(jobs):
            if pics[i] is not None:
                groups.setdefault(_font_prefix(dl.font), []).append(i)
        for idx in groups.values():
            for s in range(0, len(idx), BATCH_MAX):
                self._batch(jobs, pics, idx[s:s + BATCH_MAX], dpi, errs, engine)
        return errs

    def _batch(self, jobs, pics, idx: List[int], dpi: int, errs: List[Optional[str]], engine: str) -> None:
        if not idx:
            return
        tmpd = tempfile.mkdtemp(prefix="ms_tikzb_")
        try:
            tp = os.path.join(tmpd, "batch.tex")
            with open(tp, "w", encoding="utf-8") as fh:
                fh.write(wrap_document([pics[i] for i in idx], engine, jobs[idx[0]][0].font))
            try:
                pdf = compile_tex(tp, tmpd)
            except RenderError as e:
                if len(idx) == 1:
                    errs[idx[0]] = f"RenderError: {e}"
                    return
                mid = len(idx) // 2          # bisect to isolate the bad job(s)
                self._batch(jobs, pics, idx[:mid], dpi, errs, engine)
                self._batch(jobs, pics, idx[mid:], dpi, errs, engine)
                return
            doc = None
            try:
                try:
                    import pymupdf as fitz  # type: ignore
                except ImportError:
                    import fitz  # type: ignore
                doc = fitz.open(pdf)
            except ImportError:
                doc = None
            if doc is not None and doc.page_count != len(idx):
                doc.close()
                for i in idx:
                    errs[i] = "RenderError: batch pdf has wrong page count"
                return
            for k, i in enumerate(idx):
                dl, png = jobs[i]
                try:
                    pdf_to_png(pdf, png, dpi, k, _target_px(dl.w_cm, dl.h_cm, dpi), doc=doc)
                    if getattr(self, "record_dir", None) and doc is not None:
                        rec_ = pdf_render_record(doc[k], _target_px(dl.w_cm, dl.h_cm, dpi))
                        stem = os.path.splitext(os.path.basename(png))[0]
                        os.makedirs(self.record_dir, exist_ok=True)
                        with open(os.path.join(self.record_dir, stem + ".render.json"), "w") as fh:
                            json.dump(rec_, fh)
                except Exception as e:  # noqa: BLE001
                    errs[i] = f"{type(e).__name__}: {e}"
            if doc is not None:
                doc.close()
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)


# =============================================================================
# 12c. Manim renderer
# =============================================================================
# Manim Community Edition backend for math_simulator (cairo renderer, still frame, no LaTeX).
#
# Load with:  python math_simulator.py --plugin parts/render_manim.py --backend manim ...
#
# Design
# ------
# * One manim frame unit == 1 cm.  Pixel size = round(cm / 2.54 * dpi); the frame is the exact size
#   of that pixel grid (scale exactly dpi/2.54 px per cm in x and y, no aspect drift) and the canvas
#   is anchored at the top-left pixel like the matplotlib / PDF rasterisers.  Canvas point (x, y)
#   -> manim point (x - ox, y - oy, 0) with (ox, oy) the canvas point at the frame centre.
# * Strokes: one VMobject per StrokeP, one subpath per flattened polyline (1 degree arc steps),
#   round caps and joins.  Manim's cairo camera sets line width = stroke_width * 0.01 frame
#   units, so stroke_width = width_pt * PT_CM / 0.01 (verified: 3.2 pt at 200 dpi -> 8.9 px).
#   Dashes are split manually along the arc length (pattern restarts on every polyline,
#   starting with an "on" dash).
# * Fills: one VMobject with one subpath per loop.  Cairo fills with the non-zero winding rule,
#   so the outer loop is oriented CCW and holes CW (same normalisation as the matplotlib
#   reference, equivalent to even-odd for the loops the layout produces).
# * Text: one Pango MarkupText per TextP (<span> per run: weight, style, foreground; sup runs get
#   an absolute size 0.62 em and rise 0.40 em), font family list "Times New Roman,STIXGeneral,..."
#   for per-glyph fallback like matplotlib (matplotlib's bundled STIXGeneral / DejaVu Serif are
#   registered with Pango so the angle/triangle/parallel/perp glyphs match the reference).  The
#   markup is wrapped in two "H" struts giving the baseline and the advance box; they are dropped.
#   Pango rounds glyph positions to whole points, so text is laid out at 1000 pt and scaled down
#   (manim's 500 pt wrap width is disabled by a subclass).  The em is calibrated once per font
#   (rise probe, Pango 96 dpi; cap-height fallback) and scaled so 1 em = size_pt (as matplotlib);
#   baseline at pos.y - 0.33 em, centred on pos.x.  Glyph outlines are cached per markup string.
# * The drawing code lives in the string _SCENE_LIB (depends only on manim/numpy); it is exec'd
#   lazily (manim is imported only when this backend is used) and is also written verbatim into
#   the standalone scene file produced by keep_src (<keep_src>.py, run with python or manim -s).

import atexit
import json
import linecache
import os
import shutil
import tempfile
import time

FLATTEN_STEP_DEG = 1.0

_SCENE_LIB = r'''
import math
import os
import numpy as np
import manim as _m
import manimpango as _mp
from manim.mobject.text.text_mobject import (TEXT2SVG_ADJUSTMENT_FACTOR as _ADJ,
                                             START_X as _SX, START_Y as _SY)

_m.config.verbosity = "ERROR"
try:
    _m.logger.setLevel("ERROR")
except Exception:  # noqa: BLE001
    pass

PT_CM = 2.54 / 72.0
LW_MULT = 0.01          # manim cairo camera: line width (frame units) = stroke_width * 0.01
TEXT_FS = 4800          # internal MarkupText font_size -> 1000 pt Pango font (positions rounded to 1 pt)
PANGO_DPI = 96.0        # pango-cairo default resolution: size in pt -> device units * 96/72
SUP_SCALE, SUP_RISE, BASE_DROP = 0.62, 0.40, 0.33
FALLBACK_FONTS = ["Times New Roman", "STIXGeneral", "STIX Two Text", "STIX Two Math", "Liberation Serif",
                  "Nimbus Roman", "DejaVu Serif"]


class NoWrapMarkup(_m.MarkupText):
    """MarkupText without manim's fixed 600x400 pt surface / 500 pt wrap width."""

    def _text2svg(self, color):
        color = _m.ManimColor(color)
        d = _m.config.get_dir("text_dir")
        d.mkdir(parents=True, exist_ok=True)
        fn = d / ("nowrap_" + self._text2hash(color) + ".svg")
        if not fn.exists():
            _mp.MarkupUtils.text2svg(
                f'<span foreground="{color.to_hex()}">{self.text}</span>', self.font, self.slant,
                self.weight, self._font_size / _ADJ, self.line_spacing / _ADJ, self.disable_ligatures,
                str(fn.resolve()), _SX, _SY, 1000000, 40000, pango_width=1000000)
        return str(fn.resolve())


_FONT = {}
_CAL = {}
_REGISTERED = []


def _register_mpl_fonts():
    """Make matplotlib's bundled STIXGeneral / DejaVu Serif visible to Pango, so symbols missing
    from Times New Roman (angle, triangle, parallel, perp, arc, ...) fall back to the same glyphs
    as in the matplotlib reference renderer.  Optional (skipped without matplotlib)."""
    if _REGISTERED:
        return
    _REGISTERED.append(True)
    try:
        import matplotlib
        d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        for f in ("STIXGeneral", "STIXGeneralBol", "STIXGeneralItalic", "STIXGeneralBolIta",
                  "DejaVuSerif", "DejaVuSerif-Bold", "DejaVuSerif-Italic", "DejaVuSerif-BoldItalic"):
            path = os.path.join(d, f + ".ttf")
            if os.path.exists(path):
                _mp.register_font(path)
    except Exception:  # noqa: BLE001
        pass


def pick_font(name):
    """(primary family, Pango family list) -- per-glyph fallback like matplotlib's family list."""
    if name not in _FONT:
        _register_mpl_fonts()
        try:
            avail = set(_mp.list_fonts())
        except Exception:  # noqa: BLE001
            avail = set()
        cands = [name] + [f for f in FALLBACK_FONTS if f != name]
        have = [f for f in cands if f in avail]
        primary = have[0] if have else "serif"
        _FONT[name] = (primary, ",".join(have + ["serif"]))
    return _FONT[name]


def calibrate(font):
    """(em_pt, em_dev, em_units): Pango em in pt, in device units, in manim units at TEXT_FS."""
    if font not in _CAL:
        em_pt = TEXT_FS / _ADJ
        t = NoWrapMarkup('H<span rise="%d">H</span>' % (100 * 1024), font=font, font_size=TEXT_FS,
                         disable_ligatures=True)
        a, b = t.submobjects[0], t.submobjects[-1]
        per_dev = (b.get_bottom()[1] - a.get_bottom()[1]) / 100.0
        em_dev = em_pt * PANGO_DPI / 72.0
        em_units = em_dev * per_dev
        cap = a.height / em_units
        if not 0.55 < cap < 0.8:          # unexpected Pango resolution: fall back to cap height
            em_units = a.height / 0.662
            em_dev = em_units / per_dev
        _CAL[font] = (em_pt, em_dev, em_units)
    return _CAL[font]


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", " ")


def run_markup(runs, em_pt, em_dev):
    out = []
    for text, bold, italic, sup, color in runs:
        attrs = ['weight="%s"' % ("bold" if bold else "normal"),
                 'style="%s"' % ("italic" if italic else "normal")]
        if color:
            attrs.append('foreground="%s"' % color)
        if sup:
            attrs.append('size="%d" rise="%d"' % (round(SUP_SCALE * em_pt * 1024),
                                                  round(SUP_RISE * em_dev * 1024)))
        out.append("<span %s>%s</span>" % (" ".join(attrs), _esc(text)))
    return "".join(out)


def to3(x, y, ox, oy):
    """Canvas cm -> manim point; (ox, oy) is the canvas point shown at the frame centre."""
    return np.array([x - ox, y - oy, 0.0])


def dash_split(poly, on, off):
    """Split a polyline [(x, y), ...] into dashes (pattern starts 'on' at the first point)."""
    if on <= 0 or off <= 0:
        return [poly]
    out, cur = [], [poly[0]]
    period = on + off
    phase = 0.0                           # position inside the pattern
    for (x0, y0), (x1, y1) in zip(poly, poly[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        t = 0.0
        while seg - t > 1e-12:
            drawing = phase < on
            left = (on - phase) if drawing else (period - phase)
            step = min(left, seg - t)
            t += step
            phase += step
            px, py = x0 + (x1 - x0) * t / seg, y0 + (y1 - y0) * t / seg
            if drawing:
                cur.append((px, py))
            if phase >= (on if drawing else period) - 1e-12:
                if drawing:
                    if len(cur) > 1:
                        out.append(cur)
                    cur = []
                else:
                    phase = 0.0
                    cur = [(px, py)]
    if len(cur) > 1:
        out.append(cur)
    return out


def _add_path(v, pts, ox, oy):
    arr = np.array([[x - ox, y - oy, 0.0] for x, y in pts])
    v.start_new_path(arr[0])
    v.add_points_as_corners(arr[1:])


def make_stroke(it, ox, oy):
    polys = [p for p in it["polys"] if len(p) > 1]
    if it.get("dash"):
        polys = [d for p in polys for d in dash_split(p, it["dash"][0], it["dash"][1])]
    if not polys:
        return None
    v = _m.VMobject()
    for p in polys:
        _add_path(v, p, ox, oy)
    v.set_fill(opacity=0.0)
    v.set_stroke(_m.ManimColor(it["color"]), width=it["width_pt"] * PT_CM / LW_MULT, opacity=1.0)
    v.cap_style = _m.CapStyleType.ROUND
    v.joint_type = _m.LineJointType.ROUND
    return v


def make_fill(it, ox, oy):
    v = _m.VMobject()
    prev = None
    for loop in it["loops"]:              # closed polylines, outer CCW / holes CW
        if len(loop) < 4:
            continue
        if prev is not None and math.hypot(loop[0][0] - prev[0], loop[0][1] - prev[1]) < 1e-6:
            loop = loop[1:] + [loop[1]]  # avoid manim merging it with the previous subpath
        _add_path(v, loop, ox, oy)
        prev = loop[-1]
    if prev is None:
        return None
    v.set_fill(_m.ManimColor(it["color"]), opacity=float(it["alpha"]))
    v.set_stroke(width=0, opacity=0.0)
    return v


_GLYPHS = {}            # (markup, family, colour) -> glyph outlines in em units, baseline/centre at 0
_GLYPH_CACHE_MAX = 5000


def text_glyphs(markup, family, primary, color):
    """Lay out `markup` between two 'H' struts; return [(points (n,3) in em, rgb hex, opacity)]
    with the origin at (centre of the advance box, baseline)."""
    key = (markup, family, color)
    ent = _GLYPHS.get(key)
    if ent is None:
        em_units = calibrate(primary)[2]
        t = NoWrapMarkup("H" + markup + "H", font=family, font_size=TEXT_FS, color=_m.ManimColor(color),
                         disable_ligatures=True, use_svg_cache=False)
        subs = list(t.submobjects)
        ent = []
        if len(subs) >= 3:
            h1, h2 = subs[0], subs[-1]
            org = np.array([0.5 * (h1.get_right()[0] + h2.get_left()[0]), h1.get_bottom()[1], 0.0])
            for g in subs[1:-1]:
                if len(g.points):
                    ent.append(((g.points - org) / em_units, g.get_fill_color().to_hex(),
                                float(g.get_fill_opacity())))
        if len(_GLYPHS) >= _GLYPH_CACHE_MAX:
            _GLYPHS.clear()
        _GLYPHS[key] = ent
    return ent


def make_text(it, ox, oy, font):
    runs = [r for r in it["runs"] if r[0]]
    if not runs:
        return None
    primary, family = font
    em_pt, em_dev, _ = calibrate(primary)
    glyphs = text_glyphs(run_markup(runs, em_pt, em_dev), family, primary, it["color"])
    if not glyphs:
        return None
    size_cm = it["size_pt"] * PT_CM                      # 1 em = size_pt (as in matplotlib)
    off = to3(it["x"], it["y"] - BASE_DROP * size_cm, ox, oy)   # baseline 0.33 em below the centre
    mobs = []
    for pts, col, op in glyphs:
        v = _m.VMobject()
        v.set_points(pts * size_cm + off)
        v.set_fill(_m.ManimColor(col), opacity=op)
        v.set_stroke(width=0, opacity=0.0)
        mobs.append(v)
    return _m.VGroup(*mobs)


def build_mobjects(data, origin=None):
    """Mobjects for `data`; origin = canvas point at the frame centre (default: canvas centre)."""
    ox, oy = origin if origin is not None else (data["w"] / 2.0, data["h"] / 2.0)
    font = pick_font(data.get("font") or "Times New Roman")
    mobs = []
    for it in data["items"]:
        k = it["k"]
        if k == "stroke":
            m = make_stroke(it, ox, oy)
        elif k == "fill":
            m = make_fill(it, ox, oy)
        elif k == "text":
            m = make_text(it, ox, oy, font)
        else:
            m = None
        if m is not None:
            mobs.append(m)
    return mobs


def scene_config(data, dpi, media_dir):
    """Pixel size = round(cm / 2.54 * dpi).  The frame is the exact size of that pixel grid
    (so the scale is exactly dpi / 2.54 px per cm in x and y) and the canvas is anchored at the
    top-left pixel, like the matplotlib/PDF rasterisers; returns (config, origin)."""
    W, H = data["w"], data["h"]
    pw, ph = max(1, int(round(W / 2.54 * dpi))), max(1, int(round(H / 2.54 * dpi)))
    fw, fh = pw * 2.54 / dpi, ph * 2.54 / dpi
    origin = (fw / 2.0, H - fh / 2.0)
    return {"renderer": "cairo",
            "pixel_width": pw, "pixel_height": ph,
            "frame_width": fw, "frame_height": fh,
            "background_color": _m.ManimColor(data.get("bg") or "#ffffff"),
            "save_last_frame": False, "write_to_movie": False, "disable_caching": True,
            "media_dir": media_dir, "images_dir": os.path.join(media_dir, "images"),
            "verbosity": "ERROR", "progress_bar": "none", "preview": False}, origin


def render_png(data, out_png, dpi, media_dir):
    """Render `data` to out_png; returns the PIL image size."""
    cfg, origin = scene_config(data, dpi, media_dir)
    with _m.tempconfig(cfg):
        mobs = build_mobjects(data, origin)

        class DrawListScene(_m.Scene):
            def construct(self):
                self.add(*mobs)

        sc = DrawListScene()
        sc.render()
        img = sc.renderer.camera.get_image().convert("RGB")
    if img.size != (cfg["pixel_width"], cfg["pixel_height"]):
        raise RuntimeError("manim produced %s, expected %s" % (img.size, (cfg["pixel_width"], cfg["pixel_height"])))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    img.save(out_png, dpi=(dpi, dpi))
    return img.size
'''

_LIB = None
_MEDIA = None


def _lib() -> dict:
    """Exec the scene library once per process (imports manim)."""
    global _LIB
    if _LIB is None:
        fname = "<render_manim scene lib>"
        linecache.cache[fname] = (len(_SCENE_LIB), None, _SCENE_LIB.splitlines(True), fname)
        ns: dict = {"__name__": "render_manim_scene_lib"}
        exec(compile(_SCENE_LIB, fname, "exec"), ns)
        _LIB = ns
    return _LIB


def _media_dir() -> str:
    """Private per-process manim media dir (keeps Pango SVG caches between renders)."""
    global _MEDIA
    if _MEDIA is None or not os.path.isdir(_MEDIA):
        _MEDIA = tempfile.mkdtemp(prefix="ms_manim_")
        atexit.register(shutil.rmtree, _MEDIA, True)
    return _MEDIA


_manim_NAMED = {"black": "#000000", "white": "#ffffff", "red": "#ff0000", "green": "#008000", "blue": "#0000ff",
          "gray": "#808080", "grey": "#808080", "none": "#000000"}


def _hex(c) -> str:
    """Normalise a colour (hex / matplotlib name / rgb tuple) to #rrggbb (matplotlib semantics)."""
    if c is None:
        return "#000000"
    if isinstance(c, str):
        s = c.strip()
        if s.startswith("#") and len(s) in (4, 7, 9):
            if len(s) == 4:
                s = "#" + "".join(ch * 2 for ch in s[1:])
            return s[:7].lower()
        if s.lower() in _manim_NAMED:
            return _manim_NAMED[s.lower()]
    try:
        import matplotlib.colors as mc
        return mc.to_hex(c, keep_alpha=False)
    except Exception:  # noqa: BLE001
        return "#000000"


def _r(v: float) -> float:
    return round(float(v), 6)


def _signed_area(poly) -> float:
    return 0.5 * sum(a.x * b.y - b.x * a.y for a, b in zip(poly, poly[1:] + poly[:1]))


def drawlist_to_data(dl: DrawList) -> dict:
    """Backend-neutral, JSON-able description of a DrawList (polylines in canvas cm)."""
    items = []
    for it in dl.items:
        if isinstance(it, StrokeP):
            polys = [[(_r(p.x), _r(p.y)) for p in poly] for poly in flatten_ops(it.ops, FLATTEN_STEP_DEG)]
            items.append({"k": "stroke", "polys": polys, "width_pt": float(it.width_pt), "color": _hex(it.color),
                          "dash": list(it.dash) if it.dash else None, "z": it.z})
        elif isinstance(it, FillP):
            loops = []
            for i, loop in enumerate(it.loops):
                for poly in flatten_ops(loop, FLATTEN_STEP_DEG):
                    pts = list(poly)
                    if pts[0].dist(pts[-1]) > 1e-9:
                        pts.append(pts[0])
                    if len(pts) < 4:
                        continue
                    a = _signed_area(pts[:-1])
                    if (i == 0 and a < 0) or (i > 0 and a > 0):   # outer CCW, holes CW (non-zero rule)
                        pts = pts[::-1]
                    loops.append([(_r(p.x), _r(p.y)) for p in pts])
            items.append({"k": "fill", "loops": loops, "color": _hex(it.color), "alpha": float(it.alpha), "z": it.z})
        elif isinstance(it, TextP):
            runs = [[r.text, bool(r.bold), bool(r.italic), bool(r.sup), _hex(r.color) if r.color else None]
                    for r in it.runs]
            items.append({"k": "text", "x": _r(it.pos.x), "y": _r(it.pos.y), "size_pt": float(it.size_pt),
                          "color": _hex(it.color), "runs": runs, "role": it.role, "z": it.z})
    return {"w": float(dl.w_cm), "h": float(dl.h_cm), "bg": _hex(dl.bg), "font": dl.font, "items": items}


_SRC_HEAD = '''#!/usr/bin/env python3
"""Standalone Manim CE (cairo, no LaTeX) scene reproducing {png}
(generated by parts/render_manim.py for math_simulator.py).

  python {name} [out.png] [dpi]                        # direct still render (default dpi {dpi})
  manim -s -r {pw},{ph} {name} DrawListScene           # via the manim CLI
"""
import json
import sys
import tempfile
'''

_SRC_TAIL = '''

DATA = json.loads({data!r})


class DrawListScene(_m.Scene):
    def construct(self):
        self.add(*build_mobjects(DATA))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else __file__.rsplit(".", 1)[0] + ".png"
    dpi = int(sys.argv[2]) if len(sys.argv) > 2 else {dpi}
    print(out, render_png(DATA, out, dpi, tempfile.mkdtemp(prefix="manim_scene_")))
else:  # imported by the manim CLI: 1 frame unit = 1 cm
    _m.config.frame_width, _m.config.frame_height = DATA["w"], DATA["h"]
    _m.config.background_color = _m.ManimColor(DATA["bg"])
'''


def write_scene_source(data: dict, path: str, png: str, dpi: int) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    name = os.path.basename(path)
    pw, ph = round(data["w"] / 2.54 * dpi), round(data["h"] / 2.54 * dpi)
    src = (_SRC_HEAD.format(png=os.path.basename(png), name=name, dpi=dpi, pw=pw, ph=ph) + _SCENE_LIB
           + _SRC_TAIL.format(data=json.dumps(data, ensure_ascii=False, separators=(",", ":")), dpi=dpi))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    return path


@register_backend
class ManimRenderer(Renderer):
    name = "manim"
    _avail = None
    last_timing: dict = {}

    @classmethod
    def available(cls):
        if cls._avail is None:
            try:
                import manim
                import manimpango
                import cairo  # noqa: F401  (pycairo; fails with OSError on arch mismatch)
                cls._avail = (True, f"manim {manim.__version__} (cairo, pango {manimpango.pango_version()})")
            except (ImportError, OSError) as e:
                cls._avail = (False, "pip install manim (needs pycairo + manimpango built for this "
                                     f"architecture; see math_simulator.py header) ({type(e).__name__}: {e})")
            except Exception as e:  # noqa: BLE001 -- never raise from available()
                cls._avail = (False, f"manim import failed: {type(e).__name__}: {e}")
        return cls._avail

    def render(self, dl: DrawList, out_png: str, dpi: int = 200, keep_src=None) -> None:
        ok, msg = self.available()
        if not ok:
            raise RenderError(f"manim backend unavailable: {msg}")
        t0 = time.time()
        lib = _lib()
        t1 = time.time()
        data = drawlist_to_data(dl)
        if keep_src:
            write_scene_source(data, str(keep_src) + ".py", out_png, dpi)
        try:
            lib["render_png"](data, out_png, dpi, _media_dir())
        except Exception as e:  # noqa: BLE001
            raise RenderError(f"manim render failed: {type(e).__name__}: {e}") from e
        ManimRenderer.last_timing = {"lib_load_s": t1 - t0, "render_s": time.time() - t1}



def backend_status() -> Dict[str, Tuple[bool, str]]:
    return {name: cls.available() for name, cls in BACKENDS.items()}


def resolve_backends(choice: str) -> List[str]:
    order = ["tikz", "manim", "matplotlib"]
    if choice == "all":
        return [b for b in order if b in BACKENDS and BACKENDS[b].available()[0]]
    if choice == "auto":
        for b in order:
            if b in BACKENDS and BACKENDS[b].available()[0]:
                return [b]
        raise RenderError("no rendering backend available; pip install matplotlib")
    if choice not in BACKENDS:
        raise RenderError(f"unknown backend {choice!r}; known: {list(BACKENDS)}")
    return [choice]


# =============================================================================
# 13b. Vision-language dataset export  (--vlm)
# =============================================================================
# Each problem becomes a diagram-only image plus a text prompt:
#   {"images": ["<id>.png"], "problem": "<image>...", "answer": "25", "solution": "...",
#    "is_integer": true}
# values_location: "image" -> numeric givens drawn on the diagram only (default)
#                  "text"  -> numeric givens only in the prompt (diagram keeps arcs/marks)
#                  "both"  -> drawn and stated
# Condition sentences always go in the prompt; the image never has a title.

VALUES_LOCATIONS = ("image", "text", "both")
DEFAULT_VALUES_LOCATION = "image"
VLM_TEXT_ARC_R_CM = 0.85    # arcs that mark angles whose values moved to the text
_INSTRUCTION_RE = re.compile(r"^(give|leave|use|round|write|express|answer)\b", re.I)


def _named(pids: Sequence[str]) -> bool:
    return all(not pid.startswith("_") for pid in pids)


def _join_and(items: List[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def exact_latex(ex: Exact) -> str:
    """Fully simplified LaTeX for an Exact value, e.g. 16-4\pi, \frac{9\pi}{2}, 2\sqrt{13}."""
    if not ex.terms:
        return "0"
    order = sorted(ex.terms, key=lambda k: (0 if k == "pi" else 1 if k.startswith("sqrt") else 2, k))
    pos = [k for k in order if ex.terms[k] > 0]
    neg = [k for k in order if ex.terms[k] < 0]
    out = ""
    for i, k in enumerate(pos + neg if pos else neg):
        c = ex.terms[k]
        num, den = abs(c).numerator, abs(c).denominator
        sym = "" if k == "1" else ("\\pi" if k == "pi" else "\\sqrt{%s}" % k[4:])
        head = (str(num) if (num != 1 or not sym) else "") + sym
        term = head if den == 1 else "\\frac{%s}{%d}" % (head, den)
        out += ("-" if c < 0 else ("" if i == 0 else "+")) + term
    return out


def answer_spec(prob: Problem) -> Tuple[str, bool, str]:
    """(answer string, is_integer, form).  form: integer | fraction | pi | radical | decimal_given | approx"""
    a = prob.answer
    disp_main = re.sub(r"[^0-9.\-−]", "", a.display.split("≈")[0].replace("−", "-"))
    if a.exact is not None:
        if a.exact.is_rational():
            q = a.exact.terms.get("1", Fraction(0))
            if q.denominator == 1:
                return str(q.numerator), True, "integer"
            return exact_latex(a.exact), False, "fraction"
        # the problem asks for a decimal (e.g. "Use π = 3.14."): the displayed decimal is the answer
        if not any(ch in a.display.split("≈")[0] for ch in "π√/") and re.fullmatch(r"-?\d+(\.\d+)?", disp_main or "x"):
            return disp_main, False, "decimal_given"
        return exact_latex(a.exact), False, ("pi" if "pi" in a.exact.terms else "radical")
    v = a.value
    if is_int(v, 1e-7):
        return str(int(round(v))), True, "integer"
    fr = Fraction(v).limit_denominator(1000)
    if abs(float(fr) - v) < 1e-9:
        return exact_latex(Exact.q(fr)), False, "fraction"
    return f"{v:.2f}", False, "approx"


# answer_spec form -> the dataset's answer_form field
ANSWER_FORM_FIELD = {"integer": "integer", "fraction": "exact", "pi": "exact", "radical": "exact",
                     "decimal_given": "decimal"}

_FORM_INSTRUCTION = {
    "fraction": "Give your answer as a fraction in simplest form.",
    "pi": "Give your answer in terms of π.",
    "radical": "Give your answer in exact form.",
    "approx": "Give your answer to 2 decimal places.",
}


def vlm_view(prob: Problem, values_location: str = DEFAULT_VALUES_LOCATION) -> Tuple[Problem, List[str], List[str]]:
    """Copy of the problem whose figure shows only what the image should show, plus the
    value statements for the prompt and the givens that had to stay drawn (unnamable)."""
    if values_location not in VALUES_LOCATIONS:
        raise SimulatorError(f"values_location must be one of {VALUES_LOCATIONS}")
    pv = copy.deepcopy(prob)
    f = pv.figure
    to_text = values_location in ("text", "both")
    strip = values_location == "text"
    statements: List[str] = []
    stated: List[dict] = []        # the same statements with the figure element they come from
    pv.stated = stated
    kept: List[str] = []

    def letter(pid: str) -> str:
        if pid not in pv.letters:
            # a hidden helper point (e.g. the far end of an extended line) that a stated value
            # needs: show it with a fresh letter so the value can be named in the prompt
            used = set(pv.letters.values())
            pv.letters[pid] = next((c for c in LETTER_POOL + "QSX" if c not in used), display_id(pid))
            f.points[pid].show = True
        return pv.letters[pid]

    def name(*ids: str) -> str:
        return "".join(letter(i) for i in ids)
    for m in f.angles:
        if m.role == "unknown" and not m.right:
            m.arc_to_label = True               # the x label sits on its own arc
        if m.role != "given" or not m.text or m.right:
            continue
        if to_text:
            statements.append(("reflex " if m.reflex else "") + "∠" + name(m.p, m.v, m.q) + " = " + pv.plain(m.text))
            stated.append({"ref": f"angle:{m.v},{m.p},{m.q}" + (",reflex" if m.reflex else ""),
                           "text": pv.plain(m.text), "statement": statements[-1]})
        if strip:
            m.text = None
            m.arcs = max(m.arcs, 1)             # keep the angle visibly marked
            m.arc_r = VLM_TEXT_ARC_R_CM         # clearly visible; adjacent arcs are staggered
    for fl_i, fl in enumerate(list(f.labels)):
        if fl.role != "given" or fl.size == "vertex" or not any(ch.isdigit() or ch == "{" for ch in fl.text):
            continue
        if not fl.ref:
            kept.append(pv.plain(fl.text))
            continue
        if to_text:
            ref = pv.plain(fl.ref)
            val = pv.plain(fl.text)
            val = val.split("=", 1)[1].strip() if "=" in val else val      # "Area = 16π/5" -> "16π/5"
            statements.append(f"{ref} {'is' if ref.startswith('the ') else '='} {val}")
            stated.append({"ref": f"free:{fl_i}", "text": val, "statement": statements[-1]})
        if strip:
            fl.text = ""           # not drawn (kept in the list so free:<i> references stay valid)
    for lm in list(f.lengths):
        if lm.role != "given":
            continue
        if to_text:
            statements.append(name(lm.a, lm.b) + " = " + pv.plain(lm.text))
            stated.append({"ref": f"length:{lm.a},{lm.b}", "text": pv.plain(lm.text), "statement": statements[-1]})
        if strip:
            f.lengths.remove(lm)
    return pv, statements, kept


def vlm_prompt(prob: Problem, statements: List[str], values_location: str) -> str:
    conds, instr = [], []
    for line in prob.extra_text:
        if line.startswith(LABEL_NOTE) and values_location == "text":
            continue                            # describes labels that are no longer drawn
        t = prob.plain(line).strip()
        if not t:
            continue
        t = t if t[-1] in ".?!" else t + "."
        (instr if _INSTRUCTION_RE.match(t) else conds).append(t)
    parts = list(conds)
    if statements:
        sent = _join_and(statements)
        parts.append(sent[0].upper() + sent[1:] + ".")
    q = prob.plain(prob.question).strip()
    parts.append(q if q[-1:] in ".?!" else q + ".")
    _, _, form = answer_spec(prob)
    if form in _FORM_INSTRUCTION and not instr:
        instr.append(_FORM_INSTRUCTION[form])
    parts += instr
    return "<image>" + " ".join(parts)


def vlm_solution(prob: Problem, prompt: str) -> str:
    """The solution text with its 'Problem:' line rewritten to match the prompt (without the
    <image> placeholder); the numbered steps and the 'Answer:' line are unchanged."""
    lines = prob.solution_text().split("\n")
    if lines and lines[0].startswith("Problem:"):
        lines[0] = "Problem: " + prompt[len("<image>"):]
    return "\n".join(lines)


def vlm_item(prob: Problem, style: Style, values_location: str = DEFAULT_VALUES_LOCATION,
             strict: bool = False) -> Tuple[dict, DrawList, dict]:
    """JSONL record + diagram-only drawlist for one problem.  strict=True raises LayoutError
    when a label of the diagram would touch a line/arc/label (the caller then resamples)."""
    pv, statements, kept = vlm_view(prob, values_location)
    try:
        dl = layout(pv, style, strict=True, title=False)
        relaxed = False
    except LayoutError:
        if strict:
            raise
        dl = layout(pv, style, strict=False, title=False)
        relaxed = True
    ans, is_integer, form = answer_spec(prob)
    if form == "approx":
        # the answer has no exact form and no rounding rule in the problem: not usable for exact match
        raise InvalidParams("answer only expressible to 2 decimal places")
    prompt = vlm_prompt(prob, statements, values_location)
    if values_location != "text":
        bad = [x for x in _sentences(prompt) if re.search(r"\d", x) and not _ALLOWED_NUMERIC_SENTENCE.match(x)]
        if bad:
            # a family wrote a given value into a sentence (e.g. a cramped angle "∠DEF = 20°."):
            # in image mode every value must be drawn -- resample
            raise InvalidParams(f"numeric given in the text: {bad[0]!r}")
    prob.stated_for_vlm = getattr(pv, "stated", [])
    item = {"images": [f"{prob.id}.png"], "problem": prompt,
            "answer": ans, "solution": vlm_solution(prob, prompt), "is_integer": is_integer,
            "answer_form": ANSWER_FORM_FIELD[form]}
    meta = {"answer_form": form, "values_location": values_location, "values_kept_in_image": kept,
            "layout_relaxed": relaxed}
    return item, dl, meta


# ---- answer/solution consistency check --------------------------------------
def _eval_expr(expr: str) -> float:
    e = expr.replace("−", "-").replace("·", "*").replace("×", "*").replace(" ", "")
    e = e.replace("π", "(pi)")
    e = re.sub(r"√(\d+)", r"sqrt(\1)", e)
    e = re.sub(r"\\frac\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*)\}", r"((\1)/(\2))", e)
    e = e.replace("\\pi", "(pi)")
    e = re.sub(r"\\sqrt\{(\d+)\}", r"sqrt(\1)", e)
    e = re.sub(r"(\d|\))(?=[a-z(])", r"\1*", e)
    if not re.fullmatch(r"[0-9.+\-*/()a-z]*", e) or re.search(r"[a-z]+", e.replace("pi", "").replace("sqrt", "")):
        raise ValueError(f"cannot evaluate {expr!r}")
    return float(eval(e, {"__builtins__": {}}, {"pi": math.pi, "sqrt": math.sqrt}))


def solution_final_answer(solution: str) -> str:
    """The value part of the solution's final 'Answer: x = ...' line."""
    lines = [l for l in solution.strip().splitlines() if l.startswith("Answer:")]
    if not lines:
        raise ValueError("no 'Answer:' line")
    rhs = lines[-1].split("=", 1)[1] if "=" in lines[-1] else lines[-1][7:]
    rhs = rhs.split("≈")[0].strip().rstrip("°").strip()
    # trailing units such as "cm", "m²", "square units" (a bare trailing digit is part of the value)
    return re.sub(r"\s+(square\s+)?(cm|mm|m|km|in|inches|ft|feet|units?)(²|\^2)?$", "", rhs).strip()


def check_vlm_item(item: dict) -> Optional[str]:
    """None if the answer field equals the solution's final answer, else a description."""
    try:
        sol = solution_final_answer(item["solution"])
        a, b = _eval_expr(item["answer"]), _eval_expr(sol)
    except Exception as e:  # noqa: BLE001
        return f"could not compare: {e}"
    tol = 0.005001 if re.fullmatch(r"-?\d+\.\d\d?", item["answer"]) else 1e-6 * max(1.0, abs(b))
    if abs(a - b) > tol:
        return f"answer {item['answer']!r} ({a:.6g}) != solution {sol!r} ({b:.6g})"
    return None


# =============================================================================
# 13c. Dataset verification: label records, independent solvers, checks
# =============================================================================
# Every --vlm problem leaves two records next to its image (outdir/labels/):
#   <id>.layout.json  the layout's record: every label's text, role, element reference and box,
#                     and every stroke (px, image coordinates, y down)
#   <id>.render.json  the renderer's own record (TikZ): glyph boxes and stroke paths read back
#                     from the compiled PDF
# verify_record() checks one problem against its records; run_verify() checks whole folders.

VERIFY_CHECKS = ("image", "prompt_format", "prompt_no_numbers", "labels_givens_drawn", "labels_no_extra_numbers",
                 "labels_unknown_once", "labels_rendered", "labels_legible", "answer_field", "geometry",
                 "solvable", "duplicates")

_ALLOWED_NUMERIC_SENTENCE = re.compile(
    r"^(Use π ?= ?3\.14|Round (your answer )?to the nearest (tenth|hundredth|whole number|integer))\.$")
_QUESTION_RE = re.compile(r"^(Find|Solve|Calculate|Determine|Work out|What|How|Which|Evaluate)\b")


def label_record(dl: DrawList, dpi: int) -> dict:
    """The layout's record of what it placed: labels (text, role, element, box) and strokes, in
    image pixels (origin top-left, y down) of the rendered PNG."""
    W, H = _target_px(dl.w_cm, dl.h_cm, dpi)
    sx, sy = W / dl.w_cm, H / dl.h_cm

    def px(p: V) -> List[float]:
        return [round(p.x * sx, 2), round((dl.h_cm - p.y) * sy, 2)]
    labels, strokes = [], []
    for it in dl.items:
        if isinstance(it, TextP):
            a, b = px(V(it.pos.x - it.w / 2, it.pos.y + it.h / 2)), px(V(it.pos.x + it.w / 2, it.pos.y - it.h / 2))
            labels.append({"text": "".join(r.text for r in it.runs), "role": it.role, "ref": it.ref,
                           "unknown": it.unknown, "box": a + b, "size_pt": it.size_pt})
        elif isinstance(it, StrokeP):
            for poly in flatten_ops(it.ops, 4.0):
                strokes.append({"w": round(it.width_pt * PT_CM * sx, 2), "pts": [px(q) for q in poly]})
    return {"size": [W, H], "dpi": dpi, "labels": labels, "strokes": strokes}


_DESCENDERS = set("gjpqy(),;Q")


def pdf_render_record(page, size: Tuple[int, int]) -> dict:
    """The renderer's own record of one PDF page, in the PNG's pixels: every glyph with an ink box
    (cap height above the baseline, descenders below) and every stroked path as line segments."""
    sx, sy = size[0] / page.rect.width, size[1] / page.rect.height
    chars = []
    for b in page.get_text("rawdict").get("blocks", []):
        for ln in b.get("lines", []):
            for sp in ln.get("spans", []):
                sz = sp.get("size", 10.0)
                for ch in sp.get("chars", []):
                    c = ch.get("c", "")
                    if not c.strip():
                        continue
                    x0, _, x1, _ = ch["bbox"]
                    oy = ch["origin"][1]
                    top, bot = oy - 0.72 * sz, oy + (0.22 * sz if c in _DESCENDERS else 0.02 * sz)
                    chars.append({"c": c, "box": [round(x0 * sx, 2), round(top * sy, 2), round(x1 * sx, 2),
                                                  round(bot * sy, 2)]})
    segs = []
    for d in page.get_drawings():
        if "s" not in (d.get("type") or ""):
            continue                     # fills only (background, shading, dots)
        w = float(d.get("width") or 0.0) * (sx + sy) / 2

        def P(q):
            return (q.x * sx, q.y * sy)
        for item in d.get("items", []):
            k = item[0]
            if k == "l":
                segs.append([*P(item[1]), *P(item[2]), w])
            elif k == "c":
                p0, p1, p2, p3 = (P(q) for q in item[1:5])
                prev = p0
                for i in range(1, 9):
                    t = i / 8
                    q = tuple((1 - t) ** 3 * p0[j] + 3 * (1 - t) ** 2 * t * p1[j] + 3 * (1 - t) * t * t * p2[j]
                              + t ** 3 * p3[j] for j in range(2))
                    segs.append([*prev, *q, w])
                    prev = q
            elif k in ("re", "qu"):
                if k == "re":
                    r = item[1]
                    corners = [P(r.tl), P(r.tr), P(r.br), P(r.bl)]
                else:
                    qd = item[1]
                    corners = [P(qd.ul), P(qd.ur), P(qd.lr), P(qd.ll)]
                for i in range(4):
                    segs.append([*corners[i], *corners[(i + 1) % 4], w])
    return {"size": list(size), "chars": chars, "segments": [[round(v, 2) for v in sg] for sg in segs]}


# ---- values as drawn ----------------------------------------------------------
def parse_label_value(text: str, symbol: str = "x") -> Tuple[Optional[float], Optional[Tuple[float, float]]]:
    """Numeric value of a drawn/stated label ('60°', '25π/3', '2√13', 'Area = 156 m²') or, when
    it contains the unknown, its linear expression (a, b) for a·x + b ('(3x + 43)°')."""
    t = text.split("=", 1)[1] if "=" in text else text
    t = t.replace("°", "").replace("−", "-").replace("·", "*").replace("×", "*")
    t = re.sub(r"\s*(cm|mm|m|km|in|ft|units?)(²|\^2)?\s*$", "", t.strip())
    t = t.replace(" ", "")
    if symbol in t or "x" in t:
        var = symbol if symbol in t else "x"
        e = t.replace(var, "(X)")

        def f(v):
            return _eval_expr(e.replace("X", repr(float(v))))
        f0, f1, f2 = f(0), f(1), f(2)
        a, b = f1 - f0, f0
        if abs(f2 - (2 * a + b)) > 1e-9:
            raise ValueError(f"label {text!r} is not linear in {var}")
        return None, (a, b)
    return _eval_expr(t), None


@dataclass
class GivenInfo:
    """One given value as the solver sees it."""
    kind: str                       # angle | length | arc | arc_length | area | other
    ids: Tuple[str, ...]            # figure point ids: angle (p, v, q) = ∠PVQ; length (a, b); arc (a, b)
    name: str                       # as displayed: '∠ABC', 'AB', 'arc AB', 'the area of ...'
    text: str                       # label text exactly as drawn / stated
    value: Optional[float]          # numeric value (None when it contains x)
    expr: Optional[Tuple[float, float]]   # (a, b) for a·x + b when the label contains x
    reflex: bool = False
    source: str = "image"           # image | text
    inside: Optional[Tuple[str, ...]] = None   # angles: points (ids) drawn strictly inside the wedge


@dataclass
class SolverView:
    """Everything a solver may use: what is drawn (values only from labels), what the prompt says,
    the figure's structure (which points/segments/circles/marks exist) and the problem type
    (categorical parameters only).  No coordinates and no numeric parameters."""
    family: str
    kind: Dict[str, Any]
    givens: List[GivenInfo]
    unknown: Optional[GivenInfo]
    question: str
    conditions: List[str]
    instructions: List[str]
    points: Dict[str, str]           # point id -> displayed letter ('' when not lettered)
    segments: List[Tuple[str, str]]
    circles: List[Dict[str, Any]]    # {'center': id or None, 'on': [ids]}
    lines: List[List[str]]           # maximal groups of >= 3 collinear points (ids)
    right_angles: List[Tuple[str, str, str]]       # (p, v, q)
    marked_angles: List[Tuple[str, str, str, int]]  # unlabelled arcs (p, v, q, arcs)
    ticks: List[Tuple[str, str, int]]
    parallels: List[Tuple[str, str, int]]
    shaded: int
    answer_symbol: str
    answer_unit: str

    def given(self, kind: Optional[str] = None) -> List[GivenInfo]:
        return [g for g in self.givens if kind is None or g.kind == kind]

    def angle(self, p: str, v: str, q: str) -> Optional[GivenInfo]:
        for g in self.givens:
            if g.kind == "angle" and g.ids[1] == v and {g.ids[0], g.ids[2]} == {p, q}:
                return g
        return None

    def length(self, a: str, b: str) -> Optional[GivenInfo]:
        for g in self.givens:
            if g.kind == "length" and set(g.ids) == {a, b}:
                return g
        return None


class Unsolvable(SimulatorError):
    """A solver could not determine the answer from the view (missing or inconsistent information)."""


SOLVERS: Dict[str, Callable[[SolverView], float]] = {}


def register_solver(family: str):
    def deco(fn):
        SOLVERS[family] = fn
        return fn
    return deco


def _resolve_ref(prob: Problem, ref: str) -> Tuple[str, Tuple[str, ...], str, bool]:
    f = prob.figure

    def L(i):
        return prob.letters.get(i, "" if i.startswith("_") else display_id(i))
    kind, _, rest = ref.partition(":")
    parts = rest.split(",")
    if kind == "angle":
        v, p_, q = parts[0], parts[1], parts[2]
        return "angle", (p_, v, q), "∠" + L(p_) + L(v) + L(q), len(parts) > 3
    if kind == "length":
        return "length", (parts[0], parts[1]), L(parts[0]) + L(parts[1]), False
    if kind == "free":
        fl = f.labels[int(parts[0])]
        r = fl.ref or ""
        ids = tuple(re.findall(r"\{([A-Z][A-Za-z0-9_]*)\}", r))
        if r.startswith("the length of arc"):
            k = "arc_length"
        elif r.startswith("arc "):
            k = "arc"
        elif "area" in r:
            k = "area"
        elif r.startswith("{angle}"):
            k = "angle"
            ids = (ids[0], ids[1], ids[2]) if len(ids) == 3 else ids
        else:
            k = "other"
        return k, ids, prob.plain(r) if r else "", False
    return kind, tuple(parts), "", False


def _collinear_groups(f: Figure, extra: Sequence[str] = ()) -> List[List[str]]:
    ids = [k for k in f.points if f._used(k) or k in extra]
    groups: List[set] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = f.P(ids[i]), f.P(ids[j])
            if a.dist(b) < 1e-9:
                continue
            g = {ids[i], ids[j]} | {k for k in ids if dist_point_line(f.P(k), a, b) < 1e-7 * max(1.0, a.dist(b))}
            if len(g) >= 3 and not any(g <= h for h in groups):
                groups = [h for h in groups if not h <= g] + [g]
    return [sorted(g) for g in groups]


def _wedge_inside(f: Figure, ids: Tuple[str, ...], reflex: bool, visible: set) -> Tuple[str, ...]:
    """Visible points strictly inside the angle (p, v, q) -- what the picture shows inside a wedge."""
    if len(ids) != 3 or not all(i in f.points for i in ids):
        return ()
    p_, v, q = (f.P(i) for i in ids)
    u1, u2 = p_ - v, q - v
    st, sw = _wedge_sweep(u1.unit(), u2.unit(), reflex)
    out = []
    for k in sorted(visible):
        if k in ids or f.P(k).dist(v) < 1e-9:
            continue
        a = ((f.P(k) - v).ang() - st) % 360.0
        if 1e-6 < a < sw - 1e-6:
            out.append(k)
    return tuple(out)


def build_solver_view(prob: Problem, layout_rec: dict, prompt: str, stated: Optional[List[dict]] = None) -> SolverView:
    """The solver's view: values only from the drawn labels (layout record) and from statements
    that really are in the prompt; structure from the figure; categorical parameters only."""
    f = prob.figure
    # points whose letter is drawn as a free label (e.g. the crossing point E of two chords)
    free_letters = {}
    for fl in f.labels:
        if fl.size == "vertex":
            for pid in re.findall(r"\{([A-Z][A-Za-z0-9_]*)\}", fl.text):
                if pid in f.points:
                    free_letters[pid] = prob.letters.get(pid, display_id(pid))
    visible = {k for k in f.points if f._used(k)} | set(free_letters)
    givens: List[GivenInfo] = []
    unknown = None
    for lab in layout_rec["labels"]:
        ref = lab.get("ref", "")
        if not ref or ref.startswith("point:") or lab.get("role") == "title":
            continue
        kind, ids, name, reflex = _resolve_ref(prob, ref)
        inside = _wedge_inside(f, ids, reflex, visible) if kind == "angle" else None
        if lab.get("unknown"):
            unknown = GivenInfo(kind, ids, name, lab["text"], None, None, reflex, "image", inside)
            continue
        try:
            val, expr = parse_label_value(lab["text"], prob.answer.symbol)
        except Exception:  # noqa: BLE001 -- not a value (e.g. a letter drawn as a free label)
            continue
        givens.append(GivenInfo(kind, ids, name, lab["text"], val, expr, reflex, "image", inside))
    low = prompt.lower()
    for st in stated or []:
        if st["statement"].lower() not in low:       # the first statement is capitalised in the prompt
            continue
        kind, ids, name, reflex = _resolve_ref(prob, st["ref"])
        val, expr = parse_label_value(st["text"], prob.answer.symbol)
        inside = _wedge_inside(f, ids, reflex, visible) if kind == "angle" else None
        givens.append(GivenInfo(kind, ids, name, st["text"], val, expr, reflex, "text", inside))
    sents = [x.strip() for x in re.split(r"(?<=[.?!])\s+", prompt.replace("<image>", "", 1)) if x.strip()]
    instr = [x for x in sents if _INSTRUCTION_RE.match(x)]
    rest = [x for x in sents if not _INSTRUCTION_RE.match(x)]
    question = rest[-1] if rest else ""
    circles = []
    for c in f.circles:
        cen = next((k for k, pt in f.points.items() if pt.p.dist(c.c) < 1e-9), None)
        on = [k for k, pt in f.points.items() if abs(pt.p.dist(c.c) - c.r) < 1e-7 * max(1.0, c.r)]
        circles.append({"center": cen, "on": on})
    return SolverView(
        family=prob.family,
        kind={k: v for k, v in prob.params.items()
              if isinstance(v, bool) or (isinstance(v, str) and not re.search(r"\d", v))},
        givens=givens, unknown=unknown, question=question, conditions=rest[:-1], instructions=instr,
        points={k: (prob.letters.get(k, display_id(k)) if pt.show else free_letters.get(k, ""))
                for k, pt in f.points.items()},
        segments=[(sg.a, sg.b) for sg in f.segments], circles=circles, lines=_collinear_groups(f, set(free_letters)),
        right_angles=[(m.p, m.v, m.q) for m in f.angles if m.right],
        marked_angles=[(m.p, m.v, m.q, m.arcs) for m in f.angles if m.role == "mark"],
        ticks=[(t.a, t.b, t.n) for t in f.ticks], parallels=[(pm.a, pm.b, pm.n) for pm in f.parallels],
        shaded=len(f.shades), answer_symbol=prob.answer.symbol, answer_unit=prob.answer.unit)


# ---- the individual checks -------------------------------------------------------
def _sentences(prompt: str) -> List[str]:
    return [x.strip() for x in re.split(r"(?<=[.?!])\s+", prompt.replace("<image>", "", 1)) if x.strip()]


def check_prompt_format(item: dict) -> Optional[str]:
    p = item["problem"]
    if not p.startswith("<image>"):
        return "prompt does not start with <image>"
    if p.count("<image>") != 1:
        return "prompt contains <image> more than once"
    sents = _sentences(p)
    if not sents:
        return "empty prompt"
    rest = [x for x in sents if not _INSTRUCTION_RE.match(x)]
    if not rest:
        return "no question sentence"
    q = rest[-1]
    if not (_QUESTION_RE.match(q) or q.endswith("?")):
        return f"last sentence before any instructions is not a question: {q!r}"
    if sents[-1] != q and not all(_INSTRUCTION_RE.match(x) for x in sents[sents.index(q) + 1:]):
        return "text after the question that is not an answer instruction"
    return None


def check_prompt_no_numbers(item: dict) -> Optional[str]:
    bad = [x for x in _sentences(item["problem"])
           if re.search(r"\d", x) and not _ALLOWED_NUMERIC_SENTENCE.match(x)]
    return f"numeric values in the prompt: {bad}" if bad else None


def _figure_givens(prob: Problem) -> Dict[str, str]:
    """element ref -> label text for every numeric/algebraic given of the figure."""
    f = prob.figure
    out = {}
    for m in f.angles:
        if m.role == "given" and m.text and not m.right:
            out[f"angle:{m.v},{m.p},{m.q}" + (",reflex" if m.reflex else "")] = prob.plain(m.text)
    for lm in f.lengths:
        if lm.role == "given":
            out[f"length:{lm.a},{lm.b}"] = prob.plain(lm.text)
    for i, fl in enumerate(f.labels):
        if fl.role == "given" and fl.size != "vertex" and fl.text and any(ch.isdigit() or ch == "{" for ch in fl.text):
            out[f"free:{i}"] = prob.plain(fl.text)
    return out


def _norm(t: str) -> str:
    return re.sub(r"\s+", "", t.replace("−", "-"))


def check_givens_drawn(prob: Problem, layout_rec: dict, values_location: str, stated: List[dict],
                       prompt: str) -> Optional[str]:
    want = _figure_givens(prob)
    drawn = {lab["ref"]: lab["text"] for lab in layout_rec["labels"] if lab.get("ref") and not lab.get("unknown")}
    msgs = []
    for ref, text in want.items():
        in_img = ref in drawn and _norm(drawn[ref]) == _norm(text)
        in_txt = any(st["ref"] == ref and st["statement"].lower() in prompt.lower() for st in stated)
        if values_location in ("image", "both") and not in_img:
            msgs.append(f"{ref} = {text!r} not drawn" + (f" (drawn {drawn.get(ref)!r})" if ref in drawn else ""))
        if values_location in ("text", "both") and not in_txt:
            msgs.append(f"{ref} = {text!r} not stated in the prompt")
        if values_location == "text" and ref in drawn:
            msgs.append(f"{ref} still drawn in text mode")
    return "; ".join(msgs) or None


def check_no_extra_numbers(prob: Problem, layout_rec: dict, item: dict) -> Optional[str]:
    """Every label with digits must be a given; the unknown's label must not show the answer."""
    want = _figure_givens(prob)
    msgs = []
    for lab in layout_rec["labels"]:
        if not re.search(r"\d", lab["text"]) or lab.get("role") in ("vertex", "title"):
            continue
        if lab.get("unknown"):
            msgs.append(f"unknown label shows a number: {lab['text']!r}")
        elif lab.get("ref") not in want:
            msgs.append(f"numeric label {lab['text']!r} ({lab.get('ref')}) is not a given")
    return "; ".join(msgs) or None


def check_unknown_once(prob: Problem, layout_rec: dict, item: dict) -> Optional[str]:
    """The unknown is drawn at most once, as its bare symbol; if the question asks for the symbol,
    it is drawn (or appears in a drawn expression, or the text defines it)."""
    sym = prob.answer.symbol
    labs = [lab for lab in layout_rec["labels"] if lab.get("role") not in ("vertex", "title")]
    unk = [lab for lab in labs if lab.get("unknown")]
    standalone = [lab for lab in labs if _norm(lab["text"]) == sym]
    in_expr = any(sym in lab["text"] and _norm(lab["text"]) != sym for lab in labs)
    sents = _sentences(item["problem"])
    tok = re.compile(r"(^|[^A-Za-z])" + re.escape(sym) + r"([^A-Za-z]|$)")
    asks = any(tok.search(x) for x in sents if _QUESTION_RE.match(x) or x.endswith("?"))
    # the symbol may be introduced by a condition ("x is the length of AC", "A regular n-gon fits ...")
    defined = any(tok.search(x) for x in sents if not (_QUESTION_RE.match(x) or x.endswith("?")))
    if len(unk) > 1 or len(standalone) > 1:
        return f"the unknown is labelled {max(len(unk), len(standalone))} times"
    if unk and _norm(unk[0]["text"]) != sym:
        return f"unknown label is {unk[0]['text']!r}, expected {sym!r}"
    if asks and not (unk or in_expr or defined):
        return f"the question asks for {sym} but no {sym} is drawn"
    if unk and not any(tok.search(x) for x in sents):
        return f"{sym} is drawn but the prompt never refers to it"
    return None


def _ink_groups(layout_rec: dict, render_rec: dict) -> Tuple[List[Tuple[dict, List[dict]]], List[dict]]:
    """Assign rendered glyphs to layout labels (glyph centre inside the label box, widened)."""
    labs = [lab for lab in layout_rec["labels"]]
    groups = [(lab, []) for lab in labs]
    stray = []
    for ch in render_rec["chars"]:
        x0, y0, x1, y1 = ch["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        best, bd = None, 1e18
        for gi, (lab, _) in enumerate(groups):
            bx0, by0, bx1, by1 = lab["box"]
            w, h = bx1 - bx0, by1 - by0
            if bx0 - 0.35 * w - 6 <= cx <= bx1 + 0.35 * w + 6 and by0 - 0.45 * h - 6 <= cy <= by1 + 0.45 * h + 6:
                d = abs(cx - (bx0 + bx1) / 2) + abs(cy - (by0 + by1) / 2)
                if d < bd:
                    best, bd = gi, d
        if best is None:
            stray.append(ch)
        else:
            groups[best][1].append(ch)
    return groups, stray


_GLYPH_EQUIV = str.maketrans({"−": "-", "–": "-", "\u2009": "", "\u00a0": "",
                              # superscript / subscript digits are typeset as raised / lowered digits
                              **{c: str(i) for i, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")},
                              **{c: str(i) for i, c in enumerate("₀₁₂₃₄₅₆₇₈₉")}})


def check_labels_rendered(layout_rec: dict, render_rec: Optional[dict]) -> Optional[str]:
    if render_rec is None:
        return None
    groups, stray = _ink_groups(layout_rec, render_rec)
    msgs = []
    for lab, chars in groups:
        want = _norm(lab["text"]).translate(_GLYPH_EQUIV)
        got = "".join(c["c"] for c in sorted(chars, key=lambda c: c["box"][0])).translate(_GLYPH_EQUIV)
        if sorted(want) != sorted(got):
            msgs.append(f"label {lab['text']!r} rendered as {got!r}")
    if stray:
        msgs.append("glyphs outside every label: " + "".join(c["c"] for c in stray))
    return "; ".join(msgs) or None


def _box_seg_dist(box, x1, y1, x2, y2) -> float:
    return seg_box_dist(V(x1, y1), V(x2, y2), Box((box[0] + box[2]) / 2, (box[1] + box[3]) / 2,
                                                   box[2] - box[0], box[3] - box[1]))


def check_labels_legible(layout_rec: dict, render_rec: Optional[dict]) -> Optional[str]:
    """No label's ink overlaps another label, touches a stroke, or leaves the image."""
    W, H = layout_rec["size"]
    if render_rec is not None:
        groups, _ = _ink_groups(layout_rec, render_rec)
        inks = []
        for lab, chars in groups:
            if chars:
                inks.append((lab, [min(c["box"][0] for c in chars), min(c["box"][1] for c in chars),
                                   max(c["box"][2] for c in chars), max(c["box"][3] for c in chars)]))
        segs = render_rec["segments"]
    else:   # no renderer record (matplotlib/manim): the layout's own boxes and strokes
        inks = [(lab, lab["box"]) for lab in layout_rec["labels"]]
        segs = [[*s_["pts"][i], *s_["pts"][i + 1], s_["w"]] for s_ in layout_rec["strokes"]
                for i in range(len(s_["pts"]) - 1)]
    msgs = []
    for i, (la, ba) in enumerate(inks):
        if ba[0] < -0.5 or ba[1] < -0.5 or ba[2] > W + 0.5 or ba[3] > H + 0.5:
            msgs.append(f"{la['text']!r} leaves the image")
        for lb, bb in inks[i + 1:]:
            if ba[0] < bb[2] and bb[0] < ba[2] and ba[1] < bb[3] and bb[1] < ba[3]:
                msgs.append(f"{la['text']!r} overlaps {lb['text']!r}")
        for x1, y1, x2, y2, w in segs:
            if max(x1, x2) < ba[0] - w or min(x1, x2) > ba[2] + w or max(y1, y2) < ba[1] - w or min(y1, y2) > ba[3] + w:
                continue
            if _box_seg_dist(ba, x1, y1, x2, y2) < w / 2:
                msgs.append(f"{la['text']!r} touches a line")
                break
    return "; ".join(dict.fromkeys(msgs)) or None


_LATEX_TOKEN = re.compile(r"\\frac|\\sqrt|\\pi|[0-9]+|[{}+\-]")


def latex_ok(s: str) -> bool:
    """Valid LaTeX of the forms the dataset uses: integers, \\frac{.}{.}, \\sqrt{.}, \\pi, + and -."""
    pos, depth = 0, 0
    while pos < len(s):
        m = _LATEX_TOKEN.match(s, pos)
        if not m:
            return False
        tok = m.group(0)
        depth += tok == "{"
        depth -= tok == "}"
        if depth < 0:
            return False
        if tok in ("\\frac", "\\sqrt") and not s.startswith("{", m.end()):
            return False
        pos = m.end()
    return depth == 0 and bool(s)


def check_answer_field(item: dict, rec: dict) -> Optional[str]:
    a, form = item.get("answer", ""), item.get("answer_form")
    msgs = []
    if form not in ("integer", "exact", "decimal"):
        msgs.append(f"answer_form {form!r} invalid")
    if re.search(r"[°a-zA-Z²]", re.sub(r"\\(frac|sqrt|pi)", "", a)):
        msgs.append(f"answer {a!r} contains units, letters or a degree sign")
    if form == "integer" and not re.fullmatch(r"-?\d+", a):
        msgs.append(f"integer answer {a!r} is not an integer")
    if form == "decimal":
        if not re.fullmatch(r"-?\d+\.\d+|-?\d+", a):
            msgs.append(f"decimal answer {a!r} is not a decimal number")
        if not any(_ALLOWED_NUMERIC_SENTENCE.match(x) for x in _sentences(item["problem"])):
            msgs.append("decimal answer without a rounding rule in the prompt")
    if form == "exact":
        if not latex_ok(a):
            msgs.append(f"exact answer {a!r} is not valid LaTeX")
        elif re.fullmatch(r"-?\d+", a):
            msgs.append(f"exact answer {a!r} is an integer")
        else:
            try:
                if abs(_eval_expr(a) - rec["answer"]["value"]) > 1e-9 * max(1.0, abs(rec["answer"]["value"])):
                    msgs.append(f"exact answer {a!r} = {_eval_expr(a)} differs from the manifest value "
                                f"{rec['answer']['value']}")
            except Exception as e:  # noqa: BLE001
                msgs.append(f"exact answer {a!r} does not evaluate: {e}")
    if item.get("is_integer") != (form == "integer"):
        msgs.append("is_integer disagrees with answer_form")
    bad = check_vlm_item(item)
    if bad:
        msgs.append(bad)
    return "; ".join(msgs) or None


def check_solvable(prob: Problem, view: SolverView, answer_value: float) -> Optional[str]:
    fn = SOLVERS.get(prob.family)
    if fn is None:
        return f"no independent solver for {prob.family}"
    try:
        got = float(fn(view))
    except Unsolvable as e:
        return f"not solvable from the image and text: {e}"
    except Exception as e:  # noqa: BLE001
        return f"solver error {type(e).__name__}: {e}"
    if not math.isfinite(got) or abs(got - answer_value) > 1e-6 * max(1.0, abs(answer_value)):
        return f"independent answer {got:.10g} != stored {answer_value:.10g}"
    return None


def _regenerate(rec: dict) -> Tuple[Problem, DrawList]:
    rq = rec.get("request") or {}
    st = Style(**rec["style"]) if rec.get("style") else Style()
    loc = (rec.get("vlm_meta") or {}).get("values_location", DEFAULT_VALUES_LOCATION)
    if rq.get("cf_exact") or rec.get("role") == "cf":
        gen = REGISTRY[rec["family"]]()
        coerced = coerce_overrides(gen, rq.get("overrides") or rec.get("params") or {})
        cf_seed = int(rq.get("cf_seed", rec["seed"] ^ 0x5A5A))
        prob = gen.build(dict(coerced), random.Random(cf_seed))
        prob.family, prob.seed, prob.style = rec["family"], rec["seed"], st
        prob.params = {k: coerced[k] for k in coerced}
        prob.id = rq.get("id") or rec["id"]
        if rq.get("question"):
            prob.question = rq["question"]
        eq_text = prob.figure.equality_text()
        if eq_text and eq_text not in prob.extra_text:
            prob.extra_text.append(eq_text)
        if rq.get("extra_text") is not None:
            prob.extra_text = list(rq["extra_text"])
        verify_problem(prob, st)
        if rq.get("allow_rotation") is not None:
            prob.figure.allow_rotation = bool(rq["allow_rotation"])
        if rq.get("orientation_hint") is not None:
            prob.figure.orientation_hint = rq["orientation_hint"]
        prob.letters = dict(rq.get("letters") or rec.get("letters") or {})
        layout(prob, st, strict=True, show_answer=False)
        item, dl, meta = vlm_item(prob, st, loc, strict=True)
        prob.vlm = (item, meta)
        return prob, dl
    job = Job(rq.get("index", 0), rec["family"], rec["seed"], rq.get("overrides") or {}, rq.get("preset"),
              rq.get("question"), st, bool(rq.get("nice_only")), vlm=loc)
    prob, dl, _ = _prepare_vlm(job)
    return prob, dl


def verify_record(rec: dict, outdir: str, prob: Optional[Problem] = None, dl: Optional[DrawList] = None) -> Dict[str, Optional[str]]:
    """Run every per-problem check.  Returns {check: None (pass) | reason (fail)}."""
    res: Dict[str, Optional[str]] = {}
    item = rec["vlm"]
    loc = rec["vlm_meta"]["values_location"]
    stem = item["images"][0][:-4]
    png = os.path.join(outdir, "images", item["images"][0])
    lp = os.path.join(outdir, "labels", stem + ".layout.json")
    rp = os.path.join(outdir, "labels", stem + ".render.json")
    layout_rec = json.load(open(lp)) if os.path.exists(lp) else None
    render_rec = json.load(open(rp)) if os.path.exists(rp) else None
    res["image"] = None
    if not os.path.exists(png):
        res["image"] = "image file missing"
    elif layout_rec is None:
        res["image"] = "layout record missing"
    else:
        try:
            from PIL import Image
            with Image.open(png) as im:
                if list(im.size) != layout_rec["size"]:
                    res["image"] = f"image size {im.size} != layout {layout_rec['size']}"
        except ImportError:
            pass
    res["prompt_format"] = check_prompt_format(item)
    res["prompt_no_numbers"] = check_prompt_no_numbers(item)
    res["answer_field"] = check_answer_field(item, rec)
    # regenerate deterministically from the recorded request: geometry checks + the figure
    try:
        if prob is None:
            prob, dl = _regenerate(rec)
        regen_item = prob.vlm[0]
        g = [c for c in prob.checks if not c.ok]
        msgs = [f"{c.name}: expected {c.expected}, got {c.got}" for c in g]
        if abs(prob.answer.value - rec["answer"]["value"]) > 1e-9 * max(1.0, abs(rec["answer"]["value"])):
            msgs.append("regenerated answer differs")
        if regen_item["problem"] != item["problem"] or regen_item["answer"] != item["answer"]:
            msgs.append("regenerated prompt/answer differ from the stored record")
        if layout_rec is not None and dl is not None:
            fresh = label_record(dl, layout_rec["dpi"])
            if [(x["text"], x["ref"]) for x in fresh["labels"]] != [(x["text"], x["ref"]) for x in layout_rec["labels"]]:
                msgs.append("regenerated labels differ from the layout record")
        res["geometry"] = "; ".join(msgs) or None
    except Exception as e:  # noqa: BLE001
        res["geometry"] = f"regeneration failed: {type(e).__name__}: {e}"
        prob = None
    if prob is None or layout_rec is None:
        for k in ("labels_givens_drawn", "labels_no_extra_numbers", "labels_unknown_once", "labels_rendered",
                  "labels_legible", "solvable"):
            res[k] = "skipped (no regenerated problem or layout record)"
        return res
    stated = getattr(prob, "stated_for_vlm", [])
    res["labels_givens_drawn"] = check_givens_drawn(prob, layout_rec, loc, stated, item["problem"])
    res["labels_no_extra_numbers"] = check_no_extra_numbers(prob, layout_rec, item)
    res["labels_unknown_once"] = check_unknown_once(prob, layout_rec, item)
    res["labels_rendered"] = check_labels_rendered(layout_rec, render_rec)
    res["labels_legible"] = check_labels_legible(layout_rec, render_rec)
    try:
        view = build_solver_view(prob, layout_rec, item["problem"], stated)
        res["solvable"] = check_solvable(prob, view, rec["answer"]["value"])
    except Exception as e:  # noqa: BLE001
        res["solvable"] = f"could not build the solver view: {type(e).__name__}: {e}"
    return res


def _verify_worker(args):
    recs, outdir = args
    out = []
    for rec in recs:
        try:
            out.append((rec["id"], verify_record(rec, outdir)))
        except Exception as e:  # noqa: BLE001
            out.append((rec["id"], {"geometry": f"verification crashed: {type(e).__name__}: {e}"}))
    return out


def verify_records(recs: List[dict], outdir: str, workers: int = 1) -> Dict[str, Dict[str, Optional[str]]]:
    chunks = [recs[i:i + 25] for i in range(0, len(recs), 25)]
    res: Dict[str, Dict[str, Optional[str]]] = {}
    if workers > 1 and len(chunks) > 1:
        import multiprocessing as mp
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                                    initializer=_worker_init, initargs=(list(_PLUGINS),)) as ex:
            for part in ex.map(_verify_worker, [(c, outdir) for c in chunks]):
                res.update(dict(part))
    else:
        for c in chunks:
            res.update(dict(_verify_worker((c, outdir))))
    return res


def write_verify_report(outdir: str, recs: List[dict], results: Dict[str, Dict[str, Optional[str]]],
                        dup_within: Dict[str, str], dup_between: Dict[str, str], extra: Sequence[str] = (),
                        pair_results: Optional[Dict[str, Dict[str, Optional[str]]]] = None) -> List[str]:
    """verify_report.txt: pass counts per check and every failed problem with the reason."""
    lines, failed = [], []
    n = len(recs)
    counts = {c: 0 for c in VERIFY_CHECKS}
    for rec in recs:
        r = dict(results.get(rec["id"], {}))
        r["duplicates"] = dup_within.get(rec["id"]) or dup_between.get(rec["id"])
        rec["_verify"] = r
        for c in VERIFY_CHECKS:
            if r.get(c) is None and c in r or (c not in r and c == "duplicates"):
                counts[c] += 1
        bad = {c: v for c, v in r.items() if v}
        if bad:
            failed.append(rec["id"])
    lines.append(f"verification of {outdir}: {n} problems, {n - len(failed)} passed every check, {len(failed)} failed")
    lines.append("")
    for c in VERIFY_CHECKS:
        lines.append(f"  {c:26s} {counts[c]:5d} / {n} passed")
    if pair_results:
        np = len(pair_results)
        pcounts = {c: 0 for c in PAIR_VERIFY_CHECKS}
        pfailed = []
        for pid, pr in pair_results.items():
            for c in PAIR_VERIFY_CHECKS:
                if pr.get(c) is None:
                    pcounts[c] += 1
            bad_p = {c: v for c, v in pr.items() if v}
            if bad_p:
                pfailed.append((pid, bad_p))
                if pid not in failed:
                    failed.append(pid)
        lines.append("")
        lines.append(f"counterfactual pair verification: {np} pairs, {np - len(pfailed)} passed every pair check, {len(pfailed)} failed")
        for c in PAIR_VERIFY_CHECKS:
            lines.append(f"  {c:26s} {pcounts[c]:5d} / {np} passed")
        if pfailed:
            lines.append("failed pairs:")
            for pid, bad_p in pfailed:
                lines.append(f"- {pid}")
                for c, v in bad_p.items():
                    lines.append(f"    {c}: {v}")
    lines += [""] + list(extra) + ([""] if extra else [])
    if failed:
        lines.append("failed problems:")
        for rec in recs:
            bad = {c: v for c, v in rec["_verify"].items() if v}
            if bad:
                lines.append(f"- {rec['id']}")
                for c, v in bad.items():
                    lines.append(f"    {c}: {v}")
    with open(os.path.join(outdir, "verify_report.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for rec in recs:
        rec.pop("_verify", None)
    return failed


def find_duplicates(recs: List[dict], other: Sequence[dict] = ()) -> Tuple[Dict[str, str], Dict[str, str]]:
    """(within, between): id -> description for every record that repeats an earlier record of the
    same set, or any record of the other sets (same family and parameters)."""
    within, between, seen = {}, {}, {}
    others = {}
    for r in other:
        if "error" not in r:
            for k_ in record_keys(r):
                others.setdefault(k_, r["id"])
    what = ("same family and parameters", "same visible content (prompt, answer and givens)")
    for rec in sorted(recs, key=lambda r: (int(r["id"].split("-")[-2]), 1 if r.get("role") == "cf" else 0)):
        ks = record_keys(rec)
        for k_, w in zip(ks, what):
            if k_ in seen and rec["id"] not in within:
                within[rec["id"]] = f"{w} as {seen[k_]}"
            if k_ in others and rec["id"] not in between:
                between[rec["id"]] = f"{w} as {others[k_]} in another set"
        for k_ in ks:
            seen.setdefault(k_, rec["id"])
    return within, between


def write_review_html(outdir: str, recs: List[dict], per_family: int = 5, seed: int = 0) -> str:
    """review.html: a random sample of problems per family with image, prompt, answer and solution."""
    import html as _h
    rng = random.Random(seed)
    by: Dict[str, List[dict]] = {}
    for r in recs:
        by.setdefault(r["family"], []).append(r)
    rows = []
    for fam in sorted(by):
        pick = rng.sample(by[fam], min(per_family, len(by[fam])))
        rows.append(f'<h2 id="{fam}">{fam} <small>({len(by[fam])} problems, showing {len(pick)})</small></h2>')
        for r in pick:
            it = r["vlm"]
            rows.append(
                '<div class="card"><img loading="lazy" src="images/{img}" alt="{id}">'
                '<div class="txt"><div class="id">{id}</div><div class="prompt">{prompt}</div>'
                '<div class="ans">answer: <code>{ans}</code> <span class="form">{form}</span></div>'
                '<details><summary>solution</summary><pre>{sol}</pre></details></div></div>'.format(
                    img=_h.escape(it["images"][0]), id=_h.escape(r["id"]), prompt=_h.escape(it["problem"]),
                    ans=_h.escape(it["answer"]), form=_h.escape(it.get("answer_form", "")),
                    sol=_h.escape(it["solution"])))
    nav = " · ".join(f'<a href="#{f}">{f}</a>' for f in sorted(by))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Dataset review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:16px;background:#fafafa;color:#222}}
h2{{margin-top:32px;border-bottom:1px solid #ddd}} small{{color:#777;font-weight:normal}}
.card{{display:flex;gap:16px;background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:12px;margin:10px 0;flex-wrap:wrap}}
.card img{{max-width:420px;width:100%;height:auto;border:1px solid #eee}}
.txt{{flex:1;min-width:260px}} .id{{font-size:12px;color:#888}} .prompt{{margin:8px 0;font-size:15px}}
.ans code{{background:#eef;padding:2px 6px;border-radius:4px}} .form{{color:#888;font-size:12px}}
pre{{white-space:pre-wrap;font-size:13px;background:#f6f6f6;padding:8px;border-radius:6px}}
nav{{font-size:13px;line-height:1.8}}
</style></head><body><h1>Review sample: {_h.escape(os.path.basename(os.path.abspath(outdir)))}</h1>
<p>{per_family} random problems per family (seed {seed}). Images are in <code>images/</code>.</p>
<nav>{nav}</nav>{''.join(rows)}</body></html>"""
    path = os.path.join(outdir, "review.html")
    with open(path, "w") as fh:
        fh.write(page)
    return path


# =============================================================================
# 13d. Counterfactual Paired Generation, Foils, Verification & Live Auditing
# =============================================================================
PAIR_VERIFY_CHECKS = (
    "pair_both_valid",
    "pair_same_prompt",
    "pair_same_letters",
    "pair_visual_diff",
    "pair_distinct_answer",
    "pair_solver_causality",
)

PAIRS_JSONL = "pairs_dataset.jsonl"


def _i_see_elem_name(prob: Problem, view: SolverView, g: GivenInfo) -> str:
    def L(pid: str) -> str:
        return prob.letters.get(pid) or (pid.lstrip("_") if pid.startswith("_") else display_id(pid))

    nm = g.name or ""
    if g.kind == "angle":
        if len(g.ids) == 3 and (len(nm) < 4 or any(i.startswith("_") for i in g.ids)):
            nm = "∠" + "".join(L(i) for i in g.ids)
        if g.reflex and not nm.startswith("reflex "):
            nm = "reflex " + nm
    elif g.kind == "length":
        if not nm or any(i.startswith("_") for i in g.ids):
            nm = "".join(L(i) for i in g.ids)
    elif g.kind in ("arc", "arc_length"):
        if nm.startswith("the length of "):
            nm = nm[len("the length of "):]
        elif not nm and g.ids:
            nm = "arc " + "".join(L(i) for i in g.ids)
    elif g.kind == "area":
        if nm.startswith("the area of "):
            nm = "area of " + nm[len("the area of "):]
        elif not nm:
            nm = "area"
    elif not nm:
        nm = "".join(L(i) for i in g.ids) if g.ids else g.kind
    return nm


def extract_i_see(prob: Problem, view: SolverView) -> dict:
    """Produce a canonical, machine-gradable representation of what is visually shown in the diagram."""
    def L(pid: str) -> str:
        return prob.letters.get(pid) or (pid.lstrip("_") if pid.startswith("_") else display_id(pid))

    if view.unknown is not None:
        u_name = _i_see_elem_name(prob, view, view.unknown)
        unknown_info = {
            "symbol": view.answer_symbol,
            "kind": view.unknown.kind,
            "name": u_name,
            "ids": list(view.unknown.ids),
            "reflex": bool(view.unknown.reflex),
            "text": f"{view.answer_symbol} = {u_name}",
        }
    else:
        q_low = view.question.lower()
        m_ang = re.search(r"∠\s*([A-Z]{3})", view.question)
        m_seg = re.search(r"(?:length of (?:chord |segment )?|^Find )([A-Z]{2})\b", view.question)
        if view.shaded:
            t_text = "target = shaded area"
        elif m_ang:
            pos_str = f" ({view.kind['position']})" if "position" in view.kind else ""
            if view.kind.get("cf_target") == "same_side":
                pos_str += " (same_side)"
            ref_str = "reflex " if view.kind.get("cf_reflex") else ""
            t_text = f"{view.answer_symbol} = {ref_str}∠{m_ang.group(1)}{pos_str}"
        elif m_seg:
            t_text = f"{view.answer_symbol} = {m_seg.group(1)}"
        elif "perimeter" in q_low:
            t_text = "target = perimeter"
        elif "area" in q_low:
            t_text = "target = area"
        elif "sum" in q_low:
            n_pts = len({a for s in view.segments for a in s})
            steps = sorted({min((int(re.sub(r"\D", "", a) or 0) - int(re.sub(r"\D", "", b) or 0)) % max(1, n_pts),
                                (int(re.sub(r"\D", "", b) or 0) - int(re.sub(r"\D", "", a) or 0)) % max(1, n_pts))
                            for a, b in view.segments if re.search(r"\d", a) and re.search(r"\d", b)})
            step_s = f"{{{n_pts}/{steps[0]}}}" if len(steps) == 1 else f"{n_pts}-gon"
            mk_s = f", {len(view.marked_angles)} marked" if view.marked_angles else ""
            t_text = f"{view.answer_symbol} = sum of angles ({step_s}{mk_s})"
        elif view.answer_symbol == "n" and view.marked_angles:
            mk = view.marked_angles[0]
            t_text = f"n = fit(∠{L(mk[0])}{L(mk[1])}{L(mk[2])})"
        else:
            t_text = f"target = {view.answer_symbol}"
        unknown_info = {
            "symbol": view.answer_symbol,
            "kind": "global",
            "name": "shaded_region" if view.shaded else "figure",
            "ids": [],
            "reflex": False,
            "text": t_text,
        }

    givens_list = []
    for g in view.givens:
        if g.source != "image":
            continue
        g_name = _i_see_elem_name(prob, view, g)
        lbl = g.text.strip()
        if "=" in lbl and g.kind == "area":
            lbl = lbl.split("=", 1)[1].strip()
        stmt = f"{g_name} = {lbl}" if g_name else lbl
        givens_list.append({
            "kind": g.kind,
            "name": g_name,
            "ids": list(g.ids),
            "label": g.text,
            "value": g.value,
            "expr": list(g.expr) if g.expr else None,
            "statement": stmt,
        })

    marks: List[str] = []
    for p_, v_, q_ in view.right_angles:
        marks.append(f"∠{L(p_)}{L(v_)}{L(q_)} = 90°")
    tick_groups: Dict[int, List[str]] = {}
    for a, b, n in view.ticks:
        tick_groups.setdefault(n, []).append(f"{L(a)}{L(b)}")
    for _, segs in sorted(tick_groups.items()):
        if len(segs) >= 2:
            marks.append(" = ".join(segs))
        elif len(segs) == 1:
            marks.append(f"tick({segs[0]})")
    par_groups: Dict[int, List[str]] = {}
    for a, b, n in view.parallels:
        if a.startswith("_pa") or b.startswith("_pa"):
            continue
        par_groups.setdefault(n, []).append(f"{L(a)}{L(b)}")
    for _, segs in sorted(par_groups.items()):
        if len(segs) >= 2:
            marks.append(" ∥ ".join(segs))

    parts = [unknown_info["text"]] + [g["statement"] for g in givens_list]
    if not givens_list and marks:
        parts.extend(marks[:2])
    canonical_line = "I see: " + ", ".join(parts)
    return {
        "unknown": unknown_info,
        "givens": givens_list,
        "marks": marks,
        "canonical_line": canonical_line,
    }


def _sync_synonym_line(orig_line: str, cf_line: str) -> str:
    if orig_line == cf_line:
        return cf_line
    low_o, low_c = orig_line.lower(), cf_line.lower()
    if ("centre of the circle" in low_o or "circumcentre" in low_o) and (
        "centre of the circle" in low_c or "circumcentre" in low_c
    ):
        return orig_line
    orig_pts = re.findall(r"\{([A-Z][A-Za-z0-9_]*)\}", orig_line)
    cf_pts = re.findall(r"\{([A-Z][A-Za-z0-9_]*)\}", cf_line)
    if set(orig_pts) != set(cf_pts):
        return cf_line
    if ("centre" in low_o or "circumc" in low_o) and ("centre" in low_c or "circumc" in low_c):
        if ("orthocentre" in low_o) == ("orthocentre" in low_c):
            return orig_line
    if ("cyclic" in low_o or "lie on the circle" in low_o) and ("cyclic" in low_c or "lie on the circle" in low_c):
        return orig_line
    if ("tangent" in low_o or "touch" in low_o) and ("tangent" in low_c or "touch" in low_c):
        return orig_line
    return cf_line


def _try_build_cf(
    prob_orig: Problem,
    rec_orig: dict,
    orig_i_see: dict,
    cand_params: Dict[str, Any],
    style: Style,
    values_location: str,
    nice_only: bool = False,
) -> Optional[Tuple[Problem, DrawList, dict]]:
    family = prob_orig.family
    gen = REGISTRY[family]()
    try:
        coerced = coerce_overrides(gen, cand_params)
    except Exception:  # noqa: BLE001
        return None
    if coerced == prob_orig.params:
        return None
    cf_seed = prob_orig.seed ^ 0x5A5A
    rng = random.Random(cf_seed)
    try:
        prob_cf = gen.build(dict(coerced), rng)
        prob_cf.family, prob_cf.seed, prob_cf.style = family, prob_orig.seed, style
        prob_cf.params = {k: coerced[k] for k in coerced}
        prob_cf.id = f"{prob_orig.id}_cf"
        if ("{x}" in prob_orig.question) == ("{x}" in prob_cf.question):
            if "{x}" in prob_orig.question:
                prob_cf.question = prob_orig.question
            else:
                qo, qc = prob_orig.question.lower(), prob_cf.question.lower()
                if (("area" in qo and "area" in qc) or ("perimeter" in qo and "perimeter" in qc)
                        or ("sum" in qo and "sum" in qc) or (prob_orig.question == prob_cf.question)
                        or (coerced.get("ask") == prob_orig.params.get("ask") and "∠" not in qo and "∠" not in qc
                            and "{angle}" not in prob_orig.question and "{angle}" not in prob_cf.question)):
                    prob_cf.question = prob_orig.question
        eq_text = prob_cf.figure.equality_text()
        if eq_text and eq_text not in prob_cf.extra_text:
            prob_cf.extra_text.append(eq_text)
        if len(prob_cf.extra_text) == len(prob_orig.extra_text):
            prob_cf.extra_text = [_sync_synonym_line(o, c) for o, c in zip(prob_orig.extra_text, prob_cf.extra_text)]
        if nice_only and not prob_cf.answer.is_nice():
            return None
        if verify_problem(prob_cf, style):
            return None
        ids = [pid for pid in prob_cf.figure.points if not pid.startswith("_")]
        base_letters = assign_letters(ids, style, random.Random(prob_orig.seed ^ 0x5EED))
        used = set()
        letters = {}
        for pid in ids:
            if pid in prob_orig.letters:
                letters[pid] = prob_orig.letters[pid]
                used.add(letters[pid])
        for pid in ids:
            if pid not in letters:
                cand_l = base_letters.get(pid, display_id(pid))
                if cand_l in used:
                    cand_l = next((c for c in LETTER_POOL + "QSX" if c not in used), display_id(pid))
                letters[pid] = cand_l
                used.add(cand_l)
        prob_cf.letters = letters
        layout(prob_cf, style, strict=True, show_answer=False)
        cf_item, dl_cf, cf_meta = vlm_item(prob_cf, style, values_location, strict=True)
    except Exception:  # noqa: BLE001
        return None

    orig_item = rec_orig["vlm"]
    if cf_item["problem"] != orig_item["problem"]:
        return None
    if cf_item["answer"] == orig_item["answer"]:
        return None
    if abs(prob_cf.answer.value - prob_orig.answer.value) <= 1e-4:
        return None

    lay_cf = label_record(dl_cf, style.dpi)
    stated_cf = getattr(prob_cf, "stated_for_vlm", [])
    if check_givens_drawn(prob_cf, lay_cf, values_location, stated_cf, cf_item["problem"]) is not None:
        return None
    if check_no_extra_numbers(prob_cf, lay_cf, cf_item) is not None:
        return None
    if check_unknown_once(prob_cf, lay_cf, cf_item) is not None:
        return None
    if check_labels_legible(lay_cf, None) is not None:
        return None
    try:
        view_cf = build_solver_view(prob_cf, lay_cf, cf_item["problem"], stated_cf)
    except Exception:  # noqa: BLE001
        return None
    if check_solvable(prob_cf, view_cf, prob_cf.answer.value) is not None:
        return None
    cf_i_see = extract_i_see(prob_cf, view_cf)
    if cf_i_see["canonical_line"] == orig_i_see["canonical_line"]:
        return None

    prob_cf.vlm = (cf_item, cf_meta)
    rec_cf = problem_record(prob_cf, dl_cf)
    rec_cf["vlm"] = cf_item
    rec_cf["vlm_meta"] = cf_meta
    rec_cf["i_see"] = cf_i_see
    rec_cf["role"] = "cf"
    rec_cf["pair_id"] = prob_orig.id
    rec_cf["orig_problem_key"] = problem_key(prob_orig.family, prob_orig.params)
    rec_cf["request"] = {
        "cf_exact": True,
        "cf_seed": cf_seed,
        "overrides": prob_cf.params,
        "preset": None,
        "question": prob_cf.question,
        "extra_text": list(prob_cf.extra_text),
        "letters": dict(prob_cf.letters),
        "id": prob_cf.id,
        "nice_only": nice_only,
        "index": (rec_orig.get("request") or {}).get("index", 0),
        "allow_rotation": prob_cf.figure.allow_rotation,
        "orientation_hint": prob_cf.figure.orientation_hint,
    }
    if check_answer_field(cf_item, rec_cf) is not None:
        return None
    return prob_cf, dl_cf, rec_cf


def _param_l1(p1: Dict[str, Any], p2: Dict[str, Any]) -> float:
    dist = 0.0
    for k in set(p1) | set(p2):
        if k in ("rot", "psi", "ext", "ratio"):
            continue
        v1, v2 = p1.get(k), p2.get(k)
        if v1 == v2:
            continue
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)) and not isinstance(v1, bool):
            dist += abs(float(v1) - float(v2))
        elif isinstance(v1, str) and isinstance(v2, str) and "," in v1 and "," in v2:
            try:
                a1 = [float(x) for x in v1.split(",") if x.strip()]
                a2 = [float(x) for x in v2.split(",") if x.strip()]
                if len(a1) == len(a2):
                    dist += sum(abs(x - y) for x, y in zip(a1, a2))
                else:
                    dist += 25.0
            except ValueError:
                dist += 25.0
        else:
            dist += 20.0
    return dist


def generate_counterfactual_twin(
    prob_orig: Problem,
    dl_orig: DrawList,
    rec_orig: dict,
    orig_i_see: Optional[dict] = None,
    nice_only: bool = False,
    skip_first: int = 0,
) -> Optional[Tuple[Problem, DrawList, dict]]:
    """Deterministically generate a counterfactual twin problem sharing the same family, prompt,
    and vertex lettering while perturbing a visual given or target so the answer changes."""
    family = prob_orig.family
    gen = REGISTRY[family]()
    style = prob_orig.style or Style().updated(degree="symbol")
    values_location = (rec_orig.get("vlm_meta") or {}).get("values_location", DEFAULT_VALUES_LOCATION)
    if orig_i_see is None:
        lay_orig = label_record(dl_orig, style.dpi)
        view_orig = build_solver_view(
            prob_orig, lay_orig, rec_orig["vlm"]["problem"], getattr(prob_orig, "stated_for_vlm", [])
        )
        orig_i_see = extract_i_see(prob_orig, view_orig)

    orig_p = dict(prob_orig.params)
    skip_numeric = {"rot", "psi", "ext", "ratio", "vertex", "unknown", "tip", "given_slot", "ask_slot"}
    if family in ("regular_polygon", "polygon_equilateral", "two_polygons", "circle_chase", "angles_at_point"):
        skip_numeric.update({"n", "m", "n_points", "count"})
    elif family == "polygon_diagonals_star" and orig_p.get("variant") != "star":
        skip_numeric.add("n")

    numeric_specs = [
        s for s in gen.PARAMS
        if s.kind in ("int", "float") and s.name not in skip_numeric
    ]
    structural_fixed: Dict[str, Any] = {}
    for s in gen.PARAMS:
        if s.kind in ("choice", "bool") or s.name in skip_numeric:
            if s.name in orig_p:
                structural_fixed[s.name] = orig_p[s.name]
    for k in ("given1", "given2", "unknown"):
        if k in orig_p and orig_p[k]:
            structural_fixed[k] = orig_p[k]

    # --- STAGE 1A: Small Single-Parameter / Local Perturbations ---
    candidates: List[Dict[str, Any]] = []
    for delta_mult in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8):
        for s in numeric_specs:
            k = s.name
            if k not in orig_p or orig_p[k] is None:
                continue
            step = s.step or (2 if (family == "langley" and k == "apex") else 1)
            if family == "two_polygons" and k == "theta":
                step = 5
            nv = orig_p[k] + delta_mult * step
            if s.lo is not None and nv < s.lo:
                continue
            if s.hi is not None and nv > s.hi:
                continue
            c1 = dict(orig_p)
            c1[k] = nv
            if k in ("A", "B", "C") and {"A", "B", "C"} <= set(orig_p):
                other_k = "C" if k != "C" else "B"
                c1[other_k] = orig_p[other_k] - delta_mult * step
            if family == "cyclic_quad" and k in ("a1", "a2", "a3", "a4"):
                opp = {"a1": "a3", "a3": "a1", "a2": "a4", "a4": "a2"}[k]
                if opp in c1:
                    c1[opp] = 180 - nv
            candidates.append(c1)

    for str_k in ("values", "angles", "betas", "arcs"):
        if str_k in orig_p and isinstance(orig_p[str_k], str) and "," in orig_p[str_k]:
            try:
                arr = [int(x) for x in orig_p[str_k].split(",") if x.strip()]
            except ValueError:
                arr = []
            if len(arr) >= 2:
                step = 2 if str_k == "arcs" else 5
                for d in (step, -step, 2 * step, -2 * step, 3 * step, -3 * step):
                    for i in range(len(arr)):
                        j = (i + 1) % len(arr)
                        a2 = list(arr)
                        a2[i] += d
                        a2[j] -= d
                        c_arr = dict(orig_p)
                        c_arr[str_k] = ",".join(str(x) for x in a2)
                        candidates.append(c_arr)

    if "triple" in orig_p and gen.spec("triple") and gen.spec("triple").choices:
        choices = list(gen.spec("triple").choices)
        cur_idx = choices.index(orig_p["triple"]) if orig_p["triple"] in choices else 0
        for offset in range(1, len(choices)):
            c_tr = dict(orig_p)
            c_tr["triple"] = choices[(cur_idx + offset) % len(choices)]
            candidates.append(c_tr)

    skipped = 0
    seen_cands = set()
    for cand in candidates:
        ck = problem_key(family, cand)
        if ck in seen_cands:
            continue
        seen_cands.add(ck)
        res = _try_build_cf(prob_orig, rec_orig, orig_i_see, cand, style, values_location, nice_only)
        if res is not None:
            if skipped < skip_first:
                skipped += 1
                continue
            return res

    # --- STAGE 1B: Coupled-Parameter Sampling via gen.sample(rng_cf, fixed_structural) ---
    sampled_cands: List[Dict[str, Any]] = []
    rng_cf = random.Random(prob_orig.seed ^ 0xC0FFEE)
    relaxed_structural = {
        k: v for k, v in structural_fixed.items()
        if k not in ("given_slot", "ask_slot", "relation", "given1", "given2", "unknown", "vertex", "rot", "psi", "ext", "ratio")
    }
    for fx_dict, n_tries in ((structural_fixed, 55), (relaxed_structural, 55)):
        for _ in range(n_tries):
            try:
                sc = gen.sample(rng_cf, dict(fx_dict))
                if sc != orig_p:
                    sampled_cands.append(sc)
            except Exception:  # noqa: BLE001
                continue
    sampled_cands.sort(key=lambda c: _param_l1(c, orig_p))
    for cand in sampled_cands:
        ck = problem_key(family, cand)
        if ck in seen_cands:
            continue
        seen_cands.add(ck)
        res = _try_build_cf(prob_orig, rec_orig, orig_i_see, cand, style, values_location, nice_only)
        if res is not None:
            if skipped < skip_first:
                skipped += 1
                continue
            return res

    # --- STAGE 2: Visual-Target Perturbation for Fixed-Shape Problems ---
    stage2_cands: List[Dict[str, Any]] = []
    if family == "regular_polygon":
        v_orig = orig_p.get("variant")
        if v_orig == "sum":
            stage2_cands.append(dict(orig_p, cf_target="sum_sub"))
        else:
            alt_vars = (
                ["exterior", "interior"] if v_orig in ("interior", "exterior")
                else ["center_triangle", "central"] if v_orig in ("central", "center_triangle")
                else ["interior", "exterior", "central", "center_triangle"]
            )
            for av in alt_vars:
                if av != v_orig:
                    stage2_cands.append(dict(orig_p, variant=av))
            if v_orig in ("central", "center_triangle"):
                stage2_cands.append(dict(orig_p, cf_target="corner"))
                stage2_cands.append(dict(orig_p, cf_target="span_three"))
    elif family == "polygon_equilateral":
        mark_opts = [orig_p.get("mark_unknown", True)]
        if "{x}" not in prob_orig.question and False not in mark_opts:
            mark_opts.append(False)
        for mk in mark_opts:
            for pos in (orig_p.get("position", "inside"), "inside", "outside"):
                for ask in ("BCX", "XCD", "CXD", "BXC", "AXC", "CDE"):
                    c2 = dict(orig_p, position=pos, ask=ask, mark_unknown=mk)
                    if c2 != orig_p:
                        stage2_cands.append(c2)
        if not orig_p.get("mark_unknown", True):
            stage2_cands.append(dict(orig_p, cf_reflex=True))
    elif family == "two_polygons":
        if orig_p.get("variant") == "shared_side":
            alt_ask = "base" if orig_p.get("ask") == "gap" else "gap"
            stage2_cands.append(dict(orig_p, ask=alt_ask))
            if "{angle}" in prob_orig.question:
                stage2_cands.append(dict(orig_p, cf_target="same_side"))
            elif orig_p.get("ask") == "base":
                stage2_cands.append(dict(orig_p, cf_target="ext_base"))
            else:
                stage2_cands.append(dict(orig_p, cf_target="corner"))
        else:
            if orig_p.get("ask") == "fit":
                stage2_cands.append(dict(orig_p, cf_target="fit_split"))
                stage2_cands.append(dict(orig_p, cf_target="fit_corner"))
            else:
                stage2_cands.append(dict(orig_p, cf_target="corner"))
    elif family == "isosceles_chain":
        if orig_p.get("variant") == "closed":
            alt_ask = "base" if orig_p.get("ask") == "apex" else "apex"
            stage2_cands.append(dict(orig_p, ask=alt_ask))
    elif family == "polygon_diagonals_star":
        v_orig = orig_p.get("variant")
        if v_orig == "crossing":
            stage2_cands.append(dict(orig_p, cf_angle="supp"))
            stage2_cands.append(dict(orig_p, cf_angle="corner"))
        if v_orig in ("inscribed", "crossing"):
            for _ in range(40):
                try:
                    sc = gen.sample(rng_cf, {"n": orig_p["n"], "named": orig_p.get("named", True), "circle": orig_p.get("circle", False)})
                    stage2_cands.append(sc)
                except Exception:  # noqa: BLE001
                    pass
        elif v_orig == "star":
            for k_alt in range(2, 6):
                stage2_cands.append(dict(orig_p, k=k_alt))
            for n_alt in range(5, 13):
                for k_alt in range(2, 6):
                    stage2_cands.append(dict(orig_p, n=n_alt, k=k_alt))
            stage2_cands.append(dict(orig_p, cf_angle="star_cross"))

    for cand in stage2_cands:
        ck = problem_key(family, cand)
        if ck in seen_cands:
            continue
        seen_cands.add(ck)
        res = _try_build_cf(prob_orig, rec_orig, orig_i_see, cand, style, values_location, nice_only)
        if res is not None:
            if skipped < skip_first:
                skipped += 1
                continue
            return res

    return None


def _format_target_response(prob: Problem, rec: dict) -> str:
    i_see_line = rec["i_see"]["canonical_line"]
    ans_str = rec["vlm"]["answer"]
    unit_suffix = "°" if prob.answer.unit == "deg" and not ans_str.endswith("°") else ""
    return f"{i_see_line}\nAnswer: {prob.answer.symbol} = {ans_str}{unit_suffix}"


def _generate_math_slips(prob: Problem, rec: dict, other_prob: Problem, other_rec: dict) -> List[str]:
    A = float(prob.answer.value)
    A_other = float(other_prob.answer.value)
    true_ans = rec["vlm"]["answer"]
    other_ans = other_rec["vlm"]["answer"]
    form = rec["vlm"].get("answer_form", "integer")
    exclude_strs = {true_ans, other_ans, "0", "-0", ""}
    out: List[str] = []

    def add_str(s: str) -> None:
        s = s.strip()
        if s and s not in exclude_strs and s not in out:
            out.append(s)

    if form == "exact" and prob.answer.exact is not None:
        ex = prob.answer.exact
        for mult in (Fraction(1, 2), Fraction(2, 1), Fraction(3, 2), Fraction(4, 1)):
            try:
                cand_ex = ex * mult
                if cand_ex.value > 0:
                    add_str(exact_latex(cand_ex))
            except Exception:  # noqa: BLE001
                pass
        for g in (rec.get("i_see") or {}).get("givens", []):
            gv = g.get("value")
            if gv is not None and gv > 0 and is_int(gv):
                for sign in (1, -1):
                    try:
                        cand_ex = ex + Exact.q(sign * int(round(gv)))
                        if cand_ex.value > 0:
                            add_str(exact_latex(cand_ex))
                    except Exception:  # noqa: BLE001
                        pass
        for offset in (1, 2, 4, 6, 8):
            try:
                cand_ex = ex + Exact.q(offset)
                if cand_ex.value > 0:
                    add_str(exact_latex(cand_ex))
            except Exception:  # noqa: BLE001
                pass
        if len(out) >= 3:
            return out[:4]

    raw_vals: List[float] = []
    if prob.answer.unit == "deg":
        if 0 < 180.0 - A < 180.0:
            raw_vals.append(180.0 - A)
        if 0 < 90.0 - A < 90.0:
            raw_vals.append(90.0 - A)
        if 180.0 < 360.0 - A < 360.0:
            raw_vals.append(360.0 - A)

    for g in (rec.get("i_see") or {}).get("givens", []):
        gv = g.get("value")
        if gv is not None and gv > 0:
            raw_vals.append(float(gv))

    delta = abs(A - A_other)
    if delta > 1e-4:
        raw_vals.append(A + delta)
        if A - delta > 0:
            raw_vals.append(A - delta)

    if form == "integer":
        if is_int(A / 2.0):
            raw_vals.append(A / 2.0)
        raw_vals.append(2.0 * A)
    else:
        raw_vals.append(A / 2.0)
        raw_vals.append(2.0 * A)

    for step in (10.0, -10.0, 5.0, -5.0, 2.0, -2.0, 15.0, 20.0):
        if A + step > 0:
            raw_vals.append(A + step)

    for v in raw_vals:
        if v <= 0:
            continue
        if form == "integer":
            iv = int(round(v))
            if iv > 0:
                add_str(str(iv))
        elif form == "decimal":
            add_str(f"{v:.2f}" if "." in true_ans and len(true_ans.split(".")[1]) == 2 else fmt_num(v, 2))
        else:
            fr = Fraction(v).limit_denominator(60)
            if fr.denominator == 1:
                add_str(str(fr.numerator))
            else:
                add_str(f"\\frac{{{fr.numerator}}}{{{fr.denominator}}}")
        if len(out) >= 4:
            break
    return out[:4]


def build_pair_foils(prob_orig: Problem, rec_orig: dict, prob_cf: Problem, rec_cf: dict) -> Tuple[dict, dict]:
    """Compute structured incorrect/foil answers and hallucinated 'I see' strings for both pictures."""
    orig_ans_unit = rec_orig["vlm"]["answer"] + ("°" if prob_orig.answer.unit == "deg" and not rec_orig["vlm"]["answer"].endswith("°") else "")
    cf_ans_unit = rec_cf["vlm"]["answer"] + ("°" if prob_cf.answer.unit == "deg" and not rec_cf["vlm"]["answer"].endswith("°") else "")

    foils_orig = {
        "ignores_picture_foil": rec_cf["vlm"]["answer"],
        "ignores_picture_i_see": rec_cf["i_see"]["canonical_line"],
        "math_slip_foils": _generate_math_slips(prob_orig, rec_orig, prob_cf, rec_cf),
        "hallucinated_i_see_foil": f"{rec_cf['i_see']['canonical_line']}\nAnswer: {prob_orig.answer.symbol} = {orig_ans_unit}",
    }
    foils_cf = {
        "ignores_picture_foil": rec_orig["vlm"]["answer"],
        "ignores_picture_i_see": rec_orig["i_see"]["canonical_line"],
        "math_slip_foils": _generate_math_slips(prob_cf, rec_cf, prob_orig, rec_orig),
        "hallucinated_i_see_foil": f"{rec_orig['i_see']['canonical_line']}\nAnswer: {prob_cf.answer.symbol} = {cf_ans_unit}",
    }
    return foils_orig, foils_cf


def _param_diff_dict(p_orig: Dict[str, Any], p_cf: Dict[str, Any]) -> Dict[str, List[Any]]:
    diff: Dict[str, List[Any]] = {}
    for k in sorted(set(p_orig) | set(p_cf)):
        if p_orig.get(k) != p_cf.get(k):
            diff[k] = [p_orig.get(k), p_cf.get(k)]
    return diff


def _build_pair_dataset_entry(prob_orig: Problem, rec_orig: dict, prob_cf: Problem, rec_cf: dict) -> dict:
    foils_orig, foils_cf = build_pair_foils(prob_orig, rec_orig, prob_cf, rec_cf)
    target_orig = _format_target_response(prob_orig, rec_orig)
    target_cf = _format_target_response(prob_cf, rec_cf)

    rec_orig["vlm"]["pair_id"] = prob_orig.id
    rec_orig["vlm"]["role"] = "orig"
    rec_orig["vlm"]["i_see"] = rec_orig["i_see"]["canonical_line"]
    rec_orig["vlm"]["target_response"] = target_orig
    rec_orig["vlm"]["incorrect_answers"] = foils_orig

    rec_cf["vlm"]["pair_id"] = prob_orig.id
    rec_cf["vlm"]["role"] = "cf"
    rec_cf["vlm"]["i_see"] = rec_cf["i_see"]["canonical_line"]
    rec_cf["vlm"]["target_response"] = target_cf
    rec_cf["vlm"]["incorrect_answers"] = foils_cf

    return {
        "pair_id": prob_orig.id,
        "family": prob_orig.family,
        "problem": rec_orig["vlm"]["problem"],
        "param_diff": _param_diff_dict(rec_orig["params"], rec_cf["params"]),
        "orig": {
            "id": rec_orig["id"],
            "image": rec_orig["vlm"]["images"][0],
            "i_see": rec_orig["i_see"]["canonical_line"],
            "i_see_struct": rec_orig["i_see"],
            "answer": rec_orig["vlm"]["answer"],
            "target_response": target_orig,
            "solution": rec_orig["vlm"]["solution"],
            "incorrect_answers": foils_orig,
        },
        "cf": {
            "id": rec_cf["id"],
            "image": rec_cf["vlm"]["images"][0],
            "i_see": rec_cf["i_see"]["canonical_line"],
            "i_see_struct": rec_cf["i_see"],
            "answer": rec_cf["vlm"]["answer"],
            "target_response": target_cf,
            "solution": rec_cf["vlm"]["solution"],
            "incorrect_answers": foils_cf,
        },
        "is_integer": bool(rec_orig["vlm"]["is_integer"] and rec_cf["vlm"]["is_integer"]),
        "answer_form": rec_orig["vlm"]["answer_form"],
    }


def verify_counterfactual_pair(
    rec_orig: dict,
    rec_cf: dict,
    outdir: str,
    res_orig: Optional[Dict[str, Optional[str]]] = None,
    res_cf: Optional[Dict[str, Optional[str]]] = None,
    prob_orig: Optional[Problem] = None,
    prob_cf: Optional[Problem] = None,
) -> Dict[str, Optional[str]]:
    """Run all 6 counterfactual pair verification checks."""
    out: Dict[str, Optional[str]] = {}
    if res_orig is None:
        res_orig = verify_record(rec_orig, outdir, prob_orig)
    if res_cf is None:
        res_cf = verify_record(rec_cf, outdir, prob_cf)

    bad_o = [f"orig.{k}: {v}" for k, v in res_orig.items() if v]
    bad_c = [f"cf.{k}: {v}" for k, v in res_cf.items() if v]
    out["pair_both_valid"] = "; ".join(bad_o + bad_c) if (bad_o or bad_c) else None

    p_o = rec_orig["vlm"]["problem"]
    p_c = rec_cf["vlm"]["problem"]
    out["pair_same_prompt"] = None if p_o == p_c else f"prompts differ: {p_o!r} vs {p_c!r}"

    let_o = rec_orig.get("letters") or {}
    let_c = rec_cf.get("letters") or {}
    shared = sorted(set(let_o) & set(let_c))
    diff_let = [f"{k}: {let_o[k]} != {let_c[k]}" for k in shared if let_o[k] != let_c[k]]
    out["pair_same_letters"] = "; ".join(diff_let) if diff_let else None

    try:
        if prob_orig is None:
            prob_orig, _ = _regenerate(rec_orig)
        if prob_cf is None:
            prob_cf, _ = _regenerate(rec_cf)
        lp_o = os.path.join(outdir, "labels", rec_orig["id"] + ".layout.json")
        lp_c = os.path.join(outdir, "labels", rec_cf["id"] + ".layout.json")
        lay_o = json.load(open(lp_o))
        lay_c = json.load(open(lp_c))
        view_o = build_solver_view(prob_orig, lay_o, p_o, getattr(prob_orig, "stated_for_vlm", []))
        view_c = build_solver_view(prob_cf, lay_c, p_c, getattr(prob_cf, "stated_for_vlm", []))
        isee_o = rec_orig.get("i_see") or extract_i_see(prob_orig, view_o)
        isee_c = rec_cf.get("i_see") or extract_i_see(prob_cf, view_c)
        out["pair_visual_diff"] = (
            None if isee_o["canonical_line"] != isee_c["canonical_line"]
            else f"identical 'I see' canonical_line: {isee_o['canonical_line']!r}"
        )
        sol_o = check_solvable(prob_orig, view_o, rec_orig["answer"]["value"])
        sol_c = check_solvable(prob_cf, view_c, rec_cf["answer"]["value"])
        if sol_o or sol_c:
            out["pair_solver_causality"] = "; ".join(x for x in (sol_o, sol_c) if x)
        else:
            out["pair_solver_causality"] = None
    except Exception as e:  # noqa: BLE001
        out.setdefault("pair_visual_diff", f"error computing visual diff: {e}")
        out["pair_solver_causality"] = f"solver causality check failed: {type(e).__name__}: {e}"

    a_o, a_c = rec_orig["vlm"]["answer"], rec_cf["vlm"]["answer"]
    v_o, v_c = float(rec_orig["answer"]["value"]), float(rec_cf["answer"]["value"])
    if a_o == a_c or abs(v_o - v_c) <= 1e-4:
        out["pair_distinct_answer"] = f"answers not distinct: orig={a_o!r} ({v_o}) vs cf={a_c!r} ({v_c})"
    else:
        out["pair_distinct_answer"] = None
    return out


def _format_audit_block(
    pair_entry: dict,
    verify_orig: Dict[str, Optional[str]],
    verify_cf: Dict[str, Optional[str]],
    verify_pair: Dict[str, Optional[str]],
) -> str:
    fam = pair_entry["family"]
    orig = pair_entry["orig"]
    cf = pair_entry["cf"]
    pdiff = ", ".join(f"{k}: {v[0]} -> {v[1]}" for k, v in pair_entry["param_diff"].items())
    n_single_o = sum(1 for c in VERIFY_CHECKS if verify_orig.get(c) is None)
    n_single_c = sum(1 for c in VERIFY_CHECKS if verify_cf.get(c) is None)
    n_pair = sum(1 for c in PAIR_VERIFY_CHECKS if verify_pair.get(c) is None)
    all_pass = (n_single_o == len(VERIFY_CHECKS) and n_single_c == len(VERIFY_CHECKS) and n_pair == len(PAIR_VERIFY_CHECKS))
    status = "PASS" if all_pass else "FAIL"
    lines = [
        "=" * 80,
        f"[AUDIT PAIR] Family: {fam} | Pair ID: {orig['id']} <-> {cf['id']}",
        f"Shared Prompt : {pair_entry['problem']}",
        f"Param Delta   : {pdiff}",
        "-" * 80,
        f"PICTURE 1 (Original)      : images/{orig['image']}",
        f"  Ground-Truth \"I see\"    : {orig['i_see']}",
        f"  Correct Answer          : {orig['answer']}",
        f"  Incorrect / Foil Answers: ignores_pic={orig['incorrect_answers']['ignores_picture_foil']}, math_slips={orig['incorrect_answers']['math_slip_foils']}",
        f"PICTURE 2 (Counterfactual): images/{cf['image']}",
        f"  Ground-Truth \"I see\"    : {cf['i_see']}",
        f"  Correct Answer          : {cf['answer']}",
        f"  Incorrect / Foil Answers: ignores_pic={cf['incorrect_answers']['ignores_picture_foil']}, math_slips={cf['incorrect_answers']['math_slip_foils']}",
        f"Verification              : {status} ({n_single_o}/{len(VERIFY_CHECKS)} + {n_single_c}/{len(VERIFY_CHECKS)} single checks, {n_pair}/{len(PAIR_VERIFY_CHECKS)} pair checks)",
        "=" * 80,
    ]
    return "\n".join(lines)


def _print_sample_pair_audit(
    pair_entry: dict,
    verify_orig: Dict[str, Optional[str]],
    verify_cf: Dict[str, Optional[str]],
    verify_pair: Dict[str, Optional[str]],
    outdir: str,
    print_stdout: bool = True,
) -> None:
    """Print live sample pair audit block to stdout and append/flush immediately to
    sample_pairs_audit.jsonl and sample_pairs_audit.md."""
    block = _format_audit_block(pair_entry, verify_orig, verify_cf, verify_pair)
    if print_stdout:
        print(block, flush=True)

    jsonl_path = os.path.join(outdir, "sample_pairs_audit.jsonl")
    with open(jsonl_path, "a") as fh:
        audit_rec = dict(pair_entry)
        audit_rec["verify"] = {
            "orig": verify_orig,
            "cf": verify_cf,
            "pair": verify_pair,
        }
        fh.write(json.dumps(_jsonable(audit_rec), ensure_ascii=False) + "\n")
        fh.flush()

    md_path = os.path.join(outdir, "sample_pairs_audit.md")
    orig = pair_entry["orig"]
    cf = pair_entry["cf"]
    pdiff = ", ".join(f"`{k}: {v[0]} -> {v[1]}`" for k, v in pair_entry["param_diff"].items())
    md_entry = (
        f"## [{pair_entry['family']}] `{orig['id']}` ↔ `{cf['id']}`\n\n"
        f"- **Shared Prompt**: `{pair_entry['problem']}`\n"
        f"- **Parameter Delta**: {pdiff}\n\n"
        f"| Role | Image | Ground-Truth `\"I see\"` | Correct Answer | `ignores_picture_foil` | `math_slip_foils` |\n"
        f"| :--- | :--- | :--- | :--- | :--- | :--- |\n"
        f"| **Picture 1 (`orig`)** | `images/{orig['image']}` | `{orig['i_see']}` | **`{orig['answer']}`** | `{orig['incorrect_answers']['ignores_picture_foil']}` | `{orig['incorrect_answers']['math_slip_foils']}` |\n"
        f"| **Picture 2 (`cf`)** | `images/{cf['image']}` | `{cf['i_see']}` | **`{cf['answer']}`** | `{cf['incorrect_answers']['ignores_picture_foil']}` | `{cf['incorrect_answers']['math_slip_foils']}` |\n\n"
        f"```text\n{block}\n```\n\n"
    )
    with open(md_path, "a") as fh:
        fh.write(md_entry)
        fh.flush()


def write_review_pairs_html(outdir: str, pair_entries: List[dict], per_family: int = 5, seed: int = 0) -> str:
    """review_pairs.html: side-by-side cards of Picture 1 (Original) and Picture 2 (Counterfactual)."""
    import html as _h
    rng = random.Random(seed)
    by: Dict[str, List[dict]] = {}
    for p in pair_entries:
        by.setdefault(p["family"], []).append(p)
    rows = []
    for fam in sorted(by):
        pick = rng.sample(by[fam], min(per_family, len(by[fam])))
        rows.append(f'<h2 id="{fam}">{fam} <small>({len(by[fam])} pairs, showing {len(pick)})</small></h2>')
        for p in pick:
            orig, cf = p["orig"], p["cf"]
            pdiff = ", ".join(f"{k}: {v[0]} → {v[1]}" for k, v in p.get("param_diff", {}).items())
            rows.append(f"""
<div class="pair-card">
  <div class="pair-header">
    <div><strong>Pair ID:</strong> <code>{_h.escape(p['pair_id'])}</code> &nbsp;|&nbsp; <strong>Family:</strong> <code>{_h.escape(fam)}</code> &nbsp;|&nbsp; <strong>Form:</strong> <span class="badge">{_h.escape(p.get('answer_form', ''))}</span></div>
    <div class="pdiff"><strong>Param Delta:</strong> <code>{_h.escape(pdiff)}</code></div>
    <div class="prompt"><strong>Shared Prompt:</strong> {_h.escape(p['problem'])}</div>
  </div>
  <div class="side-by-side">
    <div class="pic-col">
      <div class="role-title orig-title">Picture 1 — Original (<code>{_h.escape(orig['id'])}</code>)</div>
      <img loading="lazy" src="images/{_h.escape(orig['image'])}" alt="{_h.escape(orig['id'])}">
      <div class="isee"><strong>Ground-Truth "I see":</strong><br><code>{_h.escape(orig['i_see'])}</code></div>
      <div class="ans"><strong>Correct Answer:</strong> <code class="correct">{_h.escape(orig['answer'])}</code></div>
      <div class="foils">
        <strong>Incorrect / Foil Answers:</strong><br>
        • Counterfactual Trap (<code>ignores_picture_foil</code>): <code class="foil">{_h.escape(orig['incorrect_answers']['ignores_picture_foil'])}</code><br>
        • Math Slips (<code>math_slip_foils</code>): <code class="foil">{_h.escape(', '.join(orig['incorrect_answers']['math_slip_foils']))}</code><br>
        <details><summary>Hallucinated "I see" Foil (Slide 2 test)</summary><pre>{_h.escape(orig['incorrect_answers']['hallucinated_i_see_foil'])}</pre></details>
      </div>
      <details><summary>Worked Solution (Original)</summary><pre>{_h.escape(orig['solution'])}</pre></details>
    </div>
    <div class="pic-col">
      <div class="role-title cf-title">Picture 2 — Counterfactual (<code>{_h.escape(cf['id'])}</code>)</div>
      <img loading="lazy" src="images/{_h.escape(cf['image'])}" alt="{_h.escape(cf['id'])}">
      <div class="isee"><strong>Ground-Truth "I see":</strong><br><code>{_h.escape(cf['i_see'])}</code></div>
      <div class="ans"><strong>Correct Answer:</strong> <code class="correct">{_h.escape(cf['answer'])}</code></div>
      <div class="foils">
        <strong>Incorrect / Foil Answers:</strong><br>
        • Counterfactual Trap (<code>ignores_picture_foil</code>): <code class="foil">{_h.escape(cf['incorrect_answers']['ignores_picture_foil'])}</code><br>
        • Math Slips (<code>math_slip_foils</code>): <code class="foil">{_h.escape(', '.join(cf['incorrect_answers']['math_slip_foils']))}</code><br>
        <details><summary>Hallucinated "I see" Foil (Slide 2 test)</summary><pre>{_h.escape(cf['incorrect_answers']['hallucinated_i_see_foil'])}</pre></details>
      </div>
      <details><summary>Worked Solution (Counterfactual)</summary><pre>{_h.escape(cf['solution'])}</pre></details>
    </div>
  </div>
</div>""")
    nav = " · ".join(f'<a href="#{f}">{f}</a>' for f in sorted(by))
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Counterfactual Pairs Review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:16px;background:#f7f8fa;color:#222}}
h2{{margin-top:32px;border-bottom:2px solid #ddd;padding-bottom:4px}} small{{color:#666;font-weight:normal}}
.pair-card{{background:#fff;border:1px solid #dcdcdc;border-radius:10px;padding:16px;margin:16px 0;box-shadow:0 1px 3px rgba(0,0,0,0.04)}}
.pair-header{{border-bottom:1px solid #eee;padding-bottom:10px;margin-bottom:12px}}
.prompt{{margin-top:6px;font-size:15px;background:#f4f6fb;padding:8px 10px;border-radius:6px}}
.pdiff{{margin-top:4px;font-size:13px;color:#444}}
.side-by-side{{display:flex;gap:20px;flex-wrap:wrap}}
.pic-col{{flex:1;min-width:320px;border:1px solid #eee;border-radius:8px;padding:12px;background:#fcfcfc}}
.pic-col img{{max-width:420px;width:100%;height:auto;border:1px solid #e5e5e5;border-radius:4px;display:block;margin:8px auto;background:#fff}}
.role-title{{font-weight:600;padding:4px 8px;border-radius:4px;margin-bottom:6px;font-size:14px}}
.orig-title{{background:#e8f4fd;color:#0b5394}}
.cf-title{{background:#fef3e2;color:#b45f06}}
.isee,.ans,.foils{{margin:8px 0;font-size:13.5px;line-height:1.5}}
code{{background:#f0f0f0;padding:2px 5px;border-radius:4px;font-size:12.5px}}
code.correct{{background:#d9ead3;color:#274e13;font-weight:bold;font-size:14px}}
code.foil{{background:#f4cccc;color:#990000}}
.badge{{background:#eee;padding:2px 6px;border-radius:4px;font-size:12px}}
pre{{white-space:pre-wrap;font-size:12.5px;background:#f5f5f5;padding:8px;border-radius:6px;margin:6px 0}}
nav{{font-size:13px;line-height:1.9;background:#fff;padding:10px;border-radius:8px;border:1px solid #e3e3e3}}
</style></head><body><h1>Counterfactual Pairs Review: {_h.escape(os.path.basename(os.path.abspath(outdir)))}</h1>
<p>Showing up to {per_family} counterfactual pairs per family (seed {seed}). Total pairs: {len(pair_entries)} ({2 * len(pair_entries)} images).</p>
<nav>{nav}</nav>{''.join(rows)}</body></html>"""
    path = os.path.join(outdir, "review_pairs.html")
    with open(path, "w") as fh:
        fh.write(page)
    return path


def _copy_if_needed(src_dir: str, dst_dir: str, pid: str) -> bool:
    """Copy existing rendered image, layout, render, answer, and solution files for pid if present."""
    src_png = os.path.join(src_dir, "images", f"{pid}.png")
    src_lay = os.path.join(src_dir, "labels", f"{pid}.layout.json")
    src_ren = os.path.join(src_dir, "labels", f"{pid}.render.json")
    if not (os.path.exists(src_png) and os.path.exists(src_lay)):
        return False
    if os.path.abspath(src_dir) == os.path.abspath(dst_dir):
        return True
    import shutil
    for sub, fn in (
        ("images", f"{pid}.png"),
        ("labels", f"{pid}.layout.json"),
        ("labels", f"{pid}.render.json"),
        ("answers", f"{pid}.json"),
        ("solutions", f"{pid}.txt"),
    ):
        s_p = os.path.join(src_dir, sub, fn)
        if os.path.exists(s_p):
            d_sub = os.path.join(dst_dir, sub)
            os.makedirs(d_sub, exist_ok=True)
            d_p = os.path.join(d_sub, fn)
            if not os.path.exists(d_p):
                shutil.copy2(s_p, d_p)
    return True


def _pair_chunk_worker(args):
    items, src_outdir, outdir, backends, dpi, verify = args
    prepared_pairs = []
    failed_items = []
    for item_spec in items:
        job: Job = item_spec["job"]
        src_rec: Optional[dict] = item_spec.get("src_rec")
        rnd: int = item_spec.get("rnd", 0)
        reused_orig = False
        prob_orig = dl_orig = rec_orig = orig_i_see = None
        twin = None

        if src_rec is not None:
            try:
                prob_o, dl_o = _regenerate(src_rec)
                lay_o = label_record(dl_o, dpi)
                view_o = build_solver_view(
                    prob_o, lay_o, src_rec["vlm"]["problem"], getattr(prob_o, "stated_for_vlm", [])
                )
                isee_o = extract_i_see(prob_o, view_o)
                rec_o = copy.deepcopy(src_rec)
                rec_o["i_see"] = isee_o
                nice_o = bool((src_rec.get("request") or {}).get("nice_only"))
                for skip_k in range(rnd, rnd + 8):
                    tw = generate_counterfactual_twin(prob_o, dl_o, rec_o, isee_o, nice_only=nice_o, skip_first=skip_k)
                    if tw is None:
                        break
                    prob_cf_cand, dl_cf_cand, rec_cf_cand = tw
                    if job.exclude and (set(record_keys(rec_cf_cand)) & job.exclude):
                        continue
                    prob_orig, dl_orig, rec_orig, orig_i_see = prob_o, dl_o, rec_o, isee_o
                    twin = tw
                    if src_outdir and _copy_if_needed(src_outdir, outdir, rec_orig["id"]):
                        reused_orig = True
                    break
            except Exception:  # noqa: BLE001
                twin = None

        if twin is None and src_rec is None:
            for try_i in range(45):
                cand_seed = job.seed if (try_i == 0 and src_rec is None) else seed_for(job.seed, job.family, 20_000 + rnd * 500 + try_i)
                cand_ov = dict(job.overrides)
                if job.family == "polygon_equilateral" and try_i >= 8:
                    ns_pool = (5, 6, 7, 8, 9, 10, 12)
                    cand_ov = {
                        "n": ns_pool[(try_i - 8) % len(ns_pool)],
                        "position": "inside",
                        "ask": "CDE" if ((try_i - 8) // len(ns_pool)) % 2 == 0 else "BCX",
                        "mark_unknown": True,
                        "ticks": bool(try_i % 2),
                    }
                cand_job = dataclasses.replace(job, seed=cand_seed, overrides=cand_ov, exclude=None)
                try:
                    prob_o, dl_o, _ = _prepare_vlm(cand_job)
                    rec_o = problem_record(prob_o, dl_o)
                    rec_o["request"] = {
                        "overrides": cand_job.overrides,
                        "preset": cand_job.preset,
                        "question": cand_job.question,
                        "nice_only": cand_job.nice_only,
                        "index": cand_job.index,
                    }
                    rec_o["vlm"], rec_o["vlm_meta"] = prob_o.vlm
                    rec_o["images"], rec_o["render_errors"] = {}, {}
                    if job.exclude and (set(record_keys(rec_o)) & job.exclude):
                        continue
                    lay_o = label_record(dl_o, dpi)
                    view_o = build_solver_view(
                        prob_o, lay_o, rec_o["vlm"]["problem"], getattr(prob_o, "stated_for_vlm", [])
                    )
                    isee_o = extract_i_see(prob_o, view_o)
                    rec_o["i_see"] = isee_o
                    tw = generate_counterfactual_twin(prob_o, dl_o, rec_o, isee_o, nice_only=cand_job.nice_only)
                    if tw is None:
                        continue
                    _, _, rec_cf_cand = tw
                    if job.exclude and (set(record_keys(rec_cf_cand)) & job.exclude):
                        continue
                    prob_orig, dl_orig, rec_orig, orig_i_see = prob_o, dl_o, rec_o, isee_o
                    twin = tw
                    reused_orig = False
                    break
                except Exception:  # noqa: BLE001
                    continue

        if twin is None or prob_orig is None or rec_orig is None:
            failed_items.append({
                "index": job.index, "family": job.family, "seed": job.seed,
                "job": job, "src_rec": src_rec, "error": "could not build counterfactual pair",
            })
            continue

        prob_cf, dl_cf, rec_cf = twin
        rec_orig["role"] = "orig"
        rec_orig["pair_id"] = prob_orig.id
        rec_orig["cf_id"] = prob_cf.id
        rec_orig.setdefault("images", {})
        rec_orig.setdefault("render_errors", {})
        rec_cf["images"], rec_cf["render_errors"] = {}, {}
        pair_entry = _build_pair_dataset_entry(prob_orig, rec_orig, prob_cf, rec_cf)
        prepared_pairs.append((prob_orig, dl_orig, rec_orig, reused_orig, prob_cf, dl_cf, rec_cf, pair_entry))

    if prepared_pairs:
        os.makedirs(os.path.join(outdir, "images"), exist_ok=True)
        os.makedirs(os.path.join(outdir, "labels"), exist_ok=True)
        bname = backends[0]
        rjobs = []
        owners = []
        for prob_o, dl_o, rec_o, reused_o, prob_c, dl_c, rec_c, _ in prepared_pairs:
            if not reused_o:
                lay_o = label_record(dl_o, dpi)
                lay_o_path = os.path.join(outdir, "labels", f"{prob_o.id}.layout.json")
                ren_o_path = os.path.join(outdir, "labels", f"{prob_o.id}.render.json")
                png_o = os.path.join(outdir, "images", f"{prob_o.id}.png")
                if os.path.exists(png_o) and os.path.exists(ren_o_path) and os.path.exists(lay_o_path):
                    try:
                        with open(lay_o_path) as fh:
                            if json.load(fh) == lay_o:
                                reused_o = True
                                rec_o["images"][bname] = os.path.relpath(png_o, outdir)
                                rec_o["backend_used"] = [bname]
                                rec_o["solution_file"] = f"solutions/{prob_o.id}.txt"
                    except Exception:  # noqa: BLE001
                        reused_o = False
                if not reused_o:
                    with open(lay_o_path, "w") as fh:
                        json.dump(lay_o, fh)
                    rjobs.append((dl_o, png_o))
                    owners.append((rec_o, png_o))
            lay_c = label_record(dl_c, dpi)
            lay_c_path = os.path.join(outdir, "labels", f"{prob_c.id}.layout.json")
            ren_c_path = os.path.join(outdir, "labels", f"{prob_c.id}.render.json")
            png_c = os.path.join(outdir, "images", f"{prob_c.id}.png")
            reused_c = False
            if os.path.exists(png_c) and os.path.exists(ren_c_path) and os.path.exists(lay_c_path):
                try:
                    with open(lay_c_path) as fh:
                        if json.load(fh) == lay_c:
                            reused_c = True
                            rec_c["images"][bname] = os.path.relpath(png_c, outdir)
                except Exception:  # noqa: BLE001
                    reused_c = False
            if not reused_c:
                with open(lay_c_path, "w") as fh:
                    json.dump(lay_c, fh)
                rjobs.append((dl_c, png_c))
                owners.append((rec_c, png_c))

        if rjobs:
            renderer = BACKENDS[bname]()
            renderer.record_dir = os.path.join(outdir, "labels")
            try:
                errs = renderer.render_many(rjobs, dpi, None)
            except Exception as e:  # noqa: BLE001
                errs = [f"{type(e).__name__}: {e}"] * len(rjobs)
            for (d, png), (rec, _), err in zip(rjobs, owners, errs):
                if err is not None:
                    rec["render_errors"][bname] = err
                elif os.path.exists(png):
                    rec["images"][bname] = os.path.relpath(png, outdir)

        for prob_o, dl_o, rec_o, reused_o, prob_c, dl_c, rec_c, _ in prepared_pairs:
            if not reused_o:
                rec_o["backend_used"] = sorted({k.split("_")[0] for k in rec_o["images"]})
                rec_o["solution_file"] = f"solutions/{prob_o.id}.txt"
            _write_answer_files(prob_o, rec_o, outdir)
            rec_c["backend_used"] = sorted({k.split("_")[0] for k in rec_c["images"]})
            rec_c["solution_file"] = f"solutions/{prob_c.id}.txt"
            _write_answer_files(prob_c, rec_c, outdir)

    out_results = list(failed_items)
    for item_spec, (prob_o, dl_o, rec_o, _, prob_c, dl_c, rec_c, pair_entry) in zip(
        [it for it in items if not any(f.get("index") == it["job"].index for f in failed_items)],
        prepared_pairs,
    ):
        v_o: Dict[str, Optional[str]] = {}
        v_c: Dict[str, Optional[str]] = {}
        v_p: Dict[str, Optional[str]] = {}
        if verify:
            try:
                v_o = verify_record(rec_o, outdir, prob_o, dl_o)
                v_c = verify_record(rec_c, outdir, prob_c, dl_c)
                v_p = verify_counterfactual_pair(rec_o, rec_c, outdir, v_o, v_c, prob_o, prob_c)
            except Exception as e:  # noqa: BLE001
                v_p = {"pair_both_valid": f"verification crashed: {type(e).__name__}: {e}"}
        rec_o["verify"] = v_o
        rec_c["verify"] = v_c
        out_results.append({
            "index": int(rec_o["id"].split("-")[-2]),
            "family": rec_o["family"],
            "job": item_spec["job"],
            "src_rec": item_spec.get("src_rec"),
            "rec_orig": rec_o,
            "rec_cf": rec_c,
            "pair_entry": pair_entry,
            "verify_orig": v_o,
            "verify_cf": v_c,
            "verify_pair": v_p,
        })
    return out_results


def build_vlm_pairs_set(
    fams: List[str],
    per_family: int,
    base_seed: int,
    index_start: int,
    style: Style,
    values_location: str,
    outdir: str,
    backends: List[str],
    dpi: int,
    workers: int,
    exclude: frozenset = frozenset(),
    verify: bool = True,
    max_rounds: int = 8,
    quiet: bool = False,
    other_sets: Sequence[dict] = (),
    pair_manifest: Optional[str] = None,
    audit_every: int = 2,
    nice_only: bool = False,
) -> dict:
    """Generate or pair counterfactual problem pairs; stream live sample pair audits, verify all
    12 single-image checks x2 and all 6 counterfactual-pair checks, and export pairs_dataset.jsonl,
    flattened dataset.jsonl, manifest.jsonl, sample_pairs_audit.{jsonl,md}, and review_pairs.html."""
    os.makedirs(outdir, exist_ok=True)
    audit_jsonl = os.path.join(outdir, "sample_pairs_audit.jsonl")
    audit_md = os.path.join(outdir, "sample_pairs_audit.md")
    with open(audit_jsonl, "w") as fh:
        fh.write("")
    with open(audit_md, "w") as fh:
        fh.write(f"# Counterfactual Sample Pairs Live Audit (`{outdir}`)\n\n")
        fh.flush()

    src_outdir = os.path.dirname(os.path.abspath(pair_manifest)) if pair_manifest else None
    pending: List[dict] = []
    next_idx = index_start
    manifest_orig_keys: set = set()
    if pair_manifest:
        src_recs = [json.loads(l) for l in open(pair_manifest) if l.strip()]
        src_recs = [r for r in src_recs if "error" not in r and r.get("role") != "cf"]
        manifest_orig_keys = {k_ for r in src_recs for k_ in record_keys(r)}
        init_exclude = frozenset(exclude) | frozenset(manifest_orig_keys)
        fams_seen = []
        by_fam: Dict[str, List[dict]] = {}
        for r in src_recs:
            if r["family"] not in by_fam:
                fams_seen.append(r["family"])
            by_fam.setdefault(r["family"], []).append(r)
        if not fams:
            fams = fams_seen
        for r in src_recs:
            if r["family"] not in fams:
                continue
            idx = int(r["id"].split("-")[-2])
            next_idx = max(next_idx, idx + 1)
            rq = r.get("request") or {}
            st = Style(**r["style"]) if r.get("style") else style
            job = Job(
                idx, r["family"], r["seed"], rq.get("overrides") or {}, rq.get("preset"),
                rq.get("question"), st, bool(rq.get("nice_only") or nice_only),
                vlm=values_location, exclude=init_exclude, verify=verify,
            )
            pending.append({"job": job, "src_rec": r, "rnd": 0})
        if per_family is None and by_fam:
            per_family = max(len(v) for v in by_fam.values())
    else:
        for fam in fams:
            for _ in range(per_family):
                job = Job(
                    next_idx, fam, seed_for(base_seed, fam, next_idx), {}, None, None,
                    style, nice_only=nice_only, vlm=values_location, exclude=exclude, verify=verify,
                )
                pending.append({"job": job, "src_rec": None, "rnd": 0})
                next_idx += 1

    kept_pairs: List[Tuple[dict, dict, dict, dict, dict, dict]] = []
    audited_counts: Dict[str, int] = {f_: 0 for f_ in fams}
    log: List[str] = []
    replaced = {"duplicate": 0, "verification": 0, "generation": 0}
    reasons: Dict[str, Dict[str, int]] = {}

    for rnd in range(max_rounds + 1):
        if not pending:
            break
        if not quiet:
            print(f"counterfactual round {rnd}: {len(pending)} pair job(s)", flush=True)
        eff_workers = max(1, min(workers, len(pending)))
        chunk_sz = max(1, min(15, math.ceil(len(pending) / eff_workers)))
        chunks = [pending[k:k + chunk_sz] for k in range(0, len(pending), chunk_sz)]
        worker_args = [(c, src_outdir, outdir, backends, dpi, verify) for c in chunks]

        seen = set(exclude) | set(manifest_orig_keys) | {k_ for ro, rc, _, _, _, _ in kept_pairs for r in (ro, rc) for k_ in record_keys(r)}
        seen_orig = {k_ for ro, _, _, _, _, _ in kept_pairs for k_ in record_keys(ro)}
        short: Dict[str, int] = {}
        retry_src_items: List[Tuple[Job, dict]] = []

        def handle_batch(batch_res: List[dict]) -> None:
            for item in sorted(batch_res, key=lambda x: x.get("index", 0)):
                fam = item.get("family")
                s_rec = item.get("src_rec")
                s_job = item.get("job")
                if "error" in item:
                    replaced["generation"] += 1
                    if s_rec is not None and s_job is not None:
                        retry_src_items.append((s_job, s_rec))
                    else:
                        short[fam] = short.get(fam, 0) + 1
                    log.append(f"seed {item.get('seed')}: {item['error']}")
                    continue
                ro, rc = item["rec_orig"], item["rec_cf"]
                pe = item["pair_entry"]
                vo, vc, vp = item["verify_orig"], item["verify_cf"], item["verify_pair"]
                ks_o = record_keys(ro)
                ks_c = record_keys(rc)
                why = None
                orig_dup = (ks_o[0] in seen_orig or ks_o[1] in seen_orig) if s_rec is not None else (ks_o[0] in seen or ks_o[1] in seen)
                if orig_dup or ks_c[0] in seen or ks_c[1] in seen:
                    why = "duplicate"
                elif verify and (any(vo.values()) or any(vc.values()) or any(vp.values())):
                    why = "verification"
                    for prefix, vd in (("orig", vo), ("cf", vc), ("pair", vp)):
                        for c, v in vd.items():
                            if v:
                                key_c = f"{prefix}.{c}" if prefix != "pair" else c
                                reasons.setdefault(fam, {}).setdefault(key_c, 0)
                                reasons[fam][key_c] += 1
                                log.append(f"{ro['id']} ({prefix}): {c}: {v}")
                if why:
                    replaced[why] += 1
                    _remove_problem_files(outdir, rc)
                    if s_rec is not None and s_job is not None:
                        retry_src_items.append((s_job, s_rec))
                    else:
                        _remove_problem_files(outdir, ro)
                        short[fam] = short.get(fam, 0) + 1
                else:
                    seen.update(ks_o)
                    seen_orig.update(ks_o)
                    seen.update(ks_c)
                    kept_pairs.append((ro, rc, pe, vo, vc, vp))
                    if audited_counts.get(fam, 0) < audit_every:
                        audited_counts[fam] = audited_counts.get(fam, 0) + 1
                        _print_sample_pair_audit(pe, vo, vc, vp, outdir, print_stdout=not quiet)

        if eff_workers > 1 and len(chunks) > 1:
            import multiprocessing as mp
            with concurrent.futures.ProcessPoolExecutor(
                eff_workers, mp_context=mp.get_context("spawn"),
                initializer=_worker_init, initargs=(list(_PLUGINS),)
            ) as ex:
                for batch_res in ex.map(_pair_chunk_worker, worker_args):
                    handle_batch(batch_res)
        else:
            for wa in worker_args:
                handle_batch(_pair_chunk_worker(wa))

        if (not short and not retry_src_items) or rnd == max_rounds:
            break
        excl = frozenset(seen)
        pending = []
        for s_job, s_rec in retry_src_items:
            pending.append({"job": dataclasses.replace(s_job, exclude=excl), "src_rec": s_rec, "rnd": rnd + 1})
        for fam, k in sorted(short.items()):
            for _ in range(k):
                job = Job(
                    next_idx, fam, seed_for(base_seed, fam, next_idx), {}, None, None,
                    style, nice_only=nice_only, vlm=values_location, exclude=excl, verify=verify,
                )
                pending.append({"job": job, "src_rec": None, "rnd": rnd + 1})
                next_idx += 1

    kept_pairs.sort(key=lambda t: int(t[0]["id"].split("-")[-2]))
    kept_recs: List[dict] = []
    pair_entries: List[dict] = []
    results: Dict[str, Dict[str, Optional[str]]] = {}
    pair_results: Dict[str, Dict[str, Optional[str]]] = {}
    counts = {f_: 0 for f_ in fams}
    for ro, rc, pe, vo, vc, vp in kept_pairs:
        kept_recs.append(ro)
        kept_recs.append(rc)
        pair_entries.append(pe)
        results[ro["id"]] = vo
        results[rc["id"]] = vc
        pair_results[pe["pair_id"]] = vp
        counts[ro["family"]] = counts.get(ro["family"], 0) + 1

    shortfall = {f_: per_family - c for f_, c in counts.items() if c < per_family}
    with open(os.path.join(outdir, "manifest.jsonl"), "w") as fh:
        for rec in kept_recs:
            fh.write(json.dumps(_jsonable({k: v for k, v in rec.items() if k != "verify"}), ensure_ascii=False) + "\n")
    with open(os.path.join(outdir, PAIRS_JSONL), "w") as fh:
        for pe in pair_entries:
            fh.write(json.dumps(_jsonable(pe), ensure_ascii=False) + "\n")
    write_vlm_dataset(kept_recs, outdir, quiet=True)
    within, between = find_duplicates(kept_recs, other_sets)
    for pid, vp in pair_results.items():
        cf_id = f"{pid}_cf"
        if pid in within or pid in between or cf_id in within or cf_id in between:
            vp["pair_both_valid"] = "duplicate detected"
    extra = [
        f"counterfactual pairs: {len(pair_entries)} pairs ({len(kept_recs)} total images)",
        f"replaced during generation: {replaced['duplicate']} duplicate(s), {replaced['verification']} "
        f"verification failure(s), {replaced['generation']} generation failure(s)",
    ]
    if reasons:
        extra.append("verification failures that were replaced, by family: " +
                     "; ".join(f"{f_}: " + ", ".join(f"{c} {n}" for c, n in sorted(d.items())) for f_, d in sorted(reasons.items())))
    extra.append("shortfall (target not reached): " + (", ".join(f"{f_} -{n}" for f_, n in sorted(shortfall.items()))
                                                       if shortfall else "none"))
    failed = write_verify_report(outdir, kept_recs, results, within, between, extra, pair_results=pair_results) if verify else []
    with open(os.path.join(outdir, "generation_report.txt"), "w") as fh:
        fh.write(f"{len(pair_entries)} pairs ({len(kept_recs)} problems) kept\n" + "\n".join(extra) + "\n")
    with open(os.path.join(outdir, "replaced_log.txt"), "w") as fh:
        fh.write("\n".join(log) + ("\n" if log else ""))
    write_review_html(outdir, kept_recs)
    write_review_pairs_html(outdir, pair_entries)
    return {
        "kept": kept_recs,
        "pairs": pair_entries,
        "counts": counts,
        "shortfall": shortfall,
        "replaced": replaced,
        "failed": failed,
        "reasons": reasons,
    }


# ---- building a verified, duplicate-free set -------------------------------------
def _remove_problem_files(outdir: str, rec: dict) -> None:
    pid = rec.get("id")
    if not pid:
        return
    for p_ in (os.path.join(outdir, "images", pid + ".png"), os.path.join(outdir, "answers", pid + ".json"),
               os.path.join(outdir, "solutions", pid + ".txt"), os.path.join(outdir, "labels", pid + ".layout.json"),
               os.path.join(outdir, "labels", pid + ".render.json")):
        if os.path.exists(p_):
            os.remove(p_)


def build_vlm_set(fams: List[str], per_family: int, base_seed: int, index_start: int, style: Style,
                  values_location: str, outdir: str, backends: List[str], dpi: int, workers: int,
                  exclude: frozenset = frozenset(), verify: bool = True, max_rounds: int = 8,
                  quiet: bool = False, other_sets: Sequence[dict] = ()) -> dict:
    """Generate per_family problems per family; drop duplicates (within the set and against
    `exclude`) and problems failing verification, and resample them from the same family until
    each family reaches its target or runs out of distinct configurations."""
    os.makedirs(outdir, exist_ok=True)
    next_idx = index_start
    jobs = []
    for fam in fams:
        for _ in range(per_family):
            jobs.append(Job(next_idx, fam, seed_for(base_seed, fam, next_idx), {}, None, None, style, vlm=values_location,
                            verify=verify))
            next_idx += 1
    kept: List[dict] = []
    log: List[str] = []
    replaced = {"duplicate": 0, "verification": 0, "generation": 0}
    reasons: Dict[str, Dict[str, int]] = {}
    pending = jobs
    for rnd in range(max_rounds + 1):
        if not pending:
            break
        if not quiet:
            print(f"round {rnd}: {len(pending)} job(s)")
        recs = _run_jobs(pending, outdir, backends, dpi, workers)
        seen = set(exclude) | {k_ for r in kept for k_ in record_keys(r)}
        short: Dict[str, int] = {}
        for rec in sorted(recs, key=lambda r: r.get("index", 0) if "error" in r else int(r["id"].split("-")[-2])):
            fam = rec.get("family")
            why = None
            if "error" in rec:
                why = "generation"
            else:
                ks = record_keys(rec)
                if ks[0] in seen or ks[1] in seen:
                    why = "duplicate"
                elif rec.get("verify") and any(rec["verify"].values()):
                    why = "verification"
                    for c, v in rec["verify"].items():
                        if v:
                            reasons.setdefault(fam, {}).setdefault(c, 0)
                            reasons[fam][c] += 1
                            log.append(f"{rec['id']}: {c}: {v}")
                else:
                    seen.update(ks)
                    kept.append(rec)
            if why:
                replaced[why] += 1
                _remove_problem_files(outdir, rec)
                short[fam] = short.get(fam, 0) + 1
        if not short or rnd == max_rounds:
            break
        excl = frozenset(seen)
        pending = []
        for fam, k in sorted(short.items()):
            for _ in range(k):
                pending.append(Job(next_idx, fam, seed_for(base_seed, fam, next_idx), {}, None, None, style,
                                   vlm=values_location, exclude=excl, verify=verify))
                next_idx += 1
    kept.sort(key=lambda r: int(r["id"].split("-")[-2]))
    counts = {f_: 0 for f_ in fams}
    for r in kept:
        counts[r["family"]] += 1
    shortfall = {f_: per_family - c for f_, c in counts.items() if c < per_family}
    with open(os.path.join(outdir, "manifest.jsonl"), "w") as fh:
        for rec in kept:
            fh.write(json.dumps(_jsonable({k: v for k, v in rec.items() if k != "verify"}), ensure_ascii=False) + "\n")
    write_vlm_dataset(kept, outdir, quiet=True)
    within, between = find_duplicates(kept, other_sets)
    extra = [f"replaced during generation: {replaced['duplicate']} duplicate(s), {replaced['verification']} "
             f"verification failure(s), {replaced['generation']} generation failure(s)"]
    if reasons:
        extra.append("verification failures that were replaced, by family: " +
                     "; ".join(f"{f_}: " + ", ".join(f"{c} {n}" for c, n in sorted(d.items())) for f_, d in sorted(reasons.items())))
    extra.append("shortfall (target not reached): " + (", ".join(f"{f_} -{n}" for f_, n in sorted(shortfall.items()))
                                                       if shortfall else "none"))
    results = {r["id"]: (r.get("verify") or {}) for r in kept}
    failed = write_verify_report(outdir, kept, results, within, between, extra) if verify else []
    with open(os.path.join(outdir, "generation_report.txt"), "w") as fh:   # survives a later --verify
        fh.write(f"{len(kept)} problems kept\n" + "\n".join(extra) + "\n")
    with open(os.path.join(outdir, "replaced_log.txt"), "w") as fh:
        fh.write("\n".join(log) + ("\n" if log else ""))
    write_review_html(outdir, kept)
    return {"kept": kept, "counts": counts, "shortfall": shortfall, "replaced": replaced, "failed": failed,
            "reasons": reasons}


def _verify_pair_worker(args):
    pairs_chunk, outdir = args
    out = []
    for pid, ro, rc, r_o, r_c in pairs_chunk:
        try:
            vp = verify_counterfactual_pair(ro, rc, outdir, res_orig=r_o, res_cf=r_c)
        except Exception as e:  # noqa: BLE001
            vp = {"pair_both_valid": f"pair verification crashed: {type(e).__name__}: {e}"}
        out.append((pid, vp))
    return out


def run_verify(dirs: List[str], workers: int = 1, quiet: bool = False) -> int:
    """Verify existing --vlm folders on their own (re-runs every check, including duplicates
    within and between the folders).  Returns the number of failed problems."""
    sets = []
    for d in dirs:
        recs = [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl")) if l.strip()]
        sets.append((d, [r for r in recs if "error" not in r]))
    total_failed = 0
    for i, (d, recs) in enumerate(sets):
        others = [r for j, (_, rs) in enumerate(sets) if j != i for r in rs]
        if not quiet:
            print(f"verifying {len(recs)} problems in {d} ...")
        results = verify_records(recs, d, workers)
        within, between = find_duplicates(recs, others)
        by_id = {r["id"]: r for r in recs}
        cf_recs = [r for r in recs if r.get("role") == "cf" and r.get("pair_id") in by_id]
        pair_results = None
        if cf_recs:
            pair_tasks = []
            for rc in cf_recs:
                pid = rc["pair_id"]
                ro = by_id[pid]
                r_o = dict(results.get(pid, {}))
                r_c = dict(results.get(rc["id"], {}))
                r_o["duplicates"] = within.get(pid) or between.get(pid)
                r_c["duplicates"] = within.get(rc["id"]) or between.get(rc["id"])
                pair_tasks.append((pid, ro, rc, r_o, r_c))
            pchunks = [pair_tasks[k:k + 25] for k in range(0, len(pair_tasks), 25)]
            pair_results = {}
            if workers > 1 and len(pchunks) > 1:
                import multiprocessing as mp
                with concurrent.futures.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                                            initializer=_worker_init, initargs=(list(_PLUGINS),)) as ex:
                    for part in ex.map(_verify_pair_worker, [(c, d) for c in pchunks]):
                        pair_results.update(dict(part))
            else:
                for c in pchunks:
                    pair_results.update(dict(_verify_pair_worker((c, d))))
        failed = write_verify_report(d, recs, results, within, between, pair_results=pair_results)
        write_review_html(d, recs)
        pairs_p = os.path.join(d, PAIRS_JSONL)
        if os.path.exists(pairs_p):
            p_entries = [json.loads(l) for l in open(pairs_p) if l.strip()]
            write_review_pairs_html(d, p_entries)
        total_failed += len(failed)
        print(open(os.path.join(d, "verify_report.txt")).read().split("\nfailed problems:")[0].rstrip())
        if failed:
            print(f"  {len(failed)} failed: " + ", ".join(failed[:10]) + (" ..." if len(failed) > 10 else ""))
    return total_failed


# ---- developer harness for solvers ---------------------------------------------
def solver_test(fams: List[str], n: int, seed: int = 7, values_location: str = "image", verbose: bool = True) -> bool:
    """Generate n --vlm problems per family in memory and compare each family's independent solver
    with the stored answer.  Prints mismatches / unsolvable cases."""
    style = Style().updated(degree="symbol")
    all_ok = True
    for fam in fams:
        ok = bad = uns = err = 0
        notes = []
        for i in range(n):
            job = Job(i, fam, seed_for(seed, fam, i), {}, None, None, style, vlm=values_location)
            try:
                prob, dl, _ = _prepare_vlm(job)
            except Exception:  # noqa: BLE001 -- generation failures are not the solver's problem
                continue
            item = prob.vlm[0]
            rec_ = label_record(dl, style.dpi)
            view = build_solver_view(prob, rec_, item["problem"], getattr(prob, "stated_for_vlm", []))
            r = check_solvable(prob, view, prob.answer.value)
            if r is None:
                ok += 1
            else:
                if "not solvable" in r:
                    uns += 1
                elif "solver error" in r or "no independent solver" in r:
                    err += 1
                else:
                    bad += 1
                notes.append(f"{prob.id} params={json.dumps({k: v for k, v in prob.params.items()}, default=str)[:200]}: {r}")
        all_ok &= not (bad or uns or err)
        print(f"  {fam:24s} solved {ok:4d}  mismatch {bad:3d}  unsolvable {uns:3d}  error {err:3d}")
        if verbose:
            for x in notes[:8]:
                print("      - " + x)
    return all_ok


def estimate_configs(fams: List[str], n: int, workers: int = 1) -> Dict[str, Tuple[int, float, bool]]:
    """Distinct configurations per family, estimated from n samples with the --vlm filters:
    observed distinct, Chao1 estimate, and whether the sample looks saturated."""
    args = [(f_, n) for f_ in fams]
    out = {}
    if workers > 1:
        import multiprocessing as mp
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                                    initializer=_worker_init, initargs=(list(_PLUGINS),)) as ex:
            for f_, r in zip(fams, ex.map(_estimate_one, args)):
                out[f_] = r
    else:
        for a in args:
            out[a[0]] = _estimate_one(a)
    return out


def _estimate_one(args) -> Tuple[int, float, bool]:
    fam, n = args
    style = Style().updated(degree="symbol")
    from collections import Counter
    cnt: Counter = Counter()
    for i in range(n):
        try:
            prob, _ = generate_problem(fam, seed_for(99, fam, i), {}, style)
            if answer_spec(prob)[2] == "approx":
                continue
            cnt[problem_key(fam, prob.params)] += 1
        except Exception:  # noqa: BLE001
            continue
    s_obs = len(cnt)
    f1 = sum(1 for v in cnt.values() if v == 1)
    f2 = sum(1 for v in cnt.values() if v == 2)
    chao1 = s_obs + (f1 * f1 / (2 * f2) if f2 else f1 * (f1 - 1) / 2)
    return s_obs, chao1, f1 == 0



# =============================================================================
# 13d. Independent solvers: triangles
# =============================================================================
# Independent solvers for the triangle angle families (dataset verification, section 13c).
#
#     langley, triangle_exterior, isosceles_chain, triangle_bisectors, two_cevians, triangle_centers
#
# Each solver sees only a SolverView: the values drawn in the image (view.givens), the sentences of
# the prompt, the visible structure of the figure (points, segments, collinear groups, ticks, right
# angles) and the categorical problem type.  It never touches the figure's coordinates, the numeric
# parameters, the stored answer or the solution text.
#
# Two independent routes are used:
#   * angle algebra (triangle_exterior, isosceles_chain): every angle is written as a linear form in
#     one unknown and the theorems (angle sum, angles on a line, isosceles base angles, exterior angle)
#     give the equation;
#   * fresh construction (the rest): a triangle is rebuilt from the drawn angles alone with its own
#     small vector code (B = (0, 0), C = (1, 0)), the centre / cevian / bisector points are
#     constructed from their defining property, and the asked angle is measured.  When the drawn
#     values leave a degree of freedom (e.g. only ∠A is given), the construction is repeated for
#     several admissible choices and the answer must not depend on the choice; otherwise the problem
#     is reported as not solvable.
#
# Load with:  python math_simulator.py --plugin parts/solve_triangles.py --solver-test --family ...
import math
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple


Pt = Tuple[float, float]
EPS_INV = 1e-7          # an answer that changes by more than this with a free choice is not determined


# =============================================================================
# tiny independent plane geometry
# =============================================================================
def _sub(a: Pt, b: Pt) -> Pt:
    return (a[0] - b[0], a[1] - b[1])


def _stri_add(a: Pt, b: Pt) -> Pt:
    return (a[0] + b[0], a[1] + b[1])


def _mul(a: Pt, k: float) -> Pt:
    return (a[0] * k, a[1] * k)


def _cross(a: Pt, b: Pt) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _unit(a: Pt) -> Pt:
    n = math.hypot(*a)
    if n < 1e-15:
        raise Unsolvable("degenerate construction (zero-length direction)")
    return (a[0] / n, a[1] / n)


def _dir(deg: float) -> Pt:
    r = math.radians(deg)
    return (math.cos(r), math.sin(r))


def _meet(p: Pt, d: Pt, q: Pt, e: Pt) -> Pt:
    """Intersection of the lines p + t·d and q + s·e."""
    den = _cross(d, e)
    if abs(den) < 1e-14:
        raise Unsolvable("construction lines are parallel")
    t = _cross(_sub(q, p), e) / den
    return _stri_add(p, _mul(d, t))


def _angle_at(p: Pt, v: Pt, q: Pt) -> float:
    a, b = _sub(p, v), _sub(q, v)
    return math.degrees(math.atan2(abs(_cross(a, b)), a[0] * b[0] + a[1] * b[1]))


def _stri_triangle(B: float, C: float) -> Dict[str, Pt]:
    """Triangle with base angles B (at B = (0,0)) and C (at C = (1,0)); A above BC."""
    if not (B > 0 and C > 0 and B + C < 180):
        raise Unsolvable(f"the drawn angles do not form a triangle (B = {B:g}, C = {C:g})")
    pB, pC = (0.0, 0.0), (1.0, 0.0)
    pA = _meet(pB, _dir(B), pC, _dir(180 - C))
    return {"A": pA, "B": pB, "C": pC}


def _bis_int(pts: Dict[str, Pt], v: str, a: str, b: str) -> Pt:
    """Direction of the internal bisector at v of the angle between rays va and vb."""
    return _stri_add(_unit(_sub(pts[a], pts[v])), _unit(_sub(pts[b], pts[v])))


def _bis_dirs(d1: Pt, d2: Pt) -> Pt:
    return _stri_add(_unit(d1), _unit(d2))


def _measure(pts: Dict[str, Pt], g: GivenInfo) -> float:
    if g.kind != "angle" or len(g.ids) != 3:
        raise Unsolvable(f"the asked element {g.name or g.ids} is not an angle")
    for k in g.ids:
        if k not in pts:
            raise Unsolvable(f"the asked angle uses point {k}, which the construction does not determine")
    a = _angle_at(pts[g.ids[0]], pts[g.ids[1]], pts[g.ids[2]])
    return 360.0 - a if g.reflex else a


def _answer(view: SolverView, pts: Dict[str, Pt], unk: GivenInfo) -> float:
    """Measure the asked angle on a rebuilt figure, after confirming that every drawn / stated
    numeric angle whose points the construction determines has exactly its labelled value (so a
    label that the solver misread, or that contradicts the others, can never yield an answer)."""
    for g in view.givens:
        if g.kind != "angle" or len(g.ids) != 3 or g.value is None or not all(k in pts for k in g.ids):
            continue
        got = _measure(pts, g)
        if abs(got - g.value) > 1e-6:
            raise Unsolvable(f"the rebuilt figure gives {g.name} = {got:.6g}, but it is labelled {g.text!r}")
    return _measure(pts, unk)


def _invariant(fn: Callable[[float], float], ts: Sequence[float], what: str) -> float:
    """fn evaluated for several admissible free choices; the answer must not depend on them."""
    vals = []
    for t in ts:
        try:
            vals.append(fn(t))
        except Unsolvable:
            continue
    if len(vals) < 2:
        # a single admissible choice cannot show that the answer is independent of the choice
        raise Unsolvable(f"fewer than two admissible constructions for {what}; independence not shown")
    if max(vals) - min(vals) > EPS_INV * max(1.0, abs(vals[0])):
        raise Unsolvable(f"the answer depends on {what}, which is neither drawn nor stated "
                         f"(range {min(vals):.6g}..{max(vals):.6g})")
    return vals[len(vals) // 2]


def _bisect_root(g: Callable[[float], float], lo: float, hi: float, what: str, n: int = 400) -> float:
    """Root of g on (lo, hi) by scanning for a sign change, then bisection."""
    xs = [lo + (hi - lo) * i / n for i in range(n + 1)]
    prev_x, prev_v = None, None
    roots = []
    for x in xs:
        try:
            v = g(x)
        except Unsolvable:
            prev_x, prev_v = None, None
            continue
        if v == 0:
            roots.append(x)                  # exact root on the grid: record it, restart the scan
            prev_x, prev_v = None, None
            continue
        if prev_v is not None and (prev_v < 0) != (v < 0):
            a, b, fa = prev_x, x, prev_v
            for _ in range(200):
                m = (a + b) / 2
                fm = g(m)
                if (fm < 0) == (fa < 0):
                    a, fa = m, fm
                else:
                    b = m
            roots.append((a + b) / 2)
        prev_x, prev_v = x, v
    roots = sorted(set(round(r, 9) for r in roots))
    if not roots:
        raise Unsolvable(f"no value of {what} reproduces the drawn angle")
    if len(roots) > 1:
        raise Unsolvable(f"{what} is not unique: {roots}")
    return roots[0]


# =============================================================================
# reading the view
# =============================================================================
def _stri_num(view: SolverView, p: str, v: str, q: str) -> Optional[float]:
    g = view.angle(p, v, q)
    if g is None:
        return None
    if g.value is None:
        raise Unsolvable(f"{g.name} is drawn as an expression {g.text!r}, a number was expected")
    return 360.0 - g.value if g.reflex else g.value


def _need(view: SolverView, p: str, v: str, q: str, why: str = "") -> float:
    val = _stri_num(view, p, v, q)
    if val is None:
        raise Unsolvable(f"∠{view.points.get(p, p)}{view.points.get(v, v)}{view.points.get(q, q)} is "
                         f"neither drawn nor stated" + (f" ({why})" if why else ""))
    return val


def _unknown(view: SolverView) -> GivenInfo:
    if view.unknown is None:
        raise Unsolvable("no element is labelled with the unknown")
    return view.unknown


def _cond_text(view: SolverView) -> str:
    return " ".join(view.conditions)


def _letter_to_id(view: SolverView) -> Dict[str, str]:
    return {lt: pid for pid, lt in view.points.items() if lt}


def _stri_collinear(view: SolverView, *ids: str) -> bool:
    s = set(ids)
    return any(s <= set(g) for g in view.lines)


def _stated_order(view: SolverView) -> List[List[str]]:
    """Point orders from sentences 'P, Q, R lie on a straight line.' (ids)."""
    l2i = _letter_to_id(view)
    out = []
    for c in view.conditions:
        m = re.match(r"^((?:[A-Z]\w*,\s*)+[A-Z]\w*) lie on a straight line", c)
        if m:
            out.append([l2i.get(t.strip(), t.strip()) for t in m.group(1).split(",")])
    return out


# =============================================================================
# langley
# =============================================================================
@register_solver("langley")
def solve_langley(view: SolverView) -> float:
    """Isosceles-type triangle ABC with cevians BE (E on AC) and CF (F on AB): the four angles the
    cevians make at B and C fix the triangle; rebuild it and measure the asked angle at E or F."""
    unk = _unknown(view)
    b1, b2 = _stri_num(view, "C", "B", "E"), _stri_num(view, "E", "B", "A")
    c1, c2 = _stri_num(view, "B", "C", "F"), _stri_num(view, "F", "C", "A")
    apex = _stri_num(view, "B", "A", "C")
    if not (_stri_collinear(view, "A", "E", "C") and _stri_collinear(view, "A", "F", "B")):
        raise Unsolvable("the figure does not show E on AC and F on AB")
    tAB = [t[2] for t in view.ticks if {t[0], t[1]} == {"A", "B"}]
    tAC = [t[2] for t in view.ticks if {t[0], t[1]} == {"A", "C"}]
    isosceles = bool(tAB) and tAB == tAC          # same tick marks on AB and AC: AB = AC
    B = b1 + b2 if b1 is not None and b2 is not None else None
    C = c1 + c2 if c1 is not None and c2 is not None else None
    if B is None and C is not None and apex is not None:
        B = 180 - apex - C
    if C is None and B is not None and apex is not None:
        C = 180 - apex - B
    if isosceles:
        if B is None and C is not None:
            B = C
        if C is None and B is not None:
            C = B
        if B is None and C is None and apex is not None:
            B = C = (180 - apex) / 2
    if B is None or C is None:
        raise Unsolvable("the angles at B and C are not determined by the drawn values")
    if b1 is None and b2 is not None:
        b1 = B - b2
    if c1 is None and c2 is not None:
        c1 = C - c2
    if b1 is None or c1 is None:
        raise Unsolvable("the directions of the cevians BE / CF are not determined")
    if apex is not None and abs(apex + B + C - 180) > 1e-9:
        raise Unsolvable(f"drawn angles are inconsistent: A + B + C = {apex + B + C:g}")
    if isosceles and abs(B - C) > 1e-9:
        raise Unsolvable(f"AB = AC is marked but the drawn angles give B = {B:g}, C = {C:g}")
    pts = _stri_triangle(B, C)
    pts["E"] = _meet(pts["B"], _dir(b1), pts["A"], _sub(pts["C"], pts["A"]))
    pts["F"] = _meet(pts["C"], _dir(180 - c1), pts["A"], _sub(pts["B"], pts["A"]))
    return _answer(view, pts, unk)


# =============================================================================
# triangle_exterior: linear forms a·x + b
# =============================================================================
Form = Tuple[float, float]


def _form_of(g: GivenInfo) -> Form:
    if g.expr is not None:
        return (float(g.expr[0]), float(g.expr[1]))
    if g.value is None:
        raise Unsolvable(f"{g.name}: label {g.text!r} has no value")
    return (0.0, 360.0 - g.value if g.reflex else float(g.value))


@register_solver("triangle_exterior")
def solve_triangle_exterior(view: SolverView) -> float:
    """Interior angles of ABC from the drawn labels (directly, or as 180° minus an exterior angle
    on a straight line through a side); their sum is 180°, which is one linear equation in x."""
    tri = ("A", "B", "C")
    labelled: List[Tuple[GivenInfo, Form]] = [(g, _form_of(g)) for g in view.givens if g.kind == "angle"]
    if view.unknown is not None:
        if view.unknown.kind != "angle":
            raise Unsolvable("the unknown is not an angle")
        labelled.append((view.unknown, (1.0, 0.0)))
    orders = _stated_order(view)
    interior: Dict[str, Form] = {}
    for g, fm in labelled:
        p, v, q = g.ids
        if v not in tri:
            raise Unsolvable(f"label at {g.name} is not at a vertex of the triangle")
        others = [t for t in tri if t != v]
        if {p, q} == set(others):
            new = fm
        else:
            # exterior angle: one arm along a side, the other along the extension of the other side
            arm = p if p in others else q if q in others else None
            ext = q if arm == p else p
            if arm is None or ext in tri:
                raise Unsolvable(f"cannot interpret {g.name}")
            w = [t for t in others if t != arm][0]
            if not _stri_collinear(view, v, w, ext):
                raise Unsolvable(f"{g.name}: {view.points[ext]} is not shown on line {view.points[v]}{view.points[w]}")
            for od in orders:            # a stated order must put ext beyond v (not between v and w)
                if v in od and w in od and ext in od:
                    iv, iw, ie = od.index(v), od.index(w), od.index(ext)
                    if min(iv, iw) < ie < max(iv, iw):
                        raise Unsolvable(f"{g.name} is not an exterior angle in the stated order")
            new = (-fm[0], 180.0 - fm[1])
        if v in interior and (abs(interior[v][0] - new[0]) > 1e-9 or abs(interior[v][1] - new[1]) > 1e-9):
            raise Unsolvable(f"two different labels determine the angle at {view.points[v]}")
        interior[v] = new
    missing = [t for t in tri if t not in interior]
    if missing:
        raise Unsolvable("no label determines the angle at " + ", ".join(view.points[t] for t in missing))
    a = sum(interior[t][0] for t in tri)
    b = sum(interior[t][1] for t in tri)
    if abs(a) < 1e-12:
        raise Unsolvable("the angle sum does not involve x")
    x = (180.0 - b) / a
    for t in tri:
        if not 0 < interior[t][0] * x + interior[t][1] < 180:
            raise Unsolvable(f"x = {x:g} gives an impossible angle at {view.points[t]}")
    return x


# =============================================================================
# isosceles_chain: every angle as a linear form in θ = ∠A
# =============================================================================
def _stri_chain(view: SolverView) -> List[str]:
    adj: Dict[str, List[str]] = {}
    for a, b, _ in view.ticks:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    ends = [k for k, v in adj.items() if len(v) == 1]
    if "A" not in adj or len(adj["A"]) != 1 or any(len(v) > 2 for v in adj.values()) or len(ends) != 2:
        raise Unsolvable("the tick marks do not form one chain of equal segments starting at A")
    path, prev = ["A"], None
    while True:
        nxt = [k for k in adj[path[-1]] if k != prev]
        if not nxt:
            break
        prev = path[-1]
        path.append(nxt[0])
    if len(path) != len(adj):
        raise Unsolvable("the tick marks do not form one chain")
    return path


@register_solver("isosceles_chain")
def solve_isosceles_chain(view: SolverView) -> float:
    """OQ1 = Q1Q2 = Q2Q3 = ... zig-zag between two rays from A, with θ = ∠A.  Triangle
    Q(k-1)Q(k)Q(k+1) is isosceles with apex Q(k); its base angles β_k satisfy β_1 = θ and
    β_(k+1) = θ + β_k (exterior angle of △A Q(k) Q(k+1)), so β_k = kθ and the apex angle is
    180° − 2kθ.  Every drawn angle and every equal-sides statement is a linear equation in θ."""
    Q = _stri_chain(view)
    m = len(Q) - 1
    idx = {pid: k for k, pid in enumerate(Q)}
    ray_pts: List[set] = [set(), set()]          # ray 0 holds Q1, Q3, ...; ray 1 holds Q2, Q4, ...
    for r in (0, 1):
        anchor = Q[1 + r] if 1 + r <= m else None
        if anchor is None:
            continue
        ray_pts[r] = {anchor} | {Q[k] for k in range(1 + r, m + 1, 2)}
        for grp in view.lines:
            if "A" in grp and anchor in grp:
                ray_pts[r] |= set(grp) - {"A"}
    if ray_pts[0] & ray_pts[1]:
        raise Unsolvable("the two rays share a point")

    def ray_of(pid: str) -> Optional[int]:
        for r in (0, 1):
            if pid in ray_pts[r]:
                return r
        return None

    def pos(pid: str) -> float:
        if pid == "A":
            return 0.0
        return float(idx[pid]) if pid in idx else float("inf")   # unlabelled ray ends lie beyond the chain

    def form(p: str, v: str, q: str) -> Form:
        if v == "A":
            rp, rq = ray_of(p), ray_of(q)
            if rp is None or rq is None:
                raise Unsolvable(f"angle at A between {p} and {q}: point not on a ray")
            return (1.0, 0.0) if rp != rq else (0.0, 0.0)
        if v not in idx:
            raise Unsolvable(f"angle vertex {v} is not a chain point")
        k = idx[v]
        rv = ray_of(v)

        def cls(t: str) -> str:
            if k >= 1 and t == Q[k - 1]:
                return "prev"
            if k + 1 <= m and t == Q[k + 1]:
                return "next"
            if t == "A" or ray_of(t) == rv:
                return "near" if pos(t) < k else "far"
            raise Unsolvable(f"angle at {v} towards {t}: not along a drawn segment of the chain")
        pair = frozenset((cls(p), cls(q)))
        table = {
            frozenset(("prev", "next")): (-2.0 * k, 180.0),
            frozenset(("prev", "near")): (k - 1.0, 0.0),
            frozenset(("next", "near")): (-(k + 1.0), 180.0),
            frozenset(("next", "far")): (k + 1.0, 0.0),
            frozenset(("prev", "far")): (-(k - 1.0), 180.0),
            frozenset(("near", "far")): (0.0, 180.0),
        }
        if pair not in table:
            raise Unsolvable(f"cannot express the angle at {v}")
        return table[pair]

    eqs: List[Tuple[float, float, float]] = []       # a·θ + b = c
    for g in view.givens:
        if g.kind != "angle":
            continue
        if g.value is None:
            raise Unsolvable(f"{g.name} is an expression")
        a, b = form(*g.ids)
        val = 360.0 - g.value if g.reflex else g.value
        eqs.append((a, b, val))
    l2i = _letter_to_id(view)
    for c in view.conditions:
        for mm in re.finditer(r"\b([A-Z])([A-Z]) = ([A-Z])([A-Z])\b", c):
            s1 = (l2i.get(mm.group(1)), l2i.get(mm.group(2)))
            s2 = (l2i.get(mm.group(3)), l2i.get(mm.group(4)))
            common = set(s1) & set(s2)
            if len(common) != 1:
                continue
            x_ = common.pop()
            y_ = s1[0] if s1[1] == x_ else s1[1]
            z_ = s2[0] if s2[1] == x_ else s2[1]
            # isosceles triangle XYZ with XY = XZ: ∠XYZ = ∠XZY
            f1, f2 = form(x_, y_, z_), form(x_, z_, y_)
            eqs.append((f1[0] - f2[0], f1[1] - f2[1], 0.0))
    eqs = [e for e in eqs if abs(e[0]) > 1e-12 or abs(e[1] - e[2]) > 1e-9]
    if not eqs:
        raise Unsolvable("no drawn angle or stated equality fixes the angle at A")
    solving = [e for e in eqs if abs(e[0]) > 1e-12]
    if not solving:
        raise Unsolvable("the drawn information is inconsistent")
    a, b, c = solving[0]
    th = (c - b) / a
    for a2, b2, c2 in eqs:
        if abs(a2 * th + b2 - c2) > 1e-7:
            raise Unsolvable("the drawn angles / statements are inconsistent")
    if not 0 < th < 90:
        raise Unsolvable(f"θ = {th:g} is not a valid angle")
    unk = _unknown(view)
    if unk.kind != "angle":
        raise Unsolvable("the unknown is not an angle")
    fa, fb = form(*unk.ids)
    x = fa * th + fb
    return 360.0 - x if unk.reflex else x


# =============================================================================
# triangle_bisectors: rebuild the triangle and the bisector intersection
# =============================================================================
def _bisector_point(pts: Dict[str, Pt], mode: str) -> Tuple[str, Pt]:
    A, B, C = pts["A"], pts["B"], pts["C"]
    if mode == "incenter":
        return "I", _meet(B, _bis_int(pts, "B", "A", "C"), C, _bis_int(pts, "C", "A", "B"))
    if mode == "excenter":
        # exterior angle at B: between BC and the extension of AB beyond B; likewise at C
        dB = _bis_dirs(_sub(C, B), _sub(B, A))
        dC = _bis_dirs(_sub(B, C), _sub(C, A))
        return "J", _meet(B, dB, C, dC)
    if mode == "mixed":
        # internal bisector of ∠ABC; bisector of ∠ACD with D on BC extended beyond C
        dC = _bis_dirs(_sub(C, B), _sub(A, C))
        return "K", _meet(B, _bis_int(pts, "B", "A", "C"), C, dC)
    raise Unsolvable(f"unknown bisector configuration {mode}")


@register_solver("triangle_bisectors")
def solve_triangle_bisectors(view: SolverView) -> float:
    unk = _unknown(view)
    cond = _cond_text(view)
    if "bisect" not in cond:
        raise Unsolvable("the prompt does not say which lines are angle bisectors")
    if "exterior angles at" in cond:
        mode = "excenter"
    elif re.search(r"bisects ∠\w+; \w+ bisects ∠", cond) and "J" not in view.points and "K" in view.points:
        mode = "mixed"
    else:
        mode = "incenter"
    if view.kind.get("mode") in ("incenter", "excenter", "mixed", "reverse"):
        km = "incenter" if view.kind["mode"] == "reverse" else view.kind["mode"]
        if km != mode:
            raise Unsolvable(f"the stated bisectors ({mode}) do not match the problem type ({km})")
    ctr = {"incenter": "I", "excenter": "J", "mixed": "K"}[mode]
    if mode == "excenter" and not (_stri_collinear(view, "A", "B", "D") and _stri_collinear(view, "A", "C", "E")):
        raise Unsolvable("the figure does not show the extensions of AB and AC")
    if mode == "mixed" and not _stri_collinear(view, "B", "C", "D"):
        raise Unsolvable("the figure does not show BC extended to D")
    A = _stri_num(view, "B", "A", "C")
    half_b = half_c = None
    if mode == "incenter":
        # ∠ABI = ∠IBC = ½∠B and ∠ACI = ∠ICB = ½∠C only for the incentre; at J or K a drawn
        # ∠ABJ / ∠ACK is not a half angle -- such labels are still checked against the rebuilt figure
        half_b = _stri_num(view, "A", "B", ctr)
        half_b = half_b if half_b is not None else _stri_num(view, ctr, "B", "C")
        half_c = _stri_num(view, "A", "C", ctr)
        half_c = half_c if half_c is not None else _stri_num(view, ctr, "C", "B")
    at_ctr = _stri_num(view, "B", ctr, "C")

    def build(Aa: float, Bb: float) -> Dict[str, Pt]:
        pts = _stri_triangle(Bb, 180 - Aa - Bb)
        name, P = _bisector_point(pts, mode)
        pts[name] = P
        return pts

    if half_b is not None and half_c is not None:
        Bb, Cc = 2 * half_b, 2 * half_c
        if A is not None and abs(A + Bb + Cc - 180) > 1e-9:
            raise Unsolvable("drawn angles are inconsistent")
        return _answer(view, build(180 - Bb - Cc, Bb), unk)
    if A is not None:
        if not 0 < A < 180:
            raise Unsolvable("∠A is not a valid angle")
        return _invariant(lambda t: _answer(view, build(A, t * (180 - A)), unk), (0.2, 0.35, 0.5, 0.65, 0.8),
                          "how ∠B and ∠C split the remaining angle")
    if at_ctr is not None:
        # reverse: find ∠A (with an arbitrary split of B and C) that reproduces the drawn angle
        def solve_for(t: float) -> float:
            def g(a: float) -> float:
                p = build(a, t * (180 - a))
                return _angle_at(p["B"], p[ctr], p["C"]) - at_ctr
            Aa = _bisect_root(g, 0.5, 179.5, "∠A")
            return _answer(view, build(Aa, t * (180 - Aa)), unk)
        return _invariant(solve_for, (0.3, 0.5, 0.7), "how ∠B and ∠C split the remaining angle")
    raise Unsolvable("neither ∠A, the half angles nor the angle at the bisector point is drawn")


# =============================================================================
# two_cevians
# =============================================================================
@register_solver("two_cevians")
def solve_two_cevians(view: SolverView) -> float:
    unk = _unknown(view)
    if "D" in view.points and "E" in view.points:
        # BD (D on AC) and CE (E on AB) meet at P
        if not (_stri_collinear(view, "A", "D", "C") and _stri_collinear(view, "A", "E", "B")
                and _stri_collinear(view, "B", "P", "D") and _stri_collinear(view, "C", "P", "E")):
            raise Unsolvable("the figure does not show D on AC, E on AB and P = BD ∩ CE")
        A = _stri_num(view, "B", "A", "C")
        abd, ace = _stri_num(view, "A", "B", "D"), _stri_num(view, "A", "C", "E")
        dbc, ecb = _stri_num(view, "D", "B", "C"), _stri_num(view, "E", "C", "B")
        Bt, Ct = _stri_num(view, "A", "B", "C"), _stri_num(view, "A", "C", "B")

        def build(Bb: float, Cc: float, u: float, w: float) -> Dict[str, Pt]:
            # u = ∠DBC, w = ∠ECB
            if not (0 < u < Bb and 0 < w < Cc):
                raise Unsolvable("cevian outside the angle")
            pts = _stri_triangle(Bb, Cc)
            pts["D"] = _meet(pts["B"], _dir(u), pts["A"], _sub(pts["C"], pts["A"]))
            pts["E"] = _meet(pts["C"], _dir(180 - w), pts["A"], _sub(pts["B"], pts["A"]))
            pts["P"] = _meet(pts["B"], _dir(u), pts["C"], _dir(180 - w))
            return pts

        if dbc is not None and ecb is not None:
            # only the angles at the base are drawn: the triangle above them is free
            def f(t: float) -> float:
                if Bt is not None and Ct is not None:
                    Bb, Cc = Bt, Ct
                else:
                    room = 180 - dbc - ecb
                    Bb, Cc = dbc + t * room * 0.6, ecb + (1 - t) * room * 0.6
                return _answer(view, build(Bb, Cc, dbc, ecb), unk)
            return _invariant(f, (0.2, 0.4, 0.6, 0.8), "the shape of triangle ABC")
        if A is not None and abd is not None and ace is not None:
            def g(t: float) -> float:
                room = 180 - A - abd - ace           # B = abd + s, C = ace + (room − s)
                if room <= 0:
                    raise Unsolvable("drawn angles leave no room for ∠DBC, ∠ECB")
                s = t * room
                Bb, Cc = abd + s, ace + room - s
                return _answer(view, build(Bb, Cc, Bb - abd, Cc - ace), unk)
            return _invariant(g, (0.2, 0.35, 0.5, 0.65, 0.8), "how ∠B and ∠C split")
        raise Unsolvable("the drawn angles do not fix the directions of BD and CE")
    # point P inside ABC joined to the three vertices: four base angles drawn
    pbc, pba = _stri_num(view, "C", "B", "P"), _stri_num(view, "P", "B", "A")
    pcb, pca = _stri_num(view, "B", "C", "P"), _stri_num(view, "P", "C", "A")
    A = _stri_num(view, "B", "A", "C")
    if not any({a, b} == {"A", "P"} for a, b in view.segments):
        raise Unsolvable("AP is not drawn")
    if None in (pbc, pcb):
        raise Unsolvable("∠PBC or ∠PCB is not drawn")
    if (pba is None) != (pca is None) and A is not None:
        # angle sum: ∠ABP + ∠ACP = 180° − ∠A − ∠PBC − ∠PCB
        rest = 180 - A - pbc - pcb
        if pba is None:
            pba = rest - pca
        else:
            pca = rest - pba
    if pba is None or pca is None:
        raise Unsolvable("triangle ABC not determined (∠ABP / ∠ACP not drawn and not derivable)")
    pts = _stri_triangle(pbc + pba, pcb + pca)
    pts["P"] = _meet(pts["B"], _dir(pbc), pts["C"], _dir(180 - pcb))
    if A is not None and abs(_angle_at(pts["B"], pts["A"], pts["C"]) - A) > 1e-7:
        raise Unsolvable("drawn ∠A disagrees with the other angles")
    return _answer(view, pts, unk)


# =============================================================================
# triangle_centers
# =============================================================================
def _circumcentre(pts: Dict[str, Pt]) -> Pt:
    A, B, C = pts["A"], pts["B"], pts["C"]
    mAB, mBC = _mul(_stri_add(A, B), 0.5), _mul(_stri_add(B, C), 0.5)
    nAB, nBC = (-(B[1] - A[1]), B[0] - A[0]), (-(C[1] - B[1]), C[0] - B[0])
    return _meet(mAB, nAB, mBC, nBC)


def _orthocentre(pts: Dict[str, Pt]) -> Pt:
    A, B, C = pts["A"], pts["B"], pts["C"]
    # altitude from B is perpendicular to AC, from C perpendicular to AB
    dB = (-(C[1] - A[1]), C[0] - A[0])
    dC = (-(B[1] - A[1]), B[0] - A[0])
    return _meet(B, dB, C, dC)


@register_solver("triangle_centers")
def solve_triangle_centers(view: SolverView) -> float:
    unk = _unknown(view)
    cond = _cond_text(view)
    if "O" in view.points and view.points["O"]:
        if not ("centre" in cond or "circumcentre" in cond or "center" in cond):
            raise Unsolvable("the prompt does not say O is the centre")
        centre, ctr = "O", _circumcentre
    elif "H" in view.points:
        if "⊥" not in cond:
            raise Unsolvable("the prompt does not say BE, CF are altitudes")
        centre, ctr = "H", _orthocentre
    else:
        raise Unsolvable("no circumcentre or orthocentre in the figure")
    ob = view.kind.get("obtuse")             # which vertex the figure shows obtuse (visible shape)
    if ob not in ("no", "A", "B", "C"):
        raise Unsolvable("the problem type does not record which angle the figure shows obtuse")

    def build(Aa: float, Bb: float) -> Dict[str, Pt]:
        Cc = 180 - Aa - Bb
        ang = {"A": Aa, "B": Bb, "C": Cc}
        shown = [k for k in "ABC" if ang[k] > 90]
        if shown != ([] if ob == "no" else [ob]):
            raise Unsolvable("triangle shape not as drawn")
        pts = _stri_triangle(Bb, Cc)
        pts[centre] = ctr(pts)
        return pts

    def splits(Aa: float) -> List[float]:
        """admissible B values (as drawn: which angle is obtuse) for a given A."""
        rest = 180 - Aa
        if ob == "no":
            lo, hi = max(0.0, 90 - Aa), min(90.0, rest)
        elif ob == "A":
            lo, hi = 0.0, rest
        elif ob == "B":
            lo, hi = 90.0, rest
        else:                                     # C obtuse: B < rest − 90
            lo, hi = 0.0, rest - 90
        if hi - lo <= 1e-9:
            raise Unsolvable(f"no triangle with ∠A = {Aa:g} has the drawn shape")
        return [lo + (hi - lo) * t for t in (0.2, 0.35, 0.5, 0.65, 0.8)]

    A = _stri_num(view, "B", "A", "C")
    if A is not None:
        return _invariant(lambda Bb: _answer(view, build(A, Bb), unk), splits(A), "∠B and ∠C")
    gc = _stri_num(view, "B", centre, "C")
    if gc is not None:
        def solve_for(t: float) -> float:
            def g(a: float) -> float:
                ss = splits(a)
                Bb = ss[0] + (ss[-1] - ss[0]) * t
                p = build(a, Bb)
                return _angle_at(p["B"], p[centre], p["C"]) - gc
            Aa = _bisect_root(g, 0.5, 179.5, "∠A")
            ss = splits(Aa)
            return _answer(view, build(Aa, ss[0] + (ss[-1] - ss[0]) * t), unk)
        return _invariant(solve_for, (0.0, 0.5, 1.0), "∠B and ∠C")
    raise Unsolvable("neither ∠A nor the angle at the centre is drawn")


# =============================================================================
# 13e. Independent solvers: altitude/bisector, lines, polygons
# =============================================================================
# Independent solvers for the lines-and-angles and polygon families (dataset verification).
#
# Each solver sees only a SolverView: the values drawn in the image (view.givens), the prompt's
# sentences (conditions / question), the figure's structure (which points, segments, collinear
# groups and marks exist) and the categorical problem type (view.kind).  It never sees coordinates,
# numeric parameters, the stored answer or the solution text.  Every answer is re-derived here from
# the angle theorems.
#
# Load with:  ./.env/bin/python math_simulator.py --plugin parts/solve_lines_polys.py --solver-test \
#                 --family altitude_bisector,parallel_transversal,angles_at_point,regular_polygon,\
#                          polygon_equilateral,two_polygons --seeds 200
import re
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
_POLY_WORDS = {"triangle": 3, "quadrilateral": 4, "square": 4, "pentagon": 5, "hexagon": 6,
               "heptagon": 7, "octagon": 8, "nonagon": 9, "decagon": 10, "hendecagon": 11,
               "undecagon": 11, "dodecagon": 12}
_POLY_RE = re.compile(r"\b(equilateral triangle|" + "|".join(sorted(_POLY_WORDS, key=len, reverse=True)) + r")(s?)\b")


def _norm_id(i: str) -> str:
    """Point id without the 'unnamed' underscore prefix ('_G' -> 'G')."""
    return i[1:] if i.startswith("_") and len(i) == 2 else i


def _letter_map(view: SolverView) -> Dict[str, str]:
    """displayed letter -> point id (lettered points only)."""
    out = {}
    for pid, let in view.points.items():
        if let:
            out[let] = pid
    return out


def _target_angle(view: SolverView) -> Tuple[str, str, str]:
    """(p, v, q) of the asked angle: the angle labelled with the unknown symbol, or the angle the
    question names ('Find ∠ABC')."""
    if view.unknown is not None:
        if view.unknown.kind != "angle" or len(view.unknown.ids) != 3:
            raise Unsolvable(f"unknown is not an angle: {view.unknown}")
        return tuple(view.unknown.ids)
    m = re.search(r"∠\s*([A-Z])([A-Z])([A-Z])", view.question)
    if not m:
        raise Unsolvable(f"no unknown drawn and the question names no angle: {view.question!r}")
    lm = _letter_map(view)
    try:
        return lm[m.group(1)], lm[m.group(2)], lm[m.group(3)]
    except KeyError as e:
        raise Unsolvable(f"question names an angle with a letter not in the figure: {e}")


def _same_angle(a: Sequence[str], b: Sequence[str]) -> bool:
    return a[1] == b[1] and {a[0], a[2]} == {b[0], b[2]}


def _angle_givens(view: SolverView) -> List[GivenInfo]:
    return [g for g in view.givens if g.kind == "angle" and len(g.ids) == 3]


def _numeric_angle_at(view: SolverView, v: str) -> List[GivenInfo]:
    return [g for g in _angle_givens(view) if g.ids[1] == v and g.value is not None]


def _lin(g: GivenInfo) -> Tuple[float, float]:
    """(a, b) for a·x + b (a = 0 for a plain number)."""
    if g.expr is not None:
        return float(g.expr[0]), float(g.expr[1])
    if g.value is None:
        raise Unsolvable(f"given {g.text!r} has neither a value nor an expression")
    return 0.0, float(g.value)


def _solve_linear(terms: List[Tuple[float, float, float]], rhs: float) -> float:
    """Solve sum(c_i · (a_i x + b_i)) = rhs for x; terms are (c, a, b)."""
    A = sum(c * a for c, a, _ in terms)
    B = sum(c * b for c, _, b in terms)
    if abs(A) < 1e-12:
        raise Unsolvable("the equation does not contain x")
    return (rhs - B) / A


def _poly_counts(text: str) -> List[int]:
    """Number of sides of every polygon named in a sentence ('Two regular hexagons' -> [6, 6])."""
    out = []
    for m in _POLY_RE.finditer(text):
        word, plural = m.group(1), m.group(2)
        n = 3 if word == "equilateral triangle" else _POLY_WORDS[word]
        out += [n, n] if plural else [n]
    return out


def _regular_count(text: str) -> int:
    """How many of the polygons named in a sentence are stated to be regular ('Two regular
    hexagons' -> 2, 'A square and a regular pentagon' -> 2, 'A pentagon' -> 0)."""
    out = 0
    for m in _POLY_RE.finditer(text):
        word, plural = m.group(1), m.group(2)
        k = 2 if plural else 1
        if word in ("square", "equilateral triangle") or text[:m.start()].rstrip().endswith("regular"):
            out += k
    return out


def _interior(n: int) -> float:
    """Interior angle of a regular n-gon: (n − 2)·180 / n."""
    return (n - 2) * 180.0 / n


def _has_parallel_statement(view: SolverView) -> bool:
    return any("∥" in c or "parallel" in c.lower() for c in view.conditions)


def _mentions(text: str, sym: str) -> bool:
    return re.search(r"(^|[^A-Za-z])" + re.escape(sym) + r"([^A-Za-z]|$)", text) is not None


def _require_asks_variable(view: SolverView, gs: List[GivenInfo]) -> None:
    """No angle carries the unknown symbol and the question names no angle: the question must ask
    for the variable of the drawn expressions ('Solve for x' with '(3x + 10)°' labels)."""
    sym = view.answer_symbol
    if not _mentions(view.question, sym):
        raise Unsolvable(f"the question {view.question!r} does not ask for {sym}")
    if not any(g.expr is not None and _mentions(g.text, sym) for g in gs):
        raise Unsolvable(f"no drawn expression contains {sym}; the question asks for {sym}")


def _lookup(lm: Dict[str, str], letters: str) -> List[str]:
    try:
        return [lm[ch] for ch in letters]
    except KeyError as e:
        raise Unsolvable(f"the prompt names a point {e} that is not lettered in the figure")


# ---------------------------------------------------------------------------
# altitude_bisector: triangle ABC, AD bisects ∠A, AH ⊥ BC
# ---------------------------------------------------------------------------
@register_solver("altitude_bisector")
def solve_altitude_bisector(view: SolverView) -> float:
    conds = " ".join(view.conditions)
    if not ("AD bisects ∠BAC" in conds or "∠BAD = ∠DAC" in conds or "∠DAC = ∠BAD" in conds):
        raise Unsolvable("the prompt does not say AD bisects ∠BAC")
    if not any({"B", "C", "D"} <= set(g) for g in view.lines):
        raise Unsolvable("D is not drawn on BC")
    # triangle angles at A, B, C (interior angles of ABC as labelled)
    tri = {}
    for g in _angle_givens(view):
        v = g.ids[1]
        if v in ("A", "B", "C") and {g.ids[0], g.ids[2]} <= {"A", "B", "C", "D", "H"} and g.value is not None:
            # the interior angle of the triangle at v: at A between AB and AC; at B (C) between
            # BA (CA) and the base line BC (D lies on segment BC, so BD is along BC)
            ends = {g.ids[0], g.ids[2]}
            if v == "A":
                if ends == {"B", "C"}:
                    tri["A"] = g.value
            elif "A" in ends and (ends - {"A"}) <= ({"B", "C", "D"} - {v}):
                tri[v] = g.value
    if len(tri) == 2:
        missing = ({"A", "B", "C"} - set(tri)).pop()
        tri[missing] = 180.0 - sum(tri.values())
    if len(tri) != 3:
        raise Unsolvable(f"need two angles of triangle ABC, have {sorted(tri)}")
    A, B, C = tri["A"], tri["B"], tri["C"]
    half = A / 2.0                      # ∠BAD = ∠DAC (bisector)
    p, v, q = _target_angle(view)
    if v == "A" and {p, q} == {"H", "D"}:
        # needs AH ⊥ BC (right-angle mark at H or 'AH ⊥ BC') with H on line BC
        perp = "AH ⊥ BC" in conds or any(r[1] == "H" and "A" in (r[0], r[2]) for r in view.right_angles)
        if not perp:
            raise Unsolvable("AH ⊥ BC is neither marked nor stated")
        if not any({"B", "C", "H"} <= set(g) for g in view.lines):
            raise Unsolvable("H is not drawn on line BC")
        # right triangle AHB: ∠HAB = 90 − B (B acute); ∠DAB = A/2; difference
        if B >= 90 or C >= 90:
            # with an obtuse base angle the foot H is outside BC; use the acute vertex
            if B < 90:
                return abs((90.0 - B) - half)
            return abs((90.0 - C) - half)
        return abs((90.0 - B) - half)
    if v == "D" and "A" in (p, q):
        other = q if p == "A" else p
        if other == "C":
            # ∠ADC: exterior angle of triangle ABD at D = ∠B + ∠BAD
            return B + half
        if other == "B":
            # ∠ADB: exterior angle of triangle ADC at D = ∠C + ∠DAC
            return C + half
    raise Unsolvable(f"asked angle {p}{v}{q} not covered")


# ---------------------------------------------------------------------------
# parallel_transversal
# ---------------------------------------------------------------------------
# Crossing figure (slots / algebraic): AB ∥ CD, transversal EF meets AB at G and CD at H.
# Ray directions at each crossing: along the parallels (right +1 / left −1) and along the
# transversal (towards E = +1 / towards F = −1).  An angle between a parallel-line ray and a
# transversal ray equals θ when the two signs agree and 180 − θ when they differ (vertically
# opposite angles are equal, adjacent ones are supplementary, and the parallel postulate makes the
# directions at G and H the same: corresponding angles are equal).
_LINE_SIGN = {"G": {"B": 1, "A": -1}, "H": {"D": 1, "C": -1}}
_TRANS_SIGN = {"G": {"E": 1, "H": -1}, "H": {"G": 1, "F": -1}}


def _crossing_sign(ids: Sequence[str]) -> Tuple[str, int]:
    p, v, q = (_norm_id(i) for i in ids)
    if v not in _LINE_SIGN:
        raise Unsolvable(f"angle {ids} is not at a crossing")
    ls, ts = _LINE_SIGN[v], _TRANS_SIGN[v]
    if p in ls and q in ts:
        return v, ls[p] * ts[q]
    if q in ls and p in ts:
        return v, ls[q] * ts[p]
    raise Unsolvable(f"angle {ids} is not between a parallel line and the transversal")


def _solve_crossing(view: SolverView) -> float:
    gs = _angle_givens(view)
    asks_angle = view.unknown is not None or "∠" in view.question
    tgt = _target_angle(view) if asks_angle else None
    crossings = {_crossing_sign(g.ids)[0] for g in gs}
    if tgt is not None:
        tv, ts = _crossing_sign(tgt)
        crossings.add(tv)
    if len(crossings) > 1 and not _has_parallel_statement(view):
        raise Unsolvable("angles at different crossings but the lines are not stated parallel")
    if len(gs) == 1 and gs[0].value is not None and view.unknown is not None:
        g = gs[0]
        _, sg = _crossing_sign(g.ids)
        theta = g.value if sg > 0 else 180.0 - g.value
        return theta if ts > 0 else 180.0 - theta
    if len(gs) == 2 and any(g.expr is not None for g in gs):
        (g1, g2) = gs
        _, s1 = _crossing_sign(g1.ids)
        _, s2 = _crossing_sign(g2.ids)
        a1, b1 = _lin(g1)
        a2, b2 = _lin(g2)
        if s1 == s2:     # equal angles: e1 − e2 = 0
            x = _solve_linear([(1, a1, b1), (-1, a2, b2)], 0.0)
        else:            # supplementary: e1 + e2 = 180
            x = _solve_linear([(1, a1, b1), (1, a2, b2)], 180.0)
        if tgt is not None:
            for g in gs:
                if _same_angle(g.ids, tgt):
                    a, b = _lin(g)
                    return a * x + b
            raise Unsolvable("the question names an angle that carries no label")
        _require_asks_variable(view, gs)
        return x
    raise Unsolvable(f"unexpected givens for a crossing figure: {[g.text for g in gs]}")


def _solve_bend(view: SolverView) -> float:
    # AB ∥ CD, path A–P–C.  Through P draw a parallel: ∠APC splits into the angle alternate to
    # ∠BAP and the angle alternate to ∠DCP.  An angle measured from the other half of a line
    # (towards _A0 / _C0) is the supplement (co-interior with the part at P).
    if not _has_parallel_statement(view):
        raise Unsolvable("lines not stated parallel")
    tgt = _target_angle(view)
    def role(ids):
        p, v, q = ids
        ends = {p, q}
        if v == "A" and "P" in ends:
            return "a", ("_A0" in ends)
        if v == "C" and "P" in ends:
            return "c", ("_C0" in ends)
        if v == "P" and ends == {"A", "C"}:
            return "p", False
        raise Unsolvable(f"angle {ids} not part of the bend")
    vals: Dict[str, Optional[float]] = {}
    supp: Dict[str, bool] = {}
    for g in _angle_givens(view):
        r, s = role(g.ids)
        vals[r], supp[r] = g.value, s
    r, s = role(tgt)
    vals[r], supp[r] = None, s
    if set(vals) != {"a", "c", "p"} or sum(v is None for v in vals.values()) != 1:
        raise Unsolvable(f"need two of the three bend angles, have {vals}")
    # equation: part(a) + part(c) = p, part = value or 180 − value
    def part(k, val):
        return 180.0 - val if supp[k] else val
    if r == "p":
        return part("a", vals["a"]) + part("c", vals["c"])
    other = "c" if r == "a" else "a"
    pv = vals["p"] - part(other, vals[other])
    return 180.0 - pv if supp[r] else pv


def _solve_two_bend(view: SolverView) -> float:
    # AB ∥ CD, path A–E–F–C.  Parallels through E and F: angles pointing one way equal angles
    # pointing the other way: ∠BAE + ∠EFC = ∠AEF + ∠DCF.
    if not _has_parallel_statement(view):
        raise Unsolvable("lines not stated parallel")
    side = {("A", frozenset({"B", "E"})): ("L", 1), ("E", frozenset({"A", "F"})): ("R", 1),
            ("F", frozenset({"E", "C"})): ("L", 2), ("C", frozenset({"D", "F"})): ("R", 2)}

    def key(ids):
        k = (ids[1], frozenset({ids[0], ids[2]}))
        if k not in side:
            raise Unsolvable(f"angle {ids} not part of the zigzag")
        return k
    vals = {}
    for g in _angle_givens(view):
        vals[key(g.ids)] = g.value
    t = key(_target_angle(view))
    vals[t] = None
    if len(vals) != 4 or sum(v is None for v in vals.values()) != 1:
        raise Unsolvable(f"need three of the four zigzag angles, have {len(vals) - 1}")
    lsum = sum(v for k, v in vals.items() if side[k][0] == "L" and v is not None)
    rsum = sum(v for k, v in vals.items() if side[k][0] == "R" and v is not None)
    return rsum - lsum if side[t][0] == "L" else lsum - rsum


@register_solver("parallel_transversal")
def solve_parallel_transversal(view: SolverView) -> float:
    var = view.kind.get("variant")
    if var in ("slots", "algebraic"):
        return _solve_crossing(view)
    if var == "bend":
        return _solve_bend(view)
    if var == "two_bend":
        return _solve_two_bend(view)
    raise Unsolvable(f"unknown variant {var}")


# ---------------------------------------------------------------------------
# angles_at_point
# ---------------------------------------------------------------------------
def _center_of(view: SolverView, angles: List[Tuple[str, str, str]]) -> str:
    vs = {a[1] for a in angles}
    if len(vs) != 1:
        raise Unsolvable(f"angles do not share a vertex: {vs}")
    return vs.pop()


def _opposite(view: SolverView, o: str, a: str, b: str) -> bool:
    """Rays OA and OB are opposite (A, O, B on one line, O between -- the lines through O are
    drawn as single segments A–B through O)."""
    on_line = any({o, a, b} <= set(g) for g in view.lines)
    seg = (a, b) in view.segments or (b, a) in view.segments
    return on_line and seg


@register_solver("angles_at_point")
def solve_angles_at_point(view: SolverView) -> float:
    var = view.kind.get("variant")
    gs = _angle_givens(view)
    if var == "vertical":
        # two crossing lines: vertically opposite angles are equal, adjacent ones supplementary
        if len(view.lines) < 2 and not any("straight" in c for c in view.conditions):
            raise Unsolvable("the lines are not shown/stated to be straight")

        def rel(a, b):
            """'eq' if the angles are vertically opposite, 'sup' if adjacent."""
            o = a[1]
            sa, sb = {a[0], a[2]}, {b[0], b[2]}
            if sa == sb:
                return "same"
            if len(sa & sb) == 1:
                # adjacent: the two non-shared rays must be opposite (a linear pair)
                r1, r2 = (sa - sb).pop(), (sb - sa).pop()
                if not _opposite(view, o, r1, r2):
                    raise Unsolvable(f"angles {a} and {b} share a ray but are not a linear pair")
                return "sup"
            # no shared ray: opposite when each ray of a is opposite to one of b
            a0, a2 = a[0], a[2]
            if all(any(_opposite(view, o, r, s) for s in sb) for r in (a0, a2)):
                return "eq"
            raise Unsolvable(f"angles {a} and {b} are neither adjacent nor opposite")
        if len(gs) == 1 and gs[0].value is not None:
            tgt = _target_angle(view)
            r = rel(gs[0].ids, tgt)
            return gs[0].value if r in ("eq", "same") else 180.0 - gs[0].value
        if len(gs) == 2:
            g1, g2 = gs
            a1, b1 = _lin(g1)
            a2, b2 = _lin(g2)
            r = rel(g1.ids, g2.ids)
            x = (_solve_linear([(1, a1, b1), (-1, a2, b2)], 0.0) if r == "eq"
                 else _solve_linear([(1, a1, b1), (1, a2, b2)], 180.0))
            if view.unknown is None:
                _require_asks_variable(view, gs)
                return x
            tgt = tuple(view.unknown.ids)
            r1 = rel(g1.ids, tgt)
            th = a1 * x + b1
            return th if r1 in ("eq", "same") else 180.0 - th
        raise Unsolvable(f"unexpected givens {[g.text for g in gs]}")

    # sectors around one point: straight line (sum 180) or full turn (sum 360)
    sectors: List[Tuple[Tuple[str, str, str], Optional[GivenInfo]]] = [(tuple(g.ids), g) for g in gs]
    if view.unknown is not None:
        sectors.append((tuple(view.unknown.ids), None))
    o = _center_of(view, [s[0] for s in sectors] or [("", "", "")])
    rights = [r for r in view.right_angles if r[1] == o]
    for r in rights:
        sectors.append((tuple(r), "RIGHT"))
    # graph of rays: each sector joins its two rays
    deg: Dict[str, int] = {}
    for (p, _, q), _g in sectors:
        deg[p] = deg.get(p, 0) + 1
        deg[q] = deg.get(q, 0) + 1
    if any(d > 2 for d in deg.values()):
        raise Unsolvable("sectors overlap")
    ends = [r for r, d in deg.items() if d == 1]
    if not ends and len(sectors) == len(deg):
        S = 360.0                                   # the sectors close up around the point
    elif len(ends) == 2 and len(sectors) == len(deg) - 1:
        if not any({o, ends[0], ends[1]} <= set(g) for g in view.lines):
            raise Unsolvable("the outer rays do not form a straight line")
        if not any("straight" in c for c in view.conditions):
            raise Unsolvable("the prompt does not state the straight line")
        S = 180.0
    else:
        raise Unsolvable("the labelled sectors neither fill a straight line nor a full turn")
    terms = []
    for _ids, g in sectors:
        if g is None:
            continue
        if g == "RIGHT":
            terms.append((1.0, 0.0, 90.0))
        else:
            a, b = _lin(g)
            terms.append((1.0, a, b))
    if view.unknown is not None:
        # x itself is one sector: x = S − Σ(others)
        if any(a for _, a, _ in terms):
            raise Unsolvable("both an x sector and x-expressions")
        return S - sum(b for _, _, b in terms)
    _require_asks_variable(view, gs)
    return _solve_linear(terms, S)


# ---------------------------------------------------------------------------
# regular_polygon (and an irregular polygon with one missing angle)
# ---------------------------------------------------------------------------
def _polygon_n(view: SolverView) -> Tuple[int, bool]:
    for c in view.conditions:
        ns = _poly_counts(c)
        if ns:
            return ns[0], ("regular" in c or "square" in c or "equilateral" in c)
    raise Unsolvable("the prompt does not name the polygon")


def _slp_has_seg(view: SolverView, a: str, b: str) -> bool:
    return (a, b) in view.segments or (b, a) in view.segments


def _is_corner(view: SolverView, ids: Sequence[str]) -> bool:
    """∠PVQ is a polygon corner: VP and VQ are both drawn sides."""
    p, v, q = ids
    return _slp_has_seg(view, v, p) and _slp_has_seg(view, v, q)


def _segment_degree(view: SolverView) -> Dict[str, int]:
    deg: Dict[str, int] = {}
    for a, b in view.segments:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    return deg


@register_solver("regular_polygon")
def solve_regular_polygon(view: SolverView) -> float:
    n, regular = _polygon_n(view)
    q = view.question.lower()
    gs = _angle_givens(view)
    if not regular:
        # any n-gon: interior angles add up to (n − 2)·180
        S = (n - 2) * 180.0
        if len(gs) != n - 1 or any(g.value is None for g in gs):
            raise Unsolvable(f"need the other {n - 1} angles, have {len(gs)}")
        tgt = _target_angle(view)
        poly = {k for k, d in _segment_degree(view).items() if d >= 2}
        if len(poly) != n:
            raise Unsolvable(f"{len(poly)} polygon vertices drawn, the prompt says {n}")
        # each labelled angle (and the asked one) is the interior angle at a different vertex,
        # between its two sides
        verts = [g.ids[1] for g in gs] + [tgt[1]]
        if set(verts) != poly or not all(_is_corner(view, ids) for ids in [g.ids for g in gs] + [tgt]):
            raise Unsolvable("the labelled angles are not the interior angles at the other vertices")
        return S - sum(g.value for g in gs)
    if "sum" in q:
        # (n − 2) triangles from one vertex
        if len(view.marked_angles) == n - 1 and n >= 5:
            return (n - 3) * 180.0
        if "marked" in q and len(view.marked_angles) != n:
            raise Unsolvable(f"{len(view.marked_angles)} marked angles in a {n}-gon")
        return (n - 2) * 180.0
    centre = None
    if any("centre" in c or "center" in c for c in view.conditions):
        lm = _letter_map(view)
        m = re.search(r"\b([A-Z]) is the cent(re|er)", " ".join(view.conditions))
        centre = lm.get(m.group(1)) if m else None
    deg = _segment_degree(view)
    poly = {k for k, d in deg.items() if d >= 2 and k != centre}
    if len(poly) != n:
        raise Unsolvable(f"{len(poly)} polygon vertices drawn, the prompt says {n}")
    p, v, q_ = _target_angle(view)
    central = 360.0 / n                    # n congruent isosceles triangles meet at the centre
    if centre is not None and v == centre:
        if not _slp_has_seg(view, p, q_):      # the two radii go to the ends of one side
            raise Unsolvable("the central angle does not span one side")
        return central
    if centre is not None and centre in (p, q_):
        other = q_ if p == centre else p
        if not (v in poly and _slp_has_seg(view, v, other)):
            raise Unsolvable("the centre-triangle angle is not at the end of a side")
        if view.kind.get("cf_target") == "span_three":
            return (180.0 - 3.0 * central) / 2.0
        return (180.0 - central) / 2.0     # base angle of the isosceles triangle O-V-V'
    if v in poly and p in poly and q_ in poly:
        if not _is_corner(view, (p, v, q_)):
            raise Unsolvable("the asked angle is not between two sides")
        return _interior(n)
    if v in poly and (p not in poly or q_ not in poly):
        # angle between a side and the extension of the adjacent side: exterior angle
        ext, side = (p, q_) if p not in poly else (q_, p)
        if side not in poly or not _slp_has_seg(view, v, side):
            raise Unsolvable("the exterior angle's other ray is not a side")
        if not any({ext, v} <= set(g) and len(set(g) & poly) >= 2 and side not in g for g in view.lines):
            raise Unsolvable("the exterior ray is not drawn as an extension of a side")
        return 180.0 - _interior(n)
    raise Unsolvable(f"asked angle {p}{v}{q_} not recognised")


# ---------------------------------------------------------------------------
# polygon_equilateral: regular n-gon ABCD..., equilateral triangle ABX on side AB
# ---------------------------------------------------------------------------
@register_solver("polygon_equilateral")
def solve_polygon_equilateral(view: SolverView) -> float:
    lm = _letter_map(view)
    poly_ids = tri_ids = None
    n = None
    for c in view.conditions:
        m = re.match(r"^([A-Z]+) is an? (.*)\.$", c)
        if not m:
            continue
        if "equilateral triangle" in m.group(2):
            tri_ids = _lookup(lm, m.group(1))
        else:
            ns = _poly_counts(m.group(2))
            if ns and ("regular" in m.group(2) or "square" in m.group(2)):
                n = ns[0]
                poly_ids = _lookup(lm, m.group(1))
    if poly_ids is None or tri_ids is None or n is None or len(poly_ids) != n:
        raise Unsolvable("the prompt does not name the regular polygon and the equilateral triangle")
    A, B, C = poly_ids[0], poly_ids[1], poly_ids[2]
    D = poly_ids[3] if n > 3 else None
    if len(tri_ids) != 3 or set(tri_ids[:2]) != {A, B}:
        raise Unsolvable("the equilateral triangle is not on side AB")
    if not all(_slp_has_seg(view, poly_ids[i], poly_ids[(i + 1) % n]) for i in range(n)):
        raise Unsolvable("the polygon's sides are not all drawn")
    X = tri_ids[2]
    pos = view.kind.get("position")
    al = _interior(n)
    # ∠XBC: inside the polygon the triangle's 60° is taken from the interior angle; outside it is
    # added (the non-reflex angle when the sum exceeds 180)
    if pos == "inside":
        xbc = al - 60.0
    elif pos == "outside":
        xbc = al + 60.0 if al + 60.0 <= 180.0 else 360.0 - 60.0 - al
    else:
        raise Unsolvable(f"position {pos!r}")
    # BX = BA = BC: triangle XBC is isosceles, base angles equal
    bcx = (180.0 - xbc) / 2.0
    p, v, q = _target_angle(view)
    ends = {p, q}

    def _raw_ans() -> float:
        if v in poly_ids and p in poly_ids and q in poly_ids and _is_corner(view, (p, v, q)):
            return al
        if v == C and ends == {B, X}:
            return bcx
        if v == X and ends == {B, C}:
            return bcx
        if v == C and ends == {X, D}:
            # X lies inside ∠BCD (inside, or outside with a narrow wedge): ∠XCD = ∠BCD − ∠BCX
            if pos == "inside" or al + 60.0 < 180.0:
                return al - bcx
            return al + bcx
        if v == X and ends == {A, C}:
            # ray XB lies between XA and XC when inside or al > 120; XC lies inside ∠AXB when outside and al < 120
            if pos != "inside":
                return (60.0 - bcx) if al < 120.0 else (60.0 + bcx)
            return 60.0 + bcx
        if v == X and ends == {C, D}:
            xcd = al - bcx
            if n == 4:
                # the symmetry axis of AB is that of CD: XC = XD, base angles XCD = XDC
                return 180.0 - 2.0 * xcd
            if n == 5:
                # the symmetry axis of AB passes through D and bisects ∠CDE
                return 180.0 - xcd - al / 2.0
            raise Unsolvable(f"CXD for n = {n}")
        raise Unsolvable(f"asked angle {p}{v}{q} not recognised")

    ans_v = _raw_ans()
    return 360.0 - ans_v if view.kind.get("cf_reflex") else ans_v


# ---------------------------------------------------------------------------
# two_polygons
# ---------------------------------------------------------------------------
@register_solver("two_polygons")
def solve_two_polygons(view: SolverView) -> float:
    lm = _letter_map(view)
    ns: List[int] = []
    sentence = ""
    for c in view.conditions:
        if "share the side" in c or "meet at" in c:
            ns = _poly_counts(c)
            sentence = c
            break
    if len(ns) != 2:
        raise Unsolvable(f"the prompt does not name two polygons: {view.conditions}")
    if _regular_count(sentence) != 2:
        raise Unsolvable(f"the prompt does not say both polygons are regular: {sentence!r}")
    an, am = _interior(ns[0]), _interior(ns[1])
    if "A" not in lm:
        raise Unsolvable("the common vertex A is not lettered")
    Aid = lm["A"]
    shared = "share the side" in sentence
    # angles around A: both polygons' interior angles, the gap ∠PAQ and (two_at_vertex) the angle
    # between the polygons on the other side
    other = 0.0
    gap_ends = None
    if shared:
        # the common side AB: no angle between the polygons; the gap is between the other sides at A
        m = re.search(r"share the side ([A-Z])([A-Z])", sentence)
        ends = _lookup(lm, m.group(1) + m.group(2)) if m else []
        if Aid not in ends:
            raise Unsolvable("the shared side does not end at A")
        gap_ends = set(ends) - {Aid}
    else:
        between = [g for g in _angle_givens(view) if g.ids[1] == Aid]
        if len(between) > 1 or any(g.value is None for g in between):
            raise Unsolvable(f"unexpected angle labels at A: {[g.text for g in between]}")
        if between:
            other = between[0].value
            gap_ends = {between[0].ids[0], between[0].ids[2]}
        elif not any("same ray" in c for c in view.conditions):
            raise Unsolvable("the angle between the two polygons at A is neither drawn nor stated")
    cf_t = view.kind.get("cf_target", "")
    gap = abs(an - am) if (shared and cf_t == "same_side") else (360.0 - an - am - other)
    if view.answer_symbol == "n":
        # a regular k-gon fits the gap: 180 − 360/k = gap
        if not any("n-gon" in c and "fits" in c for c in view.conditions):
            raise Unsolvable("the question asks for n but the prompt never says an n-gon fits the gap")
        if not any(mk[1] == Aid for mk in view.marked_angles):
            raise Unsolvable("the gap at A is not marked")
        if cf_t == "fit_corner":
            gap = an
        if 180.0 - gap <= 0:
            raise Unsolvable("gap too large for a polygon")
        return 360.0 / (180.0 - gap)
    p, v, q = _target_angle(view)
    if v == Aid:
        # the gap: between the two sides at A that are neither shared nor the labelled angle's arms
        if not (_slp_has_seg(view, Aid, p) and _slp_has_seg(view, Aid, q)) or (gap_ends and {p, q} & gap_ends):
            raise Unsolvable(f"asked angle {p}{v}{q} at A is not the gap")
        return gap
    if shared and cf_t == "ext_base" and v in ("P", "Q"):
        return 180.0 - (180.0 - gap) / 2.0
    if Aid in (p, q):
        other_end = q if p == Aid else p
        if cf_t == "corner" and v in ("P", "Q") and _slp_has_seg(view, v, Aid) and _slp_has_seg(view, v, other_end):
            return an if v == "P" else am
        if shared:
            # AP = AB = AQ (equal sides of regular polygons sharing AB): triangle APQ is isosceles, apex gap
            if not (_slp_has_seg(view, v, Aid) and _slp_has_seg(view, v, other_end) and _slp_has_seg(view, Aid, other_end)):
                raise Unsolvable(f"asked angle {p}{v}{q} is not a base angle of triangle APQ")
            return (180.0 - gap) / 2.0
    raise Unsolvable(f"asked angle {p}{v}{q} not recognised")


# =============================================================================
# 13f. Independent solvers: stars, circles (angles, tangents)
# =============================================================================
# Independent solvers (dataset verification) for the circle/polygon families
# polygon_diagonals_star, inscribed_central, thales, cyclic_quad, tangent_radius, two_tangents.
#
# Each solver sees only a SolverView: the values drawn as labels (view.givens), the prompt's
# sentences, the visible structure of the figure (points, segments, circles, collinear groups,
# marks) and the categorical problem type (view.kind).  No coordinates, no numeric parameters,
# no stored answer.  Numeric strings that leak into view.kind (e.g. 'quad', 'betas', 'triple')
# are deliberately ignored.
#
# Load with:  --plugin parts/solve_circles_a.py
import math
import re

# Only the solver API is imported: no figures, generators, registries or parameters are reachable.


# =============================================================================
# shared helpers
# =============================================================================
POLY_WORDS = {
    "triangle": 3, "quadrilateral": 4, "square": 4, "pentagon": 5, "hexagon": 6, "heptagon": 7,
    "octagon": 8, "nonagon": 9, "enneagon": 9, "decagon": 10, "hendecagon": 11, "undecagon": 11,
    "dodecagon": 12,
}


def _sca_ids_by_letter(view: SolverView) -> dict:
    return {lt: pid for pid, lt in view.points.items() if lt}


def _seg_set(view: SolverView) -> set:
    return {frozenset(s) for s in view.segments}


def _sca_has_seg(view: SolverView, a: str, b: str) -> bool:
    return frozenset((a, b)) in _seg_set(view)


def _sca_collinear(view: SolverView, *ids) -> bool:
    s = set(ids)
    return any(s <= set(g) for g in view.lines)


def _vertex(g: GivenInfo) -> str:
    return g.ids[1]


def _rays(g: GivenInfo) -> frozenset:
    return frozenset((g.ids[0], g.ids[2]))


def _sca_num(g: GivenInfo) -> float:
    if g.value is None:
        raise Unsolvable(f"given {g.name} {g.text!r} is not a number")
    return float(g.value)


def _angle_value(g: GivenInfo) -> float:
    """The non-reflex size of a drawn angle label (a label drawn on the reflex side counts as 360 - v)."""
    v = _sca_num(g)
    return 360.0 - v if g.reflex else v


def _leg(hyp: float, other: float) -> float:
    """Pythagoras for a leg; the drawn hypotenuse must be longer than the drawn leg."""
    if hyp <= other:
        raise Unsolvable(f"drawn hypotenuse {hyp:g} is not longer than the drawn leg {other:g}")
    return math.sqrt(hyp * hyp - other * other)


def _need_unknown(view: SolverView, kind: str = "angle") -> GivenInfo:
    u = view.unknown
    if u is None or u.kind != kind:
        raise Unsolvable(f"no {kind} labelled with the unknown symbol")
    return u


def _centre(view: SolverView) -> str:
    cs = [c["center"] for c in view.circles if c.get("center")]
    if not cs:
        raise Unsolvable("the centre of the circle is not marked")
    return cs[0]


def _sca_centre_stated(view: SolverView, cen: str) -> bool:
    L = view.points.get(cen, "")
    txt = " ".join(view.conditions)
    return bool(L) and bool(re.search(rf"\b{L} is the centre|centre {L}\b|with centre {L}\b", txt))


def _on_circle(view: SolverView) -> set:
    out = set()
    for c in view.circles:
        out |= set(c["on"])
    return out


def _natkey(pid: str):
    m = re.match(r"^(_?[A-Za-z]+?)(\d+)$", pid)
    return (m.group(1), int(m.group(2))) if m else (pid, -1)


def _equal_arc_angle(pos: dict, n: int, p: str, v: str, q: str) -> float:
    """Inscribed angle PVQ at a point of n equally spaced points on a circle: half the arc PQ that
    does not contain V, i.e. (number of steps on that arc) x 180/n."""
    ip, iv, iq = pos[p], pos[v], pos[q]
    d = (iq - ip) % n
    inside = 0 < (iv - ip) % n < d
    steps = n - d if inside else d
    return 180.0 * steps / n


def _arc_steps_avoiding(pos: dict, n: int, a: str, b: str, avoid) -> int:
    """Steps on the arc from a to b that contains none of the points in avoid."""
    ia, ib = pos[a], pos[b]
    d = (ib - ia) % n
    fwd_hits = any(0 < (pos[c] - ia) % n < d for c in avoid)
    bwd_hits = any(0 < (ia - pos[c]) % n < n - d for c in avoid)
    if fwd_hits and bwd_hits:
        raise Unsolvable("chord endpoints do not alternate around the circle")
    return n - d if fwd_hits else d


# =============================================================================
# polygon_diagonals_star
# =============================================================================
def _polygon_n_from_text(view: SolverView):
    txt = " ".join(view.conditions).lower()
    for w, n in POLY_WORDS.items():
        if re.search(rf"\bregular {w}\b", txt):
            return n
    return None


def _polygon_order(view: SolverView) -> list:
    """Vertices of the regular polygon in boundary order.  Named polygons: the order of the name in
    the prompt ('ABCDEF is a regular hexagon'); unnamed ones: the point-id order.  Every
    consecutive pair must be a drawn side."""
    verts = sorted({a for s in view.segments for a in s}, key=_natkey)
    m = None
    for c in view.conditions:
        m = re.match(r"^([A-Z]{3,}) is a regular ", c)
        if m:
            break
    if m:
        byL = _sca_ids_by_letter(view)
        try:
            order = [byL[ch] for ch in m.group(1)]
        except KeyError as e:
            raise Unsolvable(f"polygon name uses an undrawn letter {e}")
    else:
        order = verts
    n = len(order)
    if set(order) != set(verts):
        raise Unsolvable("polygon vertices do not match the drawn segment endpoints")
    for i in range(n):
        if not _sca_has_seg(view, order[i], order[(i + 1) % n]):
            raise Unsolvable(f"side {order[i]}{order[(i + 1) % n]} of the polygon is not drawn")
    nt = _polygon_n_from_text(view)
    if nt is not None and nt != n:
        raise Unsolvable(f"prompt names a {nt}-gon but {n} vertices are drawn")
    if nt is None:
        raise Unsolvable("the prompt does not say the polygon is regular (or which polygon)")
    return order


@register_solver("polygon_diagonals_star")
def solve_polygon_diagonals_star(view: SolverView) -> float:
    v = view.kind.get("variant")
    txt = " ".join(view.conditions).lower()

    if v == "irregular_star":
        # The five tips of any pentagram add up to 180 degrees.
        if "pentagram" not in txt and "five-pointed star" not in txt:
            raise Unsolvable("the prompt does not say the figure is a pentagram")
        u = _need_unknown(view)
        tips = [g for g in view.given("angle")]
        tip_vertices = {_vertex(g) for g in tips} | {_vertex(u)}
        if len(tips) != 4 or len(tip_vertices) != 5:
            raise Unsolvable(f"need the other four tip angles drawn, found {len(tips)}")
        if len(view.segments) != 5:
            raise Unsolvable("the star is not drawn as five lines")
        return 180.0 - sum(_sca_num(g) for g in tips)

    if v == "star":
        if "equally spaced" not in txt or "circle" not in txt:
            raise Unsolvable("the prompt does not say the points are equally spaced on a circle")
        pts = sorted({a for s in view.segments for a in s}, key=_natkey)
        n = len(pts)
        pos = {p: i for i, p in enumerate(pts)}
        # every point is joined to the two points k steps away on either side (k from the drawing)
        steps = {min((pos[a] - pos[b]) % n, (pos[b] - pos[a]) % n) for a, b in view.segments}
        if len(steps) != 1:
            raise Unsolvable(f"segments do not form a regular star (steps {sorted(steps)})")
        k = steps.pop()
        if view.unknown is not None:
            u = _need_unknown(view)
            p, c, q = u.ids
            if c in pos:
                if not (_sca_has_seg(view, c, p) and _sca_has_seg(view, c, q)):
                    raise Unsolvable("the unknown angle's arms are not drawn segments")
                return _equal_arc_angle(pos, n, p, c, q)
            chords = [s for s in view.segments if _sca_collinear(view, s[0], s[1], c)]
            if len(chords) != 2:
                raise Unsolvable(f"expected two star segments through crossing point, found {len(chords)}")
            ch1 = next((s for s in chords if p in s), None)
            ch2 = next((s for s in chords if q in s), None)
            if ch1 is None or ch2 is None or ch1 == ch2:
                raise Unsolvable("the unknown angle's arms are not along the two star segments")
            p2 = ch1[1] if ch1[0] == p else ch1[0]
            q2 = ch2[1] if ch2[0] == q else ch2[0]
            s1 = _arc_steps_avoiding(pos, n, p, q, (p2, q2))
            s2 = _arc_steps_avoiding(pos, n, p2, q2, (p, q))
            return 180.0 * (s1 + s2) / n
        if "sum" not in view.question.lower():
            raise Unsolvable("no unknown labelled and the question is not a sum of angles")
        marks = view.marked_angles
        if marks:
            return sum(_equal_arc_angle(pos, n, p, c, q) for p, c, q, _ in marks)
        # no marks: the angles at the points are the n tips
        return sum(_equal_arc_angle(pos, n, pts[(i - k) % n], pts[i], pts[(i + k) % n]) for i in range(n))

    if v in ("inscribed", "crossing"):
        order = _polygon_order(view)
        n = len(order)
        pos = {p: i for i, p in enumerate(order)}
        u = _need_unknown(view)
        p, c, q = u.ids
        if c in pos:     # inscribed angle at a vertex
            if not (_sca_has_seg(view, c, p) and _sca_has_seg(view, c, q)):
                raise Unsolvable("the unknown angle's arms are not drawn segments")
            return _equal_arc_angle(pos, n, p, c, q)
        # angle between two crossing diagonals at their (unlabelled) crossing point c
        chords = [s for s in view.segments
                  if not (abs(pos[s[0]] - pos[s[1]]) in (1, n - 1)) and _sca_collinear(view, s[0], s[1], c)]
        if len(chords) != 2:
            raise Unsolvable(f"expected two diagonals through the crossing point, found {len(chords)}")
        ch1 = next((s for s in chords if p in s), None)
        ch2 = next((s for s in chords if q in s), None)
        if ch1 is None or ch2 is None or ch1 == ch2:
            raise Unsolvable("the unknown angle's arms are not along the two diagonals")
        p2 = ch1[1] if ch1[0] == p else ch1[0]
        q2 = ch2[1] if ch2[0] == q else ch2[0]
        s1 = _arc_steps_avoiding(pos, n, p, q, (p2, q2))
        s2 = _arc_steps_avoiding(pos, n, p2, q2, (p, q))
        # angle between two chords = half the sum of the two intercepted arcs
        return 180.0 * (s1 + s2) / n

    raise Unsolvable(f"unknown variant {v!r}")


# =============================================================================
# inscribed_central
# =============================================================================
@register_solver("inscribed_central")
def solve_inscribed_central(view: SolverView) -> float:
    v = view.kind.get("variant")
    u = _need_unknown(view)
    angles = view.given("angle")
    if len(angles) != 1:
        raise Unsolvable(f"expected one drawn angle, found {len(angles)}")
    g = angles[0]
    on = _on_circle(view)
    if _rays(g) != _rays(u):
        raise Unsolvable("the given and unknown angles do not stand on the same chord")
    a, b = sorted(_rays(u))
    if not {a, b} <= on:
        raise Unsolvable("the chord's endpoints are not on the circle")

    if v == "same_arc":
        # angles in the same segment (both vertices on the circle, same side of AB) are equal
        if not {_vertex(g), _vertex(u)} <= on:
            raise Unsolvable("both angle vertices must lie on the circle")
        return _sca_num(g)

    if v not in ("standard", "reflex"):
        raise Unsolvable(f"unknown variant {v!r}")
    cen = _centre(view)
    if not _sca_centre_stated(view, cen):
        raise Unsolvable("the prompt does not say the marked point is the centre")
    # which arc the circumference point is on: the problem type (C on the major arc for
    # 'standard', on the minor arc for 'reflex'), visible in the figure
    c_on_minor = v == "reflex"
    if _vertex(u) == cen:
        # unknown = central angle AOB, given = angle at the circumference.  The angle at the
        # centre on the arc away from C is twice the inscribed angle; it is the minor angle AOB
        # when C is on the major arc and the reflex angle when C is on the minor arc.
        if _vertex(g) not in on or g.reflex:
            raise Unsolvable("the given angle is not an angle at the circumference")
        central_c = 2 * _sca_num(g)
        minor = 360 - central_c if c_on_minor else central_c
        return 360 - minor if u.reflex else minor
    if _vertex(g) != cen or _vertex(u) not in on or u.reflex:
        raise Unsolvable("expected a central angle given and an inscribed angle unknown")
    minor = _angle_value(g)               # the non-reflex angle AOB
    central = 360 - minor if c_on_minor else minor
    return central / 2


# =============================================================================
# thales
# =============================================================================
def _diameter(view: SolverView):
    byL = _sca_ids_by_letter(view)
    for c in view.conditions:
        m = re.search(r"\b([A-Z])([A-Z]) is a diameter\b", c)
        if m and m.group(1) in byL and m.group(2) in byL:
            return byL[m.group(1)], byL[m.group(2)]
    raise Unsolvable("the prompt does not say which chord is a diameter")


def _lengths(view: SolverView) -> dict:
    return {frozenset(g.ids): _sca_num(g) for g in view.given("length")}


@register_solver("thales")
def solve_thales(view: SolverView) -> float:
    v = view.kind.get("variant")
    a, b = _diameter(view)
    on = _on_circle(view)
    cs = [p for p in on if p not in (a, b)]
    if len(cs) != 1:
        raise Unsolvable("expected exactly one further point on the circle")
    c = cs[0]
    # angle in a semicircle: angle ACB = 90

    if v == "angle":
        u = _need_unknown(view)
        angs = view.given("angle")
        if len(angs) != 1:
            raise Unsolvable("expected one drawn angle")
        g = angs[0]
        gv = _vertex(g)
        if gv not in (a, b) or _rays(g) != frozenset((c, b if gv == a else a)):
            raise Unsolvable("the given angle is not a base angle of the right triangle on the diameter")
        P = gv                       # vertex of the given angle (one end of the diameter)
        Q = b if P == a else a       # the other end
        alpha = _sca_num(g)              # angle CPQ
        beta = 90.0 - alpha          # angle CQP (angle sum, with angle PCQ = 90)
        uv, ur = _vertex(u), _rays(u)
        if uv == Q and ur == frozenset((P, c)):
            return beta
        if uv == P and ur == frozenset((Q, c)):
            return alpha
        if uv == c and ur == frozenset((a, b)):
            return 90.0
        cen = _centre(view)
        if not _sca_centre_stated(view, cen):
            raise Unsolvable("the centre is not identified in the prompt")
        if not _sca_collinear(view, a, b, cen):
            raise Unsolvable("the centre is not on the diameter")
        if uv == c and ur == frozenset((cen, Q)):
            return beta              # OC = OQ: isosceles, angle OCQ = angle OQC
        if uv == c and ur == frozenset((cen, P)):
            return alpha
        if uv == cen and ur == frozenset((P, c)):
            return 180.0 - 2 * alpha  # isosceles triangle POC with base angles alpha
        if uv == cen and ur == frozenset((Q, c)):
            return 2 * alpha          # exterior angle of triangle POC
        raise Unsolvable(f"unknown angle {u.ids} not handled")

    L = _lengths(view)
    AC, BC, AB = L.get(frozenset((a, c))), L.get(frozenset((b, c))), L.get(frozenset((a, b)))
    # Pythagoras in the right triangle ACB (hypotenuse = diameter AB)
    if AB is None and AC is not None and BC is not None:
        AB = math.hypot(AC, BC)
    if AC is None and AB is not None and BC is not None:
        AC = _leg(AB, BC)
    if BC is None and AB is not None and AC is not None:
        BC = _leg(AB, AC)

    if v == "length":
        u = _need_unknown(view, "length")
        s = frozenset(u.ids)
        if s == frozenset((a, b)):
            val = AB
        elif s == frozenset((a, c)):
            val = AC
        elif s == frozenset((b, c)):
            val = BC
        else:
            cen = _centre(view) if any(cc.get("center") for cc in view.circles) else None
            if cen is not None and cen in s and (s - {cen}) <= {a, b, c}:
                if not _sca_centre_stated(view, cen):
                    raise Unsolvable("the centre is not identified in the prompt")
                val = None if AB is None else AB / 2      # a radius
            else:
                raise Unsolvable(f"unknown length {u.ids} not handled")
        if val is None:
            raise Unsolvable("not enough sides of the right triangle are drawn")
        return val

    if v == "shaded":
        if AB is None or AC is None or BC is None:
            raise Unsolvable("not enough sides of the right triangle are drawn")
        if view.shaded < 1:
            raise Unsolvable("nothing is shaded")
        r = AB / 2
        tri = AC * BC / 2
        shade = view.kind.get("shade")
        if shade == "semicircle":
            return math.pi * r * r / 2 - tri
        if shade == "circle":
            return math.pi * r * r - tri
        raise Unsolvable(f"unknown shaded region {shade!r}")

    raise Unsolvable(f"unknown variant {v!r}")


# =============================================================================
# cyclic_quad
# =============================================================================
def _connected(view: SolverView, p: str, q: str) -> bool:
    """p and q are joined by a drawn line: a segment pq, or a drawn segment along a line through both."""
    if _sca_has_seg(view, p, q):
        return True
    for grp in view.lines:
        if p in grp and q in grp and any(set(s) <= set(grp) for s in view.segments):
            return True
    return False


def _quad_cycle(view: SolverView, verts: list) -> list:
    import itertools
    a0 = verts[0]
    cyc = []
    for perm in itertools.permutations(verts[1:]):
        order = [a0, *perm]
        if all(_connected(view, order[i], order[(i + 1) % 4]) for i in range(4)):
            key = frozenset(frozenset((order[i], order[(i + 1) % 4])) for i in range(4))
            if key not in [c[1] for c in cyc]:
                cyc.append((order, key))
    if len(cyc) != 1:
        raise Unsolvable(f"the quadrilateral's side order is not determined ({len(cyc)} candidates)")
    return cyc[0][0]


@register_solver("cyclic_quad")
def solve_cyclic_quad(view: SolverView) -> float:
    txt = " ".join(view.conditions)
    on = sorted(_on_circle(view))
    if len(on) != 4:
        raise Unsolvable("expected four points on the circle")
    if "cyclic quadrilateral" not in txt and "lie on the circle" not in txt:
        raise Unsolvable("the prompt does not say the quadrilateral is cyclic")
    order = _quad_cycle(view, on)
    nb = {order[i]: (order[i - 1], order[(i + 1) % 4]) for i in range(4)}
    opp = {order[i]: order[(i + 2) % 4] for i in range(4)}

    def classify(ids):
        """(vertex, 'interior' | 'exterior') for an angle; exterior = between a side and the
        extension of the other side through the vertex."""
        p, c, q = ids
        if c not in nb:
            raise Unsolvable(f"angle at {c} is not at a vertex of the quadrilateral")
        if {p, q} == set(nb[c]):
            return c, "interior"
        for side, ext in ((p, q), (q, p)):
            if side in nb[c] and ext not in on:
                other = nb[c][0] if nb[c][1] == side else nb[c][1]
                if _sca_collinear(view, other, c, ext):
                    return c, "exterior"
        raise Unsolvable(f"angle {ids} is neither an interior nor an exterior angle")

    # interior angle at each vertex as an affine expression (a, b) = a*x + b
    interior = {}
    for g in view.given("angle"):
        vtx, typ = classify(g.ids)
        a, b = (g.expr if g.expr is not None else (0.0, _sca_num(g)))
        interior[vtx] = (a, b) if typ == "interior" else (-a, 180.0 - b)

    xval = None
    for vtx in order[:2]:
        o = opp[vtx]
        if vtx in interior and o in interior:
            (a1, b1), (a2, b2) = interior[vtx], interior[o]
            if abs(a1 + a2) > 1e-12:
                xv = (180.0 - b1 - b2) / (a1 + a2)       # opposite angles are supplementary
                if xval is not None and abs(xv - xval) > 1e-9:
                    raise Unsolvable("the two pairs of opposite angles give different x")
                xval = xv
            elif abs(b1 + b2 - 180.0) > 1e-9:
                raise Unsolvable("drawn opposite angles are not supplementary")

    def ev(e):
        a, b = e
        if abs(a) > 1e-12:
            if xval is None:
                raise Unsolvable("x cannot be determined")
            return a * xval + b
        return b

    if view.unknown is None:
        sym = view.answer_symbol or "x"
        if not re.search(rf"(^|[^A-Za-z]){re.escape(sym)}([^A-Za-z]|$)", view.question):
            raise Unsolvable("no unknown drawn and the question does not ask for the symbol")
        if xval is None:
            raise Unsolvable("no unknown drawn and no equation for x")
        return xval
    u = _need_unknown(view)
    vtx, typ = classify(u.ids)
    if vtx in interior:
        raise Unsolvable("the unknown's vertex already carries a given")
    if opp[vtx] not in interior:
        raise Unsolvable(f"the angle opposite {vtx} is not given")
    ins = 180.0 - ev(interior[opp[vtx]])
    return ins if typ == "interior" else 180.0 - ins


# =============================================================================
# tangent_radius
# =============================================================================
def _tangent(view: SolverView):
    """(external point, point of contact) from 'PT is a tangent to the circle at T' / 'PT touches ...'."""
    byL = _sca_ids_by_letter(view)
    for c in view.conditions:
        m = re.search(r"\b([A-Z])([A-Z]) (?:is a tangent to|touches) the circle at ([A-Z])\b", c)
        if m:
            x1, x2, t = m.groups()
            if t not in (x1, x2):
                continue
            p = x1 if t == x2 else x2
            if p in byL and t in byL:
                return byL[p], byL[t]
    raise Unsolvable("the prompt does not state the tangent and its point of contact")


@register_solver("tangent_radius")
def solve_tangent_radius(view: SolverView) -> float:
    P, T = _tangent(view)
    O = _centre(view)
    if not _sca_centre_stated(view, O):
        raise Unsolvable("the centre is not identified in the prompt")
    if not _sca_has_seg(view, O, T) or not _connected(view, O, P):
        raise Unsolvable("triangle OTP is not drawn")
    # tangent is perpendicular to the radius: angle OTP = 90
    v = view.kind.get("variant")
    if v == "angle":
        u = _need_unknown(view)
        angs = view.given("angle")
        if len(angs) != 1:
            raise Unsolvable("expected one drawn angle")
        g = angs[0]
        tri = frozenset((O, T, P))
        for h in (g, u):
            if _vertex(h) not in (O, P) or _rays(h) | {_vertex(h)} != tri:
                raise Unsolvable(f"angle {h.ids} is not an angle of triangle OTP at O or P")
        if _vertex(g) == _vertex(u):
            raise Unsolvable("the unknown angle is the given angle")
        return 90.0 - _sca_num(g)         # angle sum in triangle OTP

    L = _lengths(view)
    r, t, h = L.get(frozenset((O, T))), L.get(frozenset((T, P))), L.get(frozenset((O, P)))
    if h is None and r is not None and t is not None:
        h = math.hypot(r, t)
    if t is None and r is not None and h is not None:
        t = _leg(h, r)
    if r is None and t is not None and h is not None:
        r = _leg(h, t)
    u = _need_unknown(view, "length")
    s = frozenset(u.ids)
    if s == frozenset((O, P)):
        val = h
    elif s == frozenset((T, P)):
        val = t
    elif s == frozenset((O, T)):
        val = r
    elif P in s:
        Q = next(iter(s - {P}))
        if Q not in _on_circle(view) or not _sca_collinear(view, O, P, Q):
            raise Unsolvable("the unknown segment's end is not where OP meets the circle")
        # the line OP meets the circle twice; the prompt fixes Q on the segment OP
        Lo, Lp, Lq = view.points.get(O, ""), view.points.get(P, ""), view.points.get(Q, "")
        if not any(re.search(rf"\b({Lo}{Lp}|{Lp}{Lo}) (meets|cuts|intersects) the circle at {Lq}\b", c)
                   for c in view.conditions if Lo and Lp and Lq):
            raise Unsolvable("the prompt does not say that Q is where the segment OP meets the circle")
        val = None if (h is None or r is None) else h - r      # PQ = OP - radius
    else:
        raise Unsolvable(f"unknown length {u.ids} not handled")
    if val is None:
        raise Unsolvable("not enough sides of triangle OTP are drawn")
    return val


# =============================================================================
# two_tangents
# =============================================================================
def _two_tangents(view: SolverView):
    byL = _sca_ids_by_letter(view)
    for c in view.conditions:
        m = re.search(r"\b([A-Z])([A-Z]) and ([A-Z])([A-Z]) (?:are tangents to|touch) the circle at ([A-Z]) and ([A-Z])\b", c)
        if m:
            p1, a, p2, b, a2, b2 = m.groups()
            if p1 == p2 and {a, b} == {a2, b2} and all(ch in byL for ch in (p1, a, b)):
                return byL[p1], byL[a], byL[b]
    raise Unsolvable("the prompt does not state the two tangents")


@register_solver("two_tangents")
def solve_two_tangents(view: SolverView) -> float:
    P, A, B = _two_tangents(view)
    v = view.kind.get("variant")
    if v == "algebra":
        # tangents from an external point are equal: PA = PB
        la, lb = view.length(P, A), view.length(P, B)
        if la is None or lb is None:
            raise Unsolvable("both tangent lengths must be drawn")
        ea = la.expr if la.expr is not None else (0.0, _sca_num(la))
        eb = lb.expr if lb.expr is not None else (0.0, _sca_num(lb))
        if abs(ea[0] - eb[0]) < 1e-12:
            raise Unsolvable("equation PA = PB does not determine x")
        return (eb[1] - ea[1]) / (ea[0] - eb[0])

    angs = view.given("angle")
    if len(angs) != 1:
        raise Unsolvable("expected one drawn angle")
    g = angs[0]
    O = _centre(view)
    if not _sca_centre_stated(view, O):
        raise Unsolvable("the centre is not identified in the prompt")
    if _rays(g) != frozenset((A, B)):
        raise Unsolvable("the given angle is not APB or AOB")
    # OA ⟂ PA and OB ⟂ PB, so in quadrilateral OAPB: APB + AOB = 180
    if _vertex(g) == P:
        apb = _angle_value(g)
    elif _vertex(g) == O:
        apb = 180.0 - _angle_value(g)
    else:
        raise Unsolvable("the given angle is not at P or O")
    aob = 180.0 - apb
    u = _need_unknown(view)
    uv, ur = _vertex(u), _rays(u)
    if uv == O and ur == frozenset((A, B)):
        return 360.0 - aob if u.reflex else aob
    if uv == P and ur == frozenset((A, B)):
        return apb
    if uv in (A, B) and ur == frozenset((P, B if uv == A else A)):
        return (180.0 - apb) / 2          # PA = PB: isosceles triangle PAB
    if uv == P and ur in (frozenset((O, A)), frozenset((O, B))):
        if not _sca_has_seg(view, O, P):
            raise Unsolvable("OP is not drawn")
        return apb / 2                    # OP bisects angle APB (congruent triangles OAP, OBP)
    if uv == O and ur in (frozenset((P, A)), frozenset((P, B))):
        if not _sca_has_seg(view, O, P):
            raise Unsolvable("OP is not drawn")
        return aob / 2
    if uv in (A, B) and ur in (frozenset((O, P)),):
        return 90.0
    on = _on_circle(view)
    if uv in on and uv not in (A, B) and ur == frozenset((A, B)):
        # C on the major arc AB (the side away from P, as drawn): half the central angle AOB
        if view.kind.get("ask") != "ACB":
            raise Unsolvable("position of the circumference point is not determined")
        return aob / 2
    raise Unsolvable(f"unknown angle {u.ids} not handled")


# =============================================================================
# 13g. Independent solvers: circles (chords, secants, sectors, chase)
# =============================================================================
# Independent solvers (dataset verification) for the circle families
# tangent_chord, chords_angle, external_angles, power_of_point, chord_arc_sector, circle_chase.
#
# Each solver sees only a SolverView: the values drawn as labels (view.givens), the prompt's
# sentences, the visible structure of the figure (points, segments, circles, collinear groups,
# marks) and the categorical problem type (view.kind).  No coordinates, no numeric parameters,
# no stored answer.  Numeric strings that leak into view.kind (circle_chase 'arcs' and the
# given/unknown codes) are deliberately ignored.
#
# The angle families share one engine (ArcModel): the points on the circle split it into arcs
# a_0 .. a_{k-1} (in cyclic order, sum 360 deg), and every angle the figure can carry is a linear
# function of those arcs, re-derived from the circle theorems:
#
#     inscribed   angle PVQ (V on the circle)       = 1/2 arc PQ not containing V
#     central     angle POQ (O the centre, < 180)   = the minor arc PQ (side found by consistency)
#     tangent     angle XVQ (VX along the tangent)  = 1/2 arc from V to Q on X's side
#     interior    angle PEQ (chords PP', QQ' at E)  = 1/2 (arc PQ + arc P'Q')
#     exterior    angle at P (secants/tangent)      = 1/2 (far arc - near arc)
#
# Each drawn value is one linear equation; the asked quantity must lie in the span of the
# equations (else the problem is not determined by what is drawn -> Unsolvable).
#
# The cyclic order of the points on the circle is the visible structure of the figure; where it
# cannot be derived from segments/lines alone (which side of a tangent line points where) the
# family's point-id conventions are used: points A, B, C, ... run counter-clockwise and the
# tangent point named T is on the counter-clockwise side (S / R on the other side).
#
# Load with:  --plugin parts/solve_circles_b.py
import math
import re
from fractions import Fraction
from itertools import product

# only the solver interface: nothing that could reach a figure, its parameters or the stored answer


# =============================================================================
# shared helpers
# =============================================================================
def _scb_ids_by_letter(view: SolverView, names=()) -> dict:
    """displayed letter -> point id.  A point whose letter is drawn as a free label (the crossing point
    of two chords) shows '' in view.points; a letter in `names` (letters the prompt uses) that no
    lettered point carries is that point's letter when exactly one such point exists."""
    inv = {}
    for pid, lt in view.points.items():
        if lt:
            if lt in inv:
                raise Unsolvable(f"two points are lettered {lt}")
            inv[lt] = pid
    missing = [lt for lt in dict.fromkeys(names) if lt not in inv]
    if missing:
        blank = [pid for pid, lt in view.points.items() if not lt and not pid.startswith("_")]
        if len(missing) == 1 and len(blank) == 1:
            inv[missing[0]] = blank[0]
    return inv


def _segset(view: SolverView) -> set:
    return {frozenset(s) for s in view.segments}


def _circle(view: SolverView) -> dict:
    if len(view.circles) != 1:
        raise Unsolvable(f"expected one circle, the figure has {len(view.circles)}")
    return view.circles[0]


def _scb_num(g: GivenInfo) -> float:
    if g.value is None:
        raise Unsolvable(f"given {g.name} {g.text!r} is not a number")
    return float(g.value)


def _F(v: float) -> Fraction:
    return Fraction(v).limit_denominator(10 ** 6)


def _scb_centre_stated(view: SolverView) -> bool:
    return any(re.search(r"\bis the cent(re|er)\b|\bhas cent(re|er) [A-Z]\b", c) for c in view.conditions)


def _tangent_from_text(view: SolverView):
    """('XY', point id of tangency) from 'XY is (a) tangent to the circle at Z.' / 'XY touches ... at Z.'"""
    for c in view.conditions:
        m = re.match(r"^([A-Z])([A-Z]) (?:is (?:a )?tangent to|touches) the circle at ([A-Z])\.$", c)
        if m:
            inv = _scb_ids_by_letter(view, m.groups())
            try:
                return (inv[m.group(1)], inv[m.group(2)]), inv[m.group(3)]
            except KeyError:
                raise Unsolvable(f"condition {c!r} names a point that is not drawn")
    return None


def _question_segment(view: SolverView):
    """Segment named by the question: 'Find the length of PD', 'Find the length of chord AB', 'Find AB'."""
    m = re.search(r"(?:length of (?:chord |segment )?|^Find )([A-Z])([A-Z])\b", view.question)
    inv = _scb_ids_by_letter(view, m.groups() if m else ())
    if not m or m.group(1) not in inv or m.group(2) not in inv:
        return None
    return inv[m.group(1)], inv[m.group(2)]


# =============================================================================
# the arc engine
# =============================================================================
class _Lin:
    """Exact linear algebra over Fractions: equations  vec . arcs = value."""

    def __init__(self, k: int):
        self.k = k
        self.rows = []          # echelon rows: (pivot, vec, value), vec[pivot] == 1

    def _reduce(self, vec, val):
        vec = list(vec)
        for piv, rv, rval in self.rows:
            f = vec[piv]
            if f != 0:
                vec = [a - f * b for a, b in zip(vec, rv)]
                val = val - f * rval
        return vec, val

    def add(self, vec, val, what=""):
        vec, val = self._reduce([Fraction(x) for x in vec], Fraction(val))
        piv = next((i for i, a in enumerate(vec) if a != 0), None)
        if piv is None:
            if abs(val) > Fraction(1, 10 ** 6):
                raise _Inconsistent(f"the drawn values are inconsistent ({what})")
            return
        p = vec[piv]
        vec = [a / p for a in vec]
        val = val / p
        # keep earlier rows reduced against the new pivot (full RREF)
        new_rows = []
        for piv2, rv, rval in self.rows:
            f = rv[piv]
            if f != 0:
                rv = [a - f * b for a, b in zip(rv, vec)]
                rval = rval - f * val
            new_rows.append((piv2, rv, rval))
        new_rows.append((piv, vec, val))
        new_rows.sort(key=lambda r: r[0])
        self.rows = new_rows

    def value(self, vec):
        """Value of vec . arcs if determined, else None."""
        r, val = self._reduce([Fraction(x) for x in vec], Fraction(0))
        if any(a != 0 for a in r):
            return None
        return -val

    def free_dims(self) -> int:
        return self.k - len(self.rows)

    def param(self, vec):
        """vec . arcs as (constant, {free var: coefficient}) over the free (non-pivot) arcs."""
        piv = {r[0]: r for r in self.rows}
        free = [i for i in range(self.k) if i not in piv]
        const, co = Fraction(0), {f: Fraction(0) for f in free}
        for i, a in enumerate(vec):
            if a == 0:
                continue
            if i in piv:
                _, rv, rval = piv[i]
                const += a * rval
                for f in free:
                    co[f] -= a * rv[f]
            else:
                co[i] += a
        return const, co

    def feasible(self, ineqs) -> bool:
        """Is there an arc vector satisfying the equations and every (vec, lo): vec . arcs >= lo?
        Fourier-Motzkin elimination over the free arcs (at most a few)."""
        rows = []
        for vec, lo in ineqs:
            const, co = self.param(vec)
            rows.append((co, Fraction(lo) - const))        # co . t >= b
        free = sorted({f for co, _ in rows for f in co})
        for j in free:
            pos = [(c, b) for c, b in rows if c.get(j, 0) > 0]
            neg = [(c, b) for c, b in rows if c.get(j, 0) < 0]
            rest = [(c, b) for c, b in rows if c.get(j, 0) == 0]
            for cp, bp in pos:
                for cn, bn in neg:
                    sp, sn = cp[j], -cn[j]
                    c = {f: cp.get(f, 0) / sp + cn.get(f, 0) / sn for f in set(cp) | set(cn) if f != j}
                    rest.append((c, bp / sp + bn / sn))
            rows = rest
        return all(b <= 0 for _, b in rows)


class _Inconsistent(Exception):
    pass


class ArcModel:
    """Points on one circle in cyclic order; arcs a_i from order[i] to order[i+1]."""

    def __init__(self, order):
        self.order = list(order)
        self.k = len(order)
        self.pos = {p: i for i, p in enumerate(order)}

    def ccw(self, p, q):
        i, j = self.pos[p], self.pos[q]
        v = [Fraction(0)] * self.k
        t = i
        while t != j:
            v[t] = Fraction(1)
            t = (t + 1) % self.k
        return v, {self.order[(i + s) % self.k] for s in range(1, (j - i) % self.k)}

    def arc_avoid(self, p, q, avoid):
        """The arc between p and q that contains none of `avoid` (other points of the circle)."""
        avoid = set(avoid) - {p, q}
        hits = []
        for a, b in ((p, q), (q, p)):
            v, inside = self.ccw(a, b)
            if not inside & avoid:
                hits.append(v)
        if len(hits) != 1:
            raise Unsolvable(f"cannot tell which arc {p}{q} is meant (avoiding {sorted(avoid)})")
        return hits[0]

    def adjacent_arc(self, p, q):
        return self.arc_avoid(p, q, set(self.order))

    def full(self):
        return [Fraction(1)] * self.k


def _scale(v, c):
    return [c * a for a in v]


def _scb_add(u, v):
    return [a + b for a, b in zip(u, v)]


class AngleContext:
    """How each kind of angle of a figure maps onto the arcs."""

    def __init__(self, model: ArcModel, centre=None, tangents=None, crossings=None, externals=None):
        self.m = model
        self.centre = centre
        self.tangents = tangents or {}     # line point id -> (tangency point, +1 ccw side / -1 cw side)
        self.crossings = crossings or {}   # E -> [(P, P'), (Q, Q')] chords through E
        self.externals = externals or {}   # P -> [(near, far, other pts on the line)]; tangent: near == far == T

    def angle_options(self, p, v, q):
        """List of candidate arc functionals for angle PVQ (two for a central angle, else one)."""
        m = self.m
        on = m.pos
        if v == self.centre and p in on and q in on:
            return [m.ccw(p, q)[0], m.ccw(q, p)[0]]            # minor arc: decided by consistency
        if v in on:
            if p in on and q in on:                           # inscribed
                return [_scale(m.arc_avoid(p, q, [v]), Fraction(1, 2))]
            for x, y in ((p, q), (q, p)):                     # tangent-chord
                if x in self.tangents and self.tangents[x][0] == v and y in on:
                    side = self.tangents[x][1]
                    arc = m.ccw(v, y)[0] if side > 0 else m.ccw(y, v)[0]
                    return [_scale(arc, Fraction(1, 2))]
        if v in self.crossings:
            ch = self.crossings[v]
            ep = {a: (c if a == b0 else b0) for b0, c in ch for a in (b0, c)}   # endpoint -> other end
            if p in ep and q in ep and ep[p] != q:
                p2, q2 = ep[p], ep[q]
                a1 = m.arc_avoid(p, q, [p2, q2])
                a2 = m.arc_avoid(p2, q2, [p, q])
                return [_scale(_scb_add(a1, a2), Fraction(1, 2))]
        if v in self.externals:
            lines = self.externals[v]

            def line_of(pt):
                for near, far, extra in lines:
                    if pt in (near, far) or pt in extra:
                        return near, far
                return None
            l1, l2 = line_of(p), line_of(q)
            if l1 and l2 and l1 != l2:
                (n1, f1), (n2, f2) = l1, l2
                far = m.arc_avoid(f1, f2, {n1, n2} - {f1, f2})
                near = m.arc_avoid(n1, n2, {f1, f2} - {n1, n2})
                return [_scale(_scb_add(far, _scale(near, -1)), Fraction(1, 2))]
        raise Unsolvable(f"angle {p}{v}{q} is not an angle the circle theorems relate to the arcs")

    def solve(self, givens, target_options, extra_rows=(), target_is_central=False):
        """givens: [(options, value, is_central)]; target_options: list of functionals.
        Tries every choice of minor arc for central angles; returns the unique consistent answer."""
        answers = set()
        reasons = []
        choice_lists = [range(len(g[0])) for g in givens] + [range(len(target_options))]
        for choice in product(*choice_lists):
            lin = _Lin(self.m.k)
            try:
                lin.add(self.m.full(), 360, "arcs of the circle")
                for vec, val in extra_rows:
                    lin.add(vec, val)
                for (opts, val, _), c in zip(givens, choice):
                    lin.add(opts[c], _F(val), "given")
            except _Inconsistent as e:
                reasons.append(str(e))
                continue
            tgt = target_options[choice[-1]]
            x = lin.value(tgt)
            if x is None:
                reasons.append("asked angle not determined by the drawn values")
                continue
            # the reading must be realisable: every arc between neighbouring points positive and,
            # when the asked angle is central, its arc the minor one (a drawn central angle's value is
            # below 180, so its arc is automatically the minor one)
            eps = Fraction(1, 100)
            ineqs = []
            for i in range(self.m.k):
                e = [Fraction(0)] * self.m.k
                e[i] = Fraction(1)
                ineqs.append((e, eps))
            ok = x > 0
            if target_is_central:
                ok = ok and x < 180
            ok = ok and lin.feasible(ineqs)
            if ok:
                answers.add(x)
        if not answers:
            raise Unsolvable("no consistent reading of the figure: " + "; ".join(dict.fromkeys(reasons)))
        if len(answers) > 1:
            raise Unsolvable("ambiguous without the picture's geometry: the answer depends on which arc a central "
                             "angle stands on (the view does not record which circle points lie inside its wedge); "
                             f"candidates {sorted(float(a) for a in answers)}")
        return float(answers.pop())


def _central_side(ctx: AngleContext, g: GivenInfo, opts):
    """A central angle has two readings (arc on either side of the centre).  The figure shows which:
    if the view records the points lying inside the angle's wedge (`inside`, visible structure),
    keep the reading whose arc holds exactly those points of the circle; otherwise keep both and
    let the consistency search decide."""
    inside = getattr(g, "inside", None)
    if inside is None or len(opts) != 2:
        return opts
    p, _, q = g.ids
    want = set(inside) & set(ctx.m.order)
    keep = [o for o, (a, b) in zip(opts, ((p, q), (q, p))) if ctx.m.ccw(a, b)[1] == want]
    if not keep:
        raise Unsolvable(f"the points inside {g.name} ({sorted(want)}) match no arc {p}{q}")
    return keep          # both arcs empty of circle points: the consistency search decides


def _angle_rows(ctx: AngleContext, view: SolverView):
    """(options, value, is_central) for every drawn angle; (vec, value) rows for drawn arc measures."""
    rows, arc_rows = [], []
    for g in view.givens:
        if g.kind == "angle":
            if g.reflex:
                raise Unsolvable(f"reflex angle {g.name} not expected here")
            p, v, q = g.ids
            opts = _central_side(ctx, g, ctx.angle_options(p, v, q))
            rows.append((opts, _scb_num(g), len(opts) == 2))
        elif g.kind == "arc":
            a, b = g.ids
            arc_rows.append((ctx.m.adjacent_arc(a, b), _F(_scb_num(g))))
        else:
            raise Unsolvable(f"unexpected given {g.kind} {g.name} {g.text!r}")
    return rows, arc_rows


def _unknown_arc(ctx: AngleContext, view: SolverView, rows, arc_rows):
    """The arc labelled with the unknown when its label carries no element reference: it must be one of
    the arcs between neighbouring points intercepted by a drawn angle that is not itself labelled."""
    m = ctx.m
    given_arcs = {tuple(v) for v, _ in arc_rows}
    cands = []
    for opts, _, _ in rows:
        for vec in opts:
            for i in range(m.k):
                if vec[i] != 0:
                    e = [Fraction(0)] * m.k
                    e[i] = Fraction(1)
                    if tuple(e) not in given_arcs and e not in cands:
                        cands.append(e)
    if len(cands) != 1:
        raise Unsolvable(f"the label {view.unknown.text!r} names no element and {len(cands)} arcs could be meant")
    return cands


def _solve_angles(ctx: AngleContext, view: SolverView) -> float:
    rows, arc_rows = _angle_rows(ctx, view)
    u = view.unknown
    if u is None:
        raise Unsolvable("no unknown is drawn and the question names no angle")
    if u.kind == "angle":
        p, v, q = u.ids
        target = _central_side(ctx, u, ctx.angle_options(p, v, q))
    elif u.kind == "arc":
        target = [ctx.m.adjacent_arc(*u.ids)]
    elif u.kind == "other" and not u.ids:
        target = _unknown_arc(ctx, view, rows, arc_rows)
    else:
        raise Unsolvable(f"unknown {u.kind} {u.name!r} not supported")
    central = u.kind == "angle" and u.ids[1] == ctx.centre
    return ctx.solve(rows, target, arc_rows, target_is_central=central)


def _crossing_point(view: SolverView, on: set):
    """The point where the two drawn chords cross (a point that is neither on the circle nor an
    endpoint of any segment, and is not the centre)."""
    ends = {a for s in view.segments for a in s}
    cen = _circle(view)["center"]
    cand = [p for p in view.points if p not in on and p not in ends and p != cen and not p.startswith("_")]
    if len(cand) != 1:
        raise Unsolvable(f"cannot identify the crossing point of the chords ({cand})")
    return cand[0]


def _chords_order(chords):
    """Two crossing chords (P, P'), (Q, Q'): their endpoints alternate around the circle."""
    (a, c), (b, d) = chords
    return [a, b, c, d]


def _secant_lines(view: SolverView, P: str, on: set):
    """Lines through the external point P: [(near, far, extra_pts)], tangent lines have near == far."""
    out = []
    segs = _segset(view)
    for grp in view.lines:
        if P not in grp:
            continue
        cpts = [x for x in grp if x in on]
        rest = [x for x in grp if x not in on and x != P]
        if len(cpts) == 2:
            a, b = cpts
            # the drawn segment runs from P to the far point; the near point lies on it
            if frozenset((P, a)) in segs and frozenset((P, b)) in segs:
                raise Unsolvable(f"both {P}{a} and {P}{b} are drawn: cannot tell the near point of the secant")
            if frozenset((P, b)) in segs:
                near, far = a, b
            elif frozenset((P, a)) in segs:
                near, far = b, a
            else:
                raise Unsolvable(f"cannot tell the near and far points of the secant through {cpts}")
            out.append((near, far, rest))
        elif len(cpts) == 1:
            out.append((cpts[0], cpts[0], rest))
    return out


# =============================================================================
# C6 tangent_chord
# =============================================================================
@register_solver("tangent_chord")
def solve_tangent_chord(view: SolverView) -> float:
    circ = _circle(view)
    on = [p for p in circ["on"]]
    tg = _tangent_from_text(view)
    if tg is None:
        raise Unsolvable("the prompt does not say which line is the tangent")
    (l1, l2), at = tg
    # family convention: A, B, C run counter-clockwise; T is on the counter-clockwise side of A, S on the other
    order = [p for p in ("A", "B", "C") if p in on]
    if set(order) != set(on) or at != "A" or {l1, l2} != {"S", "T"}:
        raise Unsolvable(f"unexpected figure: circle points {on}, tangent {l1}{l2} at {at}")
    centre = circ["center"]
    if centre is not None and not _scb_centre_stated(view):
        raise Unsolvable("a centre is used but the prompt does not say it is the centre")
    ctx = AngleContext(ArcModel(order), centre=centre, tangents={"T": ("A", +1), "S": ("A", -1)})
    return _solve_angles(ctx, view)


# =============================================================================
# C7 chords_angle
# =============================================================================
@register_solver("chords_angle")
def solve_chords_angle(view: SolverView) -> float:
    circ = _circle(view)
    on = set(circ["on"])
    E = _crossing_point(view, on)
    # family convention: E is where chords AC and BD cross (any further segments, e.g. BC and AD, are sides)
    segs = _segset(view)
    if not {frozenset("AC"), frozenset("BD")} <= segs or not set("ABCD") <= on:
        raise Unsolvable("chords AC and BD are not both drawn")
    order = _chords_order([("A", "C"), ("B", "D")])
    ctx = AngleContext(ArcModel(order), crossings={E: [("A", "C"), ("B", "D")]})
    return _solve_angles(ctx, view)


# =============================================================================
# C8 external_angles
# =============================================================================
@register_solver("external_angles")
def solve_external_angles(view: SolverView) -> float:
    circ = _circle(view)
    on = set(circ["on"])
    outside = [p for p in view.points if p not in on and not p.startswith("_") and p != circ["center"]]
    if len(outside) != 1:
        raise Unsolvable(f"cannot identify the external point ({outside})")
    P = outside[0]
    lines = sorted(_secant_lines(view, P, on), key=lambda ln: ln[0] == ln[1])   # secant first, tangent last
    if len(lines) != 2:
        raise Unsolvable(f"expected two lines through {P}, found {len(lines)}")
    (n1, f1, _), (n2, f2, _) = lines
    if n2 == f2:                                   # tangent at T: order near, far, T (around the circle)
        T = n2
        tg = _tangent_from_text(view)
        if tg is None or tg[1] != T:
            raise Unsolvable("the prompt does not state the tangent")
        order = [n1, f1, T]
    elif n1 == f1:
        raise Unsolvable("tangent listed first; unexpected structure")
    else:
        # two secants from an external point: near1, far1, far2, near2 around the circle
        order = [n1, f1, f2, n2]
    if set(order) != on:
        raise Unsolvable(f"circle points {sorted(on)} do not match the lines through {P}")
    ctx = AngleContext(ArcModel(order), externals={P: lines})
    return _solve_angles(ctx, view)


# =============================================================================
# C11 circle_chase
# =============================================================================
@register_solver("circle_chase")
def solve_circle_chase(view: SolverView) -> float:
    circ = _circle(view)
    on = circ["on"]
    # family convention: the points on the circle are A, B, C, (D, E) counter-clockwise
    order = [p for p in "ABCDE" if p in on]
    if set(order) != set(on):
        raise Unsolvable(f"unexpected points on the circle {on}")
    centre = circ["center"]
    if centre is not None and not _scb_centre_stated(view):
        raise Unsolvable("the centre is drawn but the prompt does not say it is the centre")
    tangents = {}
    tg = _tangent_from_text(view)
    if tg is not None:
        (l1, l2), at = tg
        if {l1, l2} != {"T", "R"}:
            raise Unsolvable(f"unexpected tangent line {l1}{l2}")
        tangents = {"T": (at, +1), "R": (at, -1)}       # T on the counter-clockwise side
    elif any(p in view.points for p in ("T", "R")):
        raise Unsolvable("a tangent line is drawn but the prompt does not say it is a tangent")
    ctx = AngleContext(ArcModel(order), centre=centre, tangents=tangents)
    return _solve_angles(ctx, view)


# =============================================================================
# C9 power_of_point
# =============================================================================
def _quad_roots(a, b, c):
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return []
        return [-c / b]
    disc = b * b - 4 * a * c
    if disc < -1e-9 * max(1.0, b * b):
        return []
    s = math.sqrt(max(0.0, disc))
    r = [(-b + s) / (2 * a), (-b - s) / (2 * a)]
    return r if s > 0 else r[:1]


@register_solver("power_of_point")
def solve_power_of_point(view: SolverView) -> float:
    circ = _circle(view)
    on = set(circ["on"])
    ends = {a for s in view.segments for a in s}
    # ---- the point X and the lines through it -------------------------------------------
    m = None
    for c in view.conditions:
        m = re.match(r"^Chords ([A-Z])([A-Z]) and ([A-Z])([A-Z]) intersect at ([A-Z])\.$", c)
        if m:
            break
    lines = []                  # (kind, p1, p2): 'in' X between p1, p2; 'out' near p1, far p2; 'tan' p1 == p2
    if m:
        inv = _scb_ids_by_letter(view, m.groups())
        g = [inv.get(m.group(i)) for i in range(1, 6)]
        if None in g:
            raise Unsolvable("the chords condition names a point that is not drawn")
        X = g[4]
        if X in ends or X in on:
            raise Unsolvable("the crossing point is an endpoint")
        for a, b in ((g[0], g[1]), (g[2], g[3])):
            if frozenset((a, b)) not in _segset(view) or not {a, b} <= on:
                raise Unsolvable(f"chord {a}{b} is not drawn")
            lines.append(("in", a, b))
    else:
        outside = [p for p in view.points if p not in on and not p.startswith("_") and p != circ["center"]]
        if len(outside) != 1:
            raise Unsolvable(f"cannot identify the external point ({outside})")
        X = outside[0]
        for near, far, _ in _secant_lines(view, X, on):
            if near == far:
                tg = _tangent_from_text(view)
                if tg is None or tg[1] != near or X not in tg[0]:
                    raise Unsolvable(f"line {X}{near} is not stated to be a tangent")
                lines.append(("tan", near, near))
            else:
                lines.append(("out", near, far))
    if len(lines) != 2:
        raise Unsolvable(f"expected two lines through {X}, found {len(lines)}")

    # ---- every drawn piece as a linear expression (a, b) = a*x + b ------------------------
    pieces = {}
    for g in view.givens:
        if g.kind != "length":
            raise Unsolvable(f"unexpected given {g.kind} {g.name!r}")
        pieces[frozenset(g.ids)] = g.expr if g.value is None else (0.0, float(g.value))
    u = view.unknown
    if u is not None:
        if u.kind != "length":
            raise Unsolvable(f"unknown {u.kind} not supported")
        tgt = frozenset(u.ids)
    else:
        seg = _question_segment(view)
        if seg is None:
            raise Unsolvable("no unknown is drawn and the question names no segment")
        tgt = frozenset(seg)
        if tgt in pieces:
            raise Unsolvable("the asked segment is already labelled")
    if tgt in pieces:
        raise Unsolvable("the unknown's segment also carries a value")
    pieces[tgt] = (1.0, 0.0)

    # ---- per line: the two distances d1 = X-p1, d2 = X-p2 as linear expressions ---------------
    def ds(kind, p1, p2):
        k = lambda a, b: pieces.get(frozenset((a, b)))   # noqa: E731
        if kind == "tan":
            d = k(X, p1)
            if d is None:
                raise Unsolvable(f"tangent {X}{p1} is not labelled")
            return [d, d]
        x1, x2, w = k(X, p1), k(X, p2), k(p1, p2)
        # inside: p1-p2 = d1 + d2;  outside (p1 near, p2 far): X-p2 = X-p1 + p1-p2, i.e. d2 = d1 + w
        sgn = -1.0 if kind == "in" else 1.0
        if x1 is not None and x2 is not None:
            return [x1, x2]
        if x1 is not None and w is not None:
            return [x1, (w[0] + sgn * x1[0], w[1] + sgn * x1[1])]
        if x2 is not None and w is not None:
            if kind == "in":
                return [(w[0] - x2[0], w[1] - x2[1]), x2]
            return [(x2[0] - w[0], x2[1] - w[1]), x2]
        raise Unsolvable(f"line {p1}{p2} through {X} does not have two labelled pieces")
    prods = []
    for kind, p1, p2 in lines:
        (a1, b1), (a2, b2) = ds(kind, p1, p2)
        w = pieces.get(frozenset((p1, p2))) if kind != "tan" else None
        prods.append(((a1 * a2, a1 * b2 + a2 * b1, b1 * b2), (kind, (a1, b1), (a2, b2), w)))
    (A1, B1, C1), (A2, B2, C2) = prods[0][0], prods[1][0]
    roots = _quad_roots(A1 - A2, B1 - B2, C1 - C2)
    ok = []
    for r in roots:
        good = True
        for _, (kind, (a1, b1), (a2, b2), w) in prods:
            d1, d2 = a1 * r + b1, a2 * r + b2
            if d1 <= 1e-9 or d2 <= 1e-9 or (kind == "out" and d2 <= d1 + 1e-9):
                good = False
            if w is not None:                      # a third drawn piece on the line must agree
                wv = w[0] * r + w[1]
                if abs(wv - (d1 + d2 if kind == "in" else d2 - d1)) > 1e-6 * max(1.0, abs(wv)):
                    good = False
        for a, b in pieces.values():
            if a * r + b <= 1e-9:
                good = False
        if good and all(abs(r - o) > 1e-9 for o in ok):
            ok.append(r)
    if not ok:
        raise Unsolvable("no positive solution of the power-of-a-point equation consistent with every drawn piece")
    if len(ok) > 1:
        raise Unsolvable(f"two positive solutions {ok}")
    return ok[0]


# =============================================================================
# C10 chord_arc_sector
# =============================================================================
def _radius_given(view: SolverView, O: str, on: set):
    for g in view.givens:
        if g.kind == "length" and O in g.ids and (set(g.ids) - {O}) <= on:
            return g
    return None


@register_solver("chord_arc_sector")
def solve_chord_arc_sector(view: SolverView) -> float:
    if not _scb_centre_stated(view):
        raise Unsolvable("the prompt does not say which point is the centre")
    if view.circles:
        circ = _circle(view)
        O = circ["center"]
        if O is None:
            raise Unsolvable("the centre is not drawn")
        on = set(circ["on"])
    else:
        # only the arc of a sector is drawn: the stated centre and the ends of the radii drawn from it
        m = next((re.match(r"^([A-Z]) is the cent(?:re|er)", c) for c in view.conditions
                  if re.match(r"^([A-Z]) is the cent(?:re|er)", c)), None)
        inv = _scb_ids_by_letter(view, m.groups() if m else ())
        if m is None or m.group(1) not in inv:
            raise Unsolvable("cannot identify the centre")
        O = inv[m.group(1)]
        on = {b if a == O else a for a, b in view.segments if O in (a, b)}
        if len(on) != 2:
            raise Unsolvable(f"expected two radii from the centre, found {sorted(on)}")
    mode = view.kind.get("mode")
    u = view.unknown

    def is_radius(ids):
        return O in ids and (set(ids) - {O}) <= on and len(set(ids)) == 2

    def is_chord(ids):
        return set(ids) <= on and len(set(ids)) == 2

    if mode == "chord_distance":
        # perpendicular from the centre to the chord: right angle at M, so M bisects the chord and
        # r^2 = OM^2 + (AB/2)^2
        rights = [ra for ra in view.right_angles if O in (ra[0], ra[2])]
        if len(rights) != 1:
            raise Unsolvable("no right angle marked between the centre's segment and the chord")
        M = rights[0][1]
        other = rights[0][2] if rights[0][0] == O else rights[0][0]
        # the foot M must lie on a drawn chord (both ends on the circle), with the right angle's second
        # arm along it: only then does the perpendicular from the centre bisect that chord
        chord = [g_ for g_ in view.lines if M in g_ and len(set(g_) & on) == 2 and other in g_]
        if len(chord) != 1 or frozenset(set(chord[0]) & on) not in _segset(view):
            raise Unsolvable(f"the foot {M} of the perpendicular is not shown on a drawn chord")
        chord_ends = set(chord[0]) & on
        r = d = c = None
        for g in view.givens:
            if g.kind != "length":
                raise Unsolvable(f"unexpected given {g.name!r}")
            if is_radius(g.ids):
                if r is not None:
                    raise Unsolvable("two radii are labelled")
                r = _scb_num(g)
            elif set(g.ids) == {O, M}:
                d = _scb_num(g)
            elif set(g.ids) == chord_ends:
                c = _scb_num(g)
            else:
                raise Unsolvable(f"unexpected length {g.name!r}")
        if u is not None:
            if u.kind != "length":
                raise Unsolvable("unexpected unknown")
            ids = u.ids
        else:
            ids = _question_segment(view)
            if ids is None:
                raise Unsolvable("no unknown drawn and the question names no segment")
        if is_radius(ids):
            if d is None or c is None:
                raise Unsolvable("radius asked but OM or the chord is not labelled")
            return math.sqrt(d * d + (c / 2) ** 2)
        if set(ids) == {O, M}:
            if r is None or c is None:
                raise Unsolvable("distance asked but the radius or the chord is not labelled")
            return math.sqrt(r * r - (c / 2) ** 2)
        if set(ids) == chord_ends:
            if r is None or d is None:
                raise Unsolvable("chord asked but the radius or OM is not labelled")
            return 2 * math.sqrt(r * r - d * d)
        raise Unsolvable(f"asked segment {ids} not understood")

    # ---- sector-like modes: theta (central angle), r, and one of arc length / area / chord -------
    theta = r = L = S = c = None
    roles = [("angle" if g.kind == "angle" else "radius" if g.kind == "length" and is_radius(g.ids)
              else "chord" if g.kind == "length" and is_chord(g.ids) else g.kind) for g in view.givens]
    if len(roles) != len(set(roles)):
        raise Unsolvable(f"more than one given of the same kind ({roles}): which one is meant is unclear")
    for g in view.givens:
        if g.kind == "angle" and g.ids[1] == O:
            theta = _scb_num(g)
            if g.reflex and theta <= 180:
                raise Unsolvable("reflex angle drawn with a value <= 180")
        elif g.kind == "length" and is_radius(g.ids):
            r = _scb_num(g)
        elif g.kind == "length" and is_chord(g.ids):
            c = _scb_num(g)
        elif g.kind == "arc_length":
            L = _scb_num(g)
        elif g.kind == "area":
            S = _scb_num(g)
        else:
            raise Unsolvable(f"unexpected given {g.kind} {g.name!r}")
    if u is not None and u.kind == "angle":
        want = "theta"
    elif u is not None and u.kind == "length" and is_radius(u.ids):
        want = "r"
    elif u is not None and u.kind == "length" and is_chord(u.ids):
        want = "chord"
    elif u is not None and u.kind == "arc_length":
        # the x label names the length of an arc (its reference is 'the length of arc AB')
        if mode != "arc_length":
            raise Unsolvable(f"arc-length unknown in mode {mode}")
        want = "arc"
    elif u is not None and u.kind == "other" and not u.ids:
        # the x label sits on the arc (its label has no element reference); arc-length problems only
        if mode != "arc_length":
            raise Unsolvable(f"unknown label without an element in mode {mode}")
        want = "arc"
    elif u is None and re.search(r"\barea\b", view.question):
        if view.shaded < 1:
            raise Unsolvable("the question asks for a shaded area but nothing is shaded")
        want = "area"
    else:
        raise Unsolvable(f"cannot tell what is asked ({view.question!r})")

    def need(*vals):
        if any(v is None for v in vals):
            raise Unsolvable(f"{want} asked but a needed value is not drawn")

    if mode == "arc_length":                       # L = theta/360 * 2 pi r
        if want == "arc":
            need(theta, r)
            return theta / 360 * 2 * math.pi * r
        if want == "theta":
            need(L, r)
            return L * 360 / (2 * math.pi * r)
        if want == "r":
            need(L, theta)
            return L * 360 / (2 * math.pi * theta)
    elif mode == "sector_area":                    # S = theta/360 * pi r^2
        if want == "area":
            need(theta, r)
            return theta / 360 * math.pi * r * r
        if want == "theta":
            need(S, r)
            return S * 360 / (math.pi * r * r)
        if want == "r":
            need(S, theta)
            return math.sqrt(S * 360 / (math.pi * theta))
    elif mode == "segment_area":                   # minor segment = sector - triangle OAB
        if want == "area":
            need(theta, r)
            if theta >= 180:
                raise Unsolvable("segment with a reflex central angle")
            minor = theta / 360 * math.pi * r * r - 0.5 * r * r * math.sin(math.radians(theta))
            ask = view.kind.get("ask")
            if ask == "major":                     # the shaded region is the major segment
                return math.pi * r * r - minor
            if ask == "area":
                return minor
            raise Unsolvable(f"cannot tell which segment is shaded (ask={ask!r})")
    elif mode == "chord_from_angle":               # isosceles OAB: chord = 2 r sin(theta/2)
        if want == "chord":
            need(theta, r)
            return 2 * r * math.sin(math.radians(theta) / 2)
        if want == "r":
            need(theta, c)
            return c / (2 * math.sin(math.radians(theta) / 2))
    raise Unsolvable(f"mode {mode!r} with {want} asked is not supported")


# =============================================================================
# 13h. Independent solvers: measurement
# =============================================================================
# Independent solvers for the measurement families (section M of math_simulator.py):
# square_circle_shaded, semicircle_lunes, pythagorean, similar_triangles, quad_area, triangle_area.
#
# Each solver sees only a SolverView: the values drawn in the image (view.givens), the prompt's
# sentences, the figure's visible structure (points, segments, collinear groups, right-angle marks,
# parallel marks, ticks, shading) and the categorical problem type (view.kind).  Every answer is
# re-derived here from the geometry; nothing is read from coordinates, numeric parameters, the stored
# answer or the solution text.  When a fact the derivation needs is not available from the view
# (a value not drawn, a right angle neither marked nor stated, a parallel not stated, ...), the solver
# raises Unsolvable with the reason.
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple


PI = math.pi


# =============================================================================
# shared helpers (view access only)
# =============================================================================
def _letter(view: SolverView, pid: str) -> str:
    return view.points.get(pid) or pid


def _text(view: SolverView) -> str:
    return " ".join(view.conditions + [view.question])


def _need_len(view: SolverView, a: str, b: str, what: str = "") -> float:
    g = view.length(a, b)
    if g is None or g.value is None:
        raise Unsolvable(f"length {_letter(view, a)}{_letter(view, b)} {what}is not drawn".replace("  ", " "))
    return g.value


def _opt_len(view: SolverView, a: str, b: str) -> Optional[float]:
    g = view.length(a, b)
    return None if g is None or g.value is None else g.value


def _area_given(view: SolverView) -> Optional[float]:
    for g in view.given("area"):
        if g.value is not None and (g.text.lower().startswith("area") or "area" in g.name.lower()):
            return g.value
    return None


def _need_area(view: SolverView) -> float:
    a = _area_given(view)
    if a is None:
        raise Unsolvable("the area needed to find the unknown is not drawn")
    return a


def _unknown_ids(view: SolverView) -> Tuple[str, ...]:
    if view.unknown is None:
        raise Unsolvable(f"the unknown {view.answer_symbol} is not drawn")
    return tuple(view.unknown.ids)


def _need_unknown_segment(view: SolverView, a: str, b: str) -> None:
    ids = _unknown_ids(view)
    if view.unknown.kind != "length" or set(ids) != {a, b}:
        raise Unsolvable(f"expected the unknown on {a}{b}, found {view.unknown.kind} {ids}")


def _require(cond: bool, reason: str) -> None:
    if not cond:
        raise Unsolvable(reason)


def _has_phrase(view: SolverView, *phrases: str) -> bool:
    t = _text(view).lower()
    return any(p.lower() in t for p in phrases)


def _perp_pairs(view: SolverView) -> List[Tuple[str, str]]:
    """'XY ⊥ ZW' statements of the prompt as pairs of letter strings."""
    out = []
    for s in view.conditions:
        for m in re.finditer(r"([A-Z][A-Z]) ⊥ ([A-Z][A-Z])", s):
            out.append((m.group(1), m.group(2)))
    return out


def _ids_of(view: SolverView, letters: str) -> Optional[Tuple[str, ...]]:
    inv = {}
    for pid in view.points:
        inv.setdefault(_letter(view, pid), pid)
    try:
        return tuple(inv[ch] for ch in letters)
    except KeyError:
        return None


def _sms_collinear(view: SolverView, *pts: str) -> bool:
    s = set(pts)
    if len(s) <= 2:
        return True
    return any(s <= set(g) for g in view.lines)


def _right_at(view: SolverView, v: str, p: str, q: str) -> bool:
    """Is ∠PVQ = 90° known from the image (right-angle mark, possibly with an arm along a line
    through the vertex) or the text ('∠PVQ is a right angle', 'VP ⊥ VQ', 'right △' with v as
    the vertex opposite the hypotenuse is not used)?"""
    def same_ray(a, b):     # arm v->a and v->b along the same line (either direction ok for 90°)
        return a == b or _sms_collinear(view, v, a, b)
    for (mp, mv, mq) in view.right_angles:
        if mv != v:
            continue
        if (same_ray(mp, p) and same_ray(mq, q)) or (same_ray(mp, q) and same_ray(mq, p)):
            return True
    L = lambda x: _letter(view, x)  # noqa: E731
    for s in view.conditions:
        for pp, qq in ((p, q), (q, p)):
            if f"∠{L(pp)}{L(v)}{L(qq)} is a right angle" in s:
                return True
    for x, y in _perp_pairs(view):
        xi, yi = _ids_of(view, x), _ids_of(view, y)
        if not xi or not yi:
            continue
        for l1, l2 in ((xi, yi), (yi, xi)):
            # l1 passes through v and p (or q), l2 through v-line of q (or p)
            for a, b in ((p, q), (q, p)):
                if _sms_collinear(view, v, a, *l1) and _sms_collinear(view, v, b, *l2):
                    return True
    return False


def _perp_known(view: SolverView, src: str, foot: str, base: Sequence[str]) -> bool:
    """Is segment src-foot perpendicular to the line through base (foot on that line)?"""
    for b in base:
        if b != foot and _right_at(view, foot, src, b):
            return True
    for x, y in _perp_pairs(view):
        xi, yi = _ids_of(view, x), _ids_of(view, y)
        if not xi or not yi:
            continue
        for l1, l2 in ((xi, yi), (yi, xi)):
            if set(l1) == {src, foot} and _sms_collinear(view, foot, *base, *l2):
                return True
    return False


def _right_vertex(view: SolverView, tri: Sequence[str]) -> str:
    """The vertex of triangle `tri` whose angle is known to be right."""
    for v in tri:
        p, q = [t for t in tri if t != v]
        if _right_at(view, v, p, q):
            return v
    raise Unsolvable(f"no right angle of triangle {''.join(_letter(view, t) for t in tri)} is marked or stated")


def _is_square_number(x: float) -> bool:
    r = round(math.sqrt(x))
    return abs(r * r - x) < 1e-9


# =============================================================================
# square_circle_shaded
# =============================================================================
_SQ_PHRASES = {
    "inscribed": ("touches all four sides", "inscribed in the square"),
    "corner_quarters": ("quarter circles centred at", "centre of a quarter circle"),
    "quarter_A": ("is a quarter circle centred at",),
    "lens": ("are quarter circles centred at", "each arc is a quarter circle"),
    "circumcircle": ("square is inscribed in the circle",),
    "flower": ("is a diameter of a semicircle",),
    "window": ("semicircle on", "topped by a semicircle"),
}


@register_solver("square_circle_shaded")
def solve_square_circle_shaded(view: SolverView) -> float:
    v = view.kind.get("variant")
    if v not in _SQ_PHRASES:
        raise Unsolvable(f"unknown variant {v!r}")
    _require(_has_phrase(view, *_SQ_PHRASES[v]), f"the prompt does not describe the {v} construction")
    _require(not (view.kind.get("invert") and v in ("circumcircle", "window")),
             f"no complementary shading is defined for the {v} figure")
    if v == "window":
        _require(_has_phrase(view, "rectangle"), "the prompt does not say the base is a rectangle")
        w = _need_len(view, "A", "B")           # bottom edge = diameter of the semicircle (DC = AB)
        h = _need_len(view, "B", "C")
        r = w / 2
        if view.kind.get("ask") == "perimeter":
            _require("perimeter" in view.question.lower(), "question does not ask for the perimeter")
            _require(_has_phrase(view, "dashed line is not part of the perimeter"),
                     "the prompt does not exclude the dashed diameter from the perimeter")
            # bottom + two sides + half circumference (π·w/2)
            return w + 2 * h + PI * r
        _require("perimeter" not in view.question.lower(), "question asks perimeter, variant is area")
        return w * h + PI * r * r / 2
    _require(_has_phrase(view, "square"), "the prompt does not say the quadrilateral is a square")
    s = _need_len(view, "A", "B")
    inv = bool(view.kind.get("invert"))
    sq = s * s
    if v == "inscribed":                   # circle radius s/2
        circle = PI * (s / 2) ** 2
        return circle if inv else sq - circle
    if v == "corner_quarters":             # four quarter circles of radius s/2 = one full circle
        quarters = 4 * (PI * (s / 2) ** 2 / 4)
        return quarters if inv else sq - quarters
    if v == "quarter_A":                   # quarter circle of radius s
        quarter = PI * s * s / 4
        return quarter if inv else sq - quarter
    if v == "lens":                        # lens = two circular segments (quarter circle - half square)
        lens = 2 * (PI * s * s / 4 - s * s / 2)
        return sq - lens if inv else lens
    if v == "circumcircle":                # diagonal s√2 is a diameter
        R2 = (s * math.sqrt(2) / 2) ** 2
        return PI * R2 - sq
    if v == "flower":                      # 4 semicircles cover square once + petals twice
        semis = 4 * (PI * (s / 2) ** 2 / 2)
        petals = semis - sq
        return sq - petals if inv else petals
    raise Unsolvable(f"unhandled variant {v}")


# =============================================================================
# semicircle_lunes
# =============================================================================
def _semi_side(view: SolverView, g: GivenInfo) -> Optional[frozenset]:
    m = re.search(r"semicircle on ([A-Z])([A-Z])", g.name)
    if m:
        ids = _ids_of(view, m.group(1) + m.group(2))
        if ids:
            return frozenset(ids)
    return frozenset(g.ids) if len(g.ids) == 2 else None


@register_solver("semicircle_lunes")
def solve_semicircle_lunes(view: SolverView) -> float:
    tri = ("A", "B", "C")
    v = view.kind.get("variant")
    rv = _right_vertex(view, tri)
    legs = [frozenset((rv, t)) for t in tri if t != rv]
    hyp = frozenset(t for t in tri if t != rv)
    sides = legs + [hyp]
    _require(_has_phrase(view, "semicircle"), "the prompt does not mention the semicircles")
    # squared side lengths from drawn lengths (d) and from drawn semicircle areas (S = π d²/8)
    d2: Dict[frozenset, float] = {}
    for g in view.given("length"):
        if g.value is not None and frozenset(g.ids) in sides:
            d2[frozenset(g.ids)] = g.value ** 2
    area_on = {}
    for g in view.given("area"):
        if g.value is None:
            continue
        side = _semi_side(view, g)
        if side in sides:
            area_on[side] = g.value
            d2.setdefault(side, 8 * g.value / PI)
    if v in ("areas", "leg"):
        # a drawn π label is only known to be an area when the prompt says so; a value stated in
        # the text ("The area of the semicircle on AC is 32π") names itself
        _require(_has_phrase(view, "areas of the semicircles", "areas of semicircles")
                 or all(g.source == "text" for g in view.given("area")),
                 "the prompt does not say the π labels are semicircle areas")
    # Pythagoras on the squares
    missing = [s for s in sides if s not in d2]
    if len(missing) == 1:
        m = missing[0]
        if m == hyp:
            d2[m] = sum(d2[l] for l in legs)
        else:
            other = [l for l in legs if l != m][0]
            d2[m] = d2[hyp] - d2[other]
    elif missing:
        raise Unsolvable("fewer than two sides of the right triangle are determined by the labels")
    S = {s: PI * d2[s] / 8 for s in sides}

    if v == "lunes":
        _require(_has_phrase(view, "passes through"), "the prompt does not say the big semicircle passes through C")
        _require(view.shaded == 2, "expected the two lunes shaded")
        # lunes = S(leg1) + S(leg2) + T - S(hyp) = T (since S(leg1) + S(leg2) = S(hyp))
        T = 0.5 * math.sqrt(d2[legs[0]] * d2[legs[1]])
        return S[legs[0]] + S[legs[1]] + T - S[hyp]
    if v == "leg":
        ids = _unknown_ids(view)
        _require(view.unknown.kind == "length" and frozenset(ids) in sides, "the unknown is not a side")
        _require(frozenset(ids) not in area_on and view.length(*ids) is None, "the unknown side is also given")
        return math.sqrt(d2[frozenset(ids)])
    if v == "areas":
        unk = [s for s in sides if s not in area_on]
        _require(len(unk) == 1, "expected exactly one semicircle without an area label")
        _require(view.unknown is not None, "the unknown x is not drawn")
        return S[unk[0]]
    if v == "sides":
        target = None
        for s in view.conditions:
            m = re.search(r"is the area of the semicircle on ([A-Z])([A-Z])", s)
            if m:
                ids = _ids_of(view, m.group(1) + m.group(2))
                target = frozenset(ids) if ids else None
        _require(target in sides, "the prompt does not say which semicircle x is")
        return S[target]
    raise Unsolvable(f"unknown variant {v!r}")


# =============================================================================
# pythagorean
# =============================================================================
def _pyth_propagate(view: SolverView, sq: Dict[frozenset, float]) -> None:
    """Apply Pythagoras in every drawn triangle with a known right angle until nothing changes."""
    segs = {frozenset(s) for s in view.segments}
    tris = set()
    for v in view.points:
        for p in view.points:
            for q in view.points:
                if len({v, p, q}) == 3 and frozenset((v, p)) in segs and frozenset((v, q)) in segs \
                        and frozenset((p, q)) in segs and p < q:
                    tris.add((v, p, q))
    changed = True
    while changed:
        changed = False
        for v, p, q in tris:
            if not _right_at(view, v, p, q):
                continue
            l1, l2, h = frozenset((v, p)), frozenset((v, q)), frozenset((p, q))
            have = [k for k in (l1, l2, h) if k in sq]
            if len(have) != 2:
                continue
            if h not in sq:
                sq[h] = sq[l1] + sq[l2]
            elif l1 not in sq:
                sq[l1] = sq[h] - sq[l2]
            else:
                sq[l2] = sq[h] - sq[l1]
            changed = True


def _altitude_solve(view: SolverView, known: Dict[str, float]) -> Dict[str, float]:
    """Right triangle ACB (right angle at C), altitude CH onto AB; p = AH, q = HB.
    a = BC, b = AC, c = AB, h = CH.  Determine p, q from any two known quantities."""
    k = known
    p = q = None
    if "p" in k and "q" in k:
        p, q = k["p"], k["q"]
    elif "a" in k and "b" in k:
        c = math.hypot(k["a"], k["b"])
        p, q = k["b"] ** 2 / c, k["a"] ** 2 / c          # leg² = adjacent segment × hypotenuse
    elif "c" in k and "p" in k:
        p, q = k["p"], k["c"] - k["p"]
    elif "c" in k and "q" in k:
        p, q = k["c"] - k["q"], k["q"]
    elif "b" in k and "c" in k:
        p = k["b"] ** 2 / k["c"]
        q = k["c"] - p
    elif "a" in k and "c" in k:
        q = k["a"] ** 2 / k["c"]
        p = k["c"] - q
    elif "h" in k and "p" in k:
        p, q = k["p"], k["h"] ** 2 / k["p"]              # h² = p·q
    elif "h" in k and "q" in k:
        p, q = k["h"] ** 2 / k["q"], k["q"]
    elif "b" in k and "h" in k:
        p = math.sqrt(k["b"] ** 2 - k["h"] ** 2)
        q = k["h"] ** 2 / p
    elif "a" in k and "h" in k:
        q = math.sqrt(k["a"] ** 2 - k["h"] ** 2)
        p = k["h"] ** 2 / q
    elif "b" in k and "p" in k:
        p = k["p"]
        q = k["b"] ** 2 / p - p
    elif "a" in k and "q" in k:
        q = k["q"]
        p = k["a"] ** 2 / q - q
    elif "a" in k and "p" in k:                          # a² = q(p + q)
        p = k["p"]
        q = (-p + math.sqrt(p * p + 4 * k["a"] ** 2)) / 2
    elif "b" in k and "q" in k:
        q = k["q"]
        p = (-q + math.sqrt(q * q + 4 * k["b"] ** 2)) / 2
    if p is None or q is None or p <= 0 or q <= 0:
        raise Unsolvable(f"the altitude figure is not determined by the drawn values {sorted(k)}")
    c = p + q
    return {"p": p, "q": q, "c": c, "h": math.sqrt(p * q), "b": math.sqrt(p * c), "a": math.sqrt(q * c)}


@register_solver("pythagorean")
def solve_pythagorean(view: SolverView) -> float:
    v = view.kind.get("variant")
    ids = _unknown_ids(view)
    _require(view.unknown.kind == "length", "the unknown is not a length")
    target = frozenset(ids)
    if v == "altitude":
        _require(all(x in view.points for x in "ABCH"), "expected triangle ABC with altitude foot H")
        _require(_sms_collinear(view, "A", "H", "B"), "H is not shown on AB")
        _require(_right_at(view, "C", "A", "B"), "the right angle at C is neither marked nor stated")
        _require(_perp_known(view, "C", "H", ("A", "B")), "CH ⊥ AB is neither marked nor stated")
        names = {frozenset("BC"): "a", frozenset("AC"): "b", frozenset("AB"): "c",
                 frozenset("AH"): "p", frozenset("HB"): "q", frozenset("CH"): "h"}
        known = {}
        for g in view.given("length"):
            if g.value is not None and frozenset(g.ids) in names:
                known[names[frozenset(g.ids)]] = g.value
        _require(target in names, "the unknown is not a segment of the figure")
        _require(names[target] not in known, "the unknown is also drawn as a given")
        return _altitude_solve(view, known)[names[target]]
    # hypotenuse / leg / surd / stacked: Pythagoras in each right triangle, chained
    sq: Dict[frozenset, float] = {}
    for g in view.given("length"):
        if g.value is not None:
            sq[frozenset(g.ids)] = g.value ** 2
    _require(target not in sq, "the unknown is also drawn as a given")
    _pyth_propagate(view, sq)
    if target not in sq:
        raise Unsolvable("the unknown side is not reachable by Pythagoras from the drawn values and right angles")
    _require(sq[target] > 0, "Pythagoras gives a non-positive square")
    return math.sqrt(sq[target])


# =============================================================================
# similar_triangles
# =============================================================================
Lin = Tuple[float, float]       # a·x + b


def _lin_add(u: Lin, w: Lin, sgn: int = 1) -> Lin:
    return (u[0] + sgn * w[0], u[1] + sgn * w[1])


@register_solver("similar_triangles")
def solve_similar_triangles(view: SolverView) -> float:
    ids = _unknown_ids(view)
    _require(view.unknown.kind == "length", "the unknown is not a length")
    sym_x = (1.0, 0.0)
    known: Dict[frozenset, Lin] = {}
    for g in view.given("length"):
        if g.value is not None:
            known[frozenset(g.ids)] = (0.0, g.value)
        elif g.expr is not None:
            known[frozenset(g.ids)] = (float(g.expr[0]), float(g.expr[1]))
    known[frozenset(ids)] = sym_x

    # the two parallel segments: from the arrow marks, confirmed by a '∥' statement
    par = {}
    for a, b, n in view.parallels:
        par.setdefault(n, []).append((a, b))
    pairs = [v_ for v_ in par.values() if len(v_) == 2]
    stated = []
    for s in view.conditions:
        for m in re.finditer(r"([A-Z][A-Z]) ∥ ([A-Z][A-Z])", s):
            x1, x2 = _ids_of(view, m.group(1)), _ids_of(view, m.group(2))
            if x1 and x2:
                stated.append((frozenset(x1), frozenset(x2)))
    if not pairs and stated:
        pairs = [[tuple(stated[0][0]), tuple(stated[0][1])]]
    _require(len(pairs) >= 1, "no pair of parallel segments is marked or stated")
    (s1, s2) = pairs[0]

    # apex O: common point of two drawn lines, each through one endpoint of each parallel segment
    lines = [set(g) for g in view.lines]
    config = None
    for i in range(len(lines)):
        for j in range(len(lines)):
            if i == j:
                continue
            common = lines[i] & lines[j]
            if len(common) != 1:
                continue
            O = next(iter(common))
            P1 = [p for p in s1 if p in lines[i] and p != O]
            Q1 = [p for p in s1 if p in lines[j] and p != O]
            P2 = [p for p in s2 if p in lines[i] and p != O]
            Q2 = [p for p in s2 if p in lines[j] and p != O]
            if len(P1) == len(Q1) == len(P2) == len(Q2) == 1:
                config = (O, P1[0], Q1[0], P2[0], Q2[0], lines[i], lines[j])
                break
        if config:
            break
    _require(config is not None, "cannot find two lines through a common point cutting the parallel segments")
    O, P1, Q1, P2, Q2, line1, line2 = config

    segs = [set(s) for s in view.segments]

    def between(line: set) -> Optional[str]:
        """The point of a 3-point line that lies between the other two: the one that is not an
        endpoint of the single drawn segment carrying the line.  Anything else -> None (the
        solver then refuses rather than guess the order)."""
        on = {frozenset(s) for s in segs if len(s) == 2 and s <= line}
        if len(on) == 1:                       # one drawn segment spans the line
            inner = line - set(next(iter(on)))
            return next(iter(inner)) if len(inner) == 1 else None
        # two drawn segments on the line are either the two pieces (sharing the middle point) or
        # the whole plus one piece (sharing an end point): the order is not readable from the view
        return None

    def L(a: str, b: str) -> Optional[Lin]:
        """Length a-b as a linear expression in x: drawn directly, or as a sum / difference of
        the two drawn pieces of a 3-point line."""
        k = frozenset((a, b))
        if k in known:
            return known[k]
        for line in (line1, line2):
            if a in line and b in line and len(line) == 3:
                m = next(iter(line - {a, b}))
                mid = between(line)
                la, lb = known.get(frozenset((a, m))), known.get(frozenset((m, b)))
                if mid is None or la is None or lb is None:
                    return None
                if mid == m:                      # a - m - b
                    return _lin_add(la, lb)
                if mid == a:                      # m - a - b: ab = mb - ma
                    return _lin_add(lb, la, -1)
                return _lin_add(la, lb, -1)       # a - b - m: ab = am - bm
        return None

    ratios = []     # (num, den) pairs all equal to the similarity ratio
    for num, den in ((L(O, P1), L(O, P2)), (L(O, Q1), L(O, Q2)), (L(P1, Q1), L(P2, Q2))):
        if num is not None and den is not None:
            ratios.append((num, den))
    eqs = []
    for i in range(len(ratios)):
        for j in range(i + 1, len(ratios)):
            (n1, d1), (n2, d2) = ratios[i], ratios[j]
            # n1·d2 − n2·d1 = 0 : quadratic in x
            A = n1[0] * d2[0] - n2[0] * d1[0]
            B = n1[0] * d2[1] + n1[1] * d2[0] - n2[0] * d1[1] - n2[1] * d1[0]
            C = n1[1] * d2[1] - n2[1] * d1[1]
            if abs(A) > 1e-12 or abs(B) > 1e-12:
                eqs.append((A, B, C))
    _require(bool(eqs), "no similarity equation involves x (a needed length is not drawn)")
    A, B, C = eqs[0]
    if abs(A) < 1e-12:
        roots = [-C / B]
    else:
        disc = B * B - 4 * A * C
        _require(disc >= -1e-9, "the similarity equation has no real solution")
        sd = math.sqrt(max(0.0, disc))
        roots = [(-B + sd) / (2 * A), (-B - sd) / (2 * A)]

    def admissible(x: float) -> bool:
        # every drawn length and every length used in a ratio (sums / differences of drawn
        # pieces) must come out positive
        vals = [u[0] * x + u[1] for u in known.values()]
        vals += [u[0] * x + u[1] for nd in ratios for u in nd]
        if any(v_ <= 1e-12 for v_ in vals):
            return False
        return all(abs(a_ * x * x + b_ * x + c_) < 1e-7 * max(1.0, abs(x) ** 2) for a_, b_, c_ in eqs)
    good = sorted({round(r, 12) for r in roots if admissible(r)})
    _require(len(good) == 1, f"the similarity equations give {len(good)} admissible values of x")
    return good[0]


# =============================================================================
# quad_area
# =============================================================================
@register_solver("quad_area")
def solve_quad_area(view: SolverView) -> float:
    shape = view.kind.get("shape")
    q = view.question.lower()
    ask = "perimeter" if "perimeter" in q else ("x" if view.unknown is not None else "area")
    _require(ask == view.kind.get("ask") or (ask == "x" and view.kind.get("ask") == "height"),
             f"question {view.question!r} does not match the problem type")
    if ask == "area":
        _require(view.shaded >= 1 or "area" in q, "question does not ask for an area")

    if shape == "rectangle":
        _require(_has_phrase(view, "rectangle"), "the prompt does not say ABCD is a rectangle")
        w = _need_len(view, "A", "B")
        if ask == "x":
            _need_unknown_segment(view, "B", "C")
            return _need_area(view) / w            # area = length × width
        h = _need_len(view, "B", "C")
        return w * h if ask == "area" else 2 * (w + h)

    if shape == "parallelogram":
        _require(_has_phrase(view, "parallelogram"), "the prompt does not say ABCD is a parallelogram")
        if ask == "perimeter":
            dc = _need_len(view, "D", "C")
            ah = _need_len(view, "A", "H")
            dh = _need_len(view, "D", "H")
            _require(_sms_collinear(view, "A", "H", "B") and _perp_known(view, "D", "H", ("A", "B")),
                     "DH ⊥ AB is not shown")
            ad = math.hypot(ah, dh)                # right triangle AHD
            return 2 * (dc + ad)                   # AB = DC, BC = AD
        base = _need_len(view, "A", "B")
        _require(_perp_known(view, "D", "H", ("A", "B")), "the height DH is not marked perpendicular to AB")
        if ask == "x":
            _need_unknown_segment(view, "D", "H")
            return _need_area(view) / base         # area = base × height
        return base * _need_len(view, "D", "H")

    if shape in ("trapezoid", "right_trapezoid"):
        _require(_has_phrase(view, "AB ∥ DC"), "the prompt does not say AB ∥ DC")
        if shape == "trapezoid":
            hseg = ("D", "H")
            _require(_perp_known(view, "D", "H", ("A", "B")), "the height DH is not marked perpendicular to AB")
        else:
            hseg = ("D", "A")
            _require(_right_at(view, "A", "B", "D") and _right_at(view, "D", "A", "C"),
                     "the right angles at A and D are not marked")
        ab = _need_len(view, "A", "B")
        dc = _need_len(view, "D", "C")
        if ask == "x":
            _need_unknown_segment(view, *hseg)
            return 2 * _need_area(view) / (ab + dc)   # area = ½(AB + DC)·h
        h = _need_len(view, *hseg)
        if ask == "area":
            return (ab + dc) / 2 * h
        if shape == "trapezoid":
            _require(_has_phrase(view, "AD = BC") or
                     {(t[0], t[1]) for t in view.ticks} >= {("A", "D"), ("B", "C")},
                     "the trapezoid is not shown to be isosceles")
            ah = abs(ab - dc) / 2                  # isosceles: equal overhangs on each side
            leg = math.hypot(ah, h)
            return ab + dc + 2 * leg
        bc = math.hypot(ab - dc, h)                # drop a perpendicular from C
        return ab + dc + h + bc

    if shape == "rhombus":
        _require(_has_phrase(view, "rhombus"), "the prompt does not say ABCD is a rhombus")
        _require(_sms_collinear(view, "A", "E", "C") and _sms_collinear(view, "B", "E", "D"),
                 "the diagonals' intersection E is not shown")
        ae = _need_len(view, "A", "E")             # half diagonals (diagonals bisect each other)
        if ask == "x":
            _need_unknown_segment(view, "E", "D")
            # area = ½·AC·BD = ½·(2AE)·(2ED)
            return _need_area(view) / (2 * ae)
        ed = _need_len(view, "E", "D")
        if ask == "area":
            return 0.5 * (2 * ae) * (2 * ed)
        return 4 * math.hypot(ae, ed)              # perpendicular diagonals: side² = AE² + ED²

    if shape == "l_shape":
        _require(_has_phrase(view, "all corners are right angles"), "the prompt does not say all corners are right")
        W = _need_len(view, "A", "B")
        H = _need_len(view, "F", "A")
        if ask == "area":
            wn = _need_len(view, "C", "D")
            hn = _need_len(view, "D", "E")
            _require(0 < wn < W and 0 < hn < H, "notch larger than the shape")
            return W * H - wn * hn                 # bounding rectangle minus the notch
        # edges AB, BC, CD, DE, EF, FA: the horizontal ones (CD + EF = AB) add to 2·AB and the
        # vertical ones (BC + DE = FA) to 2·FA, whatever the notch size
        return 2 * W + 2 * H
    raise Unsolvable(f"unknown shape {shape!r}")


# =============================================================================
# triangle_area
# =============================================================================
@register_solver("triangle_area")
def solve_triangle_area(view: SolverView) -> float:
    tri = ("A", "B", "C")
    a = _need_len(view, "B", "C")
    b = _need_len(view, "A", "C")
    c = _need_len(view, "A", "B")
    _require(a + b > c and a + c > b and b + c > a, "the three drawn sides violate the triangle inequality")
    s = (a + b + c) / 2
    T = math.sqrt(s * (s - a) * (s - b) * (s - c))        # Heron
    if view.unknown is None:
        _require("area" in view.question.lower(), "question does not ask for the area")
        return T
    ids = _unknown_ids(view)
    _require(view.unknown.kind == "length" and len(ids) == 2, "the unknown is not a segment")
    src = [p for p in ids if p in tri]
    foot = [p for p in ids if p not in tri]
    _require(len(src) == 1 and len(foot) == 1, "the unknown is not a segment from a vertex to a foot")
    src, foot = src[0], foot[0]
    base = tuple(t for t in tri if t != src)
    _require(_sms_collinear(view, foot, *base), "the foot of the altitude is not on the opposite side line")
    _require(_perp_known(view, src, foot, base), "the altitude is neither marked nor stated perpendicular")
    blen = _need_len(view, *base)
    return 2 * T / blen                                      # area = ½·base·height


# =============================================================================
# 13. Output, batch generation, replay
# =============================================================================
def problem_record(prob: Problem, dl: DrawList) -> dict:
    f = prob.figure
    givens = []
    for m in f.angles:
        if m.text and m.role == "given":
            givens.append({"type": "angle", "at": prob.letters.get(m.v, m.v),
                           "angle": prob.text("{" + m.p + "}{" + m.v + "}{" + m.q + "}"),
                           "text": prob.plain(m.text), "value": m.value})
        elif m.right:
            givens.append({"type": "right_angle", "angle": prob.text("{" + m.p + "}{" + m.v + "}{" + m.q + "}")})
    for m in f.lengths:
        if m.role == "given":
            givens.append({"type": "length", "segment": prob.text("{" + m.a + "}{" + m.b + "}"),
                           "text": prob.plain(m.text), "value": m.value})
    for fl in f.labels:
        if fl.role == "given":
            givens.append({"type": "label", "text": prob.plain(fl.text)})
    return {
        "id": prob.id,
        "family": prob.family,
        "difficulty": prob.difficulty,
        "seed": prob.seed,
        "question": prob.question_plain(),
        "answer": prob.answer.to_json(),
        "params": prob.params,
        "letters": prob.letters,
        "givens": givens,
        "checks_ok": all(c.ok for c in prob.checks),
        "checks": [c.to_json() for c in prob.checks],
        "layout": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in dl.meta.items()},
        "style": dataclasses.asdict(prob.style) if prob.style else None,
        "version": __version__,
    }


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, float):
        return o if math.isfinite(o) else str(o)
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return str(o)


@dataclass
class Job:
    index: int
    family: str
    seed: int
    overrides: Dict[str, Any]
    preset: Optional[str]
    question: Optional[str]
    style: Style
    nice_only: bool = False
    vlm: Optional[str] = None          # values_location for the vision-language export, or None
    exclude: Optional[frozenset] = None  # problem keys (family + params) that must not be produced
    verify: bool = False               # --vlm: run every verification check right after rendering


def _prepare(job: Job, show_answer: bool):
    if job.vlm:
        return _prepare_vlm(job)
    prob, dl = generate_problem(job.family, job.seed, job.overrides, job.style, job.preset,
                                job.question, job.nice_only, index=job.index)
    dla = None
    if show_answer:
        # same Problem and same layout -> the answer image shows exactly the same figure
        dla = answer_drawlist(prob, dl, job.style)
    return prob, dl, dla


def problem_key(family: str, params: Dict[str, Any]) -> str:
    """Identity of a problem: its family and fully resolved parameters."""
    def norm(v):
        if isinstance(v, float):
            return round(v, 6)
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        return v
    return family + "|" + json.dumps({k: norm(v) for k, v in params.items()}, sort_keys=True, default=str)


def content_key(rec: dict) -> str:
    """Identity of what a solver sees: family, prompt, answer and the drawn/stated givens
    (two problems that differ only in orientation or other invisible parameters are the same)."""
    it = rec.get("vlm") or {}
    giv = sorted((g.get("type", ""), g.get("angle") or g.get("segment") or "", g.get("text") or "")
                 for g in rec.get("givens", []))
    return "content|" + rec["family"] + "|" + json.dumps([it.get("problem"), it.get("answer"), giv],
                                                         ensure_ascii=False)


def record_keys(rec: dict) -> Tuple[str, str]:
    pk, ck = problem_key(rec["family"], rec["params"]), content_key(rec)
    if rec.get("role") == "cf":
        orig_pk = rec.get("orig_problem_key") or rec.get("pair_id") or ""
        return f"cf|{orig_pk}|{pk}", f"cf|{orig_pk}|{ck}"
    return pk, ck


def load_problem_keys(manifest: str) -> frozenset:
    keys = set()
    for line in open(manifest):
        if line.strip():
            r = json.loads(line)
            if "error" not in r:
                keys.update(record_keys(r))
    return frozenset(keys)


EXCLUDE_RETRIES = 40


def _prepare_excluding(job: Job, show_answer: bool):
    """Like _prepare, but a problem whose family+params is in job.exclude is replaced by a
    fresh sample (derived seed); the number of replacements is recorded."""
    base = dataclasses.replace(job, exclude=None)
    for k in range(EXCLUDE_RETRIES + 1):
        jk = base if k == 0 else dataclasses.replace(base, seed=seed_for(job.seed, job.family, 10_000 + k))
        out = _prepare(jk, show_answer)
        prob_ = out[0]
        keys = {problem_key(job.family, prob_.params)}
        if getattr(prob_, "vlm", None):
            keys.add(content_key({"family": job.family, "vlm": prob_.vlm[0],
                                  "givens": problem_record(prob_, out[1])["givens"]}))
        if not keys & job.exclude:
            prob_.replaced_duplicates = k
            return out
    raise GenerationError(f"{job.family}: every sample duplicated an excluded problem "
                          f"({EXCLUDE_RETRIES + 1} tries)")


def _prepare_vlm(job: Job):
    """Problem + diagram for the --vlm export.  The diagram is laid out strictly inside the
    generation retry loop, so a problem whose diagram labels would touch lines, arcs or each
    other is resampled like any other invalid sample."""
    def build(overrides):
        def post(prob):
            prob.vlm = vlm_item(prob, job.style, job.vlm, strict=True)
        try:
            prob, _ = generate_problem(job.family, job.seed, overrides, job.style, job.preset,
                                       job.question, job.nice_only, index=job.index, post=post)
        except GenerationError:      # fully fixed parameters: keep the problem, flag the layout
            prob, _ = generate_problem(job.family, job.seed, overrides, job.style, job.preset,
                                       job.question, job.nice_only, index=job.index)
        if not hasattr(prob, "vlm"):
            prob.vlm = vlm_item(prob, job.style, job.vlm, strict=False)   # raises for 2-dp answers
        return prob
    prob = build(job.overrides)
    item, dl, meta = prob.vlm
    if (meta["values_kept_in_image"] and job.vlm == "text" and REGISTRY[job.family]().spec("named") is not None
            and "named" not in (job.overrides or {})):
        # unlettered rays cannot be named in the prompt: use the lettered version instead
        prob = build(dict(job.overrides or {}, named=True))
        item, dl, meta = prob.vlm
    prob.vlm = (item, meta)
    return prob, dl, None


def _write_answer_files(prob: Problem, rec: dict, outdir: str) -> None:
    os.makedirs(os.path.join(outdir, "answers"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "solutions"), exist_ok=True)
    full = dict(rec)
    full["figure"] = prob.figure.to_json()
    full["solution"] = [prob.plain(s) for s in prob.solution]
    with open(os.path.join(outdir, "answers", f"{prob.id}.json"), "w") as fh:
        json.dump(_jsonable(full), fh, indent=2, ensure_ascii=False)
    with open(os.path.join(outdir, "solutions", f"{prob.id}.txt"), "w") as fh:
        # --vlm: the solution whose Problem line matches the prompt (same text as in dataset.jsonl)
        fh.write(rec["vlm"]["solution"] if "vlm" in rec else prob.solution_text())


def process_jobs(jobs: List[Job], outdir: str, backends: List[str], dpi: int, show_answer: bool,
                 keep_src: bool, render: bool = True) -> List[dict]:
    """Generate a chunk of problems, render them (batched per backend via
    Renderer.render_many), and write answer keys + solutions.  One record per job."""
    records: List[dict] = []
    prepared = []
    for job in jobs:
        try:
            prob, dl, dla = _prepare_excluding(job, show_answer) if job.exclude else _prepare(job, show_answer)
            rec = problem_record(prob, dl)
            if job.exclude:
                rec["replaced_duplicates"] = getattr(prob, "replaced_duplicates", 0)
            # exactly what was requested: replaying this reproduces the problem bit for bit
            rec["request"] = {"overrides": job.overrides, "preset": job.preset, "question": job.question,
                              "nice_only": job.nice_only, "index": job.index}
            if job.vlm:
                rec["vlm"], rec["vlm_meta"] = prob.vlm
            rec["images"], rec["render_errors"] = {}, {}
            prepared.append((prob, dl, dla, rec))
            records.append(rec)
        except Exception as e:  # noqa: BLE001
            records.append({"index": job.index, "family": job.family, "seed": job.seed,
                            "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=3)})
    src_dir = os.path.join(outdir, "tex") if keep_src else None
    if render and prepared:
        os.makedirs(os.path.join(outdir, "images"), exist_ok=True)
        single = len(backends) == 1
        for bname in backends:
            suffix = "" if single else f".{bname}"
            rjobs, owners = [], []
            for prob, dl, dla, rec in prepared:
                for d, extra in ((dl, ""), (dla, "_answer")):
                    if d is None:
                        continue
                    png = os.path.join(outdir, "images", f"{prob.id}{extra}{suffix}.png")
                    rjobs.append((d, png))
                    owners.append((rec, extra, png))
            renderer = BACKENDS[bname]()
            if any(j.vlm for j in jobs):
                renderer.record_dir = os.path.join(outdir, "labels")     # renderer's own label record
                os.makedirs(renderer.record_dir, exist_ok=True)
                for prob, dl, dla, rec in prepared:
                    with open(os.path.join(renderer.record_dir, f"{prob.id}.layout.json"), "w") as fh:
                        json.dump(label_record(dl, dpi), fh)
            try:
                errs = renderer.render_many(rjobs, dpi, src_dir)
            except Exception as e:  # noqa: BLE001
                errs = [f"{type(e).__name__}: {e}"] * len(rjobs)
            for (d, png), (rec, extra, _), err in zip(rjobs, owners, errs):
                used = bname if err is None else None
                if err is not None:
                    rec["render_errors"][f"{bname}{extra}"] = err
                    if single and bname != "matplotlib" and MatplotlibRenderer.available()[0] \
                            and not os.environ.get("MS_TEX_ONLY"):
                        try:
                            MatplotlibRenderer().render(d, png, dpi)
                            used = "matplotlib"
                        except Exception as e2:  # noqa: BLE001
                            rec["render_errors"][f"matplotlib{extra}"] = f"{type(e2).__name__}: {e2}"
                if used and os.environ.get("MS_TEX_ONLY"):
                    tex = os.path.join(src_dir or os.path.dirname(png), os.path.splitext(os.path.basename(png))[0] + ".tex")
                    if os.path.exists(tex):
                        rec["images"][f"tex{extra}"] = os.path.relpath(tex, outdir)
                elif used and os.path.exists(png):
                    rec["images"][f"{used}{extra}"] = os.path.relpath(png, outdir)
    for prob, dl, dla, rec in prepared:
        rec["backend_used"] = sorted({k.split("_")[0] for k in rec["images"]})
        rec["solution_file"] = f"solutions/{prob.id}.txt"
        _write_answer_files(prob, rec, outdir)
    if render and any(j.verify for j in jobs):
        for prob, dl, dla, rec in prepared:
            if "vlm" in rec:
                try:
                    rec["verify"] = verify_record(rec, outdir, prob, dl)
                except Exception as e:  # noqa: BLE001
                    rec["verify"] = {"geometry": f"verification crashed: {type(e).__name__}: {e}"}
    return records


def run_job(job: Job, outdir: str, backends: List[str], dpi: int, show_answer: bool,
            keep_src: bool, render: bool = True) -> dict:
    """Generate, render and write a single problem (see process_jobs)."""
    rec = process_jobs([job], outdir, backends, dpi, show_answer, keep_src, render)[0]
    if "error" in rec:
        raise GenerationError(rec["error"])
    return rec


def render_with_fallback(bname: str, dl: DrawList, png: str, dpi: int, src_dir: Optional[str],
                         allow_fallback: bool = True) -> Tuple[Optional[str], Optional[str]]:
    """Render with `bname`; on failure fall back to matplotlib.  Returns (used, error)."""
    os.makedirs(os.path.dirname(png), exist_ok=True)
    err = None
    try:
        r = BACKENDS[bname]()
        src = os.path.join(src_dir, os.path.splitext(os.path.basename(png))[0]) if src_dir else None
        r.render(dl, png, dpi, src)
        return bname, None
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    if allow_fallback and bname != "matplotlib" and MatplotlibRenderer.available()[0]:
        try:
            MatplotlibRenderer().render(dl, png, dpi)
            return "matplotlib", err
        except Exception as e2:  # noqa: BLE001
            err += f"; matplotlib fallback: {e2}"
    return None, err


_PLUGINS: List[str] = []


def load_plugin(path: str) -> None:
    path = os.path.abspath(path)
    if path in _PLUGINS:
        return
    name = "ms_plugin_" + hashlib.md5(path.encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _PLUGINS.append(path)


def _worker_init(plugins: List[str]) -> None:
    for p in plugins:
        load_plugin(p)


def _worker(args):
    chunk, outdir, backends, dpi, show_answer, keep_src = args
    return process_jobs(chunk, outdir, backends, dpi, show_answer, keep_src)


def select_families(spec: str, difficulty: Optional[str] = None) -> List[str]:
    if spec in ("all", "", None):
        fams = list(REGISTRY)
    elif spec.startswith("tag:"):
        tag = spec[4:]
        fams = [n for n, c in REGISTRY.items() if tag in c.tags]
    else:
        fams = [s.strip() for s in spec.split(",")]
        for f in fams:
            if f not in REGISTRY:
                raise SimulatorError(f"unknown family {f!r}; see --list")
    if difficulty and difficulty != "mixed":
        fams = [f for f in fams if REGISTRY[f].difficulty == difficulty or difficulty in REGISTRY[f].tags]
    if not fams:
        raise SimulatorError(f"no families match {spec!r} (difficulty {difficulty})")
    return fams


def _run_jobs(jobs: List[Job], outdir: str, backends: List[str], dpi: int, workers: int,
              show_answer: bool = False, keep_src: bool = False) -> List[dict]:
    """Run jobs (chunked, optionally in worker processes); returns the records in job order."""
    workers = max(1, min(workers, len(jobs) or 1))
    size = max(1, min(25, math.ceil(len(jobs) / workers)))
    chunks = [jobs[k:k + size] for k in range(0, len(jobs), size)]
    args = [(c, outdir, backends, dpi, show_answer, keep_src) for c in chunks]
    out: List[dict] = []
    if workers > 1 and len(chunks) > 1:
        import multiprocessing as mp
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                                    initializer=_worker_init, initargs=(list(_PLUGINS),)) as ex:
            for recs in ex.map(_worker, args):
                out.extend(recs)
    else:
        for a in args:
            out.extend(_worker(a))
    return out


def run_batch(jobs: List[Job], outdir: str, backends: List[str], dpi: int, show_answer: bool,
              keep_src: bool, workers: int, quiet: bool) -> List[dict]:
    os.makedirs(outdir, exist_ok=True)
    workers = max(1, min(workers, len(jobs)))
    size = max(1, min(25, math.ceil(len(jobs) / workers)))
    chunks = [jobs[k:k + size] for k in range(0, len(jobs), size)]
    args = [(c, outdir, backends, dpi, show_answer, keep_src) for c in chunks]
    results: List[dict] = []
    t0 = time.time()
    if workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx, initializer=_worker_init,
                                                    initargs=(list(_PLUGINS),)) as ex:
            for recs in ex.map(_worker, args):
                for rec in recs:
                    results.append(rec)
                    if not quiet:
                        _progress(rec, len(results), len(jobs))
    else:
        for a in args:
            for rec in _worker(a):
                results.append(rec)
                if not quiet:
                    _progress(rec, len(results), len(jobs))
    with open(os.path.join(outdir, "manifest.jsonl"), "w") as fh:
        for rec in results:
            fh.write(json.dumps(_jsonable(rec), ensure_ascii=False) + "\n")
    if any("vlm" in r for r in results):
        write_vlm_dataset(results, outdir, quiet)
    if not quiet:
        ok = sum(1 for r in results if "error" not in r)
        print(f"done: {ok}/{len(jobs)} problems in {time.time() - t0:.1f}s -> {outdir}")
    return results


VLM_JSONL = "dataset.jsonl"


def write_vlm_dataset(results: List[dict], outdir: str, quiet: bool = False) -> List[str]:
    """Write dataset.jsonl (images, problem, answer, solution, is_integer) and check that every
    answer equals the final answer in its solution; mismatches are reported, never fixed."""
    problems: List[str] = []
    n = 0
    with open(os.path.join(outdir, VLM_JSONL), "w") as fh:
        for rec in results:
            if "vlm" not in rec:
                continue
            item = rec["vlm"]
            img = os.path.join(outdir, "images", item["images"][0])
            if not os.path.exists(img):
                problems.append(f"{rec['id']}: image missing ({rec.get('render_errors')})")
                continue
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1
            bad = check_vlm_item(item)
            if bad:
                problems.append(f"{rec['id']}: {bad}")
            kept = rec.get("vlm_meta", {}).get("values_kept_in_image")
            if kept and rec["vlm_meta"]["values_location"] == "text":
                problems.append(f"{rec['id']}: values kept in image (no name to state them by): {kept}")
            if rec.get("vlm_meta", {}).get("layout_relaxed"):
                problems.append(f"{rec['id']}: diagram labels could not be placed with full clearance")
    with open(os.path.join(outdir, "vlm_report.txt"), "w") as fh:
        fh.write(f"{n} records in {VLM_JSONL}\n")
        fh.write(f"{len(problems)} issue(s)\n" + "".join(p + "\n" for p in problems))
    if not quiet or problems:
        print(f"vlm: {n} records -> {os.path.join(outdir, VLM_JSONL)}; "
              f"{len(problems)} issue(s){' (see vlm_report.txt)' if problems else ''}")
        for p_ in problems[:20]:
            print("  - " + p_)
    return problems


def vlm_stats(dirs: List[str]) -> int:
    """Summary of --vlm output folders: totals, per-family counts, answer forms, report issues,
    skipped problems, and duplicate problems (same family + parameters) within and across sets.
    Returns the number of cross-set duplicates (0 = the sets are disjoint)."""
    sets = []
    for d in dirs:
        man = [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl")) if l.strip()]
        data = [json.loads(l) for l in open(os.path.join(d, VLM_JSONL)) if l.strip()]
        report = open(os.path.join(d, "vlm_report.txt")).read().splitlines()
        sets.append((d, man, data, report))
    for d, man, data, report in sets:
        ok = [r for r in man if "error" not in r]
        bad = [r for r in man if "error" in r]
        fams: Dict[str, int] = {}
        for r in ok:
            fams[r["family"]] = fams.get(r["family"], 0) + 1
        pk_ = [problem_key(r["family"], r["params"]) for r in ok]
        ck_ = [content_key(r) for r in ok]
        within = len(find_duplicates(ok)[0])
        within_params = len(pk_) - len(set(pk_))
        within_content = len(ck_) - len(set(ck_))
        replaced = [r for r in ok if r.get("replaced_duplicates")]
        print(f"=== {d}")
        print(f"problems: {len(data)} in {VLM_JSONL} ({len(ok)} generated, {len(bad)} skipped)")
        print("per family: " + ", ".join(f"{k} {v}" for k, v in sorted(fams.items())))
        print(f"non-integer answers: {sum(1 for x in data if not x['is_integer'])}")
        print(f"'2 decimal places' answers: {sum(1 for x in data if '2 decimal places' in x['problem'])}")
        forms: Dict[str, int] = {}
        for r in ok:
            f_ = r.get("vlm_meta", {}).get("answer_form", "?")
            forms[f_] = forms.get(f_, 0) + 1
        print("answer forms: " + ", ".join(f"{k} {v}" for k, v in sorted(forms.items())))
        issues = [l for l in report[2:] if l.strip()]
        print(f"vlm_report issues: {len(issues)}" + "".join("\n  - " + l for l in issues[:30]))
        for r in bad:
            print(f"  skipped: {r['family']} seed={r['seed']}: {r['error'][:200]}")
        print(f"duplicates within this set: {within} (same family + params: {within_params}; "
              f"same visible content: {within_content})")
        if replaced:
            print(f"regenerated because they duplicated an excluded set: {len(replaced)} "
                  + ", ".join(f"{r['id']} (x{r['replaced_duplicates']})" for r in replaced[:20]))
    cross = 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            ki = {}
            for r in sets[i][1]:
                if "error" not in r:
                    for k_ in record_keys(r):
                        ki.setdefault(k_, r["id"])
            dup = []
            for r in sets[j][1]:
                if "error" not in r:
                    hit = next((ki[k_] for k_ in record_keys(r) if k_ in ki), None)
                    if hit:
                        dup.append((hit, r["id"]))
            cross += len(dup)
            print(f"=== duplicates between {sets[i][0]} and {sets[j][0]}: {len(dup)}"
                  + "".join(f"\n  - {a} == {b}" for a, b in dup[:30]))
    return cross


def _progress(rec: dict, i: int, n: int) -> None:
    if "error" in rec:
        print(f"[{i}/{n}] {rec.get('family')} seed={rec.get('seed')}: ERROR {rec['error']}", file=sys.stderr)
    else:
        errs = rec.get("render_errors") or {}
        extra = f"  (render warnings: {errs})" if errs else ""
        print(f"[{i}/{n}] {rec['id']}: {rec['question'][:60]}  ->  {rec['answer']['symbol']} = {rec['answer']['display']}{extra}")


# =============================================================================
# 14. Self-test
# =============================================================================
def _geometry_selftest() -> List[str]:
    fails = []

    def ok(name, cond):
        if not cond:
            fails.append(name)

    a, b, c = V(0, 0), V(4, 0), V(1, 3)
    ok("line_intersect", lines_meet(V(0, 0), V(1, 1), V(0, 1), V(1, 0)).dist(V(0.5, 0.5)) < 1e-12)
    O = circumcenter(a, b, c)
    ok("circumcenter", abs(O.dist(a) - O.dist(b)) < 1e-12 and abs(O.dist(a) - O.dist(c)) < 1e-12)
    I = incenter(a, b, c)
    ok("incenter_bisector", abs(angle_at(b, a, I) - angle_at(I, a, c)) < 1e-9)
    for opp, (v, p, q) in {"A": (a, b, c), "B": (b, c, a), "C": (c, a, b)}.items():
        X = excenter(a, b, c, opp)
        # lies on the internal bisector at the opposite vertex
        ok(f"excenter_{opp}", abs(angle_at(p, v, X) - angle_at(X, v, q)) < 1e-9)
    ok("orthocenter", abs((orthocenter(a, b, c) - a).dot(c - b)) < 1e-9)
    u = V(1, 0)
    ok("rotate_toward_ccw", rotate_toward(u, V(0, 1), 30).dist(vdir(30)) < 1e-12)
    ok("rotate_toward_cw", rotate_toward(u, V(0, -1), 30).dist(vdir(-30)) < 1e-12)
    ok("ccw_angle", abs(ccw_angle(V(1, 0), V(0, -1)) - 270) < 1e-9)
    rng = random.Random(1)
    angs = [100, 120, 110, 95, 115]
    pts = polygon_with_angles(angs, rng)
    got = [angle_at(pts[i - 1], pts[i], pts[(i + 1) % 5]) for i in range(5)]
    ok("polygon_with_angles", all(abs(x - y) < 1e-9 for x, y in zip(got, angs)))
    ok("disk_minus_square", abs(Region(loop_disk(V(0, 0), 1), [loop_polygon([V(-.5, -.5), V(.5, -.5), V(.5, .5), V(-.5, .5)])]).area() - (math.pi - 1)) < 1e-9)
    s = 4.0
    lens = Region([("M", V(s, 0)), ("A", V(0, 0), s, 0, 90), ("A", V(s, s), s, 180, 90), ("Z",)])
    ok("lens_area", abs(lens.area() - (math.pi / 2 - 1) * s * s) < 1e-9)
    # Monte-Carlo style grid check of the lens
    n, inside = 200, 0
    for i in range(n):
        for j in range(n):
            if lens.contains(V((i + 0.5) * s / n, (j + 0.5) * s / n)):
                inside += 1
    ok("lens_grid", abs(inside * (s / n) ** 2 - lens.area()) / lens.area() < 0.01)
    ok("exact_display", (Exact.q(16) - Exact.pi(4)).display() == "16 − 4π" and (Exact.pi(8) - 16).display() == "8π − 16")
    ok("exact_sqrt", Exact.sqrt(52).display() == "2√13")
    ok("sector_area", abs(Region(loop_sector(V(1, 1), 2, 30, 60)).area() - math.pi * 4 / 6) < 1e-9)
    return fails


def selftest(families: Optional[List[str]] = None, seeds: int = 20, render: bool = False,
             backends: Optional[List[str]] = None, outdir: Optional[str] = None, quiet: bool = False) -> bool:
    all_ok = True
    gf = _geometry_selftest()
    print(f"geometry unit tests: {'OK' if not gf else 'FAIL ' + ', '.join(gf)}")
    all_ok &= not gf
    fams = families or list(REGISTRY)
    style = Style()
    rows = []
    for fam in fams:
        cls = REGISTRY[fam]
        gen = cls()
        n_ok = n_fail = 0
        failures: List[str] = []
        min_pen_ok = True
        # golden problems
        for params, expected in cls.GOLDEN:
            try:
                prob, dl = generate_problem(fam, 0, params, style, max_tries=1)
                if abs(prob.answer.value - expected) > 1e-5:
                    failures.append(f"golden {params}: expected {expected}, got {prob.answer.value}")
                if not all(c.ok for c in prob.checks if not c.name.startswith("layout")):
                    failures.append(f"golden {params}: failed checks")
            except Exception as e:  # noqa: BLE001
                failures.append(f"golden {params}: {type(e).__name__}: {e}")
        # random seeds
        retries = []
        for sd in range(seeds):
            seed = seed_for(0, fam, sd)
            try:
                prob, dl = generate_problem(fam, seed, {}, style)
                bad = [c for c in prob.checks if not c.ok]
                if bad:
                    if all(c.name.startswith("layout") for c in bad):
                        min_pen_ok = False
                        failures.append(f"seed {sd}: layout fallback ({bad[0].got})")
                    else:
                        failures.append(f"seed {sd}: {[c.name for c in bad]}")
                    n_fail += 1
                    continue
                errs = validate_drawlist(dl)
                if errs:
                    failures.append(f"seed {sd}: {errs[:2]}")
                    n_fail += 1
                    continue
                # determinism
                prob2, _ = generate_problem(fam, seed, {}, style)
                if prob2.figure.coord_hash() != prob.figure.coord_hash() or prob2.answer.value != prob.answer.value:
                    failures.append(f"seed {sd}: non-deterministic")
                    n_fail += 1
                    continue
                # the same parameters under reflection + random rotation: same answer, all checks pass
                prob3, _ = generate_problem(fam, seed, prob.params, style.updated(reflect="yes", orientation="random"))
                if abs(prob3.answer.value - prob.answer.value) > 1e-9:
                    failures.append(f"seed {sd}: answer changed under reflection "
                                    f"({prob.answer.value} vs {prob3.answer.value})")
                    n_fail += 1
                    continue
                if any(not c.ok and c.name.startswith("layout") for c in prob3.checks):
                    retries.append(sd)      # layout needed the non-strict fallback when rotated
                n_ok += 1
                if render and outdir and sd % max(1, seeds // 4) == 0:
                    for b in backends or resolve_backends("all"):
                        png = os.path.join(outdir, f"{prob.id}.{b}.png")
                        used, err = render_with_fallback(b, dl, png, 110, None, allow_fallback=False)
                        if err or not os.path.exists(png) or os.path.getsize(png) < 2000:
                            failures.append(f"seed {sd}: render {b} failed: {err}")
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                failures.append(f"seed {sd}: {type(e).__name__}: {str(e)[:300]}")
        if retries:
            print(f"      note: {len(retries)} rotated/reflected layouts used the relaxed placer (seeds {retries[:5]})")
        status = "OK" if not failures else "FAIL"
        all_ok &= not failures
        rows.append((fam, n_ok, n_fail, len(cls.GOLDEN), status))
        if not quiet or failures:
            print(f"  {fam:28s} seeds ok {n_ok:3d}  fail {n_fail:3d}  golden {len(cls.GOLDEN):2d}  {status}")
            for fl in failures[:6]:
                print(f"      - {fl}")
    print(f"selftest: {'PASS' if all_ok else 'FAIL'} ({len(fams)} families, {seeds} seeds each)")
    return all_ok


def _dark_mask(png: str, width: int = 400, dilate: int = 1):
    from PIL import Image, ImageFilter
    with Image.open(png) as im:
        g = im.convert("L")
        h = max(1, round(g.height * width / g.width))
        g = g.resize((width, h), Image.LANCZOS)
        b = g.point(lambda v: 255 if v < 128 else 0)
        if dilate:
            b = b.filter(ImageFilter.MaxFilter(2 * dilate + 1))
        return b


def image_iou(png_a: str, png_b: str) -> float:
    """Dark-pixel IoU of two renderings (resized to a common width, 1px dilation)."""
    a, b = _dark_mask(png_a), _dark_mask(png_b)
    if a.size != b.size:
        b = b.resize(a.size)
    pa, pb = a.tobytes(), b.tobytes()
    inter = sum(1 for x, y in zip(pa, pb) if x and y)
    union = sum(1 for x, y in zip(pa, pb) if x or y)
    return inter / union if union else 1.0


def cross_backend_iou(outdir: str, backends: Optional[List[str]] = None, threshold: float = 0.6) -> bool:
    """Render the same problems on every available backend and compare each with
    matplotlib (catches y-flips, arc-sign errors, stroke-scale bugs)."""
    try:
        import PIL  # noqa: F401
    except Exception:  # noqa: BLE001
        print("cross-backend IoU: skipped (Pillow missing)")
        return True
    bks = [b for b in (backends or list(BACKENDS)) if b != "matplotlib" and BACKENDS[b].available()[0]]
    if not bks or not MatplotlibRenderer.available()[0]:
        print("cross-backend IoU: skipped (need matplotlib + another backend)")
        return True
    style = Style().updated(angle_arcs="all")
    cases = [("langley", {"apex": 20, "cbe": 60, "bcf": 50, "ask": "x", "mode": "free"})]
    for fam in ("inscribed_central", "square_circle_shaded", "polygon_diagonals_star", "two_cevians"):
        if fam in REGISTRY:
            cases.append((fam, None))
    ok = True
    os.makedirs(outdir, exist_ok=True)
    for fam, params in cases:
        _, dl = generate_problem(fam, seed_for(7, fam, 0), params or {}, style)
        ref = os.path.join(outdir, f"iou_{fam}.matplotlib.png")
        MatplotlibRenderer().render(dl, ref, 110)
        for b in bks:
            png = os.path.join(outdir, f"iou_{fam}.{b}.png")
            try:
                BACKENDS[b]().render(dl, png, 110)
                iou = image_iou(ref, png)
            except Exception as e:  # noqa: BLE001
                print(f"  cross-backend {fam:24s} {b:8s} ERROR {type(e).__name__}: {e}")
                ok = False
                continue
            flag = "OK" if iou >= threshold else "FAIL"
            ok &= iou >= threshold
            print(f"  cross-backend {fam:24s} {b:8s} IoU vs matplotlib = {iou:.3f}  {flag}")
    print(f"cross-backend IoU: {'PASS' if ok else 'FAIL'}")
    return ok


# =============================================================================
# 15. CLI
# =============================================================================
def _kv_list(items: Optional[List[str]]) -> Dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SimulatorError(f"expected key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="math_simulator.py",
                                 description="Generate to-scale geometry problem images with answer keys.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("information")
    g.add_argument("--list", action="store_true", help="list problem families")
    g.add_argument("--describe", metavar="FAMILY", help="show parameters and presets of a family")
    g.add_argument("--list-backends", action="store_true", help="show rendering backend availability")
    g = ap.add_argument_group("selection")
    g.add_argument("--family", default="all", help="family name, comma list, 'all' or 'tag:<tag>'")
    g.add_argument("--count", type=int, default=None, help="total number of problems (round-robin over families)")
    g.add_argument("--per-family", type=int, default=None, help="problems per family")
    g.add_argument("--seed", type=int, default=0, help="base seed")
    g.add_argument("--index-start", type=int, default=0)
    g.add_argument("--difficulty", default="mixed", help="easy|medium|hard|mixed")
    g.add_argument("--integer-answers-only", action="store_true", help="only integer / exact answers")
    g = ap.add_argument_group("parameters")
    g.add_argument("--param", action="append", metavar="K=V", help="family parameter override (repeatable)")
    g.add_argument("--preset", help="family preset (see --describe)")
    g.add_argument("--question", help="override the question/title markup, e.g. '**Find *{x}***'")
    g = ap.add_argument_group("style")
    g.add_argument("--style", action="append", metavar="K=V", help="style override (see Style dataclass)")
    g.add_argument("--random-style", action="store_true", help="randomise letters/arcs/degree style per problem")
    g.add_argument("--letters", help="canonical|random|sequential|fixed:BCAFE")
    g.add_argument("--orientation", help="hint|canonical|random|<degrees>")
    g.add_argument("--reflect", action="store_true", help="mirror the figure")
    g.add_argument("--dpi", type=int, default=None)
    g = ap.add_argument_group("output")
    g.add_argument("-o", "--outdir", default="out")
    g.add_argument("--backend", default="auto", help="auto|tikz|manim|matplotlib|all")
    g.add_argument("--show-answer", action="store_true", help="also write <id>_answer.png with the answer in red")
    g.add_argument("--vlm", action="store_true",
                   help="vision-language dataset: diagram-only images + dataset.jsonl "
                        "(images, problem, answer, solution, is_integer); default outdir out/vlm")
    g.add_argument("--counterfactual", "--pairs", "--vlm-pairs", dest="counterfactual", action="store_true",
                   help="generate counterfactual paired images (<id>.png and <id>_cf.png) + pairs_dataset.jsonl "
                        "+ live sample pair auditing")
    g.add_argument("--pair-manifest", metavar="MANIFEST", default=None,
                   help="pair an existing manifest.jsonl into counterfactual pairs")
    g.add_argument("--audit-every", type=int, default=2, metavar="N",
                   help="emit live sample pair audit blocks for N pairs per family (default: 2)")
    g.add_argument("--verify", nargs="+", metavar="DIR", dest="verify_dirs",
                   help="verify existing --vlm folders on their own (all checks, duplicates within and between "
                        "them); writes verify_report.txt and review.html in each; exit code 1 on failures")
    g.add_argument("--no-verify", action="store_true",
                   help="--vlm --per-family: skip verification (and replacement of failing problems)")
    g.add_argument("--max-rounds", type=int, default=8,
                   help="--vlm --per-family: rounds of resampling for duplicates / failures (default 8)")
    g.add_argument("--solver-test", action="store_true",
                   help="developer check: compare each family's independent solver with N=--seeds problems")
    g.add_argument("--estimate-configs", type=int, metavar="N",
                   help="estimate the number of distinct configurations per family from N samples")
    g.add_argument("--vlm-stats", nargs="+", metavar="DIR",
                   help="summarise --vlm output folders (counts, answer forms, report issues, skipped "
                        "problems, duplicates within/between sets); exit code 1 if sets overlap")
    g.add_argument("--exclude-manifest", action="append", default=[], metavar="MANIFEST",
                   help="never produce a problem (same family and parameters) listed in this "
                        "manifest.jsonl, e.g. the train set when generating the test set (repeatable)")
    g.add_argument("--values-location", default=DEFAULT_VALUES_LOCATION, choices=VALUES_LOCATIONS,
                   help="--vlm: numeric givens drawn on the diagram only (image, default), "
                        "stated in the text prompt only (text), or both")
    g.add_argument("--keep-tex", action="store_true", help="keep generated TikZ/manim sources in outdir/tex")
    g.add_argument("--tex-only", action="store_true", help="write TikZ .tex files only (no compilation)")
    g.add_argument("--workers", type=int, default=1)
    g.add_argument("--quiet", action="store_true")
    g = ap.add_argument_group("replay / testing")
    g.add_argument("--replay", metavar="MANIFEST", help="re-render problems from a manifest.jsonl")
    g.add_argument("--id", help="problem id(s) to replay, comma separated (default: all)")
    g.add_argument("--selftest", action="store_true", help="run the self-test suite")
    g.add_argument("--seeds", type=int, default=20, help="random seeds per family for --selftest")
    g.add_argument("--render", action="store_true", help="--selftest: also render samples")
    g.add_argument("--backends", default="all", help="--selftest --render: backends to exercise")
    g.add_argument("--plugin", action="append", default=[], help="load extra family/backend definitions from a .py file")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    for p in a.plugin:
        load_plugin(p)
    if a.vlm_stats:
        return 0 if vlm_stats(a.vlm_stats) == 0 else 1
    if a.verify_dirs:
        return 0 if run_verify(a.verify_dirs, max(1, a.workers), a.quiet) == 0 else 1
    if a.solver_test:
        fams = select_families(a.family)
        return 0 if solver_test(fams, a.seeds, values_location=a.values_location) else 1
    if a.estimate_configs:
        fams = select_families(a.family)
        res = estimate_configs(fams, a.estimate_configs, max(1, a.workers))
        print(f"{'family':24s} {'distinct':>9s} {'Chao1 est.':>11s}  (from {a.estimate_configs} samples)")
        for f_, (obs, chao, sat) in res.items():
            print(f"{f_:24s} {obs:9d} {chao:11.0f}  {'saturated' if sat else ''}")
        return 0
    if a.list:
        for n, c in REGISTRY.items():
            print(f"{n:28s} [{c.difficulty:6s}] {', '.join(c.tags):40s} {c.summary[:80]}")
        print(f"{len(REGISTRY)} families")
        return 0
    if a.describe:
        if a.describe not in REGISTRY:
            print(f"unknown family {a.describe!r}", file=sys.stderr)
            return 2
        print(REGISTRY[a.describe].describe())
        return 0
    if a.list_backends:
        for n, (ok, msg) in backend_status().items():
            print(f"{n:12s} {'available' if ok else 'missing  '}  {msg}")
        return 0
    style = Style()
    if a.dpi:
        style = style.updated(dpi=a.dpi)
    if a.letters:
        style = style.updated(letters=a.letters)
    if a.orientation:
        style = style.updated(orientation=a.orientation)
    if a.reflect:
        style = style.updated(reflect="yes")
    style = style.updated(**_kv_list(a.style))
    if a.selftest:
        fams = select_families(a.family) if a.family != "all" else None
        outdir = None
        bks = None
        if a.render:
            outdir = os.path.join(a.outdir, "selftest_renders")
            os.makedirs(outdir, exist_ok=True)
            bks = resolve_backends(a.backends) if a.backends in ("all", "auto") else a.backends.split(",")
        ok = selftest(fams, a.seeds, a.render, bks, outdir, a.quiet)
        if a.render:
            ok = cross_backend_iou(outdir, bks) and ok
        return 0 if ok else 1
    if a.tex_only:
        a.backend = "tikz"
        style = style.updated()
        os.environ["MS_TEX_ONLY"] = "1"
    if a.counterfactual or a.pair_manifest:
        a.counterfactual = True
        a.vlm = True
    if a.vlm:
        if "degree" not in _kv_list(a.style):
            style = style.updated(degree="symbol")      # "60°" in dataset images
        if a.outdir == "out":
            a.outdir = os.path.join("out", "vlm_pairs" if a.counterfactual else "vlm")
        if a.backend == "all":
            print("--vlm writes one image per problem: use a single --backend", file=sys.stderr)
            return 2
        if a.show_answer:
            print("note: --show-answer is ignored with --vlm", file=sys.stderr)
            a.show_answer = False
    if a.replay:
        return _replay(a, style)
    fams = select_families(a.family, a.difficulty)
    overrides = _kv_list(a.param)
    if a.exclude_manifest:
        excl = frozenset().union(*(load_problem_keys(m) for m in a.exclude_manifest))
    else:
        excl = frozenset()
    if a.counterfactual:
        backends = resolve_backends(a.backend)
        os.makedirs(a.outdir, exist_ok=True)
        with open(os.path.join(a.outdir, "run_config.json"), "w") as fh:
            json.dump(_jsonable({"argv": sys.argv, "style": dataclasses.asdict(style), "backends": backends,
                                 "backend_status": backend_status(), "version": __version__,
                                 "python": sys.version.split()[0]}), fh, indent=2)
        others = [json.loads(l) for m in a.exclude_manifest for l in open(m) if l.strip()]
        t0 = time.time()
        per_fam = a.per_family if a.per_family is not None else (None if a.pair_manifest else 1)
        res = build_vlm_pairs_set(
            fams, per_fam, a.seed, a.index_start, style, a.values_location, a.outdir,
            backends, a.dpi or style.dpi, max(1, a.workers), excl, not a.no_verify,
            a.max_rounds, a.quiet, others, pair_manifest=a.pair_manifest,
            audit_every=max(1, a.audit_every), nice_only=a.integer_answers_only,
        )
        print(f"done in {time.time() - t0:.0f}s: {len(res['pairs'])} pairs ({len(res['kept'])} images) -> {a.outdir}; "
              f"replaced {res['replaced']}; shortfall {res['shortfall'] or 'none'}; failing verification {len(res['failed'])}")
        return 0 if not res["failed"] else 1
    jobs: List[Job] = []
    if a.per_family is not None:
        idx = a.index_start
        for f in fams:
            for _ in range(a.per_family):
                jobs.append(Job(idx, f, seed_for(a.seed, f, idx), overrides, a.preset, a.question, style,
                                a.integer_answers_only))
                idx += 1
    else:
        n = a.count if a.count is not None else (1 if len(fams) == 1 else len(fams))
        for i in range(n):
            idx = a.index_start + i
            f = fams[i % len(fams)]
            jobs.append(Job(idx, f, seed_for(a.seed, f, idx), overrides, a.preset, a.question, style,
                            a.integer_answers_only))
    if a.random_style:
        for j in jobs:
            j.style = style.randomized(random.Random(j.seed ^ 0xBEEF))
    if a.vlm:
        for j in jobs:
            j.vlm = a.values_location
    if excl:
        for j in jobs:
            j.exclude = excl
    if a.vlm and a.per_family is not None and not a.random_style:
        backends = resolve_backends(a.backend)
        os.makedirs(a.outdir, exist_ok=True)
        with open(os.path.join(a.outdir, "run_config.json"), "w") as fh:
            json.dump(_jsonable({"argv": sys.argv, "style": dataclasses.asdict(style), "backends": backends,
                                 "backend_status": backend_status(), "version": __version__,
                                 "python": sys.version.split()[0]}), fh, indent=2)
        others = [json.loads(l) for m in a.exclude_manifest for l in open(m) if l.strip()]
        t0 = time.time()
        res = build_vlm_set(fams, a.per_family, a.seed, a.index_start, style, a.values_location, a.outdir,
                            backends, a.dpi or style.dpi, max(1, a.workers), excl, not a.no_verify,
                            a.max_rounds, a.quiet, others)
        print(f"done in {time.time() - t0:.0f}s: {len(res['kept'])} problems -> {a.outdir}; replaced "
              f"{res['replaced']}; shortfall {res['shortfall'] or 'none'}; failing verification {len(res['failed'])}")
        return 0 if not res["failed"] else 1
    if (overrides or a.preset) and len(fams) > 1:
        print("warning: --param/--preset apply to every selected family", file=sys.stderr)
    backends = [] if os.environ.get("MS_TEX_ONLY") else resolve_backends(a.backend)
    if os.environ.get("MS_TEX_ONLY"):
        backends = ["tikz"]
    dpi = a.dpi or style.dpi
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "run_config.json"), "w") as fh:
        json.dump(_jsonable({"argv": sys.argv, "style": dataclasses.asdict(style), "backends": backends,
                             "backend_status": backend_status(), "version": __version__,
                             "python": sys.version.split()[0]}), fh, indent=2)
    results = run_batch(jobs, a.outdir, backends, dpi, a.show_answer, a.keep_tex or a.tex_only,
                        max(1, a.workers), a.quiet)
    return 0 if all("error" not in r for r in results) else 1


def _replay(a, style: Style) -> int:
    recs = [json.loads(l) for l in open(a.replay) if l.strip()]
    if a.id:
        want = [i.strip() for i in a.id.split(",") if i.strip()]
        missing = [i for i in want if not any(r.get("id") == i for r in recs)]
        if missing:
            print(f"id(s) {missing} not found in {a.replay}", file=sys.stderr)
            return 2
        recs = [r for i in want for r in recs if r.get("id") == i]
    jobs = []
    for r in recs:
        if "error" in r:
            continue
        st = Style(**r["style"]) if r.get("style") else style
        if a.vlm and "degree" not in _kv_list(a.style):
            st = st.updated(degree="symbol")
        idx = int(r["id"].split("-")[-2])
        rq = r.get("request")
        if rq:   # the original request -> identical problem, text and layout
            jobs.append(Job(rq.get("index", idx), r["family"], r["seed"], rq.get("overrides") or {},
                            rq.get("preset"), rq.get("question"), st, bool(rq.get("nice_only"))))
        else:    # older manifests: same parameters and answer (wording may differ)
            jobs.append(Job(idx, r["family"], r["seed"], r["params"], None, None, st))
    if a.vlm:
        for j in jobs:
            j.vlm = a.values_location
    backends = resolve_backends(a.backend)
    results = run_batch(jobs, a.outdir, backends, a.dpi or style.dpi, a.show_answer, a.keep_tex,
                        max(1, a.workers), a.quiet)
    for old, new in zip([r for r in recs if "error" not in r], results):
        if "error" not in new and abs(old["answer"]["value"] - new["answer"]["value"]) > 1e-9:
            print(f"replay mismatch for {old['id']}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
