"""Level-set geometry primitives.

Sign convention: ``phi(x, y) < 0`` inside the body, ``> 0`` outside.
A *phase map* is any callable ``(x, y) -> int array`` giving a material index
per point; multi-phase maps (e.g. grain IDs from an RVE generator) plug into
the same FE machinery as the two-phase solid/void map built here.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

LevelSet = Callable[[np.ndarray, np.ndarray], np.ndarray]
PhaseMap = Callable[[np.ndarray, np.ndarray], np.ndarray]


def rectangle(x0: float, y0: float, x1: float, y1: float) -> LevelSet:
    def phi(x, y):
        return np.maximum.reduce([x0 - x, x - x1, y0 - y, y - y1])

    return phi


def circle(cx: float, cy: float, r: float) -> LevelSet:
    def phi(x, y):
        return np.hypot(x - cx, y - cy) - r

    return phi


def periodic_circles(period_x: float, period_y: float, r: float, origin=(0.0, 0.0)) -> LevelSet:
    """Circles of radius ``r`` centred in every cell of a lattice anchored at ``origin``."""
    ox, oy = origin

    def phi(x, y):
        lx = np.mod(x - ox, period_x) - 0.5 * period_x
        ly = np.mod(y - oy, period_y) - 0.5 * period_y
        return np.hypot(lx, ly) - r

    return phi


def union(*phis: LevelSet) -> LevelSet:
    return lambda x, y: np.minimum.reduce([p(x, y) for p in phis])


def intersection(*phis: LevelSet) -> LevelSet:
    return lambda x, y: np.maximum.reduce([p(x, y) for p in phis])


def difference(a: LevelSet, b: LevelSet) -> LevelSet:
    """Points in ``a`` that are not in ``b``."""
    return lambda x, y: np.maximum(a(x, y), -b(x, y))


def complement(a: LevelSet) -> LevelSet:
    return lambda x, y: -a(x, y)


def two_phase(phi: LevelSet, inside: int = 0, outside: int = 1) -> PhaseMap:
    """Phase ``inside`` where ``phi <= 0`` and ``outside`` elsewhere."""

    def phase(x, y):
        return np.where(phi(x, y) <= 0.0, inside, outside).astype(np.intp)

    return phase


def constant_phase(index: int = 0) -> PhaseMap:
    return lambda x, y: np.full(np.shape(x), index, dtype=np.intp)
