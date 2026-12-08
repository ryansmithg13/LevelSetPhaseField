"""Structured quadrilateral meshes with explicit, 0-based numbering.

* Node ``(i, j)`` (column ``i`` along x, row ``j`` along y) has id
  ``j * (nx + 1) + i``.
* Element ``(i, j)`` has id ``j * nx + i`` and counter-clockwise connectivity
  ``[(i, j), (i+1, j), (i+1, j+1), (i, j+1)]``.
* Node ``n`` owns DOFs ``2n`` (u_x) and ``2n + 1`` (u_y).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DOFS_PER_NODE = 2


@dataclass(frozen=True, eq=False)
class Mesh:
    nodes: np.ndarray  # (n_nodes, 2)
    elements: np.ndarray  # (n_elements, 4), CCW node ids
    _element_dofs: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        nodes = np.asarray(self.nodes, dtype=float)
        elements = np.asarray(self.elements, dtype=np.intp)
        if elements.min() < 0 or elements.max() >= len(nodes):
            raise ValueError("element connectivity references a non-existent node")
        dofs = np.empty((len(elements), 4 * DOFS_PER_NODE), dtype=np.intp)
        dofs[:, 0::2] = DOFS_PER_NODE * elements
        dofs[:, 1::2] = DOFS_PER_NODE * elements + 1
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "elements", elements)
        object.__setattr__(self, "_element_dofs", dofs)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def n_dofs(self) -> int:
        return DOFS_PER_NODE * self.n_nodes

    @property
    def element_dofs(self) -> np.ndarray:
        """(n_elements, 8) global DOFs ordered ``[ux0, uy0, ux1, uy1, ...]``."""
        return self._element_dofs

    def element_centroids(self) -> np.ndarray:
        return self.nodes[self.elements].mean(axis=1)

    def nodes_where(self, predicate) -> np.ndarray:
        return np.flatnonzero(predicate(self.nodes[:, 0], self.nodes[:, 1]))

    def nodes_on_line(self, axis: int, value: float, tol: float | None = None) -> np.ndarray:
        """Node ids with ``coord[axis] == value``, sorted along the other axis."""
        if tol is None:
            tol = 1e-9 * max(np.ptp(self.nodes, axis=0).max(), 1.0)
        ids = np.flatnonzero(np.abs(self.nodes[:, axis] - value) <= tol)
        return ids[np.argsort(self.nodes[ids, 1 - axis], kind="stable")]


@dataclass(frozen=True, eq=False)
class StructuredMesh(Mesh):
    nx: int = 1
    ny: int = 1
    origin: tuple = (0.0, 0.0)
    size: tuple = (1.0, 1.0)

    def node_id(self, i, j):
        return np.asarray(j) * (self.nx + 1) + np.asarray(i)

    def element_id(self, i, j):
        return np.asarray(j) * self.nx + np.asarray(i)


def rectangular_mesh(lx: float, ly: float, nx: int, ny: int, origin=(0.0, 0.0)) -> StructuredMesh:
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be >= 1")
    x = origin[0] + np.linspace(0.0, lx, nx + 1)
    y = origin[1] + np.linspace(0.0, ly, ny + 1)
    return tensor_mesh(x, y)


def cell_graded_coordinates(n_cells: int, cell_size: float, per_cell: int, grading: float = 0.0, origin: float = 0.0):
    """Node coordinates of ``n_cells`` cells, each split into ``per_cell`` intervals clustered
    towards both cell edges. ``grading`` in [0, 1): 0 uniform, -> 1 cosine (Chebyshev) spacing.
    Clustering at the edges resolves thin ligaments between holes centred in the cells."""
    if not 0.0 <= grading < 1.0:
        raise ValueError("grading must be in [0, 1)")
    s = np.linspace(0.0, 1.0, per_cell + 1)
    s = (1.0 - grading) * s + grading * 0.5 * (1.0 - np.cos(np.pi * s))
    cells = origin + cell_size * (np.arange(n_cells)[:, None] + s[None, :-1])
    return np.r_[cells.ravel(), origin + n_cells * cell_size]


def tensor_mesh(x: np.ndarray, y: np.ndarray) -> StructuredMesh:
    """Structured mesh on strictly increasing node coordinates ``x`` (nx+1) and ``y`` (ny+1)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("node coordinates must be strictly increasing")
    nx, ny = len(x) - 1, len(y) - 1
    X, Y = np.meshgrid(x, y)  # row j = y index, so ravel gives j*(nx+1)+i
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    i, j = i.ravel(), j.ravel()
    n0 = j * (nx + 1) + i
    elements = np.column_stack([n0, n0 + 1, n0 + nx + 2, n0 + nx + 1])
    return StructuredMesh(nodes, elements, nx=nx, ny=ny, origin=(x[0], y[0]), size=(x[-1] - x[0], y[-1] - y[0]))
