"""Stress-driven RVE selection for a 3D cantilever, and its verification.

Beam: ``nx x ny x nz`` cubic cells of side ``a``, clamped at ``x = 0`` (all DOFs),
tip load ``P`` in ``-y`` as a uniform traction on the end face ``x = L``.

Selection rule
--------------
Each macro cell ``c`` gets the RVE ``k`` that minimizes the local complementary
(compliance) energy density ``sigma_c : S_k : sigma_c`` for the cell-averaged
macro stress ``sigma_c``, **among RVEs of one solid-fraction class** (radii
calibrated to the same ``phi*``). Every assignment then has the same mass
``phi* rho V``. Without the class restriction the rule trivially picks the
densest cell everywhere. Iterate (re-solve the macro model, reselect) until no
cell changes, or a previous assignment repeats.

Three descriptions of a given assignment:

* **full FE**: H8 mesh of the actual cutout geometry (each cell's level set),
  fully void elements dropped;
* **macro FE**: H8 + incompatible modes with each cell's ``C_eff``;
* **beam theory**: Euler-Bernoulli / Timoshenko with effective section
  properties per cell column, ``EI(x) = sum_rows E_x b int (y - y_n)^2 dy``,
  ``kappa GA(x) = 5/6 sum_rows G_xy b a``, ``E_x = 1/S11``, ``G_xy = 1/S66``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .hex import HexKernel, HexMesh, LevelSetHexModel, VOID_RATIO, assemble, box_mesh, homogeneous_element, solve
from .materials import ElasticTensor
from .rve3d import RVE


@dataclass(frozen=True)
class Cantilever3D:
    n_cells: tuple = (10, 3, 1)  # (x, y, z)
    cell_size: float = 1.0
    load: float = 1.0  # N, in -y

    @property
    def size(self):
        return tuple(n * self.cell_size for n in self.n_cells)

    @property
    def length(self):
        return self.size[0]

    @property
    def n_total(self) -> int:
        return int(np.prod(self.n_cells))

    def cell_index(self, X: np.ndarray) -> np.ndarray:
        nx, ny, nz = self.n_cells
        ijk = np.clip(np.floor(np.asarray(X) / self.cell_size).astype(int), 0, np.array(self.n_cells) - 1)
        return ijk[:, 0] + nx * (ijk[:, 1] + ny * ijk[:, 2])

    def cell_ijk(self, c):
        nx, ny, _ = self.n_cells
        c = np.asarray(c)
        return c % nx, (c // nx) % ny, c // (nx * ny)


@dataclass
class BeamResult:
    tip_deflection: float  # load-weighted mean -u_y on the end face
    compliance: float  # f . u
    n_dofs: int
    seconds: float
    u: np.ndarray = field(repr=False, default=None)
    cell_stress: np.ndarray = field(repr=False, default=None)  # (n_cells, 6) cell-averaged macro stress
    mesh: HexMesh = field(repr=False, default=None)
    attached: np.ndarray = field(repr=False, default=None)  # nodes carrying stiffness

    def deflection_profile(self):
        """x and the cross-section mean of -u_y over attached nodes, per node plane."""
        nx = self.mesh.shape[0]
        i = np.arange(self.mesh.n_nodes) % (nx + 1)
        att = np.ones(self.mesh.n_nodes, bool) if self.attached is None else self.attached
        v = -self.u[1::3]
        num = np.bincount(i, weights=v * att, minlength=nx + 1)
        den = np.bincount(i, weights=att.astype(float), minlength=nx + 1)
        return self.mesh.nodes[: nx + 1, 0], num / den


def _end_load(mesh: HexMesh, beam: Cantilever3D, node_mask=None):
    """Nodal forces for a uniform -y traction on x = L (only on nodes in ``node_mask``), total ``P``."""
    nx, ny, nz = mesh.shape
    tip = mesh.nodes_on_plane(0, beam.length)
    wy = np.ones(ny + 1); wy[[0, -1]] = 0.5
    wz = np.ones(nz + 1); wz[[0, -1]] = 0.5
    j = (tip // (nx + 1)) % (ny + 1)
    k = tip // ((nx + 1) * (ny + 1))
    w = wy[j] * wz[k]
    if node_mask is not None:
        w = w * node_mask[tip]
    w = w / w.sum()
    f = np.zeros(mesh.n_dofs)
    f[3 * tip + 1] = -beam.load * w
    return f, tip, w


def _clamp(mesh: HexMesh):
    root = mesh.nodes_on_plane(0, 0.0)
    return (3 * root[:, None] + np.arange(3)).ravel()


# ------------------------------------------------------------------ macro model
def macro_solve(beam: Cantilever3D, library: dict[int, RVE], assignment: np.ndarray, per_cell: int = 2) -> BeamResult:
    t0 = time.perf_counter()
    m = per_cell
    mesh = box_mesh(tuple(n * m for n in beam.n_cells), beam.size)
    cells = beam.cell_index(mesh.element_centroids())
    ids, types = np.unique(np.asarray(assignment)[cells], return_inverse=True)
    K_types = [homogeneous_element(mesh.spacing, library[i].C)[1] for i in ids]
    K = assemble(mesh, K_types, types, np.ones(mesh.n_elements, dtype=bool))
    f, tip, w = _end_load(mesh, beam)
    u = solve(K, f, _clamp(mesh))
    B0 = HexKernel.build(mesh.spacing, np.eye(6), 1).B0
    eps = np.einsum("ia,ea->ei", B0, u[mesh.element_dofs()])
    C = np.array([library[i].C for i in ids])
    sig = np.einsum("eij,ej->ei", C[types], eps)
    cell_stress = np.zeros((beam.n_total, 6))
    np.add.at(cell_stress, cells, sig / m**3)
    return BeamResult(float(-(u[3 * tip + 1] * w).sum()), float(f @ u), mesh.n_dofs, time.perf_counter() - t0, u, cell_stress, mesh)


# ------------------------------------------------------------------ selection
@dataclass
class SelectionHistory:
    assignments: list  # per iteration (n_cells,)
    compliance: list  # macro compliance of each assignment
    changes: list  # cells changed when moving to the next assignment
    energy: list  # sum_c sigma:S:sigma * V_c (complementary energy estimate) per iteration
    converged: bool = False
    cycle: bool = False

    @property
    def final(self) -> np.ndarray:
        return self.assignments[-1]


def local_energies(stress: np.ndarray, candidates: list[RVE]) -> np.ndarray:
    """(n_cells, n_candidates) sigma : S_k : sigma."""
    S = np.array([r.S for r in candidates])
    return np.einsum("ci,kij,cj->ck", stress, S, stress)


def select(beam: Cantilever3D, library: dict[int, RVE], candidates: list[int], initial: int, max_iter: int = 20,
           per_cell: int = 2, verbose: bool = True) -> SelectionHistory:
    cand = [library[i] for i in candidates]
    a = np.full(beam.n_total, initial)
    hist = SelectionHistory([], [], [], [])
    seen = set()
    for it in range(max_iter):
        res = macro_solve(beam, library, a, per_cell)
        E = local_energies(res.cell_stress, cand)
        current = E[np.arange(beam.n_total), [candidates.index(i) for i in a]]
        hist.assignments.append(a.copy())
        hist.compliance.append(res.compliance)
        hist.energy.append(float(current.sum() * beam.cell_size**3))
        seen.add(a.tobytes())
        new = np.asarray(candidates)[np.argmin(E, axis=1)]
        n_change = int((new != a).sum())
        hist.changes.append(n_change)
        if verbose:
            print(f"iter {it}: compliance {res.compliance:.6e} N·mm, cells changed next: {n_change}", flush=True)
        if n_change == 0:
            hist.converged = True
            break
        if new.tobytes() in seen:
            hist.cycle = True
            break
        a = new
    return hist


# ------------------------------------------------------------------ full FE of the cutout geometry
def assigned_hole(beam: Cantilever3D, library: dict[int, RVE], assignment: np.ndarray, end_cap: float = 0.0):
    """Void indicator of the beam's cutouts; ``x > L - end_cap`` is kept solid (loading plate)."""
    a = beam.cell_size
    assignment = np.asarray(assignment)

    def hole(X):
        c = beam.cell_index(X)
        rid = assignment[c]
        out = np.zeros(len(X), dtype=bool)
        i, j, k = beam.cell_ijk(c)
        local = X - a * np.column_stack([i, j, k])
        for r in np.unique(rid):
            sel = rid == r
            rve = library[int(r)]
            out[sel] = rve.geometry.level_set(local[sel], rve.radius, a) < 0.0
        return out & (X[:, 0] < beam.length - end_cap)

    return hole


def full_solve(beam: Cantilever3D, library: dict[int, RVE], assignment: np.ndarray, solid: ElasticTensor,
               per_cell: int = 16, n_sub: int = 2, rtol: float = 1e-9, end_cap_layers: int = 1) -> BeamResult:
    """The tip traction acts on a solid end plate ``end_cap_layers`` elements thick: on the bare
    cut face it would load slivers left by cutouts that exit the face."""
    t0 = time.perf_counter()
    mesh = box_mesh(tuple(n * per_cell for n in beam.n_cells), beam.size)
    hole = assigned_hole(beam, library, assignment, end_cap_layers * mesh.spacing[0])
    model = LevelSetHexModel.build(mesh, solid.stiffness, hole, n_sub, drop_void=True)
    attached = np.zeros(mesh.n_nodes, dtype=bool)
    attached[mesh.elements[model.active].ravel()] = True
    f, tip, w = _end_load(mesh, beam, attached)
    u = solve(model.K, f, _clamp(mesh), rtol=rtol)
    n_dofs = 3 * int(attached.sum())
    return BeamResult(float(-(u[3 * tip + 1] * w).sum()), float(f @ u), n_dofs, time.perf_counter() - t0, u, None, mesh, attached)


# ------------------------------------------------------------------ beam theory
@dataclass
class BeamTheory:
    euler_bernoulli: float
    timoshenko: float
    EI: np.ndarray  # per cell column
    kGA: np.ndarray
    cell_size: float = 1.0
    load: float = 1.0
    length: float = 1.0

    def profile(self, n: int = 400):
        """Deflection curves (x, v_EB, v_Timoshenko) by integrating M/EI and V/kGA from the clamp."""
        x = np.linspace(0.0, self.length, n + 1)
        col = np.minimum((x / self.cell_size).astype(int), len(self.EI) - 1)
        curv = self.load * (self.length - x) / self.EI[col]
        dx = np.diff(x)
        slope = np.r_[0.0, np.cumsum(0.5 * (curv[1:] + curv[:-1]) * dx)]
        v_eb = np.r_[0.0, np.cumsum(0.5 * (slope[1:] + slope[:-1]) * dx)]
        v_sh = np.r_[0.0, np.cumsum(self.load / self.kGA[col[:-1]] * dx)]
        return x, v_eb, v_eb + v_sh


def beam_theory(beam: Cantilever3D, library: dict[int, RVE], assignment: np.ndarray, kappa: float = 5.0 / 6.0) -> BeamTheory:
    """Tip deflection by the unit-load method with piecewise-constant section properties."""
    nx, ny, nz = beam.n_cells
    a, P, L = beam.cell_size, beam.load, beam.length
    A = np.asarray(assignment).reshape(nz, ny, nx)
    Ex = np.vectorize(lambda i: 1.0 / library[int(i)].S[0, 0])(A).sum(axis=0) * a  # (ny, nx): E * width
    Gxy = np.vectorize(lambda i: 1.0 / library[int(i)].S[5, 5])(A).sum(axis=0) * a
    y0, y1 = np.arange(ny)[:, None] * a, (np.arange(ny)[:, None] + 1) * a
    yn = (Ex * 0.5 * (y0 + y1)).sum(axis=0) / Ex.sum(axis=0)
    EI = (Ex * ((y1 - yn) ** 3 - (y0 - yn) ** 3) / 3.0).sum(axis=0)
    kGA = kappa * (Gxy * a).sum(axis=0)
    x0, x1 = np.arange(nx) * a, (np.arange(nx) + 1) * a
    bending = P * (((L - x0) ** 3 - (L - x1) ** 3) / 3.0 / EI).sum()
    shear = P * ((x1 - x0) / kGA).sum()
    return BeamTheory(bending, bending + shear, EI, kGA, a, P, L)
