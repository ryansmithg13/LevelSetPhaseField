"""Periodic unit-cell homogenization: unit cell -> effective Voigt stiffness/compliance.

Each macroscopic unit strain ``E_k`` (k = xx, yy, xy with engineering shear)
is imposed as ``u = E_k . x + u_per`` with ``u_per`` periodic. By Hill-Mandel,
``C_eff[i, j] = u_i^T K u_j / |Y|``.

Thermal (optional, when ``UnitCell.thermal`` is given):

* conductivity: ``T = G_k . x + T_per``, ``K_eff[i, j] = T_i^T A T_j / |Y|``;
* expansion: a unit temperature rise with zero macro strain leaves a residual
  macro stress ``sigma_T``; ``alpha_eff = -S_eff sigma_T`` with
  ``sigma_T . E_i = u_i^T (K u_T - f_T) / |Y|``;
* heat capacity: volume average (exact).

The results are :class:`ElasticTensor` / :class:`ThermalProperties`, so a later
3D RVE (e.g. crystal plasticity grains via a multi-phase map) can return 6x6
Nye and 3x3 conductivity tensors through the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .levelset import LevelSet, PhaseMap
from .materials import ElasticTensor
from .mesh import StructuredMesh, cell_graded_coordinates, tensor_mesh
from .model import FEModel
from .thermal import ThermalModel, ThermalProperties


@dataclass
class UnitCell:
    size: tuple  # (ax, ay)
    materials: Sequence[ElasticTensor]
    phase_map: PhaseMap  # in cell coordinates, origin at the lower-left corner
    origin: tuple = (0.0, 0.0)
    thermal: Sequence[ThermalProperties] | None = None  # per phase, aligned with ``materials``
    interface: LevelSet | None = None  # e.g. hole boundary, for surface-per-area measures


@dataclass
class HomogenizationResult:
    effective: ElasticTensor
    volume_fractions: np.ndarray
    mesh: StructuredMesh = field(repr=False)
    model: FEModel = field(repr=False)
    displacements: np.ndarray = field(repr=False)  # (3, n_dofs) total u per unit strain
    thermal: ThermalProperties | None = None  # effective conductivity, capacity, expansion
    interface_density: float | None = None  # interface length per unit cell area
    thermal_model: ThermalModel | None = field(default=None, repr=False)
    temperatures: np.ndarray | None = field(default=None, repr=False)  # (2, n_nodes) T per unit gradient
    thermal_displacement: np.ndarray | None = field(default=None, repr=False)  # u for dT = 1, zero macro strain

    @property
    def stiffness(self) -> np.ndarray:
        return self.effective.stiffness

    @property
    def compliance(self) -> np.ndarray:
        return self.effective.compliance


def periodic_map(mesh: StructuredMesh, dofs_per_node: int = 2) -> sp.csr_matrix:
    """T (n_dofs x n_indep) mapping independent periodic DOFs to all DOFs.

    Node ``(i, j)`` maps to independent node ``(i % nx, j % ny)`` numbered
    ``j' * nx + i'``, so right/top boundary nodes copy left/bottom ones.
    """
    nx, ny, d = mesh.nx, mesh.ny, dofs_per_node
    j, i = np.divmod(np.arange(mesh.n_nodes), nx + 1)
    master = (j % ny) * nx + (i % nx)
    rows = np.concatenate([d * np.arange(mesh.n_nodes) + c for c in range(d)])
    cols = np.concatenate([d * master + c for c in range(d)])
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(d * mesh.n_nodes, d * nx * ny))


def _periodic_solve(A, P, rhs_full, n_pin):
    """Solve ``P^T A P w = P^T rhs`` with the first ``n_pin`` independent DOFs pinned
    (rigid translation / constant temperature); return ``P w`` for each rhs column."""
    Ar = (P.T @ A @ P).tocsr()
    free = np.arange(n_pin, Ar.shape[0])
    lu = spla.splu(Ar[free][:, free].tocsc())
    rhs = np.atleast_2d(rhs_full)
    out = np.zeros((len(rhs), A.shape[0]))
    for k, r in enumerate(rhs):
        w = np.zeros(Ar.shape[0])
        w[free] = lu.solve((P.T @ r)[free])
        out[k] = P @ w
    return out


def affine_displacement(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, gxy = strain
    x, y = nodes[:, 0], nodes[:, 1]
    u = np.empty(2 * len(nodes))
    u[0::2] = exx * x + 0.5 * gxy * y
    u[1::2] = 0.5 * gxy * x + eyy * y
    return u


def homogenize(cell: UnitCell, n_elements=(48, 48), element: str = "hybrid", n_sub: int = 8, grading: float = 0.0) -> HomogenizationResult:
    """``grading`` > 0 clusters elements towards the cell edges (see ``cell_graded_coordinates``)."""
    ax, ay = cell.size
    nx, ny = n_elements
    area = ax * ay
    mesh = tensor_mesh(
        cell_graded_coordinates(1, ax, nx, grading, cell.origin[0]),
        cell_graded_coordinates(1, ay, ny, grading, cell.origin[1]),
    )
    rel = mesh.nodes - np.asarray(cell.origin)
    thermal = None if cell.thermal is None else list(cell.thermal)
    if thermal is not None and len(thermal) != len(cell.materials):
        raise ValueError("one ThermalProperties per phase is required")
    expansions = None if thermal is None else [p.expansion for p in thermal]
    model = FEModel(mesh, cell.materials, cell.phase_map, thickness=1.0, element=element, n_sub=n_sub, expansions=expansions)
    K = model.stiffness()
    P = periodic_map(mesh)

    U_aff = np.stack([affine_displacement(rel, e) for e in np.eye(3)])
    U = U_aff + _periodic_solve(K, P, -(K @ U_aff.T).T, 2)
    C = U @ (K @ U.T) / area
    effective = ElasticTensor(C)
    phase_area = model.area @ model.phase_fraction
    fractions = phase_area / area
    result = HomogenizationResult(effective=effective, volume_fractions=fractions, mesh=mesh, model=model, displacements=U)
    if thermal is None and cell.interface is None:
        return result

    tm = ThermalModel(mesh, thermal or [ThermalProperties(np.eye(2))] * len(cell.materials), cell.phase_map,
                      thickness=1.0, n_sub=n_sub, interface=cell.interface)
    if cell.interface is not None:
        result.interface_density = tm.interface_length / area
    if thermal is None:
        return result

    A = tm.conductance()
    Tp = periodic_map(mesh, dofs_per_node=1)
    T_aff = rel.T.copy()  # unit gradients in x and y
    T = T_aff + _periodic_solve(A, Tp, -(A @ T_aff.T).T, 1)
    k_eff = T @ (A @ T.T) / area

    f_T = model.thermal_load(np.ones(mesh.n_nodes))
    u_T = _periodic_solve(K, P, f_T, 2)[0]
    sigma_T = U @ (K @ u_T - f_T) / area
    alpha_eff = -effective.compliance @ sigma_T
    capacity = float(fractions @ np.array([p.capacity for p in thermal]))

    result.thermal = ThermalProperties(0.5 * (k_eff + k_eff.T), capacity, alpha_eff)
    result.thermal_model = tm
    result.temperatures = T
    result.thermal_displacement = u_T
    return result
