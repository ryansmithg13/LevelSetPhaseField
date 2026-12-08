"""Periodic unit-cell homogenization: unit cell -> effective Voigt stiffness/compliance.

Each macroscopic unit strain ``E_k`` (k = xx, yy, xy with engineering shear)
is imposed as ``u = E_k . x + u_per`` with ``u_per`` periodic. By Hill-Mandel,
``C_eff[i, j] = u_i^T K u_j / |Y|``.

The result is an :class:`ElasticTensor`, so a later 3D RVE (e.g. crystal
plasticity grains via a multi-phase map) can return a 6x6 Nye tensor through
the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .levelset import PhaseMap
from .materials import ElasticTensor
from .mesh import StructuredMesh, rectangular_mesh
from .model import FEModel


@dataclass
class UnitCell:
    size: tuple  # (ax, ay)
    materials: Sequence[ElasticTensor]
    phase_map: PhaseMap  # in cell coordinates, origin at the lower-left corner
    origin: tuple = (0.0, 0.0)


@dataclass
class HomogenizationResult:
    effective: ElasticTensor
    volume_fractions: np.ndarray
    mesh: StructuredMesh = field(repr=False)
    model: FEModel = field(repr=False)
    displacements: np.ndarray = field(repr=False)  # (3, n_dofs) total u per unit strain

    @property
    def stiffness(self) -> np.ndarray:
        return self.effective.stiffness

    @property
    def compliance(self) -> np.ndarray:
        return self.effective.compliance


def periodic_map(mesh: StructuredMesh) -> sp.csr_matrix:
    """T (n_dofs x n_indep) mapping independent periodic DOFs to all DOFs.

    Node ``(i, j)`` maps to independent node ``(i % nx, j % ny)`` numbered
    ``j' * nx + i'``, so right/top boundary nodes copy left/bottom ones.
    """
    nx, ny = mesh.nx, mesh.ny
    j, i = np.divmod(np.arange(mesh.n_nodes), nx + 1)
    master = (j % ny) * nx + (i % nx)
    rows = np.concatenate([2 * np.arange(mesh.n_nodes), 2 * np.arange(mesh.n_nodes) + 1])
    cols = np.concatenate([2 * master, 2 * master + 1])
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(mesh.n_dofs, 2 * nx * ny))


def affine_displacement(nodes: np.ndarray, strain: np.ndarray) -> np.ndarray:
    exx, eyy, gxy = strain
    x, y = nodes[:, 0], nodes[:, 1]
    u = np.empty(2 * len(nodes))
    u[0::2] = exx * x + 0.5 * gxy * y
    u[1::2] = 0.5 * gxy * x + eyy * y
    return u


def homogenize(cell: UnitCell, n_elements=(48, 48), element: str = "hybrid", n_sub: int = 8) -> HomogenizationResult:
    ax, ay = cell.size
    nx, ny = n_elements
    mesh = rectangular_mesh(ax, ay, nx, ny, origin=cell.origin)
    model = FEModel(mesh, cell.materials, cell.phase_map, thickness=1.0, element=element, n_sub=n_sub)
    K = model.stiffness()
    T = periodic_map(mesh)
    Kr = (T.T @ K @ T).tocsr()
    free = np.arange(2, Kr.shape[0])  # pin independent node 0 against rigid translation
    Kff = Kr[free][:, free].tocsc()
    lu = spla.splu(Kff)

    U = np.empty((3, mesh.n_dofs))
    for k in range(3):
        u_aff = affine_displacement(mesh.nodes - np.asarray(cell.origin), np.eye(3)[k])
        rhs = -(T.T @ (K @ u_aff))
        w = np.zeros(Kr.shape[0])
        w[free] = lu.solve(rhs[free])
        U[k] = u_aff + T @ w

    area = ax * ay
    C = U @ (K @ U.T) / area
    phase_area = model.area @ model.phase_fraction
    return HomogenizationResult(
        effective=ElasticTensor(C),
        volume_fractions=phase_area / area,
        mesh=mesh,
        model=model,
        displacements=U,
    )
