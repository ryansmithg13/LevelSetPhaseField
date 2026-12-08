"""Global assembly, boundary conditions, solution and stress post-processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .elements import ELEMENT_TYPES, ElementKernel, shape_functions, subcell_quadrature
from .levelset import PhaseMap
from .materials import PLANE_STRESS_INDICES, ElasticTensor
from .mesh import Mesh

_CHUNK = 8192  # elements processed at once; bounds quadrature-point memory


@dataclass
class Solution:
    u: np.ndarray  # (n_dofs,)
    reactions: np.ndarray  # (n_dofs,) K u - f, non-zero only on constrained DOFs

    @property
    def displacements(self) -> np.ndarray:
        return self.u.reshape(-1, 2)


class FEModel:
    """2D plane-stress FE model whose material layout is given by a phase map.

    ``materials[k]`` is the constitutive tensor of phase ``k``; 3D (6x6 Nye)
    tensors are reduced to plane stress automatically.
    """

    def __init__(
        self,
        mesh: Mesh,
        materials: Sequence[ElasticTensor],
        phase_map: PhaseMap,
        thickness: float = 1.0,
        element: str = "q4i",
        n_sub: int = 1,
        n_gauss: int = 2,
        expansions: Sequence | None = None,
    ):
        """``expansions[k]``: Voigt thermal expansion of phase ``k`` (length 3, or 6 in
        Nye order, reduced to its in-plane ``[xx, yy, xy]`` components)."""
        if element not in ELEMENT_TYPES + ("hybrid",):
            raise ValueError(f"unknown element type {element!r}")
        self.mesh = mesh
        self.materials = [m.plane_stress() for m in materials]
        self.thickness = float(thickness)
        self.element = element
        D = np.stack([m.stiffness for m in self.materials])
        n_ph = len(D)
        self.expansions = None if expansions is None else np.stack([in_plane_expansion(a) for a in expansions])
        if self.expansions is not None and len(self.expansions) != n_ph:
            raise ValueError("one expansion vector per phase is required")

        points, weights = subcell_quadrature(n_sub, n_gauss)
        n_e = mesh.n_elements
        self.Ke = np.empty((n_e, 8, 8))
        self.Se = np.empty((n_e, 3, 8))  # element stress-integral operator
        self.Be = np.empty((n_e, 3, 8))  # centroid strain operator
        self.Ce = np.empty((n_e, 3, 8))  # centroid stress operator
        self.Ge = np.empty((n_e, 8, 4))  # thermal load per nodal temperature change
        self.SeT = np.empty((n_e, 3, 4))
        self.BeT = np.empty((n_e, 3, 4))
        self.CeT = np.empty((n_e, 3, 4))
        self.area = np.empty(n_e)
        kernels = {}
        Nc = shape_functions(0.0, 0.0)[0][0]
        pq = PhaseQuadrature(mesh, phase_map, n_ph, points, weights)
        self.centroid_phase, self.phase_fraction, self.cut = pq.centroid_phase, pq.phase_fraction, pq.cut
        for sl, xy, phase in pq.chunks():
            if element == "hybrid":
                # Incompatible modes over-soften thin solid slivers in cut elements,
                # so they are used only where the element is a single phase.
                types = np.where(self.cut[sl], "q4", "q4i")
            else:
                types = np.full(len(xy), element)
            for local, key, xy_ref, etype in group_elements(xy, types):
                if key not in kernels:
                    kernels[key] = ElementKernel.build(xy_ref, points, weights, etype)
                kernel = kernels[key]
                idx = local + sl.start
                ops = kernel.operators(D, phase[local], self.thickness, self.expansions)
                self.Ke[idx], self.Se[idx], self.Ge[idx], self.SeT[idx] = ops.K, ops.S, ops.G, ops.S_T
                Bc, BcT = kernel.centroid_operators(ops)
                Dc = D[self.centroid_phase[idx]]
                self.Be[idx], self.BeT[idx] = Bc, BcT
                self.Ce[idx] = Dc @ Bc
                ac = np.zeros((len(idx), 3)) if self.expansions is None else self.expansions[self.centroid_phase[idx]]
                self.CeT[idx] = Dc @ (BcT - ac[:, :, None] * Nc[None, None, :])
                self.area[idx] = kernel.wdet.sum()
        self._K = None

    @property
    def n_dofs(self) -> int:
        return self.mesh.n_dofs

    def stiffness(self) -> sp.csr_matrix:
        if self._K is None:
            dofs = self.mesh.element_dofs
            rows = np.repeat(dofs, 8, axis=1).ravel()
            cols = np.tile(dofs, (1, 8)).ravel()
            K = sp.coo_matrix((self.Ke.ravel(), (rows, cols)), shape=(self.n_dofs,) * 2).tocsr()
            self._K = 0.5 * (K + K.T)
        return self._K

    def solve(self, f: np.ndarray, fixed_dofs, fixed_values=0.0) -> Solution:
        """Solve ``K u = f`` with Dirichlet conditions by elimination."""
        K = self.stiffness()
        fixed = np.asarray(fixed_dofs, dtype=np.intp)
        if len(np.unique(fixed)) != len(fixed):
            raise ValueError("duplicate fixed DOFs")
        u = np.zeros(self.n_dofs)
        u[fixed] = fixed_values
        free = np.setdiff1d(np.arange(self.n_dofs), fixed)
        rhs = f[free] - K[free][:, fixed] @ u[fixed]
        u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
        return Solution(u=u, reactions=K @ u - f)

    def element_displacements(self, u: np.ndarray) -> np.ndarray:
        return u[self.mesh.element_dofs]

    def _apply(self, op_u, op_T, u, dT):
        out = np.einsum("eaj,ej->ea", op_u, self.element_displacements(u))
        if dT is not None:
            out += np.einsum("ean,en->ea", op_T, np.asarray(dT)[self.mesh.elements])
        return out

    def thermal_load(self, dT: np.ndarray) -> np.ndarray:
        """Equivalent nodal forces of the thermal strain for nodal temperature change ``dT``."""
        if self.expansions is None:
            raise ValueError("model was built without thermal expansion coefficients")
        f = np.zeros(self.n_dofs)
        np.add.at(f, self.mesh.element_dofs, np.einsum("ein,en->ei", self.Ge, np.asarray(dT)[self.mesh.elements]))
        return f

    def element_stress_integrals(self, u: np.ndarray, dT: np.ndarray | None = None) -> np.ndarray:
        """(n_e, 3) integral of stress over each element area (voids included)."""
        return self._apply(self.Se, self.SeT, u, dT)

    def centroid_strain(self, u: np.ndarray, dT: np.ndarray | None = None) -> np.ndarray:
        """(n_e, 3) total strain [exx, eyy, gxy] at element centroids."""
        return self._apply(self.Be, self.BeT, u, dT)

    def centroid_stress(self, u: np.ndarray, dT: np.ndarray | None = None) -> np.ndarray:
        return self._apply(self.Ce, self.CeT, u, dT)

    def region_average_stress(self, u: np.ndarray, region: Callable[[np.ndarray, np.ndarray], np.ndarray], dT=None):
        """Volume-averaged (homogenized) stress over elements whose centroid lies in ``region``."""
        c = self.mesh.element_centroids()
        sel = np.asarray(region(c[:, 0], c[:, 1]), dtype=bool)
        if not sel.any():
            raise ValueError("region contains no element centroids")
        return self.element_stress_integrals(u, dT)[sel].sum(axis=0) / self.area[sel].sum()


def in_plane_expansion(alpha) -> np.ndarray:
    a = np.asarray(alpha, dtype=float).ravel()
    if a.size == 6:
        return a[list(PLANE_STRESS_INDICES)]
    if a.size != 3:
        raise ValueError("expansion must be a Voigt vector of length 3 or 6")
    return a


def _evaluate_phase(phase_map, pts, n_phases):
    phase = np.asarray(phase_map(pts[..., 0], pts[..., 1]), dtype=np.intp)
    if phase.shape != pts.shape[:-1]:
        raise ValueError("phase map must return one index per point")
    if phase.min() < 0 or phase.max() >= n_phases:
        raise ValueError(f"phase index out of range [0, {n_phases})")
    return phase


class PhaseQuadrature:
    """Phase indices at element quadrature points, evaluated in memory-bounded chunks."""

    def __init__(self, mesh: Mesh, phase_map: PhaseMap, n_phases: int, points, weights):
        self.mesh, self.phase_map, self.n_phases = mesh, phase_map, n_phases
        self.N = shape_functions(points[:, 0], points[:, 1])[0]
        self.xy = mesh.nodes[mesh.elements]
        self.centroid_phase = _evaluate_phase(phase_map, self.xy.mean(axis=1)[:, None, :], n_phases)[:, 0]
        n_e = mesh.n_elements
        self.phase_fraction = np.empty((n_e, n_phases))  # area fraction of each phase per element
        self.cut = np.empty(n_e, dtype=bool)
        self._w = weights / weights.sum()

    def chunks(self):
        n_e = self.mesh.n_elements
        for start in range(0, n_e, _CHUNK):
            sl = slice(start, min(start + _CHUNK, n_e))
            xy = self.xy[sl]
            phase = _evaluate_phase(self.phase_map, np.einsum("qa,ead->eqd", self.N, xy), self.n_phases)
            self.cut[sl] = np.any(phase != phase[:, :1], axis=1)
            self.phase_fraction[sl] = np.stack([(phase == k) @ self._w for k in range(self.n_phases)], axis=1)
            yield sl, xy, phase


def group_elements(xy, types):
    """Group elements of identical type and shape (up to translation)."""
    rel = np.round(xy - xy[:, :1, :], 12).reshape(len(xy), -1)
    _, type_ids = np.unique(types, return_inverse=True)
    keys = np.column_stack([type_ids.ravel(), rel])
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    for g, e0 in enumerate(first):
        key = (str(types[e0]), rel[e0].tobytes())
        yield np.flatnonzero(inverse == g), key, xy[e0], str(types[e0])


def von_mises_plane_stress(s: np.ndarray) -> np.ndarray:
    sx, sy, txy = s[..., 0], s[..., 1], s[..., 2]
    return np.sqrt(sx**2 - sx * sy + sy**2 + 3.0 * txy**2)


def edge_load(mesh: Mesh, node_ids: np.ndarray, traction, thickness: float = 1.0, n_gauss: int = 3):
    """Consistent nodal forces for a traction ``traction(x, y) -> (tx, ty)`` (force/area)
    applied along the polyline through ``node_ids`` (ordered along the edge)."""
    f = np.zeros(mesh.n_dofs)
    g, w = np.polynomial.legendre.leggauss(n_gauss)
    s = 0.5 * (g + 1.0)
    for a, b in zip(node_ids[:-1], node_ids[1:]):
        pa, pb = mesh.nodes[a], mesh.nodes[b]
        length = np.linalg.norm(pb - pa)
        pts = pa + s[:, None] * (pb - pa)
        tx, ty = (np.broadcast_to(t, s.shape) for t in traction(pts[:, 0], pts[:, 1]))
        jw = 0.5 * length * w * thickness
        for node, Ns in ((a, 1.0 - s), (b, s)):
            f[2 * node] += np.sum(jw * Ns * tx)
            f[2 * node + 1] += np.sum(jw * Ns * ty)
    return f
