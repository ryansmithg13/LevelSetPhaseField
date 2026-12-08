"""Heat conduction on level-set geometries (steady and implicit transient).

2D in-plane conduction through a plate of thickness ``t`` with optional
convection to an ambient at temperature 0 (temperatures are rises above ambient):

    t * rho_c * dT/dt = t * div(k grad T) - s(x) T - h_wall * t * T * delta_interface

``s`` is an areal film coefficient per phase (e.g. ``2 h`` for the two faces of
a plate) and ``h_wall`` acts on the level-set interface (e.g. hole walls).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .elements import ScalarKernel, shape_functions, subcell_quadrature
from .levelset import LevelSet, PhaseMap
from .mesh import Mesh
from .model import PhaseQuadrature, group_elements


@dataclass(frozen=True, eq=False)
class ThermalProperties:
    """Conductivity tensor (2x2 in-plane, or 3x3), volumetric heat capacity rho*c and
    Voigt thermal expansion (length 3 ``[xx, yy, xy]`` or 6 in Nye order)."""

    conductivity: np.ndarray
    capacity: float = 0.0
    expansion: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        k = np.atleast_2d(np.asarray(self.conductivity, dtype=float))
        if k.shape not in ((2, 2), (3, 3)) or not np.allclose(k, k.T):
            raise ValueError("conductivity must be a symmetric 2x2 or 3x3 tensor")
        a = np.asarray(self.expansion, dtype=float).ravel()
        if a.size not in (3, 6):
            raise ValueError("expansion must be a Voigt vector of length 3 or 6")
        object.__setattr__(self, "conductivity", k)
        object.__setattr__(self, "expansion", a)
        object.__setattr__(self, "capacity", float(self.capacity))

    @classmethod
    def isotropic(cls, k: float, capacity: float = 0.0, alpha: float = 0.0, dim: int = 2):
        expansion = np.r_[np.full(dim if dim == 3 else 2, alpha), np.zeros(3 if dim == 3 else 1)]
        return cls(k * np.eye(dim), capacity, expansion)

    @property
    def in_plane_conductivity(self) -> np.ndarray:
        return self.conductivity[:2, :2]

    def scaled(self, conductivity: float = 1.0, capacity: float = 1.0) -> "ThermalProperties":
        return ThermalProperties(self.conductivity * conductivity, self.capacity * capacity, self.expansion)


def interface_segments(phi: LevelSet, xy: np.ndarray, n_sub: int = 8):
    """Piecewise-linear zero contour of ``phi`` inside each quadrilateral (marching
    squares on an ``n_sub x n_sub`` natural sub-grid).

    Returns ``(element, natural_endpoints (m, 2, 2), physical_length (m,))``.
    """
    s = np.linspace(-1.0, 1.0, n_sub + 1)
    XI, ETA = np.meshgrid(s, s, indexing="ij")
    grid = np.column_stack([XI.ravel(), ETA.ravel()])
    N = shape_functions(grid[:, 0], grid[:, 1])[0]
    i, j = np.meshgrid(np.arange(n_sub), np.arange(n_sub), indexing="ij")
    i, j = i.ravel(), j.ravel()
    gid = lambda a, b: a * (n_sub + 1) + b
    corners = np.stack([gid(i, j), gid(i + 1, j), gid(i + 1, j + 1), gid(i, j + 1)], axis=1)  # (n_sq, 4)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    out_e, out_p = [], []
    for start in range(0, len(xy), 4096):
        xe = xy[start : start + 4096]
        P = np.einsum("ga,ead->egd", N, xe)
        f = phi(P[..., 0], P[..., 1])  # (n_e, n_grid)
        inside = f <= 0.0
        cand = np.flatnonzero(inside.any(axis=1) & ~inside.all(axis=1))
        if not len(cand):
            continue
        fc, ic = f[cand][:, corners], inside[cand][:, corners]  # (n_c, n_sq, 4)
        pts = np.full(fc.shape + (2,), np.nan)
        valid = np.zeros(fc.shape, dtype=bool)
        for k, (a, b) in enumerate(edges):
            cross = ic[..., a] != ic[..., b]
            fa, fb = fc[..., a], fc[..., b]
            t = np.where(cross, fa / np.where(cross, fa - fb, 1.0), 0.0)
            pa, pb = grid[corners[:, a]], grid[corners[:, b]]
            pts[..., k, :] = pa + t[..., None] * (pb - pa)
            valid[..., k] = cross
        count = valid.sum(axis=2)
        e_idx, sq = np.nonzero(count == 2)
        order = np.argsort(~valid[e_idx, sq], axis=1, kind="stable")[:, :2]
        seg = np.take_along_axis(pts[e_idx, sq], order[..., None], axis=1)
        out_e.append(cand[e_idx] + start)
        out_p.append(seg)
        e4, sq4 = np.nonzero(count == 4)  # saddle: pair edges (0, 3) and (1, 2)
        for pair in ((0, 3), (1, 2)):
            out_e.append(cand[e4] + start)
            out_p.append(pts[e4, sq4][:, list(pair)])
    if not out_e:
        return np.zeros(0, dtype=np.intp), np.zeros((0, 2, 2)), np.zeros(0)
    elem = np.concatenate(out_e)
    nat = np.concatenate(out_p)
    Np = shape_functions(nat[:, :, 0].ravel(), nat[:, :, 1].ravel())[0].reshape(len(nat), 2, 4)
    phys = np.einsum("mpa,mad->mpd", Np, xy[elem])
    return elem, nat, np.linalg.norm(phys[:, 1] - phys[:, 0], axis=1)


@dataclass
class ThermalSolution:
    T: np.ndarray
    reactions: np.ndarray  # A T - f: heat supplied through each fixed node

    def heat_input(self, nodes) -> float:
        return float(self.reactions[np.asarray(nodes)].sum())


@dataclass
class TransientSolution:
    times: np.ndarray
    T: np.ndarray  # (n_saved, n_nodes)
    heat_input: np.ndarray  # heat supplied through fixed nodes at each saved time
    group_heat: np.ndarray | None = None  # (n_saved, n_groups): heat supplied through each node group


class ThermalModel:
    def __init__(
        self,
        mesh: Mesh,
        properties: Sequence[ThermalProperties],
        phase_map: PhaseMap,
        thickness: float = 1.0,
        n_sub: int = 1,
        n_gauss: int = 2,
        areal_film: Sequence[float] | float = 0.0,
        wall_film: float = 0.0,
        interface: LevelSet | None = None,
        interface_resolution: int = 8,
    ):
        self.mesh = mesh
        self.properties = list(properties)
        self.thickness = float(thickness)
        n_ph = len(self.properties)
        kappa = np.stack([p.in_plane_conductivity for p in self.properties])
        cap = np.array([p.capacity for p in self.properties])
        film = np.broadcast_to(np.asarray(areal_film, dtype=float), (n_ph,)).copy()

        points, weights = subcell_quadrature(n_sub, n_gauss)
        n_e = mesh.n_elements
        self.Ke = np.empty((n_e, 4, 4))
        self.Me = np.empty((n_e, 4, 4))
        self.Fe = np.empty((n_e, 4, 4))
        self.Qe = np.empty((n_e, 2, 4))  # area integral of heat flux per nodal temperature
        self.Qc = np.empty((n_e, 2, 4))  # centroid heat flux per nodal temperature
        self.area = np.empty(n_e)
        pq = PhaseQuadrature(mesh, phase_map, n_ph, points, weights)
        kernels = {}
        for sl, xy, phase in pq.chunks():
            for local, key, xy_ref, _ in group_elements(xy, np.full(len(xy), "scalar")):
                if key not in kernels:
                    kernels[key] = ScalarKernel.build(xy_ref, points, weights)
                kern = kernels[key]
                idx = local + sl.start
                self.Ke[idx], self.Me[idx], self.Fe[idx], self.Qe[idx] = kern.operators(kappa, cap, film, phase[local], self.thickness)
                self.Qc[idx] = -kappa[pq.centroid_phase[idx]] @ kern.dN_dx_centroid
                self.area[idx] = kern.wdet.sum()
        self.centroid_phase, self.phase_fraction = pq.centroid_phase, pq.phase_fraction

        self.interface_length = 0.0
        self._wall = None
        if wall_film and interface is None:
            raise ValueError("wall_film requires an interface level set")
        if interface is not None:
            elem, nat, length = interface_segments(interface, pq.xy, interface_resolution)
            self.interface_length = float(length.sum())
            if wall_film:
                g, w = np.polynomial.legendre.leggauss(2)
                s = 0.5 * (g + 1.0)
                pts = nat[:, None, 0] + s[None, :, None] * (nat[:, None, 1] - nat[:, None, 0])  # (m, 2, 2)
                Ng = shape_functions(pts[..., 0].ravel(), pts[..., 1].ravel())[0].reshape(len(nat), 2, 4)
                We = wall_film * self.thickness * np.einsum("q,m,mqi,mqj->mij", 0.5 * w, length, Ng, Ng)
                self._wall = self._assemble(We, mesh.elements[elem])
        self._A = self._M = None

    def _assemble(self, Ae, conn):
        rows = np.repeat(conn, 4, axis=1).ravel()
        cols = np.tile(conn, (1, 4)).ravel()
        A = sp.coo_matrix((Ae.ravel(), (rows, cols)), shape=(self.n_nodes,) * 2).tocsr()
        return 0.5 * (A + A.T)

    @property
    def n_nodes(self) -> int:
        return self.mesh.n_nodes

    def conductance(self) -> sp.csr_matrix:
        """Conduction + convection operator ``A`` (steady: ``A T = f``)."""
        if self._A is None:
            A = self._assemble(self.Ke + self.Fe, self.mesh.elements)
            self._A = A if self._wall is None else A + self._wall
        return self._A

    def capacity(self) -> sp.csr_matrix:
        if self._M is None:
            self._M = self._assemble(self.Me, self.mesh.elements)
        return self._M

    @staticmethod
    def _split(n, fixed):
        fixed = np.asarray(fixed, dtype=np.intp)
        if len(np.unique(fixed)) != len(fixed):
            raise ValueError("duplicate fixed nodes")
        return fixed, np.setdiff1d(np.arange(n), fixed)

    def steady(self, fixed_nodes, fixed_values=0.0, source: np.ndarray | None = None) -> ThermalSolution:
        A = self.conductance()
        f = np.zeros(self.n_nodes) if source is None else source
        fixed, free = self._split(self.n_nodes, fixed_nodes)
        T = np.zeros(self.n_nodes)
        T[fixed] = fixed_values
        T[free] = spla.spsolve(A[free][:, free].tocsc(), f[free] - A[free][:, fixed] @ T[fixed])
        return ThermalSolution(T=T, reactions=A @ T - f)

    def transient(
        self,
        T0: np.ndarray,
        dt: float,
        n_steps: int,
        fixed_nodes,
        fixed_values: Callable[[float], np.ndarray] | np.ndarray | float = 0.0,
        theta: float = 1.0,
        save_every: int = 1,
        source: np.ndarray | None = None,
        groups: Sequence[np.ndarray] = (),
    ) -> TransientSolution:
        """Implicit theta-method (theta = 1 backward Euler, 0.5 Crank-Nicolson).

        ``groups``: subsets of ``fixed_nodes`` whose supplied heat is also reported separately."""
        if not 0.5 <= theta <= 1.0:
            raise ValueError("theta must be in [0.5, 1] for unconditional stability")
        A, M = self.conductance(), self.capacity()
        f = np.zeros(self.n_nodes) if source is None else source
        fixed, free = self._split(self.n_nodes, fixed_nodes)
        bc = fixed_values if callable(fixed_values) else (lambda t, v=fixed_values: v)
        lhs = (M / dt + theta * A).tocsr()
        rhs_op = (M / dt - (1.0 - theta) * A).tocsr()
        lu = spla.splu(lhs[free][:, free].tocsc())
        L_fc = lhs[free][:, fixed]
        T = np.array(T0, dtype=float)  # saved as given: a boundary step acts from t = 0+
        groups = [np.asarray(g, dtype=np.intp) for g in groups]
        r0 = A @ T - f
        times, hist, q = [0.0], [T.copy()], [float(np.sum(r0[fixed]))]
        gq = [[float(r0[g].sum()) for g in groups]]
        for n in range(1, n_steps + 1):
            t = n * dt
            Tn = T.copy()
            Tn[fixed] = bc(t)
            r = rhs_op @ T + f
            Tn[free] = lu.solve(r[free] - L_fc @ Tn[fixed])
            # heat entering through the Dirichlet nodes, from the time-discrete balance
            res = lhs @ Tn - r
            T = Tn
            if n % save_every == 0 or n == n_steps:
                times.append(t)
                hist.append(T.copy())
                q.append(float(res[fixed].sum()))
                gq.append([float(res[g].sum()) for g in groups])
        return TransientSolution(times=np.array(times), T=np.array(hist), heat_input=np.array(q),
                                 group_heat=np.array(gq) if groups else None)

    def element_flux_integrals(self, T: np.ndarray) -> np.ndarray:
        return np.einsum("ean,en->ea", self.Qe, np.asarray(T)[self.mesh.elements])

    def centroid_flux(self, T: np.ndarray) -> np.ndarray:
        return np.einsum("ean,en->ea", self.Qc, np.asarray(T)[self.mesh.elements])

    def node_temperature_along(self, axis: int, value: float, T: np.ndarray):
        ids = self.mesh.nodes_on_line(axis, value)
        return self.mesh.nodes[ids, 1 - axis], T[ids]
