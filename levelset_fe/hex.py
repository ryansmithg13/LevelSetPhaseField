"""3D trilinear hexahedra (H8) on structured box meshes, level-set (finite-cell)
quadrature and full 6x6 (Nye) periodic homogenization.

Conventions (Nye/Voigt, engineering shear): strain ``[xx, yy, zz, yz, xz, xy]``.
Node ``(i, j, k)`` has id ``i + (nx+1) * (j + (ny+1) * k)`` and owns DOFs
``3n, 3n+1, 3n+2``. Element ``(i, j, k)`` has id ``i + nx * (j + ny * k)``; its
nodes follow the usual H8 order (bottom face counter-clockwise, then top face).

Element types, as in 2D (``model.FEModel(element="hybrid")``):

* fully solid elements: H8 + 9 Wilson-Taylor incompatible modes, condensed
  (exact pure bending of box elements, no shear locking);
* elements cut by the level set: plain H8 with sub-cell quadrature (incompatible
  modes over-soften thin slivers);
* fully void elements: ersatz ``VOID_RATIO`` x solid, or dropped (``drop_void``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

VOID_RATIO = 1e-6
NODE_SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                       [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)

HoleIndicator = Callable[[np.ndarray], np.ndarray]  # (n, 3) points -> bool (True = void)


# ------------------------------------------------------------------ mesh
@dataclass
class HexMesh:
    nodes: np.ndarray  # (n_nodes, 3)
    elements: np.ndarray  # (n_elements, 8)
    shape: tuple  # (nx, ny, nz) elements
    spacing: tuple  # (hx, hy, hz)
    origin: tuple = (0.0, 0.0, 0.0)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def n_dofs(self) -> int:
        return 3 * self.n_nodes

    def element_dofs(self) -> np.ndarray:
        return (3 * self.elements[:, :, None] + np.arange(3)).reshape(-1, 24)

    def element_centroids(self) -> np.ndarray:
        return self.nodes[self.elements].mean(axis=1)

    def nodes_on_plane(self, axis: int, value: float, tol: float = 1e-9) -> np.ndarray:
        return np.flatnonzero(np.abs(self.nodes[:, axis] - value) < tol)


def box_mesh(shape, size, origin=(0.0, 0.0, 0.0)) -> HexMesh:
    nx, ny, nz = shape
    axes = [origin[d] + np.linspace(0.0, size[d], shape[d] + 1) for d in range(3)]
    Z, Y, X = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    nid = lambda a, b, c: a + (nx + 1) * (b + (ny + 1) * c)
    elements = np.column_stack([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                                nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)])
    return HexMesh(nodes, elements, tuple(shape), tuple(size[d] / shape[d] for d in range(3)), tuple(origin))


# ------------------------------------------------------------------ kernels
def subcell_points(n_sub: int):
    """Natural coordinates and weights: ``n_sub``^3 sub-cells with 2x2x2 Gauss points each."""
    edges = np.linspace(-1.0, 1.0, n_sub + 1)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 1.0 / n_sub
    g = np.concatenate([mid - half / np.sqrt(3.0), mid + half / np.sqrt(3.0)])
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    return pts, np.full(len(pts), (1.0 / n_sub) ** 3)


def _strain_matrix(grads: np.ndarray) -> np.ndarray:
    """(P, n, 3) physical gradients of n scalar fields -> (P, 6, 3n) Voigt strain operator."""
    P, n, _ = grads.shape
    B = np.zeros((P, 6, 3 * n))
    gx, gy, gz = grads[..., 0], grads[..., 1], grads[..., 2]
    B[:, 0, 0::3], B[:, 1, 1::3], B[:, 2, 2::3] = gx, gy, gz
    B[:, 3, 1::3], B[:, 3, 2::3] = gz, gy
    B[:, 4, 0::3], B[:, 4, 2::3] = gz, gx
    B[:, 5, 0::3], B[:, 5, 1::3] = gy, gx
    return B


def shape_function_values(pts: np.ndarray) -> np.ndarray:
    return np.prod(1.0 + pts[:, None, :] * NODE_SIGNS[None], axis=2) / 8.0


def strain_operators(pts: np.ndarray, spacing):
    """B (P, 6, 24) and incompatible-mode G (P, 6, 9) for a box element."""
    s = NODE_SIGNS[None]
    p = 1.0 + pts[:, None, :] * s  # (P, 8, 3)
    dN = np.empty((len(pts), 8, 3))
    for d in range(3):
        o = [e for e in range(3) if e != d]
        dN[..., d] = s[..., d] * p[..., o[0]] * p[..., o[1]] / 8.0
    scale = 2.0 / np.asarray(spacing)
    B = _strain_matrix(dN * scale)
    dM = np.zeros((len(pts), 3, 3))  # mode m = 1 - xi_m^2
    for m in range(3):
        dM[:, m, m] = -2.0 * pts[:, m] * scale[m]
    return B, _strain_matrix(dM)


@dataclass
class HexKernel:
    """Precomputed per-point element matrices for one box shape and one solid material."""

    spacing: tuple
    D: np.ndarray
    n_sub: int
    points: np.ndarray = field(repr=False)
    Kp: np.ndarray = field(repr=False)  # (P, 576) per-point H8 stiffness
    K_h8: np.ndarray = field(repr=False)
    K_h8i: np.ndarray = field(repr=False)
    B0: np.ndarray = field(repr=False)  # (6, 24) centroid strain operator

    @classmethod
    def build(cls, spacing, D, n_sub: int = 2):
        D = np.asarray(D, dtype=float)
        pts, w = subcell_points(n_sub)
        detJ = np.prod(spacing) / 8.0
        B, _ = strain_operators(pts, spacing)
        Kp = np.einsum("p,pia,ij,pjb->pab", w * detJ, B, D, B).reshape(len(pts), -1)
        K_h8, K_h8i = homogeneous_element(spacing, D)
        B0, _ = strain_operators(np.zeros((1, 3)), spacing)
        return cls(tuple(spacing), D, n_sub, pts, Kp, K_h8, K_h8i, B0[0])

    def cut_stiffness(self, chi: np.ndarray) -> np.ndarray:
        """(ne, P) point indicators (1 solid, VOID_RATIO void) -> (ne, 24, 24) plain-H8 stiffness."""
        return (chi @ self.Kp).reshape(-1, 24, 24)


def homogeneous_element(spacing, D):
    """(plain H8, condensed H8 + incompatible modes) stiffness for a homogeneous box element."""
    g = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    detJ = np.prod(spacing) / 8.0
    B, G = strain_operators(pts, spacing)
    Kuu = detJ * np.einsum("pia,ij,pjb->ab", B, D, B)
    Kua = detJ * np.einsum("pia,ij,pjb->ab", B, D, G)
    Kaa = detJ * np.einsum("pia,ij,pjb->ab", G, D, G)
    K = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)
    return Kuu, 0.5 * (K + K.T)


# ------------------------------------------------------------------ level-set element classification
def point_indicators(mesh: HexMesh, kernel: HexKernel, hole: HoleIndicator, chunk: int = 4096) -> np.ndarray:
    """(ne, P) bool, True where the sub-cell point is solid."""
    N = shape_function_values(kernel.points)  # (P, 8)
    out = np.empty((mesh.n_elements, len(kernel.points)), dtype=bool)
    for s in range(0, mesh.n_elements, chunk):
        xyz = np.einsum("pn,enx->epx", N, mesh.nodes[mesh.elements[s : s + chunk]])
        out[s : s + chunk] = ~hole(xyz.reshape(-1, 3)).reshape(xyz.shape[:2])
    return out


@dataclass
class LevelSetHexModel:
    """Linear elastic model on a box mesh whose solid is described per sub-cell point."""

    mesh: HexMesh
    kernel: HexKernel
    solid: np.ndarray = field(repr=False)  # (ne, P) bool
    active: np.ndarray = field(repr=False)  # elements kept
    kind: np.ndarray = field(repr=False)  # 0 void, 1 solid, 2 cut
    K: sp.csr_matrix = field(repr=False)

    @classmethod
    def build(cls, mesh: HexMesh, D, hole: HoleIndicator, n_sub: int = 2, drop_void: bool = False):
        kernel = HexKernel.build(mesh.spacing, D, n_sub)
        solid = point_indicators(mesh, kernel, hole)
        frac = solid.mean(axis=1)
        kind = np.where(frac == 1.0, 1, np.where(frac == 0.0, 0, 2))
        active = kind != 0 if drop_void else np.ones(mesh.n_elements, dtype=bool)
        cut = np.flatnonzero(kind == 2)
        Ke_cut = kernel.cut_stiffness(np.where(solid[cut], 1.0, VOID_RATIO))
        types = np.full(mesh.n_elements, -1)
        types[kind == 1], types[kind == 0] = 0, 1
        K = assemble(mesh, [kernel.K_h8i, VOID_RATIO * kernel.K_h8i], types, active, cut, Ke_cut)
        return cls(mesh, kernel, solid, active, kind, K)

    @property
    def solid_fraction(self) -> float:
        return float(self.solid.mean())

    def centroid_strain(self, u: np.ndarray) -> np.ndarray:
        return np.einsum("ia,ea->ei", self.kernel.B0, u[self.mesh.element_dofs()])


def assemble(mesh: HexMesh, K_types, types: np.ndarray, active: np.ndarray, cut=None, Ke_cut=None,
             chunk: int = 20000) -> sp.csr_matrix:
    """Global stiffness from shared per-type matrices (``types >= 0``) plus explicit ``Ke_cut``."""
    edofs = mesh.element_dofs()
    n = mesh.n_dofs
    K = sp.csr_matrix((n, n))
    K_types = np.asarray(K_types)

    def add(dofs, Ke):
        nonlocal K
        rows = np.repeat(dofs, 24, axis=1).ravel()
        cols = np.tile(dofs, (1, 24)).ravel()
        K = K + sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))

    for t in range(len(K_types)):
        ids = np.flatnonzero((types == t) & active)
        for s in range(0, len(ids), chunk):
            e = ids[s : s + chunk]
            add(edofs[e], np.broadcast_to(K_types[t], (len(e), 24, 24)))
    if cut is not None and len(cut):
        keep = active[cut]
        for s in range(0, int(keep.sum()), chunk):
            sel = np.flatnonzero(keep)[s : s + chunk]
            add(edofs[cut[sel]], Ke_cut[sel])
    return K


def solve_spd(A: sp.spmatrix, b: np.ndarray, rtol: float = 1e-10, direct_below: int = 3000) -> np.ndarray:
    """SPD solve for one or several right-hand sides: Jacobi-preconditioned CG (SuperLU
    fill-in grows too fast on 3D meshes), direct for small systems."""
    A = sp.csr_matrix(A)
    B = b.reshape(len(b), -1)
    if A.shape[0] <= direct_below:
        return spla.splu(A.tocsc()).solve(B).reshape(b.shape)
    d = 1.0 / A.diagonal()
    M = spla.LinearOperator(A.shape, matvec=lambda v: d * v)
    X = np.zeros_like(B, dtype=float)
    for c in range(B.shape[1]):
        x, info = spla.cg(A, B[:, c], M=M, rtol=rtol, maxiter=50 * A.shape[0])
        if info != 0:
            raise RuntimeError(f"CG did not converge (info={info})")
        X[:, c] = x
    return X.reshape(b.shape)


def solve(K: sp.csr_matrix, f: np.ndarray, fixed: np.ndarray, values=0.0, rtol: float = 1e-10) -> np.ndarray:
    """Solve with Dirichlet DOFs; DOFs without stiffness (dropped elements) stay 0."""
    n = K.shape[0]
    u = np.zeros(n) if f.ndim == 1 else np.zeros_like(f, dtype=float)
    u[fixed] = values
    has_k = np.asarray(np.abs(K).sum(axis=1)).ravel() > 0
    free = np.setdiff1d(np.flatnonzero(has_k), fixed)
    rhs = f[free] - K[free][:, fixed] @ u[fixed]
    u[free] = solve_spd(K[free][:, free], rhs, rtol)
    return u


# ------------------------------------------------------------------ periodic homogenization
VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def strain_tensor(voigt: np.ndarray) -> np.ndarray:
    e = np.zeros((3, 3))
    for a, (i, j) in enumerate(VOIGT_PAIRS):
        e[i, j] = e[j, i] = voigt[a] if i == j else 0.5 * voigt[a]
    return e


def periodic_reduction(mesh: HexMesh) -> sp.csr_matrix:
    """(n_dofs, 3 * nx*ny*nz) map from independent (periodic) DOFs to all DOFs."""
    nx, ny, nz = mesh.shape
    idx = np.arange(mesh.n_nodes)
    i, j, k = idx % (nx + 1), (idx // (nx + 1)) % (ny + 1), idx // ((nx + 1) * (ny + 1))
    master = (i % nx) + nx * ((j % ny) + ny * (k % nz))
    rows = (3 * idx[:, None] + np.arange(3)).ravel()
    cols = (3 * master[:, None] + np.arange(3)).ravel()
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(mesh.n_dofs, 3 * nx * ny * nz))


@dataclass
class Homogenization3D:
    stiffness: np.ndarray  # 6x6 C_eff
    solid_fraction: float
    model: LevelSetHexModel = field(repr=False)
    displacements: np.ndarray = field(repr=False)  # (n_dofs, 6) total u per unit macro strain

    @property
    def compliance(self) -> np.ndarray:
        return np.linalg.inv(self.stiffness)


def homogenize_3d(hole: HoleIndicator, D, n: int = 16, size: float = 1.0, n_sub: int = 2) -> Homogenization3D:
    """Periodic unit-cube homogenization: ``C_ij = u_i^T K u_j / |Y|`` for the 6 unit macro strains."""
    mesh = box_mesh((n, n, n), (size, size, size))
    model = LevelSetHexModel.build(mesh, D, hole, n_sub)
    P = periodic_reduction(mesh)
    K = model.K
    U_aff = np.column_stack([(mesh.nodes @ strain_tensor(np.eye(6)[a]).T).ravel() for a in range(6)])
    Kr = (P.T @ K @ P).tocsc()
    free = np.arange(3, Kr.shape[0])  # pin the translation of node 0
    W = np.zeros((Kr.shape[0], 6))
    W[free] = solve_spd(Kr[free][:, free], -(P.T @ (K @ U_aff))[free])
    U = U_aff + P @ W
    C = U.T @ (K @ U) / size**3
    return Homogenization3D(0.5 * (C + C.T), model.solid_fraction, model, U)
