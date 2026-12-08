"""Bilinear quadrilateral kernels with level-set (finite-cell) quadrature.

Two formulations are provided:

* ``"q4"``  - standard isoparametric bilinear element.
* ``"q4i"`` - Q4 with Wilson-Taylor incompatible bending modes (QM6). Exact in
  pure bending for rectangles, so coarse beam meshes do not shear-lock.
  The 4 internal DOFs are statically condensed per element.

Material is sampled per quadrature point via a phase map, and each element is
integrated with ``n_sub x n_sub`` Gauss sub-cells, so a level-set interface
cutting an element is resolved without conforming the mesh.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NODE_NATURAL = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
ELEMENT_TYPES = ("q4", "q4i")


def gauss_legendre(n: int):
    return np.polynomial.legendre.leggauss(n)


def subcell_quadrature(n_sub: int = 1, n_gauss: int = 2):
    """Tensor Gauss rule on ``n_sub x n_sub`` sub-cells of [-1, 1]^2."""
    g, w = gauss_legendre(n_gauss)
    h = 2.0 / n_sub
    centres = -1.0 + h * (np.arange(n_sub) + 0.5)
    pts1 = (centres[:, None] + 0.5 * h * g[None, :]).ravel()
    w1 = np.tile(0.5 * h * w, n_sub)
    xi, eta = np.meshgrid(pts1, pts1, indexing="ij")
    wx, wy = np.meshgrid(w1, w1, indexing="ij")
    return np.column_stack([xi.ravel(), eta.ravel()]), (wx * wy).ravel()


def shape_functions(xi, eta):
    """Q4 shape functions ``N`` (n, 4) and natural derivatives ``dN`` (n, 2, 4)."""
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    a, b = NODE_NATURAL[:, 0], NODE_NATURAL[:, 1]
    N = 0.25 * (1.0 + xi[:, None] * a) * (1.0 + eta[:, None] * b)
    dN = np.empty((len(xi), 2, 4))
    dN[:, 0, :] = 0.25 * a * (1.0 + eta[:, None] * b)
    dN[:, 1, :] = 0.25 * b * (1.0 + xi[:, None] * a)
    return N, dN


def strain_displacement(dN_dx: np.ndarray) -> np.ndarray:
    """B (n, 3, 2m) from physical derivatives (n, 2, m), DOFs interleaved [ux, uy] per function."""
    n, _, m = dN_dx.shape
    B = np.zeros((n, 3, 2 * m))
    B[:, 0, 0::2] = dN_dx[:, 0]
    B[:, 1, 1::2] = dN_dx[:, 1]
    B[:, 2, 0::2] = dN_dx[:, 1]
    B[:, 2, 1::2] = dN_dx[:, 0]
    return B


@dataclass(frozen=True, eq=False)
class ElementKernel:
    """Geometry-only operators of one element shape at a set of quadrature points."""

    B: np.ndarray  # (n_q, 3, n_dof) full B incl. incompatible modes
    wdet: np.ndarray  # (n_q,) quadrature weight * det J
    B_centroid: np.ndarray  # (3, n_dof)
    incompatible: bool

    @classmethod
    def build(cls, xy: np.ndarray, points: np.ndarray, weights: np.ndarray, element: str = "q4i"):
        if element not in ELEMENT_TYPES:
            raise ValueError(f"unknown element type {element!r}; choose from {ELEMENT_TYPES}")
        incompatible = element == "q4i"
        all_pts = np.vstack([points, [[0.0, 0.0]]])
        _, dN = shape_functions(all_pts[:, 0], all_pts[:, 1])
        J = dN @ xy  # (n, 2, 2): J[r, c] = d x_c / d xi_r
        detJ = np.linalg.det(J)
        if np.any(detJ <= 0.0):
            raise ValueError("element has non-positive Jacobian; check CCW node ordering")
        dN_dx = np.linalg.solve(J, dN)
        if incompatible:
            # P1 = 1 - xi^2, P2 = 1 - eta^2 with Taylor's centroid-Jacobian correction.
            dP = np.zeros((len(all_pts), 2, 2))
            dP[:, 0, 0] = -2.0 * all_pts[:, 0]
            dP[:, 1, 1] = -2.0 * all_pts[:, 1]
            J0 = J[-1]
            dP_dx = np.linalg.solve(J0, dP) * (np.linalg.det(J0) / detJ)[:, None, None]
            dN_dx = np.concatenate([dN_dx, dP_dx], axis=2)
        B = strain_displacement(dN_dx)
        return cls(B=B[:-1], wdet=weights * detJ[:-1], B_centroid=B[-1], incompatible=incompatible)

    def operators(self, D: np.ndarray, phase: np.ndarray, thickness: float = 1.0):
        """Condensed stiffness (n_e, 8, 8), stress-integral operator (n_e, 3, 8) and
        internal-mode recovery (n_e, 4, 8) for elements whose quadrature-point
        phases are ``phase`` (n_e, n_q) and phase stiffnesses ``D`` (n_ph, 3, 3).
        """
        n_ph = D.shape[0]
        n_e, n_q = phase.shape
        nd = self.B.shape[2]
        mask = np.zeros((n_e, n_ph, n_q))
        np.put_along_axis(mask, phase[:, None, :], 1.0, axis=1)
        mask = (mask * self.wdet).reshape(n_e, n_ph * n_q)
        DB = np.einsum("kab,qbj->kqaj", D, self.B)  # (n_ph, n_q, 3, nd)
        Kp = np.einsum("qai,kqaj->kqij", self.B, DB)
        K = (mask @ Kp.reshape(n_ph * n_q, nd * nd)).reshape(n_e, nd, nd) * thickness
        S = (mask @ DB.reshape(n_ph * n_q, 3 * nd)).reshape(n_e, 3, nd)
        if not self.incompatible:
            return K, S, None
        Kuu, Kua = K[:, :8, :8], K[:, :8, 8:]
        Kau, Kaa = K[:, 8:, :8], K[:, 8:, 8:]
        R = -np.linalg.solve(Kaa, Kau)  # alpha = R @ u_e
        Kc = Kuu + Kua @ R
        Kc = 0.5 * (Kc + np.swapaxes(Kc, 1, 2))
        Sc = S[:, :, :8] + S[:, :, 8:] @ R
        return Kc, Sc, R
