"""Linear elastic constitutive tensors in Voigt (Nye) notation.

Strain vectors use engineering shear strains. Orderings:

* 2D (plane stress): ``[xx, yy, xy]``
* 3D (Nye):          ``[xx, yy, zz, yz, xz, xy]``

A 3D tensor reduces to plane stress by taking the in-plane sub-block of the
*compliance* (rows/cols ``xx, yy, xy``), which is exact for sigma_zz =
sigma_yz = sigma_xz = 0 and valid for fully anisotropic materials.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VOIGT_2D = ("xx", "yy", "xy")
VOIGT_3D = ("xx", "yy", "zz", "yz", "xz", "xy")
PLANE_STRESS_INDICES = (0, 1, 5)


@dataclass(frozen=True, eq=False)
class ElasticTensor:
    """Symmetric positive-definite Voigt stiffness of size 3 (2D) or 6 (3D)."""

    stiffness: np.ndarray

    def __post_init__(self):
        C = np.array(self.stiffness, dtype=float)
        if C.ndim != 2 or C.shape[0] != C.shape[1] or C.shape[0] not in (3, 6):
            raise ValueError(f"Voigt stiffness must be 3x3 or 6x6, got {C.shape}")
        scale = max(np.abs(C).max(), 1e-300)
        if not np.allclose(C, C.T, rtol=0.0, atol=1e-9 * scale):
            raise ValueError("Voigt stiffness must be symmetric")
        C = 0.5 * (C + C.T)
        C.setflags(write=False)
        object.__setattr__(self, "stiffness", C)

    @classmethod
    def from_compliance(cls, compliance) -> "ElasticTensor":
        return cls(np.linalg.inv(np.asarray(compliance, dtype=float)))

    @classmethod
    def isotropic_plane_stress(cls, E: float, nu: float) -> "ElasticTensor":
        f = E / (1.0 - nu**2)
        return cls(f * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, 0.5 * (1.0 - nu)]]))

    @classmethod
    def isotropic_3d(cls, E: float, nu: float) -> "ElasticTensor":
        G = E / (2.0 * (1.0 + nu))
        S = np.zeros((6, 6))
        S[:3, :3] = -nu / E
        np.fill_diagonal(S[:3, :3], 1.0 / E)
        S[3:, 3:] = np.eye(3) / G
        return cls.from_compliance(S)

    @property
    def size(self) -> int:
        return self.stiffness.shape[0]

    @property
    def dim(self) -> int:
        return 2 if self.size == 3 else 3

    @property
    def compliance(self) -> np.ndarray:
        return np.linalg.inv(self.stiffness)

    def plane_stress(self) -> "ElasticTensor":
        if self.size == 3:
            return self
        idx = np.ix_(PLANE_STRESS_INDICES, PLANE_STRESS_INDICES)
        return ElasticTensor.from_compliance(self.compliance[idx])

    def scaled(self, factor: float) -> "ElasticTensor":
        return ElasticTensor(factor * self.stiffness)

    def engineering_constants_2d(self) -> dict:
        """In-plane E1, E2, G12, nu12, nu21 from the plane-stress compliance."""
        S = self.plane_stress().compliance
        return {
            "E1": 1.0 / S[0, 0],
            "E2": 1.0 / S[1, 1],
            "G12": 1.0 / S[2, 2],
            "nu12": -S[0, 1] / S[0, 0],
            "nu21": -S[0, 1] / S[1, 1],
        }

    def __repr__(self) -> str:
        return f"ElasticTensor(size={self.size}, stiffness=\n{np.array2string(self.stiffness, precision=4)})"
