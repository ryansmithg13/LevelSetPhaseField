"""Analytical cantilever (tip point load P) solutions.

Coordinates: ``x`` from the clamp (0) to the tip (L); ``y`` measured from the
neutral axis. A downward tip load ``P > 0`` puts the top fibre in tension.
"""

from __future__ import annotations

from dataclasses import dataclass

from .materials import ElasticTensor


@dataclass(frozen=True)
class CantileverBeam:
    length: float
    height: float
    thickness: float
    load: float
    E: float
    G: float
    shear_coefficient: float = 5.0 / 6.0  # rectangular section

    @classmethod
    def from_tensor(cls, tensor: ElasticTensor, length, height, thickness, load, **kw):
        """Use the axial modulus E1 = 1/S11 and shear modulus G12 = 1/S66 (plane stress)."""
        c = tensor.engineering_constants_2d()
        return cls(length, height, thickness, load, E=c["E1"], G=c["G12"], **kw)

    @property
    def area(self) -> float:
        return self.thickness * self.height

    @property
    def second_moment(self) -> float:
        return self.thickness * self.height**3 / 12.0

    def deflection_euler_bernoulli(self, x):
        P, L, EI = self.load, self.length, self.E * self.second_moment
        return P * x**2 * (3.0 * L - x) / (6.0 * EI)

    def deflection_timoshenko(self, x):
        return self.deflection_euler_bernoulli(x) + self.load * x / (self.shear_coefficient * self.G * self.area)

    @property
    def tip_deflection_euler_bernoulli(self) -> float:
        return self.deflection_euler_bernoulli(self.length)

    @property
    def tip_deflection_timoshenko(self) -> float:
        return self.deflection_timoshenko(self.length)

    def bending_stress(self, x, y):
        """sigma_xx = M(x) y / I with M(x) = P (L - x); same in both theories."""
        return self.load * (self.length - x) * y / self.second_moment

    def max_shear_stress(self) -> float:
        return 1.5 * self.load / self.area
