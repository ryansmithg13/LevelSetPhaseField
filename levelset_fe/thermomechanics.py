"""Thermomechanical perforated beam: conduction along the length with convective
cooling (a fin), and the resulting thermal expansion of the clamped beam.

Problem (temperatures are rises above ambient):

* root ``x = 0`` held at ``T_base``; top, bottom and tip edges adiabatic;
* both faces of the plate (solid area only) and the hole walls convect with
  film coefficient ``h`` (W / area / K);
* mechanics: root clamped (u = v = 0), thermal strain ``alpha * T``.

Three descriptions of the same beam:

* **full**: every hole resolved by the level set (conduction, face film on the
  solid phase, wall film on the hole interface, thermal strain);
* **macro**: homogenized ``K_eff``, ``(rho c)_eff``, ``alpha_eff``, ``C_eff`` and the
  areal film ``s_eff = 2 h phi + h t P/A`` (``P/A``: hole perimeter per area);
* **analytical 1D fin**: ``t k T'' = s T + t rho_c dT/dt`` with ``k = K_eff[xx]``,
  and free axial expansion ``u(x) = alpha_xx int_0^x T``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from . import levelset as ls
from .cantilever import VOID_STIFFNESS_RATIO, PerforatedBeam
from .homogenization import HomogenizationResult, homogenize
from .materials import ElasticTensor
from .mesh import rectangular_mesh
from .model import FEModel
from .thermal import ThermalModel, ThermalProperties, TransientSolution

VOID_THERMAL_RATIO = 1e-6


@dataclass(frozen=True)
class FinBeam:
    """Analytical 1D fin with an adiabatic tip and free axial thermal expansion."""

    length: float
    height: float
    thickness: float
    conductivity: float  # k_xx
    film: float  # areal film coefficient s (both faces + walls, per unit plan area)
    capacity: float = 0.0  # rho*c (per unit envelope volume)
    expansion: float = 0.0  # alpha_xx
    base_temperature: float = 1.0

    @property
    def m(self) -> float:
        return np.sqrt(self.film / (self.thickness * self.conductivity))

    def temperature(self, x):
        m, L = self.m, self.length
        return self.base_temperature * np.cosh(m * (L - np.asarray(x))) / np.cosh(m * L)

    @property
    def heat_input(self) -> float:
        """Heat entering at the root = heat dissipated by the fin."""
        return self.thickness * self.height * self.conductivity * self.m * self.base_temperature * np.tanh(self.m * self.length)

    def axial_displacement(self, x):
        m, L = self.m, self.length
        x = np.asarray(x)
        return self.expansion * self.base_temperature * (np.sinh(m * L) - np.sinh(m * (L - x))) / (m * np.cosh(m * L))

    def _modes(self, n_modes):
        n = np.arange(1, n_modes + 1)
        lam = (2 * n - 1) * np.pi / (2 * self.length)
        # b_n = (2/L) int_0^L T_ss sin(lam x) dx, closed form for the cosh profile
        m, L, Tb = self.m, self.length, self.base_temperature
        b = (2.0 / L) * Tb * lam / (lam**2 + m**2)
        rate = (self.conductivity * lam**2 + self.film / self.thickness) / self.capacity
        return lam, b, rate

    def temperature_transient(self, x, t, n_modes: int = 400):
        """Root stepped from 0 to ``base_temperature`` at t = 0 (eigenfunction series)."""
        lam, b, rate = self._modes(n_modes)
        x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
        series = np.einsum("n,n...->...", b, np.sin(lam[:, None, None] * x[None, None, :]) * np.exp(-rate[:, None, None] * t[None, :, None]))
        return self.temperature(x)[None, :] - series

    def tip_displacement_transient(self, t, n_modes: int = 400):
        lam, b, rate = self._modes(n_modes)
        t = np.asarray(t, dtype=float)
        integral = (b / lam)[None, :] * np.exp(-rate[None, :] * t[:, None])  # int_0^L sin(lam x) = 1/lam
        return self.axial_displacement(self.length) - self.expansion * integral.sum(axis=1)


@dataclass(frozen=True)
class ThermalSetup:
    solid: ElasticTensor
    thermal: ThermalProperties
    film: float  # h, W / (area K)
    base_temperature: float = 100.0

    def void_mechanical(self):
        return self.solid.scaled(VOID_STIFFNESS_RATIO)

    def void_thermal(self):
        return self.thermal.scaled(VOID_THERMAL_RATIO, VOID_THERMAL_RATIO)


def homogenize_thermomechanical(beam: PerforatedBeam, setup: ThermalSetup, n_elements: int = 64) -> HomogenizationResult:
    cell = beam.unit_cell(setup.solid)
    a = beam.cell_size
    cell.thermal = [setup.thermal, setup.void_thermal()]
    cell.interface = ls.circle(0.5 * a, 0.5 * a, beam.hole_radius) if beam.hole_radius > 0 else None
    return homogenize(cell, n_elements=(n_elements, n_elements))


def effective_film(beam: PerforatedBeam, setup: ThermalSetup, hom: HomogenizationResult) -> float:
    phi = hom.volume_fractions[0]
    walls = hom.interface_density or 0.0
    return setup.film * (2.0 * phi + beam.thickness * walls)


@dataclass
class ThermoResponse:
    thermal: ThermalModel = field(repr=False)
    mechanical: FEModel = field(repr=False)
    T: np.ndarray = field(repr=False)
    u: np.ndarray = field(repr=False)
    heat_input: float
    tip_temperature: float
    tip_axial_displacement: float
    tip_deflection: float
    wall_time: float

    def along_axis(self, values_per_node, y):
        mesh = self.thermal.mesh
        ids = mesh.nodes_on_line(1, y)
        return mesh.nodes[ids, 0], values_per_node[ids]


class BeamThermoModel:
    """Thermal + mechanical FE models of a cantilever fin on one mesh."""

    def __init__(self, beam: PerforatedBeam, thermal: ThermalModel, mechanical: FEModel, base_temperature: float):
        self.beam, self.thermal, self.mechanical = beam, thermal, mechanical
        mesh = thermal.mesh
        self.root = mesh.nodes_on_line(0, 0.0)
        self.tip = mesh.nodes_on_line(0, beam.length)
        self.base_temperature = base_temperature
        self.clamp_dofs = np.concatenate([2 * self.root, 2 * self.root + 1])
        self._lu = None

    @classmethod
    def full(cls, beam: PerforatedBeam, setup: ThermalSetup, elements_per_cell: int = 24, n_sub: int = 8):
        mesh = rectangular_mesh(beam.length, beam.height, beam.n_cells_x * elements_per_cell, beam.n_cells_y * elements_per_cell)
        phases = ls.two_phase(beam.level_set)
        holes = beam.holes_level_set if beam.hole_radius > 0 else None
        th = ThermalModel(mesh, [setup.thermal, setup.void_thermal()], phases, beam.thickness, n_sub=n_sub,
                          areal_film=[2.0 * setup.film, 0.0], wall_film=setup.film if holes else 0.0, interface=holes)
        mech = FEModel(mesh, [setup.solid, setup.void_mechanical()], phases, beam.thickness, element="hybrid", n_sub=n_sub,
                       expansions=[setup.thermal.expansion, setup.thermal.expansion])
        return cls(beam, th, mech, setup.base_temperature)

    @classmethod
    def macro(cls, beam: PerforatedBeam, setup: ThermalSetup, hom: HomogenizationResult, elements_per_cell: int = 2):
        mesh = rectangular_mesh(beam.length, beam.height, beam.n_cells_x * elements_per_cell, beam.n_cells_y * elements_per_cell)
        phases = ls.constant_phase(0)
        th = ThermalModel(mesh, [hom.thermal], phases, beam.thickness, areal_film=effective_film(beam, setup, hom))
        mech = FEModel(mesh, [hom.effective], phases, beam.thickness, element="q4i", expansions=[hom.thermal.expansion])
        return cls(beam, th, mech, setup.base_temperature)

    def _mechanics(self, T):
        K = self.mechanical.stiffness()
        free = np.setdiff1d(np.arange(self.mechanical.n_dofs), self.clamp_dofs)
        if self._lu is None:
            self._free = free
            self._lu = spla.splu(K[free][:, free].tocsc())
        u = np.zeros(self.mechanical.n_dofs)
        u[free] = self._lu.solve(self.mechanical.thermal_load(T)[free])
        return u

    def steady(self) -> ThermoResponse:
        t0 = time.perf_counter()
        sol = self.thermal.steady(self.root, self.base_temperature)
        u = self._mechanics(sol.T)
        return ThermoResponse(
            thermal=self.thermal, mechanical=self.mechanical, T=sol.T, u=u,
            heat_input=sol.heat_input(self.root),
            tip_temperature=float(sol.T[self.tip].mean()),
            tip_axial_displacement=float(u[2 * self.tip].mean()),
            tip_deflection=float(-u[2 * self.tip + 1].mean()),
            wall_time=time.perf_counter() - t0,
        )

    def transient(self, t_end: float, dt: float, save_every: int = 10, theta: float = 1.0):
        """Root stepped to ``base_temperature`` at t = 0 from a uniform ambient state.

        Returns the thermal history and the tip axial displacement at each saved time
        (quasi-static mechanics, evaluated through one adjoint solve)."""
        n_steps = int(round(t_end / dt))
        hist: TransientSolution = self.thermal.transient(
            np.zeros(self.thermal.n_nodes), dt, n_steps, self.root, self.base_temperature, theta=theta, save_every=save_every
        )
        K = self.mechanical.stiffness()
        free = np.setdiff1d(np.arange(self.mechanical.n_dofs), self.clamp_dofs)
        c = np.zeros(self.mechanical.n_dofs)
        c[2 * self.tip] = 1.0 / len(self.tip)
        lam = np.zeros(self.mechanical.n_dofs)
        lam[free] = spla.spsolve(K[free][:, free].tocsc(), c[free])
        u_tip = np.array([lam @ self.mechanical.thermal_load(T) for T in hist.T])
        return hist, u_tip


def analytical_fin(beam: PerforatedBeam, setup: ThermalSetup, hom: HomogenizationResult) -> FinBeam:
    return FinBeam(
        length=beam.length,
        height=beam.height,
        thickness=beam.thickness,
        conductivity=float(hom.thermal.conductivity[0, 0]),
        film=effective_film(beam, setup, hom),
        capacity=hom.thermal.capacity,
        expansion=float(hom.thermal.expansion[0]),
        base_temperature=setup.base_temperature,
    )
