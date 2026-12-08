"""Insulating perforated beam: conduction along the length between two fixed end
temperatures, and the resulting thermal expansion of the clamped beam.

Problem (temperatures are rises above ambient):

* hot end ``x = 0`` held at ``T_h``, cold end ``x = L`` held at 0;
* top and bottom edges, both faces and the hole walls adiabatic (no convection);
* mechanics: hot end clamped (u = v = 0), thermal strain ``alpha * T``.

Convection is left out on purpose: the insulation metric is the heat conducted
*along* the beam, ``Q = heat entering at the hot end`` (= heat leaving at the cold
end in steady state). With side films the hot-end heat would also include face and
hole-wall losses that grow with ``h`` and with the wall area the holes add, which
would reward perforation for a reason unrelated to insulation.

The end planes are cell boundaries and the cells are mirror-symmetric, so the
periodic unit-cell temperature field solves the beam problem exactly: the full
model equals the homogenized one up to discretization, and
``Q / Q_solid = k_eff / k_s``.

Three descriptions of the same beam:

* **full**: every hole resolved by the level set on a mesh graded towards the cell
  edges, where the ligaments are thinnest;
* **macro**: homogenized ``K_eff``, ``(rho c)_eff``, ``alpha_eff`` and ``C_eff``;
* **analytical 1D bar**: ``t k T'' = t rho_c dT/dt`` with ``k = K_eff[xx]``, free axial
  expansion ``u(x) = alpha_xx int_0^x T``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from . import levelset as ls
from .cantilever import PerforatedBeam
from .homogenization import HomogenizationResult, homogenize
from .mesh import cell_graded_coordinates, rectangular_mesh, tensor_mesh
from .model import FEModel
from .thermal import ThermalModel, TransientSolution
from .thermomechanics import ThermalSetup

DEFAULT_GRADING = 0.9


@dataclass(frozen=True)
class ConductingBar:
    """Analytical 1D bar between a hot end (``x = 0``) and a cold end (``x = L``)."""

    length: float
    height: float
    thickness: float
    conductivity: float  # k_xx
    capacity: float = 0.0  # rho*c per unit envelope volume
    expansion: float = 0.0  # alpha_xx
    hot_temperature: float = 1.0

    @property
    def diffusivity(self) -> float:
        return self.conductivity / self.capacity

    @property
    def conductance(self) -> float:
        return self.thickness * self.height * self.conductivity / self.length

    @property
    def heat_flow(self) -> float:
        return self.conductance * self.hot_temperature

    def temperature(self, x):
        return self.hot_temperature * (1.0 - np.asarray(x) / self.length)

    def axial_displacement(self, x):
        x = np.asarray(x)
        return self.expansion * self.hot_temperature * (x - 0.5 * x**2 / self.length)

    def _modes(self, t, n_modes):
        n = np.arange(1, n_modes + 1)
        k = n * np.pi / self.length
        decay = np.exp(-self.diffusivity * k[None, :] ** 2 * np.asarray(t, dtype=float).reshape(-1, 1))
        return n, k, decay

    def temperature_transient(self, x, t, n_modes: int = 400):
        """Hot end stepped from 0 to ``hot_temperature`` at t = 0; returns (n_t, n_x)."""
        n, k, decay = self._modes(t, n_modes)
        x = np.asarray(x, dtype=float)
        b = 2.0 * self.hot_temperature / (n * np.pi)
        return self.temperature(x)[None, :] - (decay * b[None, :]) @ np.sin(k[:, None] * x[None, :])

    def heat_transient(self, t, n_modes: int = 400):
        """(heat entering at the hot end, heat leaving at the cold end) vs time."""
        n, _, decay = self._modes(t, n_modes)
        q_in = self.heat_flow * (1.0 + 2.0 * decay.sum(axis=1))
        q_out = self.heat_flow * (1.0 + 2.0 * (decay * (-1.0) ** n[None, :]).sum(axis=1))
        return q_in, q_out

    def tip_displacement_transient(self, t, n_modes: int = 400):
        n, _, decay = self._modes(t, n_modes)
        weights = 2.0 * self.hot_temperature * self.length * (1.0 - (-1.0) ** n) / (n * np.pi) ** 2
        return self.axial_displacement(self.length) - self.expansion * (decay * weights[None, :]).sum(axis=1)


def homogenize_insulation(beam: PerforatedBeam, setup: ThermalSetup, n_elements: int = 64,
                          grading: float = DEFAULT_GRADING) -> HomogenizationResult:
    cell = beam.unit_cell(setup.solid)
    cell.thermal = [setup.thermal, setup.void_thermal()]
    return homogenize(cell, n_elements=(n_elements, n_elements), grading=grading)


def analytical_bar(beam: PerforatedBeam, setup: ThermalSetup, hom: HomogenizationResult) -> ConductingBar:
    return ConductingBar(
        length=beam.length,
        height=beam.height,
        thickness=beam.thickness,
        conductivity=float(hom.thermal.conductivity[0, 0]),
        capacity=hom.thermal.capacity,
        expansion=float(hom.thermal.expansion[0]),
        hot_temperature=setup.base_temperature,
    )


def graded_beam_mesh(beam: PerforatedBeam, elements_per_cell: int, grading: float = DEFAULT_GRADING):
    a = beam.cell_size
    return tensor_mesh(cell_graded_coordinates(beam.n_cells_x, a, elements_per_cell, grading),
                       cell_graded_coordinates(beam.n_cells_y, a, elements_per_cell, grading))


@dataclass
class BarResponse:
    thermal: ThermalModel = field(repr=False)
    mechanical: FEModel | None = field(repr=False)
    T: np.ndarray = field(repr=False)
    u: np.ndarray | None = field(repr=False)
    heat_in: float
    heat_out: float
    mid_temperature: float
    tip_axial_displacement: float
    tip_deflection: float
    wall_time: float

    def along_axis(self, values_per_node, y):
        mesh = self.thermal.mesh
        ids = mesh.nodes_on_line(1, y)
        return mesh.nodes[ids, 0], values_per_node[ids]


class InsulationModel:
    """Thermal (+ optional mechanical) FE model of the hot/cold-end beam on one mesh."""

    def __init__(self, beam: PerforatedBeam, thermal: ThermalModel, mechanical: FEModel | None, hot_temperature: float):
        self.beam, self.thermal, self.mechanical = beam, thermal, mechanical
        mesh = thermal.mesh
        self.hot = mesh.nodes_on_line(0, 0.0)
        self.cold = mesh.nodes_on_line(0, beam.length)
        self.fixed = np.concatenate([self.hot, self.cold])
        self.fixed_values = np.r_[np.full(len(self.hot), hot_temperature), np.zeros(len(self.cold))]
        self.hot_temperature = hot_temperature
        self.clamp_dofs = np.concatenate([2 * self.hot, 2 * self.hot + 1])
        x_mid = 0.5 * beam.length
        self.mid = mesh.nodes_on_line(0, x_mid) if np.isclose(mesh.nodes[:, 0], x_mid).any() else None

    @classmethod
    def full(cls, beam: PerforatedBeam, setup: ThermalSetup, elements_per_cell: int = 48, grading: float = DEFAULT_GRADING,
             n_sub: int = 8, mechanics: bool = True):
        mesh = graded_beam_mesh(beam, elements_per_cell, grading)
        phases = ls.two_phase(beam.level_set)
        th = ThermalModel(mesh, [setup.thermal, setup.void_thermal()], phases, beam.thickness, n_sub=n_sub)
        mech = FEModel(mesh, [setup.solid, setup.void_mechanical()], phases, beam.thickness, element="hybrid", n_sub=n_sub,
                       expansions=[setup.thermal.expansion, setup.thermal.expansion]) if mechanics else None
        return cls(beam, th, mech, setup.base_temperature)

    @classmethod
    def macro(cls, beam: PerforatedBeam, setup: ThermalSetup, hom: HomogenizationResult, elements_per_cell: int = 2):
        mesh = rectangular_mesh(beam.length, beam.height, beam.n_cells_x * elements_per_cell, beam.n_cells_y * elements_per_cell)
        phases = ls.constant_phase(0)
        th = ThermalModel(mesh, [hom.thermal], phases, beam.thickness)
        mech = FEModel(mesh, [hom.effective], phases, beam.thickness, element="q4i", expansions=[hom.thermal.expansion])
        return cls(beam, th, mech, setup.base_temperature)

    def _free_dofs(self):
        return np.setdiff1d(np.arange(self.mechanical.n_dofs), self.clamp_dofs)

    def steady(self) -> BarResponse:
        t0 = time.perf_counter()
        sol = self.thermal.steady(self.fixed, self.fixed_values)
        u = None
        tip_u = tip_v = np.nan
        if self.mechanical is not None:
            free = self._free_dofs()
            K = self.mechanical.stiffness()
            u = np.zeros(self.mechanical.n_dofs)
            u[free] = spla.spsolve(K[free][:, free].tocsc(), self.mechanical.thermal_load(sol.T)[free])
            tip_u = float(u[2 * self.cold].mean())
            tip_v = float(-u[2 * self.cold + 1].mean())
        return BarResponse(
            thermal=self.thermal, mechanical=self.mechanical, T=sol.T, u=u,
            heat_in=sol.heat_input(self.hot), heat_out=-sol.heat_input(self.cold),
            mid_temperature=float(sol.T[self.mid].mean()) if self.mid is not None else np.nan,
            tip_axial_displacement=tip_u, tip_deflection=tip_v,
            wall_time=time.perf_counter() - t0,
        )

    def transient(self, t_end: float, dt: float, save_every: int = 10, theta: float = 1.0):
        """Hot end stepped to ``T_h`` at t = 0 from a uniform ambient state.

        Returns the thermal history (``group_heat[:, 0]`` hot-end input, ``group_heat[:, 1]``
        cold-end input, i.e. minus the outflow) and the tip axial displacement at each saved
        time (quasi-static mechanics through one adjoint solve)."""
        n_steps = int(round(t_end / dt))
        hist: TransientSolution = self.thermal.transient(
            np.zeros(self.thermal.n_nodes), dt, n_steps, self.fixed, self.fixed_values, theta=theta,
            save_every=save_every, groups=(self.hot, self.cold),
        )
        u_tip = None
        if self.mechanical is not None:
            free = self._free_dofs()
            K = self.mechanical.stiffness()
            c = np.zeros(self.mechanical.n_dofs)
            c[2 * self.cold] = 1.0 / len(self.cold)
            lam = np.zeros(self.mechanical.n_dofs)
            lam[free] = spla.spsolve(K[free][:, free].tocsc(), c[free])
            u_tip = np.array([lam @ self.mechanical.thermal_load(T) for T in hist.T])
        return hist, u_tip
