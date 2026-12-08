"""Cantilever beam with a periodic perforated (level-set) microstructure.

Two discretisations of the same structure:

* **full**  - fine mesh resolving every hole through the level set
  (finite-cell quadrature, ersatz void stiffness).
* **macro** - coarse mesh of the outer level set filled with the homogenized
  unit-cell tensor; the microstructure is abstracted into its compliance.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import levelset as ls
from .homogenization import HomogenizationResult, UnitCell, homogenize
from .materials import ElasticTensor
from .mesh import rectangular_mesh
from .model import FEModel, Solution, edge_load, von_mises_plane_stress

VOID_STIFFNESS_RATIO = 1e-6


@dataclass(frozen=True)
class PerforatedBeam:
    """Beam of ``n_cells_x x n_cells_y`` square cells (side ``cell_size``), each
    with a centred circular hole of radius ``hole_radius`` (0 -> solid)."""

    cell_size: float = 1.0
    hole_radius: float = 0.3
    n_cells_x: int = 16
    n_cells_y: int = 4
    thickness: float = 1.0

    def __post_init__(self):
        if not 0.0 <= self.hole_radius < 0.5 * self.cell_size:
            raise ValueError("hole_radius must be in [0, cell_size/2) so the cell boundary stays solid")

    @property
    def length(self) -> float:
        return self.n_cells_x * self.cell_size

    @property
    def height(self) -> float:
        return self.n_cells_y * self.cell_size

    @property
    def outer_level_set(self) -> ls.LevelSet:
        return ls.rectangle(0.0, 0.0, self.length, self.height)

    @property
    def holes_level_set(self) -> ls.LevelSet:
        a = self.cell_size
        return ls.periodic_circles(a, a, self.hole_radius)

    @property
    def level_set(self) -> ls.LevelSet:
        if self.hole_radius == 0.0:
            return self.outer_level_set
        return ls.difference(self.outer_level_set, self.holes_level_set)

    def unit_cell(self, solid: ElasticTensor) -> UnitCell:
        a = self.cell_size
        phi = ls.rectangle(0, 0, a, a) if self.hole_radius == 0.0 else ls.complement(ls.circle(0.5 * a, 0.5 * a, self.hole_radius))
        return UnitCell(size=(a, a), materials=[solid, solid.scaled(VOID_STIFFNESS_RATIO)], phase_map=ls.two_phase(phi))


@dataclass
class CantileverResponse:
    model: FEModel = field(repr=False)
    solution: Solution = field(repr=False)
    tip_deflection: float
    wall_time: float

    @property
    def n_dofs(self) -> int:
        return self.model.n_dofs


def solve_cantilever(model: FEModel, length: float, height: float, load: float) -> CantileverResponse:
    """Clamp x = 0 (u = v = 0), apply a parabolic shear traction with resultant
    ``-load`` (downward) at x = L. Tip deflection = mean downward v on x = L."""
    t0 = time.perf_counter()
    mesh = model.mesh
    clamp = mesh.nodes_on_line(0, 0.0)
    tip = mesh.nodes_on_line(0, length)
    t = model.thickness

    def traction(x, y):
        s = (y - 0.5 * height) / (0.5 * height)
        return 0.0, -1.5 * load / (t * height) * (1.0 - s**2)

    f = edge_load(mesh, tip, traction, thickness=t)
    fixed = np.concatenate([2 * clamp, 2 * clamp + 1])
    sol = model.solve(f, fixed)
    tip_v = sol.u[2 * tip + 1].mean()
    return CantileverResponse(model=model, solution=sol, tip_deflection=-tip_v, wall_time=time.perf_counter() - t0)


def build_full_model(beam: PerforatedBeam, solid: ElasticTensor, elements_per_cell: int = 24, element="hybrid", n_sub=8) -> FEModel:
    mesh = rectangular_mesh(beam.length, beam.height, beam.n_cells_x * elements_per_cell, beam.n_cells_y * elements_per_cell)
    materials = [solid, solid.scaled(VOID_STIFFNESS_RATIO)]
    return FEModel(mesh, materials, ls.two_phase(beam.level_set), beam.thickness, element=element, n_sub=n_sub)


def build_macro_model(beam: PerforatedBeam, effective: ElasticTensor, elements_per_cell: int = 1, element="q4i") -> FEModel:
    mesh = rectangular_mesh(beam.length, beam.height, beam.n_cells_x * elements_per_cell, beam.n_cells_y * elements_per_cell)
    materials = [effective, effective.scaled(VOID_STIFFNESS_RATIO)]
    return FEModel(mesh, materials, ls.two_phase(beam.outer_level_set), beam.thickness, element=element, n_sub=1)


def homogenize_beam_cell(beam: PerforatedBeam, solid: ElasticTensor, n_elements: int = 48) -> HomogenizationResult:
    return homogenize(beam.unit_cell(solid), n_elements=(n_elements, n_elements))


def probe_cell(beam: PerforatedBeam, i: int, j: int):
    """Region selector for unit cell (i, j) and its centroid."""
    a = beam.cell_size
    x0, y0 = i * a, j * a

    def region(x, y):
        return (x > x0) & (x < x0 + a) & (y > y0) & (y < y0 + a)

    return region, (x0 + 0.5 * a, y0 + 0.5 * a)


def peak_von_mises(resp: CantileverResponse, x_min: float) -> float:
    """Max centroid von Mises stress in the stiff phase for x > x_min (excludes the clamp singularity)."""
    m = resp.model
    c = m.mesh.element_centroids()
    sel = (c[:, 0] > x_min) & (m.centroid_phase == 0)
    return float(von_mises_plane_stress(m.centroid_stress(resp.solution.u)[sel]).max())
