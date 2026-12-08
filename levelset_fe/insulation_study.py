"""Insulation study: minimize heat conducted along the perforated beam subject to
an effective-stiffness floor.

Metric
------
``Q(r) / Q_solid``: heat flowing from the hot end (``T_h``) to the cold end (0 K) of
the beam with adiabatic edges and faces (no convection, see ``insulation``),
divided by the same quantity for the solid beam. In 1D this is ``k_eff / k_s``.

Constraint
----------
``E1 / E_s >= 0.05`` with ``E1 = 1 / S11`` the in-plane axial modulus, which
governs both axial and bending stiffness of the beam (``E2 = E1`` by the square
symmetry of the cell). The in-plane shear modulus ``G12 = 1 / S33`` is reported
too: it drops below 5% at a much smaller radius than ``E1``.

``Q`` falls monotonically with ``r``, so the constraint is active and the
optimum is the largest radius with ``E1 / E_s >= 0.05``, found by root finding on a
graded RVE mesh and checked for mesh convergence.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .cantilever import PerforatedBeam
from .insulation import ConductingBar, InsulationModel, analytical_bar, homogenize_insulation
from .thermo_study import DEFAULT_SETUP, CompareRow, markdown, pct, write_rows  # noqa: F401  (re-exported)
from .thermomechanics import ThermalSetup

STIFFNESS_FLOOR = 0.05
SWEEP_RADII = (0.10, 0.20, 0.30, 0.40, 0.44, 0.47, 0.48, 0.49, 0.492, 0.494)
N_CELLS = (16, 2)


def make_beam(r: float, n_cells_x: int = N_CELLS[0], n_cells_y: int = N_CELLS[1]) -> PerforatedBeam:
    return PerforatedBeam(hole_radius=r, n_cells_x=n_cells_x, n_cells_y=n_cells_y)


def solid_moduli(setup: ThermalSetup = DEFAULT_SETUP):
    c = setup.solid.engineering_constants_2d()
    return c["E1"], c["G12"]


@dataclass
class CellProperties:
    r: float
    n_elements: int
    grading: float
    solid_fraction: float
    E_ratio: float  # E1 / E_s (axial / bending)
    G_ratio: float  # G12 / G_s (in-plane shear)
    nu12: float
    k_ratio: float  # k_xx / k_s
    alpha_ratio: float  # alpha_xx / alpha_s
    capacity_ratio: float  # (rho c)_eff / (rho c)_s
    seconds: float


def cell_properties(r: float, setup: ThermalSetup = DEFAULT_SETUP, n_elements: int = 96, grading: float = 0.9) -> CellProperties:
    t0 = time.perf_counter()
    if r == 0.0:
        return CellProperties(0.0, 0, grading, 1.0, 1.0, 1.0, setup.solid.engineering_constants_2d()["nu12"], 1.0, 1.0, 1.0, 0.0)
    hom = homogenize_insulation(make_beam(r), setup, n_elements, grading)
    c = hom.effective.engineering_constants_2d()
    Es, Gs = solid_moduli(setup)
    th = setup.thermal
    return CellProperties(
        r=r, n_elements=n_elements, grading=grading,
        solid_fraction=float(hom.volume_fractions[0]),
        E_ratio=c["E1"] / Es, G_ratio=c["G12"] / Gs, nu12=c["nu12"],
        k_ratio=float(hom.thermal.conductivity[0, 0] / th.conductivity[0, 0]),
        alpha_ratio=float(hom.thermal.expansion[0] / th.expansion[0]),
        capacity_ratio=float(hom.thermal.capacity / th.capacity),
        seconds=time.perf_counter() - t0,
    )


def constraint_radius(modulus: str = "E", floor: float = STIFFNESS_FLOOR, bracket=None, setup: ThermalSetup = DEFAULT_SETUP,
                      n_elements: int = 128, grading: float = 0.9, xtol: float = 2e-5) -> float:
    """Radius where ``E1/E_s`` (``modulus="E"``) or ``G12/G_s`` (``"G"``) equals ``floor``."""
    attr = {"E": "E_ratio", "G": "G_ratio"}[modulus]
    bracket = bracket or ((0.488, 0.498) if modulus == "E" else (0.36, 0.47))
    f = lambda r: getattr(cell_properties(r, setup, n_elements, grading), attr) - floor
    return float(brentq(f, *bracket, xtol=xtol))


def convergence_study(r: float, setup: ThermalSetup = DEFAULT_SETUP,
                      meshes=((32, 0.9), (64, 0.9), (96, 0.9), (128, 0.9), (192, 0.9), (64, 0.0), (128, 0.0), (256, 0.0), (384, 0.0))):
    return [cell_properties(r, setup, n, g) for n, g in meshes]


@dataclass
class SweepRow:
    r: float
    solid_fraction: float
    E_ratio: float
    G_ratio: float
    k_ratio: float
    feasible: bool  # E1/E_s >= floor
    Q_full: float
    Q_macro: float
    Q_bar: float
    Q_ratio_full: float  # Q / Q_solid
    Q_ratio_macro: float
    Q_ratio_bar: float
    err_Q_macro_pct: float  # vs full
    err_Q_bar_pct: float
    dofs_full: int


def sweep(radii=SWEEP_RADII, setup: ThermalSetup = DEFAULT_SETUP, elements_per_cell: int = 48, n_cell: int = 96, verbose=True):
    """Steady insulation metric for each radius: full FE (resolved holes, thermal only), homogenized FE, 1D bar."""
    Q_solid = make_beam(0.0).thickness * make_beam(0.0).height * setup.thermal.conductivity[0, 0] * setup.base_temperature / make_beam(0.0).length
    rows = []
    for r in (0.0, *radii):
        beam = make_beam(r)
        props = cell_properties(r, setup, n_cell)
        if r > 0:
            hom = homogenize_insulation(beam, setup, n_cell)
            bar = analytical_bar(beam, setup, hom)
            full_m = InsulationModel.full(beam, setup, elements_per_cell, mechanics=False)
            full = full_m.steady()
            macro = InsulationModel.macro(beam, setup, hom).steady()
            Qf, Qm, Qb, dofs = full.heat_in, macro.heat_in, bar.heat_flow, full_m.thermal.n_nodes
        else:
            Qf = Qm = Qb = Q_solid
            dofs = 0
        row = SweepRow(
            r=r, solid_fraction=props.solid_fraction, E_ratio=props.E_ratio, G_ratio=props.G_ratio, k_ratio=props.k_ratio,
            feasible=bool(props.E_ratio >= STIFFNESS_FLOOR),
            Q_full=Qf, Q_macro=Qm, Q_bar=Qb,
            Q_ratio_full=Qf / Q_solid, Q_ratio_macro=Qm / Q_solid, Q_ratio_bar=Qb / Q_solid,
            err_Q_macro_pct=pct(Qm, Qf), err_Q_bar_pct=pct(Qb, Qf), dofs_full=dofs,
        )
        rows.append(row)
        if verbose:
            print(f"r/a={r:6.4f}  phi={row.solid_fraction:.3f}  E/Es={row.E_ratio:.4f}  G/Gs={row.G_ratio:.5f}  "
                  f"Q/Qs full={row.Q_ratio_full:.4f} macro={row.Q_ratio_macro:.4f}  ({row.err_Q_macro_pct:+.3f}%)", flush=True)
    return rows


def dense_curve(setup: ThermalSetup = DEFAULT_SETUP, radii=None, n_elements: int = 64):
    """Homogenized E1, G12, k_xx vs r (cheap, smooth); densified near the cell limit."""
    if radii is None:
        radii = np.unique(np.r_[np.linspace(0.02, 0.46, 23), np.linspace(0.462, 0.4975, 19)])
    props = [cell_properties(float(r), setup, n_elements) for r in radii]
    return dict(r=np.asarray(radii), E=np.array([p.E_ratio for p in props]), G=np.array([p.G_ratio for p in props]),
                k=np.array([p.k_ratio for p in props]), phi=np.array([p.solid_fraction for p in props]))


SWEEP_COLUMNS = [
    ("r/a", "r", "{:.4f}"),
    ("φ (solid)", "solid_fraction", "{:.3f}"),
    ("E1/E_s", "E_ratio", "{:.4f}"),
    ("G12/G_s", "G_ratio", "{:.5f}"),
    ("E1 ≥ 5%", lambda r: "yes" if r.feasible else "no", "{}"),
    ("Q full [W]", "Q_full", "{:.5f}"),
    ("Q/Q_solid full", "Q_ratio_full", "{:.4f}"),
    ("Q/Q_solid macro", "Q_ratio_macro", "{:.4f}"),
    ("macro Q err %", "err_Q_macro_pct", "{:+.3f}"),
    ("1D bar Q err %", "err_Q_bar_pct", "{:+.3f}"),
]


# ------------------------------------------------------------------ optimum comparison
def compare_steady(r: float, setup: ThermalSetup = DEFAULT_SETUP, elements_per_cell: int = 64, n_cell: int = 128):
    """Full FE (graded, ``elements_per_cell``) vs homogenized FE and 1D bar from an independent RVE mesh (``n_cell``)."""
    beam = make_beam(r)
    hom = homogenize_insulation(beam, setup, n_cell)
    bar = analytical_bar(beam, setup, hom)
    full_m = InsulationModel.full(beam, setup, elements_per_cell)
    macro_m = InsulationModel.macro(beam, setup, hom)
    full, macro = full_m.steady(), macro_m.steady()
    L, y = beam.length, beam.height / 2
    T_at = lambda resp, x: float(np.interp(x, *resp.along_axis(resp.T, y)))
    u_at = lambda resp, x: float(np.interp(x, *resp.along_axis(resp.u.reshape(-1, 2)[:, 0], y)))
    Q_solid = beam.thickness * beam.height * setup.thermal.conductivity[0, 0] * setup.base_temperature / L
    rows = [
        CompareRow("Q in, hot end [mW]", 1e3 * full.heat_in, 1e3 * macro.heat_in, 1e3 * bar.heat_flow),
        CompareRow("Q out, cold end [mW]", 1e3 * full.heat_out, 1e3 * macro.heat_out, 1e3 * bar.heat_flow),
        CompareRow("Q / Q_solid [%]", 100 * full.heat_in / Q_solid, 100 * macro.heat_in / Q_solid, 100 * bar.heat_flow / Q_solid),
        CompareRow("T at x = L/4 [K]", T_at(full, L / 4), T_at(macro, L / 4), float(bar.temperature(L / 4))),
        CompareRow("u_x at x = L/2 [µm]", 1e3 * u_at(full, L / 2), 1e3 * u_at(macro, L / 2), 1e3 * float(bar.axial_displacement(L / 2))),
        CompareRow("tip u_x [µm]", 1e3 * full.tip_axial_displacement, 1e3 * macro.tip_axial_displacement,
                   1e3 * float(bar.axial_displacement(L))),
    ]
    return dict(beam=beam, hom=hom, bar=bar, full=full, macro=macro, full_model=full_m, macro_model=macro_m, rows=rows,
                Q_solid=Q_solid, setup=setup)


def compare_transient(ctx, t_end=6.0, dt=0.005, save_every=10):
    beam, bar = ctx["beam"], ctx["bar"]
    hf, uf = ctx["full_model"].transient(t_end, dt, save_every)
    hm, um = ctx["macro_model"].transient(t_end, dt, save_every)
    probes = np.array([0.25, 0.5, 0.75]) * beam.length
    y = beam.height / 2

    def probe(model, hist):
        ids = model.thermal.mesh.nodes_on_line(1, y)
        x = model.thermal.mesh.nodes[ids, 0]
        return np.array([[np.interp(p, x, T[ids]) for p in probes] for T in hist.T])

    t = hf.times
    q_in, q_out = bar.heat_transient(t[1:])
    return dict(
        t=t, dt=dt, probes=probes,
        T_full=probe(ctx["full_model"], hf), T_macro=probe(ctx["macro_model"], hm), T_bar=bar.temperature_transient(probes, t),
        u_full=uf, u_macro=um, u_bar=bar.tip_displacement_transient(t),
        Qin_full=hf.group_heat[:, 0], Qin_macro=hm.group_heat[:, 0], Qin_bar=np.r_[np.inf, q_in],
        Qout_full=-hf.group_heat[:, 1], Qout_macro=-hm.group_heat[:, 1], Qout_bar=np.r_[0.0, q_out],
    )


def transient_errors(tr, hot_temperature, Q_steady):
    """Max |error| vs full FE over time: temperatures in % of T_h, cold-end heat in % of the
    steady Q, tip displacement in % of the final value."""
    out = {}
    for name, key in (("macro", "T_macro"), ("1D", "T_bar")):
        out[f"T {name}"] = 100 * np.abs(tr[key] - tr["T_full"]).max(axis=0) / hot_temperature
    for name in ("macro", "bar"):
        out[f"Qout {name}"] = 100 * np.abs(tr[f"Qout_{name}"] - tr["Qout_full"]).max() / Q_steady
        out[f"u {name}"] = 100 * np.abs(tr[f"u_{name}"] - tr["u_full"]).max() / abs(tr["u_full"][-1])
    return out
