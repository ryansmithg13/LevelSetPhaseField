"""Thermomechanical studies: radius sweep, steady and transient comparisons, figures.

Thermal transfer efficiency
---------------------------
``eta(r) = Q(r) / Q_solid``: heat dissipated by the perforated fin (heat entering
at the root at fixed base temperature) divided by that of the un-perforated fin
with the same envelope. Holes lower the conductivity (k_eff/k_s, and even
k_eff/(phi k_s), fall monotonically) but add convecting wall area, so ``eta``
has an interior optimum.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .cantilever import PerforatedBeam
from .materials import ElasticTensor
from .thermal import ThermalProperties
from .thermomechanics import BeamThermoModel, FinBeam, ThermalSetup, analytical_fin, effective_film, homogenize_thermomechanical

# Aluminium in mm, s, W, K, MPa; forced-air film coefficient 200 W/(m^2 K).
DEFAULT_SETUP = ThermalSetup(
    solid=ElasticTensor.isotropic_plane_stress(70e3, 0.33),
    thermal=ThermalProperties.isotropic(k=0.237, capacity=2.43e-3, alpha=23e-6),
    film=2e-4,
    base_temperature=100.0,
)
SWEEP_RADII = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)


def make_beam(r: float, n_cells_x: int = 32, n_cells_y: int = 4) -> PerforatedBeam:
    return PerforatedBeam(hole_radius=r, n_cells_x=n_cells_x, n_cells_y=n_cells_y)


def pct(v, ref):
    return 100.0 * (v - ref) / ref


@dataclass
class SweepRow:
    r: float
    solid_fraction: float
    k_ratio: float  # k_eff / k_s
    specific_k_ratio: float  # k_eff / (phi k_s)
    film_ratio: float  # s_eff / (2 h)
    E_ratio: float  # E_eff / E_s
    Q_full: float
    Q_macro: float
    Q_fin: float
    eta_full: float
    eta_macro: float
    eta_fin: float
    fin_efficiency: float  # Q / (s_eff L h T_b), classical
    err_Q_macro_pct: float
    err_Q_fin_pct: float
    dofs_full: int
    dofs_macro: int


def sweep(radii=SWEEP_RADII, setup: ThermalSetup = DEFAULT_SETUP, elements_per_cell: int = 24, verbose=True):
    rows = []
    reference = None
    for r in (0.0, *radii):
        beam = make_beam(r)
        hom = homogenize_thermomechanical(beam, setup)
        fin = analytical_fin(beam, setup, hom)
        full = BeamThermoModel.full(beam, setup, elements_per_cell).steady() if r > 0 else None
        macro_model = BeamThermoModel.macro(beam, setup, hom)
        macro = macro_model.steady()
        Q_full = full.heat_input if full else macro.heat_input
        if reference is None:
            reference = (Q_full, macro.heat_input, fin.heat_input)
        c = hom.effective.engineering_constants_2d()
        s_eff = effective_film(beam, setup, hom)
        row = SweepRow(
            r=r,
            solid_fraction=float(hom.volume_fractions[0]),
            k_ratio=float(hom.thermal.conductivity[0, 0] / setup.thermal.conductivity[0, 0]),
            specific_k_ratio=float(hom.thermal.conductivity[0, 0] / setup.thermal.conductivity[0, 0] / hom.volume_fractions[0]),
            film_ratio=s_eff / (2 * setup.film),
            E_ratio=c["E1"] / setup.solid.engineering_constants_2d()["E1"],
            Q_full=Q_full,
            Q_macro=macro.heat_input,
            Q_fin=fin.heat_input,
            eta_full=Q_full / reference[0],
            eta_macro=macro.heat_input / reference[1],
            eta_fin=fin.heat_input / reference[2],
            fin_efficiency=fin.heat_input / (s_eff * beam.length * beam.height * setup.base_temperature),
            err_Q_macro_pct=pct(macro.heat_input, Q_full),
            err_Q_fin_pct=pct(fin.heat_input, Q_full),
            dofs_full=full.thermal.n_nodes + full.mechanical.n_dofs if full else 0,
            dofs_macro=macro.thermal.n_nodes + macro.mechanical.n_dofs,
        )
        rows.append(row)
        if verbose:
            print(f"r/a={r:4.2f}  phi={row.solid_fraction:.3f}  k/ks={row.k_ratio:.3f}  Q full={row.Q_full:.4f} W  "
                  f"eta={row.eta_full:.4f}  macro {row.err_Q_macro_pct:+.3f}%  fin {row.err_Q_fin_pct:+.3f}%", flush=True)
    return rows


def dense_efficiency_curve(setup: ThermalSetup = DEFAULT_SETUP, radii=None):
    """eta from the analytical fin with homogenized properties (cheap, smooth)."""
    radii = np.linspace(0.0, 0.48, 49) if radii is None else np.asarray(radii)
    Q = np.array([analytical_fin(make_beam(r), setup, homogenize_thermomechanical(make_beam(r), setup, 48)).heat_input for r in radii])
    return radii, Q / Q[0]


def optimum_radius(rows: list[SweepRow]) -> tuple[float, float]:
    """Best sampled radius and a parabolic-fit refinement through its neighbours."""
    rs = np.array([r.r for r in rows if r.r > 0])
    eta = np.array([r.eta_full for r in rows if r.r > 0])
    i = int(np.argmax(eta))
    if 0 < i < len(rs) - 1:
        c = np.polyfit(rs[i - 1 : i + 2], eta[i - 1 : i + 2], 2)
        r_fit = float(-c[1] / (2 * c[0]))
    else:
        r_fit = float(rs[i])
    return float(rs[i]), r_fit


def write_rows(rows, path: Path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(rows[0])))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def markdown(rows, keys_fmt) -> str:
    head = "| " + " | ".join(k for k, _, _ in keys_fmt) + " |"
    sep = "|" + "|".join("---" for _ in keys_fmt) + "|"
    body = ["| " + " | ".join(fmt.format(getattr(r, a) if isinstance(a, str) else a(r)) for _, a, fmt in keys_fmt) + " |" for r in rows]
    return "\n".join([head, sep, *body])


SWEEP_COLUMNS = [
    ("r/a", "r", "{:.2f}"),
    ("φ (solid)", "solid_fraction", "{:.3f}"),
    ("k_eff/k_s", "k_ratio", "{:.3f}"),
    ("k_eff/(φ k_s)", "specific_k_ratio", "{:.3f}"),
    ("s_eff/2h", "film_ratio", "{:.3f}"),
    ("E_eff/E_s", "E_ratio", "{:.3f}"),
    ("Q full [W]", "Q_full", "{:.4f}"),
    ("η = Q/Q_solid", "eta_full", "{:.4f}"),
    ("macro Q err %", "err_Q_macro_pct", "{:+.3f}"),
    ("1D fin Q err %", "err_Q_fin_pct", "{:+.3f}"),
]


# ------------------------------------------------------------------ optimum comparison
@dataclass
class CompareRow:
    quantity: str
    full: float
    macro: float
    analytical: float

    @property
    def err_macro(self):
        return pct(self.macro, self.full)

    @property
    def err_analytical(self):
        return pct(self.analytical, self.full)


def compare_steady(r: float, setup: ThermalSetup = DEFAULT_SETUP, elements_per_cell: int = 24):
    beam = make_beam(r)
    hom = homogenize_thermomechanical(beam, setup, 96)
    fin = analytical_fin(beam, setup, hom)
    full_m = BeamThermoModel.full(beam, setup, elements_per_cell)
    macro_m = BeamThermoModel.macro(beam, setup, hom)
    full, macro = full_m.steady(), macro_m.steady()
    L = beam.length
    xm = L / 2
    T_mid = lambda resp: np.interp(xm, *resp.along_axis(resp.T, beam.height / 2))
    rows = [
        CompareRow("heat dissipated Q [W]", full.heat_input, macro.heat_input, fin.heat_input),
        CompareRow("T at mid-length [K]", T_mid(full), T_mid(macro), float(fin.temperature(xm))),
        CompareRow("T at tip [K]", full.tip_temperature, macro.tip_temperature, float(fin.temperature(L))),
        CompareRow("tip axial displacement [µm]", 1e3 * full.tip_axial_displacement, 1e3 * macro.tip_axial_displacement,
                   1e3 * float(fin.axial_displacement(L))),
    ]
    return dict(beam=beam, hom=hom, fin=fin, full=full, macro=macro, full_model=full_m, macro_model=macro_m, rows=rows)


def compare_transient(ctx, t_end=40.0, dt=0.02, save_every=10):
    beam, fin = ctx["beam"], ctx["fin"]
    hf, uf = ctx["full_model"].transient(t_end, dt, save_every)
    hm, um = ctx["macro_model"].transient(t_end, dt, save_every)
    probes = np.array([0.25, 0.5, 1.0]) * beam.length
    y = beam.height / 2

    def probe(model, hist):
        ids = model.thermal.mesh.nodes_on_line(1, y)
        x = model.thermal.mesh.nodes[ids, 0]
        return np.array([[np.interp(p, x, T[ids]) for p in probes] for T in hist.T])

    Tf, Tm = probe(ctx["full_model"], hf), probe(ctx["macro_model"], hm)
    t = hf.times
    Ta = fin.temperature_transient(probes, t)
    ua = fin.tip_displacement_transient(t)
    return dict(t=t, probes=probes, T_full=Tf, T_macro=Tm, T_fin=Ta, u_full=uf, u_macro=um, u_fin=ua,
                Q_full=hf.heat_input, Q_macro=hm.heat_input)


def transient_errors(tr, base_temperature):
    """Max |error| over time, normalized by the base temperature / final tip displacement."""
    out = {}
    for name, key in (("macro", "T_macro"), ("1D fin", "T_fin")):
        out[f"T {name}"] = 100 * np.abs(tr[key] - tr["T_full"]).max(axis=0) / base_temperature
    uref = abs(tr["u_full"][-1])
    out["u macro"] = 100 * np.abs(tr["u_macro"] - tr["u_full"]).max() / uref
    out["u 1D fin"] = 100 * np.abs(tr["u_fin"] - tr["u_full"]).max() / uref
    return out
