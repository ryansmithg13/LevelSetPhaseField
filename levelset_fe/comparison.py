"""Full-geometry FE vs homogenized (level-set/compliance) FE vs beam theory."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .beam import CantileverBeam
from .cantilever import (
    PerforatedBeam,
    build_full_model,
    build_macro_model,
    homogenize_beam_cell,
    peak_von_mises,
    probe_cell,
    solve_cantilever,
)
from .materials import ElasticTensor


@dataclass(frozen=True)
class Case:
    name: str
    beam: PerforatedBeam
    full_elements_per_cell: int = 24
    macro_elements_per_cell: int = 2


@dataclass
class CaseResult:
    name: str
    hole_radius: float
    porosity: float
    slenderness: float
    cells: str
    E_eff: float
    G_eff: float
    dofs_full: int
    dofs_macro: int
    time_full_s: float
    time_macro_s: float
    tip_full: float
    tip_macro: float
    tip_eb: float
    tip_timoshenko: float
    err_tip_macro_pct: float
    err_tip_eb_pct: float
    err_tip_timoshenko_pct: float
    err_tip_macro_vs_timoshenko_pct: float
    sigma_full: float
    sigma_macro: float
    sigma_beam: float
    err_sigma_macro_pct: float
    err_sigma_beam_pct: float
    peak_vm_full: float
    peak_vm_macro: float


def pct(value, reference):
    return 100.0 * (value - reference) / reference


def default_cases() -> list[Case]:
    cases = []
    for r in (0.0, 0.3):
        for lh in (4, 8, 16):
            cases.append(Case(f"{'solid' if r == 0 else 'perforated'} L/h={lh}", PerforatedBeam(hole_radius=r, n_cells_x=4 * lh, n_cells_y=4)))
    cases.append(Case("high porosity L/h=8", PerforatedBeam(hole_radius=0.4, n_cells_x=32, n_cells_y=4)))
    for ny in (2, 8):  # scale separation at fixed L/h = 8 (4 cells high is above)
        cases.append(Case(f"perforated L/h=8, {ny} cells high", PerforatedBeam(hole_radius=0.3, n_cells_x=8 * ny, n_cells_y=ny), full_elements_per_cell=24 if ny < 8 else 16))
    return cases


def run_case(case: Case, solid: ElasticTensor, load: float = 1.0, homogenization_resolution: int = 96):
    beam = case.beam
    t0 = time.perf_counter()
    hom = homogenize_beam_cell(beam, solid, homogenization_resolution)
    t_hom = time.perf_counter() - t0
    full = solve_cantilever(build_full_model(beam, solid, case.full_elements_per_cell), beam.length, beam.height, load)
    t0 = time.perf_counter()
    macro = solve_cantilever(build_macro_model(beam, hom.effective, case.macro_elements_per_cell), beam.length, beam.height, load)
    t_macro = time.perf_counter() - t0
    analytic = CantileverBeam.from_tensor(hom.effective, beam.length, beam.height, beam.thickness, load)

    # Homogenized bending stress: average sigma_xx over the top-row unit cell at mid-span.
    i_mid = beam.n_cells_x // 2
    region, (xc, yc) = probe_cell(beam, i_mid, beam.n_cells_y - 1)
    s_full = full.model.region_average_stress(full.solution.u, region)[0]
    s_macro = macro.model.region_average_stress(macro.solution.u, region)[0]
    s_beam = analytic.bending_stress(xc, yc - 0.5 * beam.height)

    consts = hom.effective.engineering_constants_2d()
    res = CaseResult(
        name=case.name,
        hole_radius=beam.hole_radius / beam.cell_size,
        porosity=float(hom.volume_fractions[1]) if len(hom.volume_fractions) > 1 else 0.0,
        slenderness=beam.length / beam.height,
        cells=f"{beam.n_cells_x}x{beam.n_cells_y}",
        E_eff=consts["E1"],
        G_eff=consts["G12"],
        dofs_full=full.n_dofs,
        dofs_macro=macro.n_dofs,
        time_full_s=full.wall_time,
        time_macro_s=t_hom + t_macro,
        tip_full=full.tip_deflection,
        tip_macro=macro.tip_deflection,
        tip_eb=analytic.tip_deflection_euler_bernoulli,
        tip_timoshenko=analytic.tip_deflection_timoshenko,
        err_tip_macro_pct=pct(macro.tip_deflection, full.tip_deflection),
        err_tip_eb_pct=pct(analytic.tip_deflection_euler_bernoulli, full.tip_deflection),
        err_tip_timoshenko_pct=pct(analytic.tip_deflection_timoshenko, full.tip_deflection),
        err_tip_macro_vs_timoshenko_pct=pct(macro.tip_deflection, analytic.tip_deflection_timoshenko),
        sigma_full=s_full,
        sigma_macro=s_macro,
        sigma_beam=s_beam,
        err_sigma_macro_pct=pct(s_macro, s_full),
        err_sigma_beam_pct=pct(s_beam, s_full),
        peak_vm_full=peak_von_mises(full, beam.cell_size),
        peak_vm_macro=peak_von_mises(macro, beam.cell_size),
    )
    return res, {"beam": beam, "hom": hom, "full": full, "macro": macro, "analytic": analytic}


MD_COLUMNS = [
    ("Case", "name", "{}"),
    ("Cells", "cells", "{}"),
    ("DOFs full / macro", None, None),
    ("δ full", "tip_full", "{:.4e}"),
    ("δ macro", "tip_macro", "{:.4e}"),
    ("δ EB", "tip_eb", "{:.4e}"),
    ("δ Timo", "tip_timoshenko", "{:.4e}"),
    ("macro err %", "err_tip_macro_pct", "{:+.2f}"),
    ("EB err %", "err_tip_eb_pct", "{:+.2f}"),
    ("Timo err %", "err_tip_timoshenko_pct", "{:+.2f}"),
    ("σ̄xx full", "sigma_full", "{:.4f}"),
    ("σ̄xx macro err %", "err_sigma_macro_pct", "{:+.2f}"),
    ("σ̄xx beam err %", "err_sigma_beam_pct", "{:+.2f}"),
    ("peak σvm full / macro", None, None),
]


def markdown_table(results: list[CaseResult]) -> str:
    head = "| " + " | ".join(c[0] for c in MD_COLUMNS) + " |"
    sep = "|" + "|".join("---" for _ in MD_COLUMNS) + "|"
    rows = []
    for r in results:
        cells = []
        for title, key, fmt in MD_COLUMNS:
            if title.startswith("DOFs"):
                cells.append(f"{r.dofs_full:,} / {r.dofs_macro:,}")
            elif title.startswith("peak"):
                cells.append(f"{r.peak_vm_full:.3f} / {r.peak_vm_macro:.3f}")
            else:
                cells.append(fmt.format(getattr(r, key)))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])


def write_csv(results: list[CaseResult], path: Path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(results[0])))
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))


def plot_results(results: list[CaseResult], details: dict, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Tip-deflection error vs slenderness
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kind in zip(axes, ("solid", "perforated")):
        rs = [r for r in results if r.name.startswith(kind) and "cells high" not in r.name]
        lh = [r.slenderness for r in rs]
        if kind == "perforated":
            ax.plot(lh, [r.err_tip_macro_pct for r in rs], "o-", label="homogenized FE (macro)")
        ax.plot(lh, [r.err_tip_eb_pct for r in rs], "s--", label="Euler-Bernoulli")
        ax.plot(lh, [r.err_tip_timoshenko_pct for r in rs], "^-.", label="Timoshenko")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("L / h")
        ax.set_title(f"{kind} beam: tip deflection error vs full FE")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("error [%]")
    fig.tight_layout()
    fig.savefig(out / "tip_deflection_error.png", dpi=150)
    plt.close(fig)

    # 2. Neutral-axis deflection and sigma_xx fields for the reference perforated case
    d = details["perforated L/h=8"]
    beam, full, macro, analytic = d["beam"], d["full"], d["macro"], d["analytic"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for resp, label, style in ((full, "full FE", "-"), (macro, "homogenized FE", "--")):
        ids = resp.model.mesh.nodes_on_line(1, 0.5 * beam.height)
        ax.plot(resp.model.mesh.nodes[ids, 0], -resp.solution.u[2 * ids + 1], style, label=label)
    x = np.linspace(0, beam.length, 200)
    ax.plot(x, analytic.deflection_euler_bernoulli(x), ":", label="Euler-Bernoulli")
    ax.plot(x, analytic.deflection_timoshenko(x), "-.", label="Timoshenko")
    ax.set_xlabel("x")
    ax.set_ylabel("downward deflection of neutral axis")
    ax.set_title("Perforated cantilever, L/h = 8, r/a = 0.3")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "deflection_profile.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 3.6), sharex=True, layout="constrained")
    for ax, resp, title in ((axes[0], full, "full FE (actual geometry)"), (axes[1], macro, "homogenized FE (level-set / compliance)")):
        m = resp.model
        s = m.centroid_stress(resp.solution.u)[:, 0]
        s = np.where(m.centroid_phase == 0, s, np.nan)
        img = s.reshape(m.mesh.ny, m.mesh.nx)
        lim = np.nanpercentile(np.abs(full.model.centroid_stress(full.solution.u)[:, 0]), 99.5)
        h = ax.imshow(img, origin="lower", extent=(0, beam.length, 0, beam.height), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="equal")
        ax.set_title(f"σxx: {title}")
    fig.colorbar(h, ax=axes, shrink=0.8)
    fig.savefig(out / "sigma_xx_fields.png", dpi=150)
    plt.close(fig)


def run(out_dir: Path, cases=None, plot: bool = True, E: float = 70e3, nu: float = 0.33, load: float = 1.0):
    out_dir.mkdir(parents=True, exist_ok=True)
    solid = ElasticTensor.isotropic_plane_stress(E, nu)
    results, details = [], {}
    for case in cases or default_cases():
        res, det = run_case(case, solid, load)
        print(
            f"{case.name:34s} macro {res.err_tip_macro_pct:+7.2f}%  EB {res.err_tip_eb_pct:+7.2f}%  "
            f"Timo {res.err_tip_timoshenko_pct:+7.2f}%  sigma macro {res.err_sigma_macro_pct:+6.2f}%  "
            f"beam {res.err_sigma_beam_pct:+6.2f}%  ({res.dofs_full:,} vs {res.dofs_macro:,} DOFs)",
            flush=True,
        )
        results.append(res)
        details[case.name] = det
    table = markdown_table(results)
    write_csv(results, out_dir / "comparison.csv")
    (out_dir / "comparison.md").write_text(
        f"# Cantilever comparison (E = {E:g}, ν = {nu:g}, P = {load:g}, unit cell a = 1)\n\n"
        "Errors are relative to the full-geometry FE model. δ = tip deflection (mean over the tip edge); "
        "σ̄xx = σxx averaged over the top-row unit cell at mid-span; peak σvm excludes the first cell next to the clamp.\n\n"
        + table
        + "\n"
    )
    print("\n" + table)
    if plot and "perforated L/h=8" in details:
        plot_results(results, details, out_dir)
    return results
