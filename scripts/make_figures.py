"""Summary figures: perforated-beam response comparison and RVE strain/compliance.

Usage: python scripts/make_figures.py [--out results]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from levelset_fe.beam import CantileverBeam
from levelset_fe.cantilever import (
    PerforatedBeam,
    build_full_model,
    build_macro_model,
    homogenize_beam_cell,
    solve_cantilever,
)
from levelset_fe.materials import ElasticTensor

E, NU, LOAD = 70e3, 0.33, 1.0  # MPa, -, N (unit thickness, lengths in mm)


def deformed_grid(model, u, scale):
    m = model.mesh
    d = u.reshape(-1, 2) * scale
    X = (m.nodes[:, 0] + d[:, 0]).reshape(m.ny + 1, m.nx + 1)
    Y = (m.nodes[:, 1] + d[:, 1]).reshape(m.ny + 1, m.nx + 1)
    return X, Y


def element_field(model, values):
    return np.where(model.centroid_phase == 0, values, np.nan).reshape(model.mesh.ny, model.mesh.nx)


def beam_figure(path: Path):
    solid = ElasticTensor.isotropic_plane_stress(E, NU)
    beam = PerforatedBeam(hole_radius=0.3, n_cells_x=24, n_cells_y=4)
    hom = homogenize_beam_cell(beam, solid, 96)
    full = solve_cantilever(build_full_model(beam, solid, 24), beam.length, beam.height, LOAD)
    macro = solve_cantilever(build_macro_model(beam, hom.effective, 2), beam.length, beam.height, LOAD)
    an = CantileverBeam.from_tensor(hom.effective, beam.length, beam.height, beam.thickness, LOAD)
    c = hom.effective.engineering_constants_2d()

    fig = plt.figure(figsize=(12, 9.5), layout="constrained")
    gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 1, 1])
    ax = fig.add_subplot(gs[0])
    for resp, label, style in ((full, "Full FEM (resolved holes)", "-"), (macro, "Level-set homogenized FEM", "--")):
        ids = resp.model.mesh.nodes_on_line(1, 0.5 * beam.height)
        ax.plot(resp.model.mesh.nodes[ids, 0], -resp.solution.u[2 * ids + 1] * 1e3, style, lw=2.2, label=label)
    x = np.linspace(0, beam.length, 300)
    ax.plot(x, an.deflection_euler_bernoulli(x) * 1e3, ":", lw=2, label="Euler-Bernoulli (S_eff)")
    ax.plot(x, an.deflection_timoshenko(x) * 1e3, "-.", lw=1.8, label="Timoshenko (S_eff, κ=5/6)")
    tips = {
        "Full FEM": full.tip_deflection,
        "Homogenized": macro.tip_deflection,
        "Euler-Bernoulli": an.tip_deflection_euler_bernoulli,
        "Timoshenko": an.tip_deflection_timoshenko,
    }
    ref = full.tip_deflection
    txt = "Tip deflection [µm]  (error vs full FEM)\n" + "\n".join(
        f"{k:16s} {v * 1e3:8.3f}" + ("" if k == "Full FEM" else f"  ({100 * (v - ref) / ref:+.2f}%)") for k, v in tips.items()
    )
    txt += f"\n\nE_eff = 1/S11 = {c['E1'] / 1e3:.2f} GPa,  G_eff = 1/S66 = {c['G12'] / 1e3:.2f} GPa"
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", family="monospace", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("downward deflection of neutral axis [µm]")
    ax.set_title(
        f"Perforated cantilever: {beam.n_cells_x}x{beam.n_cells_y} cells, a = 1 mm, r/a = 0.3, "
        f"L/h = {beam.length / beam.height:g}, P = {LOAD:g} N tip shear, Al (E = 70 GPa, ν = 0.33)"
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    scale = 0.25 * beam.height / full.tip_deflection
    norm = matplotlib.colors.Normalize(0, 1e3 * max(full.tip_deflection, macro.tip_deflection))
    for k, (resp, title) in enumerate(((full, "Full FEM"), (macro, "Level-set homogenized FEM"))):
        axd = fig.add_subplot(gs[k + 1])
        m = resp.model
        X, Y = deformed_grid(m, resp.solution.u, scale)
        mag = 1e3 * np.linalg.norm(m.element_displacements(resp.solution.u).reshape(-1, 4, 2).mean(axis=1), axis=1)
        pc = axd.pcolormesh(X, Y, element_field(m, mag), cmap="viridis", norm=norm, shading="flat", rasterized=True)
        if m.mesh.nx <= 200:
            axd.plot(X, Y, color="k", lw=0.3)
            axd.plot(X.T, Y.T, color="k", lw=0.3)
        axd.plot([0, beam.length, beam.length, 0, 0], [0, 0, beam.height, beam.height, 0], color="0.6", lw=0.8, ls="--")
        axd.set_aspect("equal")
        axd.set_title(f"{title}: deformed shape (x{scale:.0f}), {m.n_dofs:,} DOFs")
        axd.set_ylabel("y [mm]")
    axd.set_xlabel("x [mm]")
    fig.colorbar(pc, ax=fig.axes[1:], label="|u| [µm]", shrink=0.9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def rve_figure(path: Path):
    solid = ElasticTensor.isotropic_plane_stress(E, NU)
    beam = PerforatedBeam(hole_radius=0.3)
    hom = homogenize_beam_cell(beam, solid, 96)
    model, S = hom.model, hom.compliance.copy()
    S[np.abs(S) < 1e-9 * np.abs(S).max()] = 0.0

    cases = [(0, 0, "unit macro strain E = [1, 0, 0]  →  local εxx"), (2, 2, "unit macro shear E = [0, 0, 1]  →  local γxy")]
    fig = plt.figure(figsize=(14, 5.2), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])
    for k, (case, comp, title) in enumerate(cases):
        ax = fig.add_subplot(gs[k])
        u = hom.displacements[case]
        X, Y = deformed_grid(model, u, 0.08)
        strain = model.centroid_strain(u)[:, comp]
        f = element_field(model, strain)
        lim = np.nanpercentile(np.abs(f), 99.5)
        pc = ax.pcolormesh(X, Y, f, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="flat", rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x / a")
        ax.set_ylabel("y / a")
        fig.colorbar(pc, ax=ax, shrink=0.8, label="strain per unit macro strain")

    ax = fig.add_subplot(gs[2])
    ax.axis("off")
    c = hom.effective.engineering_constants_2d()
    rows = "\n".join("  [" + "  ".join(f"{1e6 * v:8.3f}" for v in row) + " ]" for row in S)
    C = np.where(np.abs(hom.stiffness) < 1e-9 * np.abs(hom.stiffness).max(), 0.0, hom.stiffness)
    Cr = "\n".join("  [" + "  ".join(f"{v / 1e3:7.2f}" for v in row) + " ]" for row in C)
    txt = (
        "Effective compliance S_eff  [10⁻⁶ MPa⁻¹]\n"
        "Voigt order [xx, yy, xy], engineering shear\n"
        f"{rows}\n\n"
        "Effective stiffness C_eff = S_eff⁻¹  [GPa]\n"
        f"{Cr}\n\n"
        f"E1 = E2 = {c['E1'] / 1e3:.2f} GPa   G12 = {c['G12'] / 1e3:.2f} GPa\n"
        f"ν12 = {c['nu12']:.3f}   solid fraction = {hom.volume_fractions[0]:.4f}\n\n"
        f"Matrix: E = {E / 1e3:g} GPa, ν = {NU:g} (plane stress)\n"
        f"Periodic BCs, {model.mesh.nx}x{model.mesh.ny} elements,\n"
        "8x8 sub-cell level-set quadrature"
    )
    ax.text(0.0, 0.95, txt, va="top", family="monospace", fontsize=10.5, transform=ax.transAxes,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    fig.suptitle("Level-set unit cell (a = 1 mm, circular hole r/a = 0.3): local strain fields (deformed x0.08) and homogenized compliance")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    beam_figure(args.out / "beam-response-comparison.png")
    rve_figure(args.out / "rve-strain-compliance.png")
    print(args.out / "beam-response-comparison.png")
    print(args.out / "rve-strain-compliance.png")


if __name__ == "__main__":
    main()
