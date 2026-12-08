"""Insulation driver: perforated Al beam between a hot and a cold end, minimize the heat
conducted along it subject to E1_eff >= 5% E_s; full FE vs homogenized FE vs 1D bar.

Modes
  sweep      constraint boundaries (E1 and G12 = 5%), RVE mesh convergence, radius sweep
  steady     steady comparison at --radius (default: optimum)
  transient  steady + implicit (backward Euler) transient comparison at --radius
  all        sweep, then steady + transient + RVE figure at the optimum radius

Usage: python run_insulation.py --mode all --out results/insulation --figures results/insulation
       python run_insulation.py --quick --mode all   (coarse meshes, for CI)
"""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from levelset_fe import insulation_study as st
from levelset_fe.thermo_study import markdown, write_rows


def run_sweep(args):
    r_E = st.constraint_radius("E", n_elements=args.cell_elements)
    r_G = st.constraint_radius("G", n_elements=max(args.cell_elements * 3 // 4, 32))
    r_opt = math.floor(r_E * 1e4) / 1e4
    print(f"E1/E_s = 5% at r/a = {r_E:.5f}; G12/G_s = 5% at r/a = {r_G:.5f}; optimum (feasible side) r/a = {r_opt:.4f}", flush=True)
    meshes = ((16, 0.9), (32, 0.9), (48, 0.9), (32, 0.0), (64, 0.0)) if args.quick else None
    conv = st.convergence_study(r_opt, meshes=meshes) if meshes else st.convergence_study(r_opt)
    radii = tuple(sorted({*args.radii, r_opt}))
    rows = st.sweep(radii, elements_per_cell=args.sweep_elements_per_cell, n_cell=args.cell_elements)
    write_rows(rows, args.out / "sweep.csv")
    conv_md = "| mesh | E1/E_s | G12/G_s | k/k_s | φ | time [s] |\n|---|---|---|---|---|---|\n" + "\n".join(
        f"| {c.n_elements} {'graded' if c.grading else 'uniform'} | {c.E_ratio:.5f} | {c.G_ratio:.6f} | {c.k_ratio:.5f} | "
        f"{c.solid_fraction:.5f} | {c.seconds:.1f} |" for c in conv)
    opt = min((r for r in rows if r.feasible), key=lambda r: r.Q_ratio_full)
    md = (
        "# Insulation sweep\n\n"
        "Metric: Q/Q_solid, heat conducted from the hot end (100 K) to the cold end (0 K), adiabatic edges and faces, "
        "no convection. Constraint: E1/E_s ≥ 5% (E1 = 1/S11, axial and bending modulus).\n\n"
        f"{markdown(rows, st.SWEEP_COLUMNS)}\n\n"
        f"E1/E_s = 5% at r/a = {r_E:.5f} (brentq, graded RVE {args.cell_elements}²); "
        f"G12/G_s = 5% already at r/a = {r_G:.5f}.\n\n"
        f"**Optimum r/a = {opt.r:.4f}**: Q/Q_solid = {opt.Q_ratio_full:.4f}, E1/E_s = {opt.E_ratio:.4f}, G12/G_s = {opt.G_ratio:.5f}.\n\n"
        f"## RVE mesh convergence at r/a = {r_opt:.4f}\n\n{conv_md}\n"
    )
    (args.out / "sweep.md").write_text(md)
    (args.out / "optimum.json").write_text(json.dumps(dict(r_E=r_E, r_G=r_G, r_opt=r_opt, optimum=asdict(opt),
                                                            convergence=[asdict(c) for c in conv]), indent=2, default=float))
    print("\n" + md)
    if args.figures:
        from levelset_fe import insulation_figures as fig

        dense = st.dense_curve(n_elements=32 if args.quick else 64,
                               radii=[0.1, 0.3, 0.45, 0.48, 0.49, 0.495] if args.quick else None)
        fig.radius_figure(rows, dense, conv, r_E, r_G, r_opt, args.figures / "insulation-vs-radius.png", n_cells=st.N_CELLS)
    return r_opt


def run_compare(r, args, transient: bool):
    ctx = st.compare_steady(r, elements_per_cell=args.elements_per_cell, n_cell=args.cell_elements)
    lines = ["| quantity | full FEM | homogenized FEM | 1D bar | macro err % | 1D err % |", "|---|---|---|---|---|---|"]
    for row in ctx["rows"]:
        lines.append(f"| {row.quantity} | {row.full:.5g} | {row.macro:.5g} | {row.analytical:.5g} | {row.err_macro:+.3f} | {row.err_analytical:+.3f} |")
    text = f"## Steady state, r/a = {r:.4f}\n\n" + "\n".join(lines) + "\n"
    if transient:
        tr = st.compare_transient(ctx, t_end=args.t_end, dt=args.dt)
        errs = st.transient_errors(tr, ctx["bar"].hot_temperature, ctx["full"].heat_in)
        text += (f"\n## Transient (backward Euler, dt = {args.dt:g} s, t_end = {args.t_end:g} s)\n\n"
                 "max |error| vs full FEM over time: % of T_h (temperature), of steady Q (cold-end heat), of final tip displacement\n\n"
                 "| quantity | macro err % | 1D err % |\n|---|---|---|\n")
        for k, xp in enumerate(tr["probes"]):
            text += f"| T at x = {xp:g} mm | {errs['T macro'][k]:.3f} | {errs['T 1D'][k]:.3f} |\n"
        text += f"| Q out (cold end) | {errs['Qout macro']:.3f} | {errs['Qout bar']:.3f} |\n"
        text += f"| tip axial displacement | {errs['u macro']:.3f} | {errs['u bar']:.3f} |\n"
    print(text)
    (args.out / f"comparison_r{r:.4f}.md").write_text(text)
    if args.figures:
        from levelset_fe import insulation_figures as fig

        fig.beam_comparison_figure(ctx, args.figures / "insulation-beam-comparison-optimal.png")
        if transient:
            fig.transient_figure(ctx, tr, args.figures / "insulation-transient-optimal.png")
        fig.rve_figure(ctx["beam"], ctx["hom"], ctx["setup"], args.figures / "insulation-rve-optimal.png")
    return ctx


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["sweep", "steady", "transient", "all"], default="all")
    p.add_argument("--radius", type=float, default=None, help="hole radius r/a for steady/transient (default: constrained optimum)")
    p.add_argument("--radii", type=float, nargs="+", default=list(st.SWEEP_RADII))
    p.add_argument("--out", type=Path, default=Path("results/insulation"))
    p.add_argument("--figures", type=Path, default=None, help="directory for PNG figures (omit to skip plotting)")
    p.add_argument("--t-end", type=float, default=6.0)
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--elements-per-cell", type=int, default=64, help="full-model (graded) resolution per cell side at the optimum")
    p.add_argument("--sweep-elements-per-cell", type=int, default=48, help="full-model resolution per cell side in the sweep")
    p.add_argument("--cell-elements", type=int, default=128, help="graded RVE resolution per side")
    p.add_argument("--quick", action="store_true", help="coarse meshes and few radii (smoke test)")
    args = p.parse_args()
    if args.quick:
        args.radii = [0.2, 0.4, 0.48]
        args.elements_per_cell, args.sweep_elements_per_cell, args.cell_elements = 16, 12, 32
        args.t_end, args.dt = 2.0, 0.02
    args.out.mkdir(parents=True, exist_ok=True)
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)

    r = args.radius
    if args.mode in ("sweep", "all"):
        r_opt = run_sweep(args)
        r = r_opt if r is None else r
    if args.mode in ("steady", "transient", "all"):
        if r is None:
            r = math.floor(st.constraint_radius("E", n_elements=args.cell_elements) * 1e4) / 1e4
        run_compare(r, args, transient=args.mode in ("transient", "all"))


if __name__ == "__main__":
    main()
