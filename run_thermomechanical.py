"""Thermomechanical driver: perforated Al fin-beam, full FE vs homogenized FE vs 1D theory.

Modes
  sweep      steady heat transfer for several hole radii -> efficiency vs r/a, optimum
  steady     steady (fixed root temperature) comparison at --radius
  transient  implicit (backward Euler) transient comparison at --radius
  all        sweep, then steady + transient + RVE figure at the optimum radius

Usage: python run_thermomechanical.py --mode all --out results/thermal --figures results/thermal
"""

import argparse
from pathlib import Path

import numpy as np

from levelset_fe import thermo_study as ts
from levelset_fe.thermomechanics import homogenize_thermomechanical


def run_steady(r, out: Path, figures: Path | None, transient: bool, t_end: float, dt: float, epc: int = 24):
    ctx = ts.compare_steady(r, elements_per_cell=epc)
    lines = [f"| quantity | full FEM | homogenized FEM | 1D theory | macro err % | 1D err % |", "|---|---|---|---|---|---|"]
    for row in ctx["rows"]:
        lines.append(f"| {row.quantity} | {row.full:.5g} | {row.macro:.5g} | {row.analytical:.5g} | {row.err_macro:+.3f} | {row.err_analytical:+.3f} |")
    text = f"## Steady state, r/a = {r:.2f}\n\n" + "\n".join(lines) + "\n"
    if transient:
        tr = ts.compare_transient(ctx, t_end=t_end, dt=dt)
        errs = ts.transient_errors(tr, ctx["fin"].base_temperature)
        text += f"\n## Transient (backward Euler, dt = {dt:g} s, t_end = {t_end:g} s)\n\nmax |error| over time, % of T_b (temperature) or of final tip displacement\n\n"
        text += "| quantity | macro err % | 1D err % |\n|---|---|---|\n"
        for k, xp in enumerate(tr["probes"]):
            text += f"| T at x = {xp:g} mm | {errs['T macro'][k]:.3f} | {errs['T 1D fin'][k]:.3f} |\n"
        text += f"| tip axial displacement | {errs['u macro']:.3f} | {errs['u 1D fin']:.3f} |\n"
    print(text)
    (out / f"comparison_r{r:.2f}.md").write_text(text)
    if figures:
        from levelset_fe import thermo_figures as tf

        tf.beam_comparison_figure(ctx, figures / "thermal-beam-comparison-optimal.png")
        if transient:
            tf.transient_figure(ctx, tr, figures / "thermal-transient-optimal.png")
        hom = homogenize_thermomechanical(ctx["beam"], ts.DEFAULT_SETUP, 96)
        tf.rve_figure(ctx["beam"], hom, ts.DEFAULT_SETUP, figures / "thermal-rve-optimal.png")
    return ctx


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["sweep", "steady", "transient", "all"], default="all")
    p.add_argument("--radius", type=float, default=None, help="hole radius r/a for steady/transient (default: sweep optimum)")
    p.add_argument("--radii", type=float, nargs="+", default=list(ts.SWEEP_RADII))
    p.add_argument("--out", type=Path, default=Path("results/thermal"))
    p.add_argument("--figures", type=Path, default=None, help="directory for PNG figures (omit to skip plotting)")
    p.add_argument("--t-end", type=float, default=40.0)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--elements-per-cell", type=int, default=24, help="full-model resolution per unit-cell side")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)

    r = args.radius
    if args.mode in ("sweep", "all"):
        rows = ts.sweep(args.radii, elements_per_cell=args.elements_per_cell)
        r_best, r_fit = ts.optimum_radius(rows)
        ts.write_rows(rows, args.out / "sweep.csv")
        table = ts.markdown(rows, ts.SWEEP_COLUMNS)
        md = (f"# Thermal transfer efficiency sweep\n\nη = Q(r)/Q(solid): heat dissipated by the fin-beam relative to the solid beam.\n\n"
              f"{table}\n\nBest sampled r/a = {r_best:.2f}; parabolic refinement r/a = {r_fit:.3f}.\n")
        (args.out / "sweep.md").write_text(md)
        print("\n" + md)
        if args.figures:
            from levelset_fe import thermo_figures as tf

            dense = ts.dense_efficiency_curve()
            tf.efficiency_figure(rows, dense, r_best, r_fit, args.figures / "thermal-efficiency-vs-radius.png")
        if r is None:
            r = round(r_fit, 2)
    if args.mode in ("steady", "transient", "all"):
        run_steady(0.3 if r is None else r, args.out, args.figures, transient=args.mode in ("transient", "all"),
                   t_end=args.t_end, dt=args.dt, epc=args.elements_per_cell)


if __name__ == "__main__":
    main()
