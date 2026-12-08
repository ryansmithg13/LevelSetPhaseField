"""3D RVE library + stress-driven RVE selection for a cantilever, verified by full FE.

Steps
  1. library: 12 cylinder-cutout geometries (1-5 cylinders along x, y, z and inclined
     lattice directions) x 2 solid-fraction classes, 6x6 periodic homogenization,
     catalog -> <out>/catalog.{md,csv,json}
  2. selection per class: minimize sigma:S_eff:sigma per macro cell within the class
     (same mass), iterate to convergence; multi-start from every uniform design
  3. compliance test (tip load): full FE of the cutout geometry vs level-set macro FE
     with per-cell S_eff vs Euler-Bernoulli / Timoshenko with effective sections,
     for the uniform baseline (XYZ) and the optimized beam

Usage: python run_rve_selection.py --out results/rve3d --figures results/rve3d
       python run_rve_selection.py --quick --out /tmp/rve --figures /tmp/rve
"""

import argparse
import json
from pathlib import Path

import numpy as np

from levelset_fe import rve3d
from levelset_fe import selection as sel
from levelset_fe.materials import ElasticTensor

AL = ElasticTensor.isotropic_3d(70e3, 0.33)
BASELINE = "XYZ"


def pct(v, ref):
    return 100.0 * (v - ref) / ref


def evaluate(beam, lib, assignment, args, label):
    macro = sel.macro_solve(beam, lib, assignment, args.macro_per_cell)
    theory = sel.beam_theory(beam, lib, assignment)
    full = sel.full_solve(beam, lib, assignment, AL, per_cell=args.full_per_cell)
    mass = float(np.mean([lib[int(i)].solid_fraction for i in assignment]))
    print(f"  {label:10s} full {full.tip_deflection:.6e} ({full.n_dofs:,} DOFs, {full.seconds:.0f}s)  macro {macro.tip_deflection:.6e}  "
          f"EB {theory.euler_bernoulli:.6e}  Timo {theory.timoshenko:.6e}  mass φ {mass:.4f}", flush=True)
    return dict(assignment=np.asarray(assignment), macro=macro, theory=theory, full=full, mass=mass)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    cat = args.out / "catalog.json"
    if cat.exists() and not args.rebuild:
        library = rve3d.load_catalog(cat)
        print(f"loaded {len(library)} RVEs from {cat}")
    else:
        geoms = rve3d.GEOMETRIES if not args.quick else tuple(g for g in rve3d.GEOMETRIES if g.name in ("X", "D[110]", "XYZ", "XY"))
        library = rve3d.build_library(AL, geoms, n=args.rve_elements)
        rve3d.save_catalog(library, args.out, AL)
    lib = {r.id: r for r in library}
    beam = sel.Cantilever3D(n_cells=tuple(args.cells))
    classes = sorted({r.target_solid_fraction for r in library})

    studies = {}
    for phi in classes:
        cand = [r.id for r in library if r.target_solid_fraction == phi]
        base = next(r.id for r in library if r.target_solid_fraction == phi and r.name == BASELINE)
        print(f"\n=== class φ* = {phi:.2f}: candidates {cand}, start from #{base} ({BASELINE})")
        hist = sel.select(beam, lib, cand, base, per_cell=args.macro_per_cell)
        starts = {i: sel.select(beam, lib, cand, i, per_cell=args.macro_per_cell, verbose=False) for i in cand}
        finals = {i: tuple(h.final) for i, h in starts.items()}
        print(f"  multi-start: {len(set(finals.values()))} distinct final design(s) from {len(cand)} uniform starts; "
              f"iterations {[len(h.compliance) - 1 for h in starts.values()]}")
        res = dict(phi=phi, solid_D=AL.stiffness, candidates=cand, baseline_id=base, history=hist, starts=starts,
                   baseline=evaluate(beam, lib, np.full(beam.n_total, base), args, "baseline"),
                   optimized=evaluate(beam, lib, hist.final, args, "optimized"))
        studies[phi] = res

    naive = sel.select(beam, lib, [r.id for r in library], studies[classes[0]]["baseline_id"], per_cell=args.macro_per_cell, verbose=False)
    naive_phi = sorted({lib[int(i)].target_solid_fraction for i in naive.final})
    print(f"\nno mass rule (all {len(library)} RVEs): final design uses classes {naive_phi} only")

    conv = []
    if not args.quick:
        a = studies[classes[0]]["optimized"]["assignment"]
        for m in args.full_convergence:
            r = sel.full_solve(beam, lib, a, AL, per_cell=m)
            conv.append(dict(per_cell=m, tip=r.tip_deflection, dofs=r.n_dofs, seconds=r.seconds))
            print(f"  full FE convergence, optimized φ*={classes[0]}: {m}/cell -> {r.tip_deflection:.6e} ({r.n_dofs:,} DOFs)", flush=True)

    write_report(args, beam, lib, studies, naive, naive_phi, conv)
    if args.figures:
        from levelset_fe import selection_figures as fig

        args.figures.mkdir(parents=True, exist_ok=True)
        fig.library_figure(library, AL, args.figures / "rve-library-3d.png")
        fig.selection_map_figure(beam, lib, studies, args.figures / "rve-selection-map.png")
        fig.comparison_figure(beam, lib, studies, conv, args.figures / "rve-selection-compliance-comparison.png")
        fig.convergence_figure(lib, studies, args.figures / "rve-selection-convergence.png")
    return studies


def write_report(args, beam, lib, studies, naive, naive_phi, conv):
    lines = [
        "# Stress-driven RVE selection: 3D cantilever",
        "",
        f"Beam {beam.n_cells[0]}x{beam.n_cells[1]}x{beam.n_cells[2]} cells (a = {beam.cell_size:g} mm), clamped at x = 0, "
        f"tip load P = {beam.load:g} N in -y (uniform traction on x = L). Al, E = 70 GPa, ν = 0.33.",
        "",
        "**Selection rule.** Each macro cell takes the RVE minimizing σ:S_eff:σ (σ = cell-averaged macro stress) among RVEs "
        "of one solid-fraction class φ* (radius calibrated so every RVE in the class has the same mass). Re-solve and reselect "
        "until no cell changes.",
        "",
        f"Without the class restriction the final design uses only φ* = {naive_phi} (densest class), i.e. compliance alone "
        "trivially favours mass.",
        "",
        "Compliance = f·u = P δ (δ = load-weighted mean tip deflection), so compliance and tip-deflection errors coincide.",
        "",
        "| class φ* | design | mass φ | full FE δ [µm] | macro FE δ [µm] | Timoshenko δ [µm] | EB δ [µm] | macro err % | Timo err % | EB err % | full DOFs |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for phi, st in studies.items():
        for key in ("baseline", "optimized"):
            e = st[key]
            f, m, t = e["full"].tip_deflection, e["macro"].tip_deflection, e["theory"]
            lines.append(f"| {phi:.2f} | {key} | {e['mass']:.4f} | {1e3 * f:.4f} | {1e3 * m:.4f} | {1e3 * t.timoshenko:.4f} | "
                         f"{1e3 * t.euler_bernoulli:.4f} | {pct(m, f):+.2f} | {pct(t.timoshenko, f):+.2f} | {pct(t.euler_bernoulli, f):+.2f} | "
                         f"{e['full'].n_dofs:,} |")
    lines += ["", "| class φ* | compliance reduction, full FE | macro FE | Timoshenko | iterations | converged |", "|---|---|---|---|---|---|"]
    for phi, st in studies.items():
        b, o = st["baseline"], st["optimized"]
        h = st["history"]
        lines.append(f"| {phi:.2f} | {pct(o['full'].compliance, b['full'].compliance):+.2f}% | {pct(o['macro'].compliance, b['macro'].compliance):+.2f}% | "
                     f"{pct(o['theory'].timoshenko, b['theory'].timoshenko):+.2f}% | {len(h.compliance) - 1} | {h.converged} |")
    lines += ["", "## Optimized assignments (rows top to bottom = y high to low, columns = x from clamp)", ""]
    nx, ny, nz = beam.n_cells
    for phi, st in studies.items():
        A = np.asarray(st["optimized"]["assignment"]).reshape(nz, ny, nx)[0][::-1]
        lines.append(f"φ* = {phi:.2f}:\n```\n" + "\n".join(" ".join(f"{i:3d}" for i in row) for row in A) + "\n```")
        used = sorted(set(A.ravel()))
        lines.append("RVEs used: " + ", ".join(f"#{i} {lib[int(i)].name}" for i in used) + "\n")
    if conv:
        lines += ["## Full FE mesh convergence (optimized design, first class)", "", "| elements per cell side | δ [µm] | DOFs |", "|---|---|---|"]
        lines += [f"| {c['per_cell']} | {1e3 * c['tip']:.4f} | {c['dofs']:,} |" for c in conv]
    text = "\n".join(lines) + "\n"
    (args.out / "selection.md").write_text(text)
    summary = {str(phi): dict(
        assignment=[int(i) for i in st["optimized"]["assignment"]],
        compliance_history=st["history"].compliance,
        **{k: dict(full=st[k]["full"].tip_deflection, macro=st[k]["macro"].tip_deflection, timoshenko=st[k]["theory"].timoshenko,
                   euler_bernoulli=st[k]["theory"].euler_bernoulli, mass=st[k]["mass"]) for k in ("baseline", "optimized")})
        for phi, st in studies.items()}
    (args.out / "selection.json").write_text(json.dumps(dict(studies=summary, full_convergence=conv), indent=1))
    print("\n" + text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/rve3d"))
    p.add_argument("--figures", type=Path, default=None)
    p.add_argument("--cells", type=int, nargs=3, default=[10, 3, 1])
    p.add_argument("--rve-elements", type=int, default=16, help="RVE mesh per side (library)")
    p.add_argument("--full-per-cell", type=int, default=16, help="full-FE elements per cell side (matches the RVE mesh)")
    p.add_argument("--macro-per-cell", type=int, default=4)
    p.add_argument("--full-convergence", type=int, nargs="*", default=[8, 12, 20])
    p.add_argument("--rebuild", action="store_true", help="rebuild the library even if a catalog exists")
    p.add_argument("--quick", action="store_true", help="small library, beam and meshes (smoke test)")
    args = p.parse_args()
    if args.quick:
        args.cells, args.rve_elements, args.full_per_cell, args.macro_per_cell = [4, 2, 1], 8, 8, 2
        args.rebuild = True
    run(args)


if __name__ == "__main__":
    main()
