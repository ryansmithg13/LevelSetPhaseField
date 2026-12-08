"""Driver: full-geometry FE vs level-set/homogenized FE vs Euler-Bernoulli/Timoshenko.

Usage: python run_comparison.py [--out results] [--no-plot] [--quick]
"""

import argparse
from pathlib import Path

from levelset_fe.cantilever import PerforatedBeam
from levelset_fe.comparison import Case, default_cases, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--quick", action="store_true", help="coarse meshes, few cases (smoke test)")
    p.add_argument("--E", type=float, default=70e3)
    p.add_argument("--nu", type=float, default=0.33)
    p.add_argument("--load", type=float, default=1.0)
    args = p.parse_args()
    cases = default_cases()
    if args.quick:
        cases = [
            Case("solid L/h=8", PerforatedBeam(hole_radius=0.0, n_cells_x=32, n_cells_y=4), 4, 2),
            Case("perforated L/h=8", PerforatedBeam(hole_radius=0.3, n_cells_x=32, n_cells_y=4), 8, 2),
        ]
    run(args.out, cases, plot=not args.no_plot, E=args.E, nu=args.nu, load=args.load)


if __name__ == "__main__":
    main()
