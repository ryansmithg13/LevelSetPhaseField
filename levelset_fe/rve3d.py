"""3D RVE library: unit cubes with periodic cylindrical cutouts (level sets).

A cylinder is an infinite line through a point of the cell with a lattice
direction ``d`` (so that it is periodic), and radius ``r``. Its level set in the
periodic cell is ``phi(x) = min_s |(x - p - s) x d| - r`` over the 27 nearest
lattice translations ``s``; ``phi < 0`` is void. A cell's cutouts are the union of
its cylinders, all with one radius.

Mass matching: for every geometry the radius is solved (brentq) so that the
solid fraction equals a target class value ``phi*``. RVEs in one class have the
same mass, which is what makes comparing their compliance meaningful.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .hex import homogenize_3d
from .materials import ElasticTensor

SHIFTS = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T.astype(float)
CENTER = (0.5, 0.5, 0.5)
AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


@dataclass(frozen=True)
class Geometry:
    name: str
    directions: tuple  # lattice directions of the cylinder axes
    points: tuple | None = None  # one point per axis (default: cell centre)
    label: str = ""

    @property
    def n_cylinders(self) -> int:
        return len(self.directions)

    def axes(self):
        pts = self.points or (CENTER,) * self.n_cylinders
        for d, p in zip(self.directions, pts):
            d = np.asarray(d, dtype=float)
            yield d / np.linalg.norm(d), np.asarray(p, dtype=float)

    def level_set(self, X: np.ndarray, radius: float, cell_size: float = 1.0, chunk: int = 65536) -> np.ndarray:
        """Signed distance to the nearest cylinder surface (``< 0`` in the void), periodic in the cell."""
        X = np.asarray(X, dtype=float) / cell_size
        out = np.full(len(X), np.inf)
        for s in range(0, len(X), chunk):
            x = np.mod(X[s : s + chunk], 1.0)
            best = np.full(len(x), np.inf)
            for d, p in self.axes():
                v = x[:, None, :] - p[None, None, :] - SHIFTS[None]  # (n, 27, 3)
                dist2 = np.einsum("nsk,nsk->ns", v, v) - np.einsum("nsk,k->ns", v, d) ** 2
                best = np.minimum(best, np.sqrt(np.maximum(dist2, 0.0)).min(axis=1))
            out[s : s + chunk] = best
        return (out - radius) * cell_size

    def hole(self, radius: float, cell_size: float = 1.0, origin=(0.0, 0.0, 0.0)):
        o = np.asarray(origin, dtype=float)
        return lambda X: self.level_set(np.asarray(X) - o, radius, cell_size) < 0.0

    def solid_fraction(self, radius: float, n: int = 48) -> float:
        """Monte-Carlo estimate on ``n``^3 fixed pseudo-random points (a symmetric grid makes
        phi(r) jump in large steps, which stalls root finding)."""
        X = np.random.default_rng(12345).random((n**3, 3))
        return float(np.mean(self.level_set(X, radius) >= 0.0))

    def radius_for(self, solid_fraction: float, n: int = 48) -> float:
        hi = 0.5
        while self.solid_fraction(hi, n) > solid_fraction - 1e-3 and hi < 0.9:
            hi += 0.1
        return float(brentq(lambda r: self.solid_fraction(r, n) - solid_fraction, 1e-3, hi, xtol=1e-4))


def _diag(*v):
    return tuple(v)


GEOMETRIES = (
    Geometry("X", (AXES["x"],), label="1 cylinder along x"),
    Geometry("Y", (AXES["y"],), label="1 cylinder along y"),
    Geometry("Z", (AXES["z"],), label="1 cylinder along z"),
    Geometry("D[110]", (_diag(1, 1, 0),), label="1 cylinder, 45° in xy"),
    Geometry("XY", (AXES["x"], AXES["y"]), label="crossed x + y"),
    Geometry("XZ", (AXES["x"], AXES["z"]), label="crossed x + z"),
    Geometry("YZ", (AXES["y"], AXES["z"]), label="crossed y + z"),
    Geometry("D[110]+D[1-10]", (_diag(1, 1, 0), _diag(1, -1, 0)), label="2 crossed, ±45° in xy"),
    Geometry("D[101]+D[10-1]", (_diag(1, 0, 1), _diag(1, 0, -1)), label="2 crossed, ±45° in xz"),
    Geometry("XYZ", (AXES["x"], AXES["y"], AXES["z"]), label="3 orthogonal"),
    Geometry("<111>x4", (_diag(1, 1, 1), _diag(-1, 1, 1), _diag(1, -1, 1), _diag(1, 1, -1)), label="4 body diagonals"),
    Geometry("XYZ+D[110]+D[1-10]", (AXES["x"], AXES["y"], AXES["z"], _diag(1, 1, 0), _diag(1, -1, 0)),
             label="3 orthogonal + ±45° in xy"),
)
SOLID_FRACTIONS = (0.65, 0.80)


@dataclass
class RVE:
    id: int
    name: str
    label: str
    n_cylinders: int
    directions: list
    radius: float  # in cell units
    target_solid_fraction: float
    solid_fraction: float  # of the discretized RVE
    compliance: list  # 6x6 S_eff [1/MPa], Nye order
    engineering: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def S(self) -> np.ndarray:
        return np.asarray(self.compliance)

    @property
    def C(self) -> np.ndarray:
        return np.linalg.inv(self.S)

    @property
    def geometry(self) -> Geometry:
        return Geometry(self.name, tuple(tuple(d) for d in self.directions), label=self.label)


def engineering_constants(S: np.ndarray) -> dict:
    return dict(E1=1 / S[0, 0], E2=1 / S[1, 1], E3=1 / S[2, 2], G23=1 / S[3, 3], G13=1 / S[4, 4], G12=1 / S[5, 5],
                nu12=-S[0, 1] / S[0, 0], nu13=-S[0, 2] / S[0, 0], nu23=-S[1, 2] / S[1, 1])


def build_library(solid: ElasticTensor, geometries=GEOMETRIES, solid_fractions=SOLID_FRACTIONS, n: int = 20, n_sub: int = 2,
                  verbose: bool = True) -> list[RVE]:
    lib = []
    for phi in solid_fractions:
        for g in geometries:
            t0 = time.perf_counter()
            r = g.radius_for(phi)
            h = homogenize_3d(g.hole(r), solid.stiffness, n=n, n_sub=n_sub)
            for _ in range(3):  # match the mass of the discretized cell (secant steps)
                if abs(h.solid_fraction - phi) <= 5e-4:
                    break
                slope = (g.solid_fraction(r + 0.01) - g.solid_fraction(r - 0.01)) / 0.02
                r += (phi - h.solid_fraction) / slope
                h = homogenize_3d(g.hole(r), solid.stiffness, n=n, n_sub=n_sub)
            S = h.compliance
            rve = RVE(id=len(lib) + 1, name=g.name, label=g.label, n_cylinders=g.n_cylinders,
                      directions=[list(d) for d in g.directions], radius=r, target_solid_fraction=phi,
                      solid_fraction=h.solid_fraction, compliance=S.tolist(), engineering=engineering_constants(S),
                      seconds=time.perf_counter() - t0)
            lib.append(rve)
            if verbose:
                e = rve.engineering
                print(f"#{rve.id:2d} {g.name:20s} phi*={phi:.2f} r={r:.4f} phi={h.solid_fraction:.4f} "
                      f"E1={e['E1']:8.0f} E2={e['E2']:8.0f} G12={e['G12']:8.0f} ({rve.seconds:.1f}s)", flush=True)
    return lib


def save_catalog(lib: list[RVE], directory: Path, solid: ElasticTensor | None = None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "catalog.json").write_text(json.dumps([asdict(r) for r in lib], indent=1))
    keys = ["E1", "E2", "E3", "G23", "G13", "G12", "nu12"]
    with open(directory / "catalog.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "name", "n_cylinders", "radius", "target_solid_fraction", "solid_fraction", *keys,
                    *[f"S{i + 1}{j + 1}" for i in range(6) for j in range(6)]])
        for r in lib:
            w.writerow([r.id, r.name, r.n_cylinders, f"{r.radius:.5f}", r.target_solid_fraction, f"{r.solid_fraction:.5f}",
                        *[f"{r.engineering[k]:.6g}" for k in keys], *[f"{v:.6e}" for v in r.S.ravel()]])
    Ss = solid.compliance if solid is not None else ElasticTensor.isotropic_3d(70e3, 0.33).compliance
    Es, Gs = 1 / Ss[0, 0], 1 / Ss[3, 3]
    lines = ["| id | geometry | cyl. | r/a | φ* | φ (mesh) | E1/E_s | E2/E_s | E3/E_s | G23/G_s | G13/G_s | G12/G_s | max \\|S_i6\\|/S11 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in lib:
        e, S = r.engineering, r.S
        coupling = max(abs(S[0, 5]), abs(S[1, 5]), abs(S[0, 4]), abs(S[2, 4])) / S[0, 0]
        lines.append(f"| {r.id} | {r.name} | {r.n_cylinders} | {r.radius:.4f} | {r.target_solid_fraction:.2f} | {r.solid_fraction:.4f} | "
                     f"{e['E1'] / Es:.4f} | {e['E2'] / Es:.4f} | {e['E3'] / Es:.4f} | {e['G23'] / Gs:.4f} | {e['G13'] / Gs:.4f} | "
                     f"{e['G12'] / Gs:.4f} | {coupling:.3f} |")
    (directory / "catalog.md").write_text(
        "# 3D RVE catalog\n\nAl matrix (E_s = 70 GPa, ν = 0.33), periodic unit cube, Nye order [xx, yy, zz, yz, xz, xy] with "
        "engineering shear. Full S_eff (6x6, 1/MPa) in `catalog.csv` / `catalog.json`.\n\n" + "\n".join(lines) + "\n")


def load_catalog(path: Path) -> list[RVE]:
    return [RVE(**d) for d in json.loads(Path(path).read_text())]
