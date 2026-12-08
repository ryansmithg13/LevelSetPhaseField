"""Figures for the 3D RVE library and the selection study (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

BOX = dict(boxstyle="round", fc="white", ec="0.7")


def _cube_edges(ax):
    for s, e in [((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)), ((0, 1, 1), (1, 1, 1)),
                 ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)),
                 ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1))]:
        ax.plot(*zip(s, e), color="k", lw=0.6)


def _render_rve(ax, rve, n=18):
    g = (np.arange(n) + 0.5) / n
    X = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    void = (rve.geometry.level_set(X, rve.radius) < 0).reshape(n, n, n)
    e = np.linspace(0, 1, n + 1)
    xe, ye, ze = np.meshgrid(e, e, e, indexing="ij")
    ax.voxels(xe, ye, ze, void, facecolors="#3b7dd8", edgecolor=None, alpha=0.9, shade=True, lightsource=matplotlib.colors.LightSource(315, 35))
    _cube_edges(ax)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-58)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel("x", labelpad=-14, fontsize=8); ax.set_ylabel("y", labelpad=-14, fontsize=8); ax.set_zlabel("z", labelpad=-14, fontsize=8)


def library_figure(library, solid, path: Path):
    n = len(library)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(3.4 * cols, 3.9 * rows + 0.8))
    S_s = solid.compliance
    for k, rve in enumerate(library):
        ax = fig.add_subplot(rows, cols, k + 1, projection="3d")
        _render_rve(ax, rve)
        S = rve.S * 1e5
        e = rve.engineering
        ax.set_title(f"#{rve.id}  {rve.name}  ({rve.n_cylinders} cyl.)\nφ = {rve.solid_fraction:.3f}, r/a = {rve.radius:.3f}",
                     fontsize=9.5, pad=0)
        ax.text2D(0.5, -0.1,
                  f"S11 S22 S33 = {S[0, 0]:.2f} {S[1, 1]:.2f} {S[2, 2]:.2f}\nS44 S55 S66 = {S[3, 3]:.2f} {S[4, 4]:.2f} {S[5, 5]:.2f}"
                  + (f"\nS16 = {S[0, 5]:+.2f}, S26 = {S[1, 5]:+.2f}" if abs(S[0, 5]) > 1e-3 * S[0, 0] else "")
                  + f"\nE1/Es = {e['E1'] * S_s[0, 0]:.3f}, G12/Gs = {e['G12'] * S_s[5, 5]:.3f}",
                  transform=ax.transAxes, ha="center", va="top", fontsize=8, family="monospace")
    fig.suptitle("3D RVE library: periodic unit cubes with cylindrical cutouts (blue = void), Al matrix; "
                 "S_eff in 10⁻⁵ /MPa, Nye order [xx, yy, zz, yz, xz, xy], engineering shear\n"
                 f"(solid Al: S11 = {S_s[0, 0] * 1e5:.3f}, S44 = {S_s[3, 3] * 1e5:.3f}); radii calibrated per row-block to φ* = "
                 + ", ".join(f"{p:.2f}" for p in sorted({r.target_solid_fraction for r in library})), fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 1.1 / fig.get_size_inches()[1], bottom=0.04, wspace=0.05, hspace=0.55)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _cell_grid(beam, values):
    nx, ny, nz = beam.n_cells
    return np.asarray(values).reshape(nz, ny, nx).mean(axis=0)


def selection_map_figure(beam, lib, studies, path: Path):
    nx, ny, nz = beam.n_cells
    phis = list(studies)
    fig, axes = plt.subplots(len(phis) + 1, 2, figsize=(16, 3.3 * (len(phis) + 1) + 0.6), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1]))
    st0 = studies[phis[0]]
    stress = st0["optimized"]["macro"].cell_stress
    for ax, (comp, name) in zip(axes[0], ((0, "σ_xx"), (5, "τ_xy"))):
        f = _cell_grid(beam, stress[:, comp])
        lim = np.abs(f).max()
        h = ax.imshow(f, origin="lower", extent=(0, nx, 0, ny), cmap="RdBu_r", vmin=-lim, vmax=lim)
        for i in range(nx):
            for j in range(ny):
                ax.text(i + 0.5, j + 0.5, f"{f[j, i]:.2f}", ha="center", va="center", fontsize=7.5)
        ax.set_title(f"cell-averaged macro {name} [MPa] (optimized design, φ* = {phis[0]:.2f}), P = {beam.load:g} N", fontsize=10)
        fig.colorbar(h, ax=ax, shrink=0.8)
        ax.set_xlabel("x / a  (clamp at 0, load at the right)")
        ax.set_ylabel("y / a")

    ids_all = sorted({int(i) for st in studies.values() for k in ("baseline", "optimized") for i in st[k]["assignment"]})
    cmap = plt.get_cmap("tab20")
    names = sorted({lib[i].name for i in ids_all})
    color = {nm: cmap(k % 20) for k, nm in enumerate(names)}
    for row, phi in enumerate(phis, start=1):
        st = studies[phi]
        for ax, key in zip(axes[row], ("baseline", "optimized")):
            A = _cell_grid(beam, st[key]["assignment"]).astype(int)
            for i in range(nx):
                for j in range(ny):
                    rve = lib[int(A[j, i])]
                    ax.add_patch(Rectangle((i, j), 1, 1, fc=color[rve.name], ec="k", lw=0.8))
                    ax.text(i + 0.5, j + 0.5, f"#{rve.id}\n{rve.name}", ha="center", va="center", fontsize=7.2)
            ax.set_xlim(0, nx); ax.set_ylim(0, ny); ax.set_aspect("equal")
            e = st[key]
            ax.set_title(f"φ* = {phi:.2f}, {key}: macro compliance {1e3 * e['macro'].compliance:.3f} N·µm, "
                         f"full FE {1e3 * e['full'].compliance:.3f} N·µm, mass φ = {e['mass']:.4f}", fontsize=10)
            ax.set_xlabel("x / a")
            ax.set_ylabel("y / a")
    fig.suptitle(f"RVE selection map: {nx}x{ny}x{nz}-cell cantilever, each cell minimizes σ:S_eff:σ within its solid-fraction class "
                 "(equal mass)\nbending fibres pick x-cylinders (max E_x at that mass), the shear-dominated neutral axis picks inclined cylinders (max G_xy)", fontsize=11.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_figure(beam, lib, studies, conv, path: Path):
    phis = list(studies)
    fig = plt.figure(figsize=(17, 11), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.9])
    styles = dict(full=("-", 2.4), macro=("--", 2.0), timo=(":", 2.0), eb=("-.", 1.4))
    for c, phi in enumerate(phis[:2]):
        ax = fig.add_subplot(gs[0, c])
        for k, (key, col) in enumerate((("baseline", "C0"), ("optimized", "C3"))):
            e = studies[phi][key]
            x, v = e["full"].deflection_profile()
            ax.plot(x, 1e3 * v, styles["full"][0], color=col, lw=styles["full"][1], label=f"{key}: full FE (cutout geometry)")
            x, v = e["macro"].deflection_profile()
            ax.plot(x, 1e3 * v, styles["macro"][0], color=col, lw=styles["macro"][1], label=f"{key}: level-set macro FE (per-cell S_eff)")
            x, veb, vt = e["theory"].profile()
            ax.plot(x, 1e3 * vt, styles["timo"][0], color="k" if k else "0.45", lw=styles["timo"][1], label=f"{key}: Timoshenko (effective EI, κGA)")
            ax.plot(x, 1e3 * veb, styles["eb"][0], color="k" if k else "0.45", lw=styles["eb"][1], label=f"{key}: Euler-Bernoulli")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("cross-section mean deflection -u_y [µm]")
        ax.set_title(f"Deflection, class φ* = {phi:.2f} (P = {beam.load:g} N)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left")

    ax = fig.add_subplot(gs[0, 2])
    labels, data = [], []
    for phi in phis:
        for key in ("baseline", "optimized"):
            e = studies[phi][key]
            labels.append(f"φ*={phi:.2f}\n{key}")
            data.append([e["full"].tip_deflection, e["macro"].tip_deflection, e["theory"].timoshenko, e["theory"].euler_bernoulli])
    data = 1e3 * np.array(data)
    w = 0.2
    for k, (name, col) in enumerate((("full FE", "0.2"), ("macro FE", "C1"), ("Timoshenko", "C2"), ("Euler-Bernoulli", "C4"))):
        ax.bar(np.arange(len(labels)) + (k - 1.5) * w, data[:, k], w, color=col, label=name)
    ax.set_xticks(np.arange(len(labels)), labels, fontsize=8.5)
    ax.set_ylabel("tip deflection δ [µm]  (compliance = P δ)")
    ax.set_title("Tip deflection / compliance")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = fig.add_subplot(gs[1, :2])
    st = studies[phis[0]]["optimized"]
    full = st["full"]
    mesh = full.mesh
    nx, ny, nz = mesh.shape
    kz = nz // 2
    e_ids = np.arange(mesh.n_elements).reshape(nz, ny, nx)[kz]
    from .hex import HexKernel
    from .model import von_mises_plane_stress  # noqa: F401
    D = studies[phis[0]]["solid_D"]
    B0 = HexKernel.build(mesh.spacing, D, 1).B0
    e = e_ids.ravel()
    sig = (D @ (B0 @ full.u[mesh.element_dofs()[e]].T)).T
    vm = np.sqrt(0.5 * ((sig[:, 0] - sig[:, 1]) ** 2 + (sig[:, 1] - sig[:, 2]) ** 2 + (sig[:, 2] - sig[:, 0]) ** 2)
                 + 3 * (sig[:, 3:] ** 2).sum(axis=1)).reshape(ny, nx)
    attached = full.attached[mesh.elements[e]].all(axis=1).reshape(ny, nx)
    img = np.ma.masked_where(~attached, vm)
    h = ax.imshow(img, origin="lower", extent=(0, beam.size[0], 0, beam.size[1]), cmap="magma", interpolation="nearest",
                  vmax=np.percentile(vm[attached], 99.5))
    fig.colorbar(h, ax=ax, label="von Mises [MPa]", shrink=0.8)
    for i in range(1, beam.n_cells[0]):
        ax.axvline(i * beam.cell_size, color="w", lw=0.4, alpha=0.6)
    for j in range(1, beam.n_cells[1]):
        ax.axhline(j * beam.cell_size, color="w", lw=0.4, alpha=0.6)
    ax.set_title(f"Full FE of the optimized φ* = {phis[0]:.2f} beam: von Mises stress, mid-depth slice z = {(kz + 0.5) * mesh.spacing[2]:.2f} mm "
                 f"(white: void / elements touching void), {full.n_dofs:,} DOFs", fontsize=10)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    pct = lambda a, b: 100 * (a - b) / b
    lines = [f"{'errors vs full FE [%]':22s} {'macro':>7s} {'Timo':>7s} {'EB':>7s}"]
    for phi in phis:
        for key in ("baseline", "optimized"):
            e = studies[phi][key]
            f = e["full"].tip_deflection
            lines.append(f"φ*={phi:.2f} {key:10s}     {pct(e['macro'].tip_deflection, f):+7.2f} {pct(e['theory'].timoshenko, f):+7.2f} "
                         f"{pct(e['theory'].euler_bernoulli, f):+7.2f}")
    lines += ["", "compliance change, optimized vs baseline [%]", f"{'':12s} {'full':>7s} {'macro':>7s} {'Timo':>7s}"]
    for phi in phis:
        b, o = studies[phi]["baseline"], studies[phi]["optimized"]
        lines.append(f"φ*={phi:.2f}     {pct(o['full'].compliance, b['full'].compliance):+7.2f} "
                     f"{pct(o['macro'].compliance, b['macro'].compliance):+7.2f} {pct(o['theory'].timoshenko, b['theory'].timoshenko):+7.2f}")
    if conv:
        lines += ["", f"full FE mesh convergence (optimized φ*={phis[0]:.2f})"]
        ref = conv[-1]["tip"]
        lines += [f"  {c['per_cell']:2d}/cell: δ = {1e3 * c['tip']:.4f} µm ({pct(c['tip'], ref):+.2f}%), {c['dofs']:,} DOFs" for c in conv]
    pc = mesh.shape[0] // beam.n_cells[0]
    lines += ["", "full FE and the RVE library use the same", f"{pc}³ mesh + 4³ sub-cell points per element,", "so the macro error is homogenization",
              "(scale separation, free surfaces, clamp,", "end plate) error, not discretization."]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=9, transform=ax.transAxes, bbox=BOX)
    fig.suptitle(f"Compliance test of the RVE-selected cantilever ({beam.n_cells[0]}x{beam.n_cells[1]}x{beam.n_cells[2]} cells, clamped, tip load): "
                 "full FE of the cutout geometry vs level-set macro FE vs homogenized beam theory", fontsize=12)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def convergence_figure(lib, studies, path: Path):
    phis = list(studies)
    fig, axes = plt.subplots(1, len(phis), figsize=(7 * len(phis), 4.8), layout="constrained", squeeze=False)
    for ax, phi in zip(axes[0], phis):
        st = studies[phi]
        ref = min(st["history"].compliance)
        for i, h in st["starts"].items():
            c = np.array(h.compliance) / ref
            ax.plot(np.arange(len(c)), c, "o-", ms=4, lw=1.2, label=f"start: all #{i} {lib[i].name}")
        h = st["history"]
        ax.plot(np.arange(len(h.compliance)), np.array(h.compliance) / ref, "k*-", ms=12, lw=2.5, label="reported run (start XYZ)")
        ax.set_xlabel("selection iteration (macro solve)")
        ax.set_ylabel("macro compliance / final")
        ax.set_title(f"φ* = {phi:.2f}: {len({tuple(s.final) for s in st['starts'].values()})} distinct final design(s) "
                     f"from {len(st['starts'])} uniform starts")
        ax.set_xticks(range(max(len(s.compliance) for s in st["starts"].values())))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Selection iterations: re-solve the macro beam, reassign argmin σ:S_eff:σ per cell (same-mass class), until no cell changes")
    fig.savefig(path, dpi=150)
    plt.close(fig)
