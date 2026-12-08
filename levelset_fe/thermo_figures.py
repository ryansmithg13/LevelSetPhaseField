"""Figures for the thermomechanical studies (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .thermo_study import transient_errors

BOX = dict(boxstyle="round", fc="white", ec="0.7")


def _element_image(model, values):
    m = model.mesh
    return np.where(model.centroid_phase == 0, values, np.nan).reshape(m.ny, m.nx)


def _nodal_image(model, T):
    m = model.mesh
    Te = np.asarray(T)[m.elements].mean(axis=1)
    return _element_image(model, Te)


def efficiency_figure(rows, dense, r_best, r_fit, path: Path):
    rs = np.array([r.r for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    ax = axes[0]
    ax.plot(dense[0], dense[1], "-", color="0.4", lw=1.5, label="1D fin with homogenized K_eff, s_eff")
    ax.plot(rs, [r.eta_full for r in rows], "o", ms=8, mfc="none", mew=2, label="full FEM (resolved holes)")
    ax.plot(rs, [r.eta_macro for r in rows], "x", ms=8, mew=2, label="level-set homogenized FEM")
    best = max(rows, key=lambda r: r.eta_full)
    ax.axvline(r_fit, color="C3", ls="--", lw=1)
    ax.annotate(f"optimum r/a ≈ {r_fit:.3f}\n(best sample {r_best:.2f}: η = {best.eta_full:.3f})",
                (r_fit, best.eta_full), xytext=(0.30, 0.6), textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="C3"), color="C3")
    ax.axhline(1.0, color="k", lw=0.6)
    ax.set_xlabel("hole radius r / a")
    ax.set_ylabel("η = Q(r) / Q(solid)")
    ax.set_title("Thermal transfer efficiency of the perforated fin")
    ax.text(0.02, 0.03,
            "η: heat dissipated by the beam (root at T_b, convective faces + hole walls,\n"
            "adiabatic edges) relative to the solid beam of the same envelope.\n"
            "32x4 cells, a = t = 1 mm, Al, h = 200 W/m²K, mL(solid) = 1.31",
            transform=ax.transAxes, fontsize=8.5, bbox=BOX)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    ax = axes[1]
    for key, label, style in (
        ("solid_fraction", "φ (solid fraction, ∝ mass)", "k-"),
        ("k_ratio", "k_eff / k_s", "C0-o"),
        ("specific_k_ratio", "k_eff / (φ k_s)  (per unit mass)", "C0--s"),
        ("film_ratio", "s_eff / 2h  (convecting area)", "C2-^"),
        ("E_ratio", "E_eff / E_s", "C1-d"),
        ("fin_efficiency", "classical fin efficiency Q / Q_max", "C4:v"),
    ):
        ax.plot(rs, [getattr(r, key) for r in rows], style, ms=5, label=label)
    ax.set_xlabel("hole radius r / a")
    ax.set_ylabel("normalized value")
    ax.set_title("Why raw metrics are monotone: competing effects")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def beam_comparison_figure(ctx, path: Path):
    beam, fin, full, macro = ctx["beam"], ctx["fin"], ctx["full"], ctx["macro"]
    y = beam.height / 2
    x = np.linspace(0, beam.length, 400)
    fig = plt.figure(figsize=(13, 10), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 0.8, 0.8])

    ax = fig.add_subplot(gs[0, 0])
    for resp, label, style in ((full, "full FEM", "-"), (macro, "homogenized FEM", "--")):
        ax.plot(*resp.along_axis(resp.T, y), style, lw=2.2, label=label)
    ax.plot(x, fin.temperature(x), ":", lw=2, color="k", label="1D fin (K_eff, s_eff)")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("temperature rise T [K]")
    ax.set_title("Steady temperature along the neutral axis")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    lines = [f"{'errors vs full FEM':26s} {'full':>8s} {'macro':>8s} {'1D':>8s} {'macro%':>7s} {'1D%':>7s}"]
    for r in ctx["rows"]:
        lines.append(f"{r.quantity:26s} {r.full:8.3f} {r.macro:8.3f} {r.analytical:8.3f} {r.err_macro:+7.3f} {r.err_analytical:+7.3f}")
    ax.text(0.98, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", ha="right", family="monospace", fontsize=7.4, bbox=BOX)

    ax = fig.add_subplot(gs[0, 1])
    for resp, label, style in ((full, "full FEM", "-"), (macro, "homogenized FEM", "--")):
        xs, u = resp.along_axis(resp.u.reshape(-1, 2)[:, 0], y)
        ax.plot(xs, 1e3 * u, style, lw=2.2, label=label)
    ax.plot(x, 1e3 * fin.axial_displacement(x), ":", lw=2, color="k", label="beam theory: α_eff ∫T dx")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("axial thermal displacement u_x [µm]")
    ax.set_title("Thermomechanical response (root clamped)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.text(0.02, 0.97, "1D theory is free expansion; the clamp's Poisson\nrestraint at the root adds ~1% in both FE models",
            transform=ax.transAxes, va="top", fontsize=8, bbox=BOX)

    vmax = beam_vmax = ctx["fin"].base_temperature
    for k, (resp, title) in enumerate(((full, "full FEM (actual geometry)"), (macro, "level-set homogenized FEM"))):
        ax = fig.add_subplot(gs[1 + k, :])
        img = _nodal_image(resp.thermal, resp.T)
        h = ax.imshow(img, origin="lower", extent=(0, beam.length, 0, beam.height), cmap="inferno", vmin=0, vmax=beam_vmax, aspect="equal")
        ax.set_title(f"Temperature field: {title}, {resp.thermal.n_nodes + resp.mechanical.n_dofs:,} DOFs (thermal + mechanical)")
        ax.set_ylabel("y [mm]")
    ax.set_xlabel("x [mm]")
    fig.colorbar(h, ax=fig.axes[2:], label="T [K]", shrink=0.9)
    fig.suptitle(f"Perforated Al fin-beam, r/a = {beam.hole_radius:.2f} (optimum), 32x4 cells, root at {vmax:g} K, h = 200 W/m²K, errors vs full FEM")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def transient_figure(ctx, tr, path: Path):
    beam, fin = ctx["beam"], ctx["fin"]
    errs = transient_errors(tr, fin.base_temperature)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    ax = axes[0]
    for k, xp in enumerate(tr["probes"]):
        c = f"C{k}"
        ax.plot(tr["t"], tr["T_full"][:, k], "-", color=c, lw=2, label=f"x = {xp:g} mm full FEM")
        ax.plot(tr["t"], tr["T_macro"][:, k], "--", color=c, lw=1.6, label="homogenized FEM")
        ax.plot(tr["t"], tr["T_fin"][:, k], ":", color="k", lw=1.3, label="1D fin series" if k == 0 else None)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("T [K]")
    ax.set_title("Temperature vs time (root stepped to T_b at t = 0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    txt = "max |ΔT| / T_b over time [%]\n" + "\n".join(
        f"x={xp:4.0f}: macro {errs['T macro'][k]:.3f}  1D {errs['T 1D fin'][k]:.3f}" for k, xp in enumerate(tr["probes"])
    )
    ax.text(0.98, 0.03, txt, transform=ax.transAxes, ha="right", fontsize=8, family="monospace", bbox=BOX)
    ax.set_ylim(top=1.6 * tr["T_full"].max())

    ax = axes[1]
    ax.plot(tr["t"], 1e3 * tr["u_full"], "-", lw=2, label="full FEM")
    ax.plot(tr["t"], 1e3 * tr["u_macro"], "--", lw=2, label="homogenized FEM")
    ax.plot(tr["t"], 1e3 * tr["u_fin"], ":", color="k", lw=1.6, label="beam theory α_eff ∫T dx")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tip axial displacement [µm]")
    ax.set_title("Thermomechanical tip displacement vs time")
    ax.text(0.98, 0.03, f"max |Δu| / u_final [%]\nmacro {errs['u macro']:.3f}\n1D    {errs['u 1D fin']:.3f}",
            transform=ax.transAxes, ha="right", fontsize=8, family="monospace", bbox=BOX)
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[2]
    ax.plot(tr["t"][1:], tr["Q_full"][1:], "-", lw=2, label="full FEM")
    ax.plot(tr["t"][1:], tr["Q_macro"][1:], "--", lw=2, label="homogenized FEM")
    ax.axhline(fin.heat_input, color="k", ls=":", label="1D fin steady state")
    ax.set_yscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("heat input at root [W]")
    ax.set_title("Heat input (backward Euler, Δt = 0.02 s)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.suptitle(f"Transient thermomechanics at the optimum r/a = {beam.hole_radius:.2f}: "
                 f"D_eff = {fin.conductivity / fin.capacity:.1f} mm²/s, (ρc)_eff = {fin.capacity * 1e3:.3f} J/(cm³K)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def rve_figure(beam, hom, setup, path: Path):
    from .thermomechanics import effective_film

    tm, mm = hom.thermal_model, hom.model
    T = hom.temperatures[0]
    q = tm.centroid_flux(T)
    fig = plt.figure(figsize=(15, 11), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.1])
    a = beam.cell_size

    ax = fig.add_subplot(gs[0, 0])
    qmag = np.linalg.norm(q, axis=1) / setup.thermal.conductivity[0, 0]
    img = ax.imshow(_element_image(tm, qmag), origin="lower", extent=(0, a, 0, a), cmap="magma", vmin=0)
    m = tm.mesh
    X = m.element_centroids()
    step = max(m.nx // 16, 1)
    sel = np.flatnonzero((tm.centroid_phase == 0) & ((np.arange(m.n_elements) % m.nx) % step == step // 2)
                         & ((np.arange(m.n_elements) // m.nx) % step == step // 2))
    ax.quiver(X[sel, 0], X[sel, 1], q[sel, 0], q[sel, 1], color="cyan", scale=14 * setup.thermal.conductivity[0, 0],
              width=0.005, pivot="middle")
    ax.set_title("heat flux |q| / (k_s |G|), arrows: flux direction\nunit gradient G = (1, 0) K/mm (heat flows to -x)", fontsize=10)
    fig.colorbar(img, ax=ax, shrink=0.8)

    ax = fig.add_subplot(gs[0, 1])
    img = ax.imshow(_nodal_image(tm, T), origin="lower", extent=(0, a, 0, a), cmap="coolwarm")
    in_hole = beam.holes_level_set(m.nodes[:, 0], m.nodes[:, 1]) < 0
    Tm = np.ma.masked_where(in_hole, T).reshape(m.ny + 1, m.nx + 1)
    ax.contour(m.nodes[:, 0].reshape(m.ny + 1, m.nx + 1), m.nodes[:, 1].reshape(m.ny + 1, m.nx + 1), Tm,
               levels=15, colors="k", linewidths=0.5)
    ax.set_title("temperature T = G·x + T_per [K]\n(isotherms bend around the insulating hole)", fontsize=10)
    fig.colorbar(img, ax=ax, shrink=0.8)

    alpha = setup.thermal.expansion[0]
    strain = mm.centroid_strain(hom.thermal_displacement, np.ones(mm.mesh.n_nodes))
    for k, (comp, title) in enumerate(((0, "εxx"), (2, "γxy"))):
        ax = fig.add_subplot(gs[1, k])
        f = _element_image(mm, strain[:, comp] / alpha)
        lim = np.nanpercentile(np.abs(f), 99.5)
        img = ax.imshow(f, origin="lower", extent=(0, a, 0, a), cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(f"total strain {title} / α_s for ΔT = 1 K, macro strain held at 0\n"
                     "(free expansion would be uniform εxx = εyy = α_s)", fontsize=10)
        fig.colorbar(img, ax=ax, shrink=0.8)

    ax = fig.add_subplot(gs[:, 2])
    ax.axis("off")
    K = hom.thermal.conductivity * 1e3  # W/(m K)
    S = hom.compliance.copy()
    S[np.abs(S) < 1e-5 * np.abs(S).max()] = 0.0
    al = hom.thermal.expansion.copy()
    al[np.abs(al) < 1e-9 * np.abs(al).max()] = 0.0
    fmt = lambda M, f: "\n".join("  [" + "  ".join(f.format(v) for v in row) + " ]" for row in np.atleast_2d(M))
    s_eff = effective_film(beam, setup, hom)
    txt = (
        f"Unit cell a = {a:g} mm, hole r/a = {beam.hole_radius:.2f}\n"
        f"solid fraction φ = {hom.volume_fractions[0]:.4f}\n"
        f"hole perimeter / area = {hom.interface_density:.4f} 1/mm\n\n"
        "K_eff [W/(m·K)]\n" + fmt(K, "{:8.2f}") + f"\n  (k_s = {setup.thermal.conductivity[0, 0] * 1e3:g})\n\n"
        "α_eff [10⁻⁶ /K], Voigt [xx, yy, xy]\n" + fmt(al * 1e6, "{:7.3f}") + "\n"
        "  (= α_s: single-phase porous solid)\n\n"
        "S_eff [10⁻⁶ /MPa], Voigt [xx, yy, xy]\n" + fmt(S * 1e6, "{:9.3f}") + "\n\n"
        f"(ρc)_eff = {hom.thermal.capacity * 1e3:.4f} J/(cm³·K)\n"
        f"s_eff = 2hφ + h t P/A = {s_eff * 1e6:.1f} W/(m²K)\n"
        f"        (solid plate: {2 * setup.film * 1e6:.0f} W/(m²K))\n\n"
        f"Matrix Al: E = 70 GPa, ν = 0.33, k = 237 W/(m·K),\n"
        f"α = 23e-6 /K, ρc = 2.43 J/(cm³K); periodic BCs,\n"
        f"{mm.mesh.nx}x{mm.mesh.ny} elements, 8x8 sub-cell quadrature"
    )
    ax.text(0.0, 0.98, txt, va="top", family="monospace", fontsize=10.5, transform=ax.transAxes, bbox=BOX)
    for axx in fig.axes[:-1]:
        if axx.get_label() != "<colorbar>" and axx.get_title():
            axx.set_xlabel("x [mm]")
            axx.set_ylabel("y [mm]")
    fig.suptitle(f"Optimal level-set RVE (r/a = {beam.hole_radius:.2f}): conduction under a unit gradient, constrained thermal strain, effective tensors")
    fig.savefig(path, dpi=160)
    plt.close(fig)
