import numpy as np
import pytest

from levelset_fe.hex import (HexKernel, LevelSetHexModel, box_mesh, homogeneous_element, homogenize_3d,
                             periodic_reduction, solve, strain_tensor)
from levelset_fe.materials import ElasticTensor
from levelset_fe.rve3d import GEOMETRIES, RVE, Geometry, build_library, load_catalog, save_catalog
from levelset_fe.selection import Cantilever3D, beam_theory, full_solve, local_energies, macro_solve, select

AL = ElasticTensor.isotropic_3d(70e3, 0.33)
GEOM = {g.name: g for g in GEOMETRIES}
NO_HOLE = lambda X: np.zeros(len(X), dtype=bool)


def solid_rve(i=0):
    return RVE(i, "solid", "", 0, [[1, 0, 0]], 0.0, 1.0, 1.0, AL.compliance.tolist())


# ---------------------------------------------------------------- hex elements
def test_box_mesh_numbering():
    m = box_mesh((3, 2, 2), (3.0, 2.0, 1.0), origin=(1.0, 0.0, 0.0))
    assert m.n_nodes == 4 * 3 * 3 and m.n_elements == 12
    np.testing.assert_allclose(m.nodes[1 + 4 * (1 + 3 * 2)], [2.0, 1.0, 1.0])
    e = m.nodes[m.elements[0]]
    np.testing.assert_allclose(e[6] - e[0], m.spacing)
    assert len(m.nodes_on_plane(0, 4.0)) == 9


@pytest.mark.parametrize("which", [0, 1])
def test_rigid_modes_and_patch_test(which):
    K_e = homogeneous_element((0.5, 1.0, 2.0), AL.stiffness)[which]
    one = box_mesh((1, 1, 1), (0.5, 1.0, 2.0))
    x = one.nodes[one.elements[0]]
    rigid = [np.tile(np.eye(3)[d], 8) for d in range(3)] + [np.column_stack([-x[:, 1], x[:, 0], 0 * x[:, 0]]).ravel()]
    for r in rigid:
        assert np.abs(K_e @ r).max() < 1e-8 * np.abs(K_e).max()
    m = box_mesh((3, 2, 2), (1.5, 1.0, 2.0))
    model = LevelSetHexModel.build(m, AL.stiffness, NO_HOLE)
    E = np.array([1e-3, -2e-4, 5e-4, 3e-4, -1e-4, 2e-4])
    exact = (m.nodes @ strain_tensor(E).T).ravel()
    bnd = np.flatnonzero((m.nodes.min(axis=1) < 1e-9) | (np.abs(m.nodes - [1.5, 1.0, 2.0]).min(axis=1) < 1e-9))
    dofs = (3 * bnd[:, None] + np.arange(3)).ravel()
    u = solve(model.K, np.zeros(m.n_dofs), dofs, exact[dofs])
    np.testing.assert_allclose(u, exact, atol=1e-12)
    np.testing.assert_allclose(model.centroid_strain(u), np.tile(E, (m.n_elements, 1)), atol=1e-12)


def test_incompatible_modes_bend_exactly():
    """One H8i element through the depth reproduces pure bending: the tip rotation under end moments."""
    L, h = 4.0, 1.0
    D = ElasticTensor.isotropic_3d(1.0, 0.0).stiffness
    m = box_mesh((4, 1, 1), (L, h, 1.0))
    K = LevelSetHexModel.build(m, D, NO_HOLE).K
    f = np.zeros(m.n_dofs)
    tip = m.nodes_on_plane(0, L)
    f[3 * tip] = np.where(m.nodes[tip, 1] > 0.5, 1.0, -1.0) / 2.0  # couple M = 1 * h about z
    root = m.nodes_on_plane(0, 0.0)
    fixed = np.r_[3 * root, 3 * root[m.nodes[root, 1] < 0.5] + 1, 3 * root[(m.nodes[root, 1] < 0.5) & (m.nodes[root, 2] < 0.5)] + 2]
    u = solve(K, f, fixed)
    v_tip = abs(u[3 * tip + 1].mean())
    assert v_tip == pytest.approx(1.0 * L**2 / (2 * 1.0 * h**3 / 12), rel=1e-8)


# ---------------------------------------------------------------- 3D homogenization
def test_solid_cell_and_prismatic_hole_axial_modulus_exact():
    h = homogenize_3d(NO_HOLE, AL.stiffness, n=3)
    np.testing.assert_allclose(h.stiffness, AL.stiffness, rtol=1e-10, atol=1e-6)
    z = GEOM["Z"]
    h = homogenize_3d(z.hole(0.3), AL.stiffness, n=8)
    assert 1.0 / h.compliance[2, 2] == pytest.approx(h.solid_fraction * 70e3, rel=1e-5)  # uniaxial along the holes


def test_orientation_symmetries():
    S = {k: homogenize_3d(GEOM[k].hole(0.3), AL.stiffness, n=8).compliance for k in ("X", "Z")}
    perm = [2, 1, 0, 5, 4, 3]  # x <-> z swaps xx/zz and yz/xy
    np.testing.assert_allclose(S["X"], S["Z"][np.ix_(perm, perm)], rtol=1e-8, atol=1e-12)
    d = homogenize_3d(GEOM["D[110]"].hole(0.25), AL.stiffness, n=8).compliance
    assert d[0, 0] == pytest.approx(d[1, 1], rel=1e-8)
    assert abs(d[0, 5]) > 0.02 * d[0, 0]  # inclined cylinder couples normal and shear
    assert d[0, 5] == pytest.approx(d[1, 5], rel=1e-6)


def test_periodic_level_set_and_radius_calibration():
    g = GEOM["<111>x4"]
    X = np.random.default_rng(0).random((200, 3))
    for s in np.eye(3):
        np.testing.assert_allclose(g.level_set(X + s, 0.1), g.level_set(X, 0.1), atol=1e-12)
    r = g.radius_for(0.7)
    assert g.solid_fraction(r) == pytest.approx(0.7, abs=1e-3)
    P = periodic_reduction(box_mesh((2, 2, 2), (1, 1, 1)))
    assert P.shape == (81, 24) and np.allclose(P.sum(axis=1), 1)


def test_library_catalog_roundtrip(tmp_path):
    lib = build_library(AL, (GEOM["X"], GEOM["XYZ"]), (0.8,), n=6, verbose=False)
    assert [r.id for r in lib] == [1, 2] and all(abs(r.solid_fraction - 0.8) < 0.02 for r in lib)
    save_catalog(lib, tmp_path, AL)
    back = load_catalog(tmp_path / "catalog.json")
    np.testing.assert_allclose(back[1].S, lib[1].S)
    assert (tmp_path / "catalog.csv").read_text().count("\n") == 3 and "XYZ" in (tmp_path / "catalog.md").read_text()


# ---------------------------------------------------------------- beam, selection
def test_solid_beam_full_equals_macro_and_beam_theory():
    beam = Cantilever3D((6, 2, 1))
    lib = {0: solid_rve()}
    a = np.zeros(beam.n_total, int)
    m = macro_solve(beam, lib, a, per_cell=2)
    f = full_solve(beam, lib, a, AL, per_cell=2)
    assert f.tip_deflection == pytest.approx(m.tip_deflection, rel=1e-6)
    assert m.compliance == pytest.approx(beam.load * m.tip_deflection, rel=1e-10)
    t = beam_theory(beam, lib, a)
    E, G, I, A, L = 70e3, 70e3 / 2.66, 1 * 2.0**3 / 12, 2.0, 6.0
    assert t.euler_bernoulli == pytest.approx(L**3 / (3 * E * I))
    assert t.timoshenko == pytest.approx(L**3 / (3 * E * I) + L / (5 / 6 * G * A))
    assert m.tip_deflection == pytest.approx(t.timoshenko, rel=0.05)  # L/H = 3, clamped
    x, veb, vt = t.profile()
    assert veb[-1] == pytest.approx(t.euler_bernoulli, rel=1e-4) and vt[-1] == pytest.approx(t.timoshenko, rel=1e-4)


def test_selection_prefers_axial_cells_in_fibres_and_needs_mass_rule():
    S_s = AL.compliance
    axial = S_s.copy(); axial[0, 0] *= 0.5  # stiff along x
    shear = S_s.copy(); shear[5, 5] *= 0.5  # stiff in xy shear
    dense = 0.3 * S_s
    lib = {1: RVE(1, "axial", "", 1, [], 0, 0.5, 0.5, axial.tolist()), 2: RVE(2, "shear", "", 1, [], 0, 0.5, 0.5, shear.tolist()),
           3: RVE(3, "dense", "", 1, [], 0, 0.8, 0.8, dense.tolist())}
    sig = np.array([[1.0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1.0]])
    E = local_energies(sig, [lib[1], lib[2]])
    assert E[0].argmin() == 0 and E[1].argmin() == 1
    np.testing.assert_allclose(E[0, 0], axial[0, 0])
    beam = Cantilever3D((6, 3, 1))
    h = select(beam, lib, [1, 2], 1, per_cell=2, verbose=False)
    A = np.asarray(h.final).reshape(3, 6)
    assert h.converged and (A[[0, 2], :4] == 1).all() and (A[1] == 2).all()
    assert h.compliance[-1] < h.compliance[0]
    assert set(select(beam, lib, [1, 2, 3], 1, per_cell=2, verbose=False).final) == {3}  # no mass rule: densest everywhere
