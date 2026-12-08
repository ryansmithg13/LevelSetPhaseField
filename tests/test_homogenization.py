import numpy as np
import pytest

from levelset_fe import levelset as ls
from levelset_fe.cantilever import (
    PerforatedBeam,
    build_full_model,
    build_macro_model,
    homogenize_beam_cell,
    solve_cantilever,
)
from levelset_fe.beam import CantileverBeam
from levelset_fe.homogenization import UnitCell, affine_displacement, homogenize, periodic_map
from levelset_fe.materials import ElasticTensor
from levelset_fe.mesh import rectangular_mesh

E, NU = 70e3, 0.33
ISO = ElasticTensor.isotropic_plane_stress(E, NU)


def test_periodic_map_ties_opposite_boundaries():
    m = rectangular_mesh(1.0, 1.0, 3, 2)
    T = periodic_map(m).toarray()
    assert T.shape == (m.n_dofs, 2 * 3 * 2)
    np.testing.assert_array_equal(T.sum(axis=1), 1.0)
    for i, j, mi, mj in [(3, 0, 0, 0), (0, 2, 0, 0), (3, 2, 0, 0), (1, 2, 1, 0), (3, 1, 0, 1), (2, 1, 2, 1)]:
        n, master = m.node_id(i, j), mj * 3 + mi
        assert T[2 * n, 2 * master] == 1 and T[2 * n + 1, 2 * master + 1] == 1


def test_affine_displacement_engineering_shear():
    u = affine_displacement(np.array([[2.0, 3.0]]), np.array([0.0, 0.0, 0.2]))
    np.testing.assert_allclose(u, [0.3, 0.2])


def test_homogenized_solid_cell_recovers_material():
    cell = UnitCell(size=(1.0, 2.0), materials=[ISO], phase_map=ls.constant_phase(0))
    res = homogenize(cell, n_elements=(4, 6))
    np.testing.assert_allclose(res.stiffness, ISO.stiffness, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(res.volume_fractions, [1.0])


def test_homogenized_anisotropic_solid_cell_recovers_material():
    C = np.array([[200.0, 30.0, 15.0], [30.0, 80.0, -10.0], [15.0, -10.0, 40.0]])
    t = ElasticTensor(C)
    res = homogenize(UnitCell((1.0, 1.0), [t], ls.constant_phase(0)), n_elements=(3, 3))
    np.testing.assert_allclose(res.stiffness, C, rtol=1e-10)


def exact_laminate_y(stiffnesses, fractions):
    """Exact effective stiffness of layers normal to y: eps_xx, sigma_yy, tau_xy continuous."""
    a, b = [0], [1, 2]
    A = sum(f * np.linalg.inv(C[np.ix_(b, b)]) for C, f in zip(stiffnesses, fractions))
    B = sum(f * np.linalg.solve(C[np.ix_(b, b)], C[np.ix_(b, a)]) for C, f in zip(stiffnesses, fractions))
    C_eff = np.zeros((3, 3))
    for k, eps in enumerate(np.eye(3)):
        sb = np.linalg.solve(A, eps[b] + B @ eps[a])
        sig = np.zeros(3)
        for C, f in zip(stiffnesses, fractions):
            eb = np.linalg.solve(C[np.ix_(b, b)], sb - C[np.ix_(b, a)] @ eps[a])
            sig[a] += f * (C[np.ix_(a, a)] @ eps[a] + C[np.ix_(a, b)] @ eb)
            sig[b] += f * sb
        C_eff[:, k] = sig
    return C_eff


def test_laminate_matches_exact_solution():
    """Layers normal to y. With equal Poisson ratios E_x is the Voigt and G_xy the Reuss average."""
    E1, E2, f1 = 100.0, 10.0, 0.25
    mats = [ElasticTensor.isotropic_plane_stress(E1, NU), ElasticTensor.isotropic_plane_stress(E2, NU)]
    phase = lambda x, y: np.where(y < f1, 0, 1)
    res = homogenize(UnitCell((1.0, 1.0), mats, phase), n_elements=(2, 8), element="q4", n_sub=1)
    np.testing.assert_allclose(res.stiffness, exact_laminate_y([m.stiffness for m in mats], [f1, 1 - f1]), rtol=1e-9, atol=1e-9)
    c = res.effective.engineering_constants_2d()
    G1, G2 = E1 / (2 * (1 + NU)), E2 / (2 * (1 + NU))
    assert c["E1"] == pytest.approx(f1 * E1 + (1 - f1) * E2, rel=1e-10)
    assert c["G12"] == pytest.approx(1 / (f1 / G1 + (1 - f1) / G2), rel=1e-10)
    np.testing.assert_allclose(res.volume_fractions, [f1, 1 - f1])


def test_anisotropic_laminate_matches_exact_solution():
    rng = np.random.default_rng(1)
    Cs = []
    for _ in range(2):
        A = rng.normal(size=(3, 3))
        Cs.append(A @ A.T + 3 * np.eye(3))
    phase = lambda x, y: np.where(y < 0.5, 0, 1)
    res = homogenize(UnitCell((1.0, 1.0), [ElasticTensor(C) for C in Cs], phase), n_elements=(2, 4), element="q4", n_sub=1)
    np.testing.assert_allclose(res.stiffness, exact_laminate_y(Cs, [0.5, 0.5]), rtol=1e-9, atol=1e-9)


def test_porous_cell_symmetry_volume_fraction_and_bounds():
    beam = PerforatedBeam(hole_radius=0.3)
    res = homogenize_beam_cell(beam, ISO, n_elements=24)
    C = res.stiffness
    assert res.volume_fractions[0] == pytest.approx(1 - np.pi * 0.09, rel=1e-3)
    assert C[0, 0] == pytest.approx(C[1, 1], rel=1e-8)  # square symmetry
    assert abs(C[0, 2]) < 1e-8 * C[0, 0] and abs(C[1, 2]) < 1e-8 * C[0, 0]
    assert np.all(np.linalg.eigvalsh(C) > 0)
    voigt = res.volume_fractions[0] * ISO.stiffness
    assert np.all(np.linalg.eigvalsh(voigt - C) > 0)  # strictly softer than the Voigt bound


def test_full_and_macro_models_agree_for_solid_beam():
    beam = PerforatedBeam(hole_radius=0.0, n_cells_x=8, n_cells_y=2)
    hom = homogenize_beam_cell(beam, ISO, n_elements=4)
    np.testing.assert_allclose(hom.stiffness, ISO.stiffness, rtol=1e-9, atol=1e-9 * E)
    full = solve_cantilever(build_full_model(beam, ISO, elements_per_cell=4, n_sub=1), beam.length, beam.height, 1.0)
    macro = solve_cantilever(build_macro_model(beam, hom.effective, elements_per_cell=4), beam.length, beam.height, 1.0)
    assert macro.tip_deflection == pytest.approx(full.tip_deflection, rel=1e-9)
    an = CantileverBeam.from_tensor(ISO, beam.length, beam.height, 1.0, 1.0)
    assert full.tip_deflection == pytest.approx(an.tip_deflection_timoshenko, rel=0.02)


def test_perforated_macro_tracks_full_model():
    beam = PerforatedBeam(hole_radius=0.3, n_cells_x=16, n_cells_y=4)
    hom = homogenize_beam_cell(beam, ISO, n_elements=24)
    full = solve_cantilever(build_full_model(beam, ISO, elements_per_cell=12), beam.length, beam.height, 1.0)
    macro = solve_cantilever(build_macro_model(beam, hom.effective, elements_per_cell=2), beam.length, beam.height, 1.0)
    assert macro.tip_deflection == pytest.approx(full.tip_deflection, rel=0.03)
    assert full.n_dofs > 20 * macro.n_dofs
