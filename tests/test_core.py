import numpy as np
import pytest

from levelset_fe import levelset as ls
from levelset_fe.beam import CantileverBeam
from levelset_fe.elements import ElementKernel, shape_functions, subcell_quadrature
from levelset_fe.materials import ElasticTensor
from levelset_fe.mesh import rectangular_mesh
from levelset_fe.model import FEModel, edge_load

E, NU = 70e3, 0.33
ISO = ElasticTensor.isotropic_plane_stress(E, NU)


# ---------------------------------------------------------------- materials
def test_plane_stress_reduction_of_3d_isotropic_matches_2d():
    np.testing.assert_allclose(ElasticTensor.isotropic_3d(E, NU).plane_stress().stiffness, ISO.stiffness, rtol=1e-12)


def test_compliance_is_inverse_and_engineering_constants():
    np.testing.assert_allclose(ISO.compliance @ ISO.stiffness, np.eye(3), atol=1e-12)
    c = ISO.engineering_constants_2d()
    assert c["E1"] == pytest.approx(E) and c["E2"] == pytest.approx(E)
    assert c["nu12"] == pytest.approx(NU)
    assert c["G12"] == pytest.approx(E / (2 * (1 + NU)))


def test_anisotropic_6x6_plane_stress_uses_compliance_subblock():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    C = A @ A.T + 6 * np.eye(6)
    t = ElasticTensor(C).plane_stress()
    idx = np.ix_([0, 1, 5], [0, 1, 5])
    np.testing.assert_allclose(t.compliance, np.linalg.inv(C)[idx], rtol=1e-10)


def test_rejects_non_symmetric_or_bad_size():
    with pytest.raises(ValueError):
        ElasticTensor(np.arange(9.0).reshape(3, 3))
    with pytest.raises(ValueError):
        ElasticTensor(np.eye(4))


# ---------------------------------------------------------------- level set
def test_levelset_signs_and_boolean_ops():
    phi = ls.difference(ls.rectangle(0, 0, 2, 1), ls.circle(1, 0.5, 0.25))
    x = np.array([0.1, 1.0, 3.0])
    y = np.array([0.1, 0.5, 0.5])
    assert list(phi(x, y) <= 0) == [True, False, False]


def test_periodic_circles_repeat():
    phi = ls.periodic_circles(1.0, 1.0, 0.3)
    np.testing.assert_allclose(phi(np.array([0.5, 3.5]), np.array([0.5, 7.5])), -0.3)


# ---------------------------------------------------------------- mesh
def test_mesh_numbering_and_connectivity():
    m = rectangular_mesh(3.0, 2.0, 3, 2)
    assert m.n_nodes == 12 and m.n_elements == 6 and m.n_dofs == 24
    assert m.node_id(2, 1) == 6
    np.testing.assert_allclose(m.nodes[m.node_id(2, 1)], [2.0, 1.0])
    e = m.element_id(1, 1)
    np.testing.assert_array_equal(m.elements[e], [5, 6, 10, 9])
    np.testing.assert_array_equal(m.element_dofs[e], [10, 11, 12, 13, 20, 21, 18, 19])
    # CCW: positive signed area for every element
    xy = m.nodes[m.elements]
    area = 0.5 * np.sum(xy[:, :, 0] * np.roll(xy[:, :, 1], -1, 1) - np.roll(xy[:, :, 0], -1, 1) * xy[:, :, 1], axis=1)
    np.testing.assert_allclose(area, 1.0)


def test_nodes_on_line_sorted():
    m = rectangular_mesh(3.0, 2.0, 3, 4)
    ids = m.nodes_on_line(0, 3.0)
    assert len(ids) == 5
    assert np.all(np.diff(m.nodes[ids, 1]) > 0)


# ---------------------------------------------------------------- elements
def test_shape_functions_partition_of_unity_and_nodal_values():
    N, dN = shape_functions([-1, 1, 1, -1, 0.3], [-1, -1, 1, 1, -0.2])
    np.testing.assert_allclose(N[:4], np.eye(4), atol=1e-15)
    np.testing.assert_allclose(N.sum(axis=1), 1.0)
    np.testing.assert_allclose(dN.sum(axis=2), 0.0, atol=1e-15)


def test_subcell_quadrature_integrates_polynomials():
    pts, w = subcell_quadrature(3, 2)
    assert w.sum() == pytest.approx(4.0)
    assert np.sum(w * pts[:, 0] ** 2 * pts[:, 1] ** 2) == pytest.approx(4.0 / 9.0)


@pytest.mark.parametrize("element", ["q4", "q4i"])
def test_element_stiffness_rigid_modes_and_symmetry(element):
    xy = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    pts, w = subcell_quadrature(1)
    k = ElementKernel.build(xy, pts, w, element)
    K, _, _ = k.operators(ISO.stiffness[None], np.zeros((1, len(w)), dtype=int))
    K = K[0]
    np.testing.assert_allclose(K, K.T, atol=1e-9 * np.abs(K).max())
    ev = np.linalg.eigvalsh(K)
    assert np.sum(ev < 1e-8 * ev.max()) == 3  # two translations + rotation only


def test_element_rejects_clockwise_nodes():
    xy = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    pts, w = subcell_quadrature(1)
    with pytest.raises(ValueError):
        ElementKernel.build(xy, pts, w, "q4")


@pytest.mark.parametrize("element", ["q4", "q4i", "hybrid"])
def test_patch_test_constant_strain(element):
    """Affine boundary displacement reproduces a uniform stress on a distorted-free patch."""
    m = rectangular_mesh(2.0, 1.0, 4, 3)
    model = FEModel(m, [ISO], ls.constant_phase(0), element=element)
    eps = np.array([1e-3, -4e-4, 6e-4])
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    u_exact = np.empty(m.n_dofs)
    u_exact[0::2] = eps[0] * x + 0.5 * eps[2] * y
    u_exact[1::2] = 0.5 * eps[2] * x + eps[1] * y
    bnd = m.nodes_where(lambda x, y: (x < 1e-9) | (x > 2 - 1e-9) | (y < 1e-9) | (y > 1 - 1e-9))
    fixed = np.concatenate([2 * bnd, 2 * bnd + 1])
    sol = model.solve(np.zeros(m.n_dofs), fixed, u_exact[fixed])
    np.testing.assert_allclose(sol.u, u_exact, atol=1e-12)
    np.testing.assert_allclose(model.centroid_stress(sol.u), np.tile(ISO.stiffness @ eps, (m.n_elements, 1)), rtol=1e-9)
    np.testing.assert_allclose(
        model.region_average_stress(sol.u, lambda x, y: x > 0), ISO.stiffness @ eps, rtol=1e-9
    )


# ---------------------------------------------------------------- assembly / BCs / loads
def test_global_stiffness_symmetric_with_translation_nullspace():
    m = rectangular_mesh(2.0, 1.0, 5, 3)
    K = FEModel(m, [ISO], ls.constant_phase(0)).stiffness()
    assert abs(K - K.T).max() < 1e-9 * abs(K).max()
    tx = np.zeros(m.n_dofs)
    tx[0::2] = 1.0
    assert np.abs(K @ tx).max() < 1e-8 * abs(K).max()


def test_edge_load_resultant_and_reactions_balance():
    m = rectangular_mesh(4.0, 1.0, 8, 4)
    model = FEModel(m, [ISO], ls.constant_phase(0), thickness=2.0)
    tip = m.nodes_on_line(0, 4.0)
    f = edge_load(m, tip, lambda x, y: (0.0, -1.5 * 3.0 / (2.0 * 1.0) * (1 - (2 * y - 1) ** 2)), thickness=2.0)
    assert f[1::2].sum() == pytest.approx(-3.0)
    clamp = m.nodes_on_line(0, 0.0)
    sol = model.solve(f, np.concatenate([2 * clamp, 2 * clamp + 1]))
    assert sol.reactions[1::2].sum() == pytest.approx(3.0)
    assert sol.reactions[0::2].sum() == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(sol.u[2 * clamp], 0) and np.allclose(sol.u[2 * clamp + 1], 0)


def _pure_bending_tip(element):
    L, h, M = 10.0, 1.0, 1.0
    m = rectangular_mesh(L, h, 5, 1)
    model = FEModel(m, [ISO], ls.constant_phase(0), element=element)
    I = h**3 / 12
    # sigma_xx = M y / I (top fibre in tension) -> hogging curvature, beam bends down
    f = edge_load(m, m.nodes_on_line(0, L), lambda x, y: (M * (y - h / 2) / I, 0.0))
    clamp = m.nodes_on_line(0, 0.0)
    fixed = np.concatenate([2 * clamp, [2 * clamp[0] + 1]])  # u = 0 on x = 0, v = 0 at one node
    sol = model.solve(f, fixed)
    v_tip = sol.u[2 * m.nodes_on_line(0, L) + 1].mean()
    return v_tip, -M * L**2 / (2 * E * I)


def test_q4i_exact_in_pure_bending_on_one_element_row():
    v, exact = _pure_bending_tip("q4i")
    assert v == pytest.approx(exact, rel=1e-9)


def test_q4_shear_locks_in_pure_bending():
    v, exact = _pure_bending_tip("q4")
    assert abs(v) < 0.5 * abs(exact)


# ---------------------------------------------------------------- analytical beam
def test_cantilever_formulas():
    b = CantileverBeam(length=10.0, height=1.0, thickness=1.0, load=2.0, E=100.0, G=40.0)
    assert b.second_moment == pytest.approx(1 / 12)
    assert b.tip_deflection_euler_bernoulli == pytest.approx(2 * 1000 / (3 * 100 / 12))
    assert b.tip_deflection_timoshenko - b.tip_deflection_euler_bernoulli == pytest.approx(2 * 10 / (5 / 6 * 40 * 1))
    assert b.bending_stress(0.0, 0.5) == pytest.approx(2 * 10 * 0.5 * 12)
    assert b.deflection_euler_bernoulli(b.length) == pytest.approx(b.tip_deflection_euler_bernoulli)
