import numpy as np
import pytest

from levelset_fe import levelset as ls
from levelset_fe.cantilever import PerforatedBeam
from levelset_fe.homogenization import UnitCell, homogenize, periodic_map
from levelset_fe.materials import ElasticTensor
from levelset_fe.mesh import rectangular_mesh
from levelset_fe.model import FEModel
from levelset_fe.thermal import ThermalModel, ThermalProperties, interface_segments
from levelset_fe.thermomechanics import BeamThermoModel, FinBeam, ThermalSetup, analytical_fin, homogenize_thermomechanical

ISO = ElasticTensor.isotropic_plane_stress(70e3, 0.33)
AL = ThermalProperties.isotropic(k=0.237, capacity=2.43e-3, alpha=23e-6)
SETUP = ThermalSetup(ISO, AL, film=2e-4, base_temperature=100.0)


# ---------------------------------------------------------------- properties
def test_thermal_properties_shapes():
    assert AL.expansion.tolist() == [23e-6, 23e-6, 0.0]
    t3 = ThermalProperties.isotropic(1.0, alpha=2.0, dim=3)
    assert t3.expansion.tolist() == [2, 2, 2, 0, 0, 0] and t3.in_plane_conductivity.shape == (2, 2)
    with pytest.raises(ValueError):
        ThermalProperties(np.array([[1.0, 2.0], [0.0, 1.0]]))


# ---------------------------------------------------------------- conduction
def test_constant_temperature_has_no_flux_and_linear_patch_is_exact():
    m = rectangular_mesh(2.0, 1.0, 5, 4)
    tm = ThermalModel(m, [ThermalProperties(np.array([[2.0, 0.5], [0.5, 1.0]]))], ls.constant_phase(0), thickness=0.5)
    A = tm.conductance()
    assert np.abs(A @ np.ones(m.n_nodes)).max() < 1e-12
    x, y = m.nodes.T
    exact = 3.0 * x - 2.0 * y + 1.0
    bnd = m.nodes_where(lambda x, y: (x < 1e-9) | (x > 2 - 1e-9) | (y < 1e-9) | (y > 1 - 1e-9))
    sol = tm.steady(bnd, exact[bnd])
    np.testing.assert_allclose(sol.T, exact, atol=1e-12)
    q = -np.array([[2.0, 0.5], [0.5, 1.0]]) @ np.array([3.0, -2.0])
    np.testing.assert_allclose(tm.centroid_flux(sol.T), np.tile(q, (m.n_elements, 1)), rtol=1e-10)
    assert sol.heat_input(bnd) == pytest.approx(0.0, abs=1e-10)  # no sources: in = out


def test_bar_conduction_heat_flow():
    L, H, t, k = 4.0, 1.0, 2.0, 3.0
    m = rectangular_mesh(L, H, 8, 2)
    tm = ThermalModel(m, [ThermalProperties.isotropic(k)], ls.constant_phase(0), thickness=t)
    hot, cold = m.nodes_on_line(0, 0.0), m.nodes_on_line(0, L)
    sol = tm.steady(np.r_[hot, cold], np.r_[np.full(len(hot), 10.0), np.zeros(len(cold))])
    assert sol.heat_input(hot) == pytest.approx(k * H * t * 10.0 / L)


def test_solid_fin_matches_analytical_tanh_solution():
    beam = PerforatedBeam(hole_radius=0.0, n_cells_x=16, n_cells_y=2)
    hom = homogenize_thermomechanical(beam, SETUP, 4)
    fin = analytical_fin(beam, SETUP, hom)
    resp = BeamThermoModel.full(beam, SETUP, elements_per_cell=4, n_sub=1).steady()
    assert resp.heat_input == pytest.approx(fin.heat_input, rel=2e-3)
    assert resp.tip_temperature == pytest.approx(float(fin.temperature(beam.length)), rel=2e-3)
    assert resp.tip_axial_displacement == pytest.approx(float(fin.axial_displacement(beam.length)), rel=0.03)
    assert abs(resp.tip_deflection) < 1e-6 * resp.tip_axial_displacement


def test_transient_converges_to_steady_and_matches_series():
    beam = PerforatedBeam(hole_radius=0.0, n_cells_x=16, n_cells_y=1)
    hom = homogenize_thermomechanical(beam, SETUP, 2)
    fin = analytical_fin(beam, SETUP, hom)
    model = BeamThermoModel.macro(beam, SETUP, hom, elements_per_cell=2)
    hist, u_tip = model.transient(t_end=40.0, dt=0.02, save_every=50)
    steady = model.steady()
    np.testing.assert_allclose(hist.T[-1], steady.T, rtol=1e-3)
    assert u_tip[-1] == pytest.approx(steady.tip_axial_displacement, rel=1e-3)
    ids = model.thermal.mesh.nodes_on_line(1, 0.0)
    x = model.thermal.mesh.nodes[ids, 0]
    i = np.searchsorted(hist.times, 2.0)
    series = fin.temperature_transient(x, hist.times[i : i + 1])[0]
    assert np.abs(hist.T[i][ids] - series).max() < 0.01 * SETUP.base_temperature
    assert hist.T[0].max() == 0.0  # initial state saved before the boundary step


def test_fin_series_initial_and_final_states():
    fin = FinBeam(10.0, 1.0, 1.0, 0.2, 1e-3, capacity=2e-3, expansion=1e-5, base_temperature=50.0)
    x = np.linspace(0.5, 10.0, 7)
    assert np.abs(fin.temperature_transient(x, [0.0], n_modes=4000)).max() < 0.5
    np.testing.assert_allclose(fin.temperature_transient(x, [1e4])[0], fin.temperature(x), rtol=1e-9)
    assert fin.tip_displacement_transient([1e4])[0] == pytest.approx(float(fin.axial_displacement(10.0)))


# ---------------------------------------------------------------- interface measure
def test_interface_perimeter_of_circle():
    m = rectangular_mesh(1.0, 1.0, 16, 16)
    _, _, length = interface_segments(ls.circle(0.5, 0.5, 0.3), m.nodes[m.elements], n_sub=8)
    assert length.sum() == pytest.approx(2 * np.pi * 0.3, rel=1e-4)


# ---------------------------------------------------------------- thermomechanical FE
@pytest.mark.parametrize("element", ["q4", "q4i", "hybrid"])
def test_free_thermal_expansion_is_stress_free(element):
    m = rectangular_mesh(2.0, 1.0, 4, 3)
    model = FEModel(m, [ISO], ls.constant_phase(0), element=element, expansions=[AL.expansion])
    dT = np.full(m.n_nodes, 10.0)
    n0 = m.node_id(0, 0)
    sol = model.solve(model.thermal_load(dT), [2 * n0, 2 * n0 + 1, 2 * m.node_id(4, 0) + 1])
    x, y = m.nodes.T
    np.testing.assert_allclose(sol.u[0::2], 23e-5 * x, atol=1e-12)
    np.testing.assert_allclose(sol.u[1::2], 23e-5 * y, atol=1e-12)
    assert np.abs(model.centroid_stress(sol.u, dT)).max() < 1e-8
    np.testing.assert_allclose(model.centroid_strain(sol.u, dT)[:, :2], 23e-5, rtol=1e-9)


def test_fully_constrained_heating_gives_biaxial_stress():
    m = rectangular_mesh(1.0, 1.0, 2, 2)
    model = FEModel(m, [ISO], ls.constant_phase(0), expansions=[AL.expansion])
    dT = np.full(m.n_nodes, 5.0)
    sol = model.solve(model.thermal_load(dT), np.arange(m.n_dofs))
    expected = -70e3 * 23e-6 * 5.0 / (1 - 0.33)
    np.testing.assert_allclose(model.centroid_stress(sol.u, dT)[:, :2], expected, rtol=1e-10)
    np.testing.assert_allclose(model.region_average_stress(sol.u, lambda x, y: x > 0, dT)[:2], expected, rtol=1e-10)


def test_six_component_expansion_is_reduced_in_plane():
    m = rectangular_mesh(1.0, 1.0, 1, 1)
    a6 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) * 1e-6
    model = FEModel(m, [ISO], ls.constant_phase(0), expansions=[a6])
    np.testing.assert_allclose(model.expansions[0], [1e-6, 2e-6, 6e-6])


# ---------------------------------------------------------------- thermal homogenization
def test_scalar_periodic_map():
    m = rectangular_mesh(1.0, 1.0, 3, 2)
    P = periodic_map(m, dofs_per_node=1).toarray()
    assert P.shape == (m.n_nodes, 6)
    assert P[m.node_id(3, 2), 0] == 1 and P[m.node_id(1, 2), 1] == 1


def test_homogenized_solid_cell_thermal():
    k = np.array([[2.0, 0.3], [0.3, 1.0]])
    cell = UnitCell((1.0, 1.0), [ISO], ls.constant_phase(0), thermal=[ThermalProperties(k, 4.0, [1e-5, 2e-5, 3e-6])])
    res = homogenize(cell, n_elements=(3, 3), n_sub=1)
    np.testing.assert_allclose(res.thermal.conductivity, k, rtol=1e-10)
    np.testing.assert_allclose(res.thermal.expansion, [1e-5, 2e-5, 3e-6], rtol=1e-8, atol=1e-15)
    assert res.thermal.capacity == pytest.approx(4.0)


def test_laminate_conductivity_and_levin_expansion_exact():
    s2 = ElasticTensor.isotropic_plane_stress(10e3, 0.2)
    t2 = ThermalProperties.isotropic(0.05, 1e-3, 5e-6)
    cell = UnitCell((1.0, 1.0), [ISO, s2], lambda x, y: np.where(y < 0.25, 0, 1), thermal=[AL, t2])
    res = homogenize(cell, n_elements=(2, 8), element="q4", n_sub=1)
    K = res.thermal.conductivity
    assert K[0, 0] == pytest.approx(0.25 * 0.237 + 0.75 * 0.05, rel=1e-10)  # parallel
    assert K[1, 1] == pytest.approx(1 / (0.25 / 0.237 + 0.75 / 0.05), rel=1e-10)  # series
    assert res.thermal.capacity == pytest.approx(0.25 * 2.43e-3 + 0.75 * 1e-3)
    S1, S2 = ISO.compliance, s2.compliance
    levin = AL.expansion + (res.compliance - S1) @ np.linalg.solve(S2 - S1, t2.expansion - AL.expansion)
    np.testing.assert_allclose(res.thermal.expansion, levin, rtol=1e-8, atol=1e-14)


def test_porous_cell_thermal_properties():
    beam = PerforatedBeam(hole_radius=0.3)
    res = homogenize_thermomechanical(beam, SETUP, 32)
    phi = res.volume_fractions[0]
    p = 1 - phi
    k = res.thermal.conductivity / 0.237
    assert k[0, 0] == pytest.approx(k[1, 1], rel=1e-8) and abs(k[0, 1]) < 1e-8
    assert k[0, 0] == pytest.approx((1 - p) / (1 + p), rel=0.01)  # Maxwell-Garnett / Rayleigh, square array
    assert k[0, 0] < phi  # below the parallel (Voigt) bound
    np.testing.assert_allclose(res.thermal.expansion[:2], 23e-6, rtol=1e-6)  # single phase: alpha_eff = alpha
    assert res.thermal.capacity == pytest.approx(phi * 2.43e-3, rel=1e-4)
    assert res.interface_density == pytest.approx(2 * np.pi * 0.3, rel=1e-4)


def test_perforated_fin_macro_and_1d_track_full_model():
    beam = PerforatedBeam(hole_radius=0.2, n_cells_x=16, n_cells_y=2)
    hom = homogenize_thermomechanical(beam, SETUP, 32)
    full = BeamThermoModel.full(beam, SETUP, elements_per_cell=12).steady()
    macro = BeamThermoModel.macro(beam, SETUP, hom).steady()
    fin = analytical_fin(beam, SETUP, hom)
    assert macro.heat_input == pytest.approx(full.heat_input, rel=5e-3)
    assert fin.heat_input == pytest.approx(full.heat_input, rel=5e-3)
    assert macro.tip_axial_displacement == pytest.approx(full.tip_axial_displacement, rel=5e-3)
