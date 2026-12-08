import numpy as np
import pytest

from levelset_fe import levelset as ls
from levelset_fe.cantilever import PerforatedBeam
from levelset_fe.homogenization import UnitCell, homogenize
from levelset_fe.insulation import ConductingBar, InsulationModel, analytical_bar, homogenize_insulation
from levelset_fe.insulation_study import cell_properties
from levelset_fe.materials import ElasticTensor
from levelset_fe.mesh import cell_graded_coordinates, rectangular_mesh, tensor_mesh
from levelset_fe.thermal import ThermalModel, ThermalProperties
from levelset_fe.thermomechanics import ThermalSetup

ISO = ElasticTensor.isotropic_plane_stress(70e3, 0.33)
AL = ThermalProperties.isotropic(k=0.237, capacity=2.43e-3, alpha=23e-6)
SETUP = ThermalSetup(ISO, AL, film=2e-4, base_temperature=100.0)


# ---------------------------------------------------------------- graded meshes
def test_cell_graded_coordinates():
    x = cell_graded_coordinates(3, 2.0, 8, grading=0.9, origin=1.0)
    assert len(x) == 25 and x[0] == 1.0 and x[-1] == pytest.approx(7.0)
    assert np.all(np.diff(x) > 0)
    np.testing.assert_allclose(x[::8], [1.0, 3.0, 5.0, 7.0])  # cell edges are nodes
    np.testing.assert_allclose(np.diff(x)[:8], np.diff(x)[8:16])  # same grading in every cell
    d = np.diff(x)[:8]
    assert d[0] < 2.0 / 8 < d[3] and d[0] == pytest.approx(d[-1])  # clustered at both cell edges
    np.testing.assert_allclose(cell_graded_coordinates(2, 1.0, 4), np.linspace(0, 2, 9))


def test_tensor_mesh_matches_rectangular_mesh_and_validates():
    a = rectangular_mesh(2.0, 1.0, 4, 3, origin=(1.0, -1.0))
    b = tensor_mesh(np.linspace(1, 3, 5), np.linspace(-1, 0, 4))
    np.testing.assert_allclose(a.nodes, b.nodes)
    np.testing.assert_array_equal(a.elements, b.elements)
    with pytest.raises(ValueError):
        tensor_mesh(np.array([0.0, 1.0, 1.0]), np.array([0.0, 1.0]))


def test_graded_homogenization_solid_exact_and_porous_consistent():
    solid = homogenize(UnitCell((1.0, 1.0), [ISO], ls.constant_phase(0)), (6, 6), grading=0.9)
    np.testing.assert_allclose(solid.effective.stiffness, ISO.stiffness, rtol=1e-10, atol=1e-6)
    beam = PerforatedBeam(hole_radius=0.4, n_cells_x=1, n_cells_y=1)
    E = [homogenize_insulation(beam, SETUP, 32, g).effective.engineering_constants_2d()["E1"] for g in (0.0, 0.9)]
    assert E[1] == pytest.approx(E[0], rel=0.01)


def test_thin_ligament_properties_monotone_and_shear_drops_first():
    props = [cell_properties(r, SETUP, n_elements=24) for r in (0.2, 0.4, 0.48)]
    for key in ("E_ratio", "G_ratio", "k_ratio", "solid_fraction"):
        vals = [getattr(p, key) for p in props]
        assert vals[0] > vals[1] > vals[2]
    assert props[-1].G_ratio < 0.05 < props[-1].E_ratio
    assert props[-1].alpha_ratio == pytest.approx(1.0, abs=1e-6)  # single-phase porous: alpha_eff = alpha_s


# ---------------------------------------------------------------- 1D bar
BAR = ConductingBar(length=10.0, height=2.0, thickness=1.0, conductivity=0.2, capacity=2e-3, expansion=1e-5, hot_temperature=50.0)


def test_bar_steady_and_series_limits():
    x = np.linspace(0, 10, 11)
    assert BAR.heat_flow == pytest.approx(0.2 * 2.0 * 50.0 / 10.0)
    np.testing.assert_allclose(BAR.temperature_transient(x, [1e3])[0], BAR.temperature(x), atol=1e-9)
    assert np.abs(BAR.temperature_transient(x[1:-1], [1e-9])).max() < 0.5  # interior still at ambient
    q_in, q_out = BAR.heat_transient([1e-3, 1e3])
    assert q_in[0] > 10 * BAR.heat_flow and q_out[0] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose([q_in[1], q_out[1]], BAR.heat_flow)
    assert BAR.axial_displacement(10.0) == pytest.approx(1e-5 * 50.0 * 5.0)


def test_bar_tip_displacement_series_is_integral_of_temperature():
    t = np.array([0.5, 2.0, 20.0])
    x = np.linspace(0, 10, 4001)
    T = BAR.temperature_transient(x, t)
    integral = BAR.expansion * np.trapezoid(T, x, axis=1)
    np.testing.assert_allclose(BAR.tip_displacement_transient(t), integral, rtol=1e-5)


# ---------------------------------------------------------------- FE bar models
def test_solid_insulation_model_exact_steady():
    beam = PerforatedBeam(hole_radius=0.0, n_cells_x=6, n_cells_y=2)
    m = InsulationModel.full(beam, SETUP, elements_per_cell=3)
    res = m.steady()
    Q = beam.thickness * beam.height * 0.237 * 100.0 / beam.length
    assert res.heat_in == pytest.approx(Q, rel=1e-10) and res.heat_out == pytest.approx(Q, rel=1e-10)
    np.testing.assert_allclose(res.T, 100.0 * (1 - m.thermal.mesh.nodes[:, 0] / beam.length), atol=1e-9)
    assert res.mid_temperature == pytest.approx(50.0)
    # free expansion apart from the clamp's Poisson restraint at the hot end
    assert res.tip_axial_displacement == pytest.approx(23e-6 * 100.0 * beam.length / 2, rel=0.05)  # L/H = 3
    assert abs(res.tip_deflection) < 1e-12


def test_transient_group_heat_matches_series_and_total():
    beam = PerforatedBeam(hole_radius=0.0, n_cells_x=8, n_cells_y=1)
    m = InsulationModel.full(beam, SETUP, elements_per_cell=4, grading=0.0, mechanics=False)
    hist, _ = m.transient(t_end=0.4, dt=0.001, save_every=50)
    np.testing.assert_allclose(hist.group_heat.sum(axis=1), hist.heat_input, rtol=1e-12, atol=1e-14)
    bar = ConductingBar(beam.length, beam.height, beam.thickness, 0.237, 2.43e-3, 23e-6, 100.0)
    q_in, q_out = bar.heat_transient(hist.times[1:])
    np.testing.assert_allclose(-hist.group_heat[1:, 1], q_out, atol=0.01 * bar.heat_flow)
    np.testing.assert_allclose(hist.group_heat[-2:, 0], q_in[-2:], rtol=0.01)
    ids = m.thermal.mesh.nodes_on_line(1, 0.0)
    x = m.thermal.mesh.nodes[ids, 0]
    np.testing.assert_allclose(hist.T[-1][ids], bar.temperature_transient(x, [hist.times[-1]])[0], atol=0.5)


def test_full_beam_equals_homogenized_when_meshes_match():
    """End planes on cell boundaries + mirror-symmetric cells: the periodic cell field solves the
    beam exactly, so Q_full = k_eff t H T_h / L whenever the per-cell meshes coincide."""
    beam = PerforatedBeam(hole_radius=0.35, n_cells_x=4, n_cells_y=1)
    hom = homogenize_insulation(beam, SETUP, 16, grading=0.9)
    full = InsulationModel.full(beam, SETUP, elements_per_cell=16, grading=0.9, mechanics=False).steady()
    macro = InsulationModel.macro(beam, SETUP, hom).steady()
    assert full.heat_in == pytest.approx(analytical_bar(beam, SETUP, hom).heat_flow, rel=1e-8)
    assert macro.heat_in == pytest.approx(full.heat_in, rel=1e-8)
    assert full.heat_out == pytest.approx(full.heat_in, rel=1e-8)
