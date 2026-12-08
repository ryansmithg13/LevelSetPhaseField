import csv

from levelset_fe.cantilever import PerforatedBeam
from levelset_fe.comparison import Case, run


def test_driver_writes_consistent_outputs(tmp_path):
    cases = [
        Case("solid L/h=4", PerforatedBeam(hole_radius=0.0, n_cells_x=8, n_cells_y=2), 2, 2),
        Case("perforated L/h=4", PerforatedBeam(hole_radius=0.3, n_cells_x=8, n_cells_y=2), 6, 2),
    ]
    results = run(tmp_path, cases, plot=False)
    assert (tmp_path / "comparison.md").read_text().count("\n| ") == 3
    rows = list(csv.DictReader(open(tmp_path / "comparison.csv")))
    assert [r["name"] for r in rows] == [c.name for c in cases]
    solid, perf = results
    assert abs(solid.err_tip_macro_pct) < 1.0
    assert solid.tip_eb < solid.tip_timoshenko
    assert perf.porosity > 0.25 and perf.tip_full > solid.tip_full
    assert perf.peak_vm_full > perf.peak_vm_macro  # hole stress concentration is not in the macro model
