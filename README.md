# LevelSetPhaseField

A finite element based level set theory to generalize microstructural property
matrices (Nye matrix).

A low-level geometric element (unit cell) is described by a level set, solved
with periodic boundary conditions and homogenized into an effective Voigt
stiffness/compliance. That tensor then fills a high-level, coarse finite
element model of the structure, whose outer shape is itself a level set.

## Layout

| Module | Role |
|---|---|
| `levelset_fe/materials.py` | `ElasticTensor`: Voigt stiffness/compliance, 3x3 (plane stress) or 6x6 (Nye), exact plane-stress reduction of 6x6 tensors |
| `levelset_fe/levelset.py` | Signed level sets (`phi < 0` inside), boolean ops, phase maps `(x, y) -> phase index` |
| `levelset_fe/mesh.py` | Structured Q4 meshes (uniform, or graded per cell via `tensor_mesh`), documented 0-based node/element/DOF numbering |
| `levelset_fe/elements.py` | Q4 and Q4 + incompatible modes (QM6) kernels with sub-cell (finite-cell) level-set quadrature |
| `levelset_fe/model.py` | `FEModel`: assembly, Dirichlet BCs, consistent edge loads, stress recovery and cell averaging |
| `levelset_fe/homogenization.py` | Periodic unit-cell homogenization (Hill-Mandel energy average) |
| `levelset_fe/beam.py` | Euler-Bernoulli and Timoshenko cantilever solutions |
| `levelset_fe/cantilever.py` | Perforated-beam geometry, full-geometry and homogenized (macro) cantilever models |
| `levelset_fe/comparison.py`, `run_comparison.py` | Driver comparing full FE, macro FE and beam theory |
| `levelset_fe/hex.py` | 3D H8 / H8 + incompatible-mode elements, level-set sub-cell quadrature, 6x6 periodic homogenization |
| `levelset_fe/rve3d.py` | 3D RVE library: periodic cylindrical cutouts, mass-matched radii, numbered catalog |
| `levelset_fe/selection.py`, `run_rve_selection.py` | Stress-driven RVE selection for a 3D cantilever; full FE vs macro FE vs beam theory |

Conventions: strains use engineering shear (`[xx, yy, xy]` in 2D, Nye order
`[xx, yy, zz, yz, xz, xy]` in 3D). Node `(i, j)` has id `j*(nx+1)+i`, and node
`n` owns DOFs `2n` (u_x) and `2n+1` (u_y). Element connectivity is
counter-clockwise.

## Usage

```bash
pip install -r requirements.txt
python -m pytest            # unit tests
python run_comparison.py    # ~1 min, writes results/comparison.{md,csv} and plots
python run_comparison.py --quick --out /tmp/quick   # smoke run
python scripts/make_figures.py --out results   # beam response + RVE strain/compliance figures
```

## Comparison study

Cantilever, clamped at `x = 0` and loaded by a parabolic shear traction
(resultant `P`) at `x = L`. The microstructure is a square lattice of unit cells
(side `a = 1`) with centred circular holes of radius `r`. We compare:

* **full FE**: fine mesh (24 elements per cell side, 8x8 sub-cell quadrature)
  resolving every hole through the level set. This is the reference.
* **macro FE**: 2 elements per cell side with the homogenized tensor
  (`C_eff` from a 96x96 periodic unit-cell solve), 60 to 130 times fewer DOFs.
* **Euler-Bernoulli / Timoshenko**: `E = 1/S11`, `G = 1/S66` of the
  homogenized compliance, with shear coefficient `κ = 5/6`.

See [`results/comparison.md`](results/comparison.md) for the full table. In summary:

* Solid beams: the full FE matches Timoshenko within 0.6%. Euler-Bernoulli
  is 4.2% too stiff at `L/h = 4` because it ignores shear deformation.
* Perforated beams with `r/a = 0.3` and 4 cells through the depth: the macro
  FE tip deflection is within 0.8% of the full FE for all slendernesses, and so
  is Timoshenko (within 1.2%). Euler-Bernoulli is 6% too stiff at `L/h = 4`,
  because the lattice's low shear stiffness (`G/E = 0.24`, against 0.38 for the solid) matters more.
  The macro FE and Timoshenko agree within 0.8% of each other in every case.
* Scale separation: with 2 cells through the depth homogenization is 11.5%
  off, with 4 cells it is 0.7% off, and with 8 cells it is 0.8% off. The
  cell-averaged bending stress in the top cell converges the same way (19%, 5%,
  2.7%) because of the free-surface boundary layer.
* The macro model does not capture the stress concentration at the holes
  (peak von Mises stress is about 4x higher in the full model). Recovering it
  requires localization with the unit-cell solutions, which is future work.

Mesh sensitivity of the reference: the tip deflection changes by less than 0.15%
from 24 to 32 elements per cell, and by 0.07% from 16 to 24 for the 8-cells-high
case, which uses 16 to limit memory (24 needs about 3 GB).

## Thermomechanics

`levelset_fe/thermal.py` adds `ThermalProperties` (conductivity tensor,
volumetric heat capacity `ρc`, Voigt expansion vector) and `ThermalModel`.
`ThermalModel` handles in-plane conduction with the same level-set phase
quadrature. It supports areal (face) convection per phase and convection on a
level-set interface such as the hole walls, using marching-squares segments.
It has steady and implicit θ-method transient solvers. `FEModel(...,
expansions=...)` adds the thermal-strain load, and stress and strain recovery
with temperature (`thermal_load`, `centroid_stress(u, dT)`, ...).

`homogenize()` returns `result.thermal` with three effective properties when
the cell has `thermal` properties:

* `K_eff`, from periodic unit-gradient solves;
* `α_eff`, from a ΔT = 1 eigenstrain solve with zero macro strain: `α_eff = -S_eff σ̄_T`;
* `(ρc)_eff`, the volume average.

It also returns the interface length per area `P/A` when the cell has an
`interface` level set. Tests check these against exact laminate results
(parallel and series conductivity, Levin's formula for α) and against the
rule that a single-phase porous solid keeps `α_eff = α`.

### Fin-beam study (`run_thermomechanical.py`)

The perforated Al beam (32x4 cells, a = t = 1 mm) acts as a cooling fin. Its
root is held at T_b = 100 K above ambient and its outer edges are adiabatic.
Both faces and the hole walls convect with h = 200 W/m²K, and the clamped root
also takes the thermal expansion. The macro model uses `K_eff`, `(ρc)_eff`,
`α_eff`, `C_eff` and the areal film coefficient `s_eff = 2hφ + h·t·P/A`. The
analytical reference is the 1D fin `t k T'' = s T + t ρc Ṫ` with
`k = K_eff[xx]`, plus free axial expansion `u = α_eff ∫T dx`.

**Thermal transfer efficiency** is `η(r) = Q(r) / Q_solid`: the heat the beam
dissipates, compared with the solid beam of the same envelope. `k_eff/k_s` and
`k_eff/(φ k_s)` both fall monotonically with r, but the hole walls add
convecting area, so η has an interior optimum. The sweep peaks at
**r/a ≈ 0.17** with η ≈ 1.19. Full FE, macro FE and the 1D fin agree within
0.16% on Q at every radius. At the optimum, the transient macro model matches
the full model within 0.04%. See `results/thermal/sweep.md` and
`results/thermal/comparison_r0.17.md`.

```bash
python run_thermomechanical.py --mode all --out results/thermal --figures results/thermal   # ~2 min
python run_thermomechanical.py --mode steady --radius 0.3
python run_thermomechanical.py --mode transient --radius 0.3 --t-end 40 --dt 0.02
```

### Insulation study (`run_insulation.py`)

The same perforated Al beam (16x2 cells, a = t = 1 mm, L = 16 mm) is used as
an insulator. The goal is to minimize the heat conducted along it subject to
`E1_eff ≥ 5% E_s`. `E1 = 1/S11` is the in-plane axial modulus, which sets the
axial and bending stiffness; `E2 = E1` by symmetry.

* **Metric:** `Q/Q_solid`. `Q` is the heat that flows from the hot end
  (`T_h = 100 K`) to the cold end (0 K) with adiabatic edges, faces and hole
  walls. Convection is excluded on purpose. Side films would add face and
  hole-wall losses to the hot-end heat, and those losses grow with `h` and with
  the wall area the holes add, so perforation would be rewarded for something
  other than insulation.
* **Exact equivalence:** the end planes are cell boundaries and the cells are
  mirror-symmetric, so the periodic unit-cell field solves the beam problem
  exactly. Hence `Q/Q_solid = k_eff/k_s`, and the full model equals the
  homogenized one up to discretization (a test checks this to 1e-8).
* **Thin ligaments:** `Q` falls monotonically with `r`, so the constraint is
  active and the optimum is the radius where `E1` reaches 5%. That happens
  near the cell limit, with a ligament about 0.011a wide. To resolve it,
  `homogenize(..., grading=...)` and the full model use meshes graded towards
  the cell edges (`mesh.cell_graded_coordinates`, `tensor_mesh`).

Results:

* `E1/E_s = 5%` at **r/a = 0.4947**. The chosen optimum, on the feasible side,
  is **r/a = 0.4946**, giving `Q/Q_solid = 0.0515` (homogenized) and `0.0518`
  (full FE). At the optimum `E1/E_s = 0.0503`.
* The shear modulus drops below 5% much earlier, at `r/a = 0.4285`. At the
  optimum `G12/G_s = 0.0009`: shear loads the ligaments in bending, which
  scales with the cube of the ligament width, while axial load stretches them,
  which scales linearly.
* Homogenized FE and the 1D bar match the full model within 0.8% on `Q` and
  within 1.1% on the transient temperatures, cold-end heat and tip
  displacement.

See `results/insulation/sweep.md` (including the RVE mesh convergence near
the ligament limit) and `results/insulation/comparison_r0.4946.md`.

```bash
python run_insulation.py --mode all --out results/insulation --figures results/insulation   # ~15 min
python run_insulation.py --quick --out /tmp/ins --figures /tmp/ins                          # smoke run
```

## 3D RVE library and stress-driven selection (`run_rve_selection.py`)

**Library.** Periodic unit cubes have cylindrical cutouts described by level sets,
`phi = min_s |(x - p - s) × d| - r` over the 27 nearest lattice images. There are
12 geometries with 1 to 5 cylinders, along x, y and z and along inclined lattice
directions ([110], [1-10], [101], [10-1] and the four <111>). Each geometry comes
in two solid-fraction classes, φ* = 0.65 and 0.80, giving 24 numbered RVEs.

The radius is solved so that the discretized cell has solid fraction φ* within
5e-4. The 6x6 `C_eff` and `S_eff` come from periodic H8 homogenization:

* 16³ elements with 4³ sub-cell points each;
* plain H8 in cut elements and H8 + incompatible modes in solid ones;
* six unit macro strains, solved with Jacobi-preconditioned CG, because SuperLU
  fill-in grows too fast in 3D.

The catalog is in `results/rve3d/catalog.{md,csv,json}`.

**Selection rule.** Each cell of the macro cantilever takes the RVE that minimizes
`σ:S_eff:σ`, where σ is the cell-averaged macro stress. Only RVEs of one
solid-fraction class are compared, so every design has the same mass.
Compliance alone would trivially pick the densest cell everywhere, and the driver
shows that it does. After each reassignment the macro model is solved again,
until no cell changes.

**Verification.** For both the uniform baseline (`XYZ`) and the optimized
design, three models are compared:

* full FE of the actual cutout geometry, on the same 16³ mesh per cell as the
  RVEs, with void elements dropped and the tip load applied through a one-layer
  solid end plate;
* the level-set macro FE with per-cell `C_eff`;
* Euler-Bernoulli and Timoshenko with effective section properties per cell column.

See `results/rve3d/selection.md`.

```bash
python run_rve_selection.py --out results/rve3d --figures results/rve3d   # ~10 min
python run_rve_selection.py --quick --out /tmp/rve --figures /tmp/rve     # smoke run
```

## Extension points

* **Full Nye (6x6) tracking**: `ElasticTensor` already accepts 6x6 tensors and
  `FEModel` reduces any material to plane stress through its compliance.
  `hex.homogenize_3d` returns the full 6x6 `C_eff` of a 3D level-set cell, and
  any hole indicator `(n, 3) points -> bool` can define a new RVE family.
* **RVE generators / crystal plasticity**: the FE model only needs a phase
  map `(x, y) -> phase id` and a list of per-phase tensors, so grain maps
  (for example Voronoi tessellations with rotated anisotropic tensors) plug
  in without changing assembly or homogenization.
