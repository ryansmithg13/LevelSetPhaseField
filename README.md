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
| `levelset_fe/mesh.py` | Structured Q4 meshes, documented 0-based node/element/DOF numbering |
| `levelset_fe/elements.py` | Q4 and Q4 + incompatible modes (QM6) kernels with sub-cell (finite-cell) level-set quadrature |
| `levelset_fe/model.py` | `FEModel`: assembly, Dirichlet BCs, consistent edge loads, stress recovery and cell averaging |
| `levelset_fe/homogenization.py` | Periodic unit-cell homogenization (Hill-Mandel energy average) |
| `levelset_fe/beam.py` | Euler-Bernoulli and Timoshenko cantilever solutions |
| `levelset_fe/cantilever.py` | Perforated-beam geometry, full-geometry and homogenized (macro) cantilever models |
| `levelset_fe/comparison.py`, `run_comparison.py` | Driver comparing full FE, macro FE and beam theory |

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

## Extension points

* **Full Nye (6x6) tracking**: `ElasticTensor` already accepts 6x6 tensors and
  `FEModel` reduces any material to plane stress through its compliance. A 3D
  homogenizer can return a 6x6 `ElasticTensor` through the same `HomogenizationResult`.
* **RVE generators / crystal plasticity**: the FE model only needs a phase
  map `(x, y) -> phase id` and a list of per-phase tensors, so grain maps
  (for example Voronoi tessellations with rotated anisotropic tensors) plug
  in without changing assembly or homogenization.
