# Stress-driven RVE selection: 3D cantilever

Beam 10x3x1 cells (a = 1 mm), clamped at x = 0, tip load P = 1 N in -y (uniform traction on x = L). Al, E = 70 GPa, ν = 0.33.

**Selection rule.** Each macro cell takes the RVE minimizing σ:S_eff:σ (σ = cell-averaged macro stress) among RVEs of one solid-fraction class φ* (radius calibrated so every RVE in the class has the same mass). Re-solve and reselect until no cell changes.

Without the class restriction the final design uses only φ* = [0.8] (densest class), i.e. compliance alone trivially favours mass.

Compliance = f·u = P δ (δ = load-weighted mean tip deflection), so compliance and tip-deflection errors coincide.

| class φ* | design | mass φ | full FE δ [µm] | macro FE δ [µm] | Timoshenko δ [µm] | EB δ [µm] | macro err % | Timo err % | EB err % | full DOFs |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.65 | baseline | 0.6498 | 5.0854 | 4.9942 | 5.0307 | 4.5968 | -1.80 | -1.08 | -9.61 | 327,108 |
| 0.65 | optimized | 0.6520 | 3.4141 | 3.4996 | 3.5493 | 3.2609 | +2.51 | +3.96 | -4.49 | 330,060 |
| 0.80 | baseline | 0.7997 | 3.4948 | 3.4794 | 3.5161 | 3.2548 | -0.44 | +0.61 | -6.87 | 382,524 |
| 0.80 | optimized | 0.8010 | 2.7906 | 2.8300 | 2.8708 | 2.6533 | +1.41 | +2.87 | -4.92 | 371,901 |

| class φ* | compliance reduction, full FE | macro FE | Timoshenko | iterations | converged |
|---|---|---|---|---|---|
| 0.65 | -32.87% | -29.93% | -29.45% | 1 | True |
| 0.80 | -20.15% | -18.67% | -18.35% | 1 | True |

## Optimized assignments (rows top to bottom = y high to low, columns = x from clamp)

φ* = 0.65:
```
  1   1   1   1   1   1   1   1   1   8
  4   4   4   4   4   4   4   4   4   4
  1   1   1   1   1   1   1   1   1   4
```
RVEs used: #1 X, #4 D[110], #8 D[110]+D[1-10]

φ* = 0.80:
```
 13  13  13  13  13  13  13  13  13  20
 16  16  16  16  16  16  16  16  16  16
 13  13  13  13  13  13  13  13  13  16
```
RVEs used: #13 X, #16 D[110], #20 D[110]+D[1-10]

## Full FE mesh convergence (optimized design, first class)

| elements per cell side | δ [µm] | DOFs |
|---|---|---|
| 8 | 3.4457 | 51,777 |
| 12 | 3.4034 | 154,293 |
| 20 | 3.4213 | 612,558 |
