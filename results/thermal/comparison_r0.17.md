## Steady state, r/a = 0.17

| quantity | full FEM | homogenized FEM | 1D theory | macro err % | 1D err % |
|---|---|---|---|---|---|
| heat dissipated Q [W] | 4.0121 | 4.0115 | 4.0114 | -0.015 | -0.019 |
| T at mid-length [K] | 48.083 | 48.062 | 48.063 | -0.045 | -0.042 |
| T at tip [K] | 34.402 | 34.38 | 34.381 | -0.067 | -0.062 |
| tip axial displacement [µm] | 40.352 | 40.365 | 39.953 | +0.031 | -0.989 |

## Transient (backward Euler, dt = 0.02 s, t_end = 40 s)

max |error| over time, % of T_b (temperature) or of final tip displacement

| quantity | macro err % | 1D err % |
|---|---|---|
| T at x = 8 mm | 0.037 | 0.598 |
| T at x = 16 mm | 0.023 | 0.256 |
| T at x = 32 mm | 0.026 | 0.113 |
| tip axial displacement | 0.040 | 0.989 |
