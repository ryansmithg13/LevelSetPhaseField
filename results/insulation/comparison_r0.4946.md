## Steady state, r/a = 0.4946

| quantity | full FEM | homogenized FEM | 1D bar | macro err % | 1D err % |
|---|---|---|---|---|---|
| Q in, hot end [mW] | 153.47 | 152.66 | 152.66 | -0.530 | -0.530 |
| Q out, cold end [mW] | 153.47 | 152.66 | 152.66 | -0.530 | -0.530 |
| Q / Q_solid [%] | 5.1804 | 5.153 | 5.153 | -0.530 | -0.530 |
| T at x = L/4 [K] | 75 | 75 | 75 | -0.000 | -0.000 |
| u_x at x = L/2 [µm] | 13.867 | 13.787 | 13.8 | -0.577 | -0.483 |
| tip u_x [µm] | 18.465 | 18.419 | 18.4 | -0.251 | -0.352 |

## Transient (backward Euler, dt = 0.005 s, t_end = 6 s)

max |error| vs full FEM over time: % of T_h (temperature), of steady Q (cold-end heat), of final tip displacement

| quantity | macro err % | 1D err % |
|---|---|---|
| T at x = 4 mm | 0.708 | 0.703 |
| T at x = 8 mm | 0.237 | 0.249 |
| T at x = 12 mm | 0.123 | 0.126 |
| Q out (cold end) | 0.953 | 0.925 |
| tip axial displacement | 1.095 | 1.040 |
