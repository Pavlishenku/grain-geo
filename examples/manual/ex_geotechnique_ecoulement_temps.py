# Heads varying with time: a confined aquifer 0.5 m thick and 10 m long (k = 1e-5 m/s,
# S_s = 1e-4 /m, diffusivity D = k/S_s = 0.1 m²/s) at rest under h0 = 2 m; the river along it
# rises by r = 0.1 m/s for 10 s. Carslaw and Jaeger's semi-infinite solid gives
# h − h0 = 4 r t i²erfc(x / 2√(D t)). The same rise given by a table (a hydrograph read from a
# file, for instance) gives the same heads.
import math

import numpy as np

from grain import geo

L, b, k, Ss, h0, r, t_end = 10.0, 0.5, 1e-5, 1e-4, 2.0, 0.1, 10.0
mesh = geo.mesh_layered_rectangle((0, L), (0, b), element_size=0.1)
soil = {1: geo.FlowMaterial(k_x=k, specific_storage=Ss)}
times = [t_end * s / 40 for s in range(41)]
rest = geo.PhreaticLevel([(0, h0), (L, h0)])


def heads(variation: geo.TimeVariation) -> np.ndarray:
    river = geo.HeadBoundary((0, 0), (0, b), h0, variation=variation)
    flow = geo.GroundwaterFlow(mesh, soil, [river])
    return flow.transient(rest, times, options=geo.FlowOptions(theta=0.5))[-1].head


def i2erfc(z: float) -> float:
    return ((1 + 2 * z * z) * math.erfc(z) - 2 * z * math.exp(-z * z) / math.sqrt(math.pi)) / 4


h = heads(geo.LinearVariation(rate=r))
x = mesh.nodes[:, 0]
exact = h0 + 4 * r * t_end * np.array([i2erfc(v / (2 * math.sqrt(k / Ss * t_end))) for v in x])
error = float(np.max(np.abs(h - exact)))
print(f"linear rise, Crank-Nicolson in 40 steps: off Carslaw and Jaeger by {error:.1e} m for 1 m")
assert error < 1.2e-4
for xi in (0.5, 1.0, 2.0):
    n = int(np.argmin(np.abs(x - xi)))
    print(f"  x = {x[n]:.1f} m: h − h0 = {h[n] - h0:.4f} m (exact {exact[n] - h0:.4f} m)")
table = geo.TableVariation(times=(0.0, t_end), values=(0.0, r * t_end))
print(f"same rise by a table: off by {float(np.max(np.abs(heads(table) - h))):.1e} m")
