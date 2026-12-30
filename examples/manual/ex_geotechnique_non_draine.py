# Soft clay under a strip embankment, loaded without drainage (undrained A), then a safety
# calculation of a slope by reduction of c and tan(phi); a progress function counts the steps.
import math
import numpy as np
from grain import geo
from grain.units import kN, kPa, MPa

# 1. Saturated clay layer 6 m thick (water table at the surface), K0 procedure with POP = 30 kPa,
#    then a strip load of 30 kPa over 3 m applied without drainage
clay = geo.SoilMaterial("clay", gamma_unsat=17 * kN, gamma_sat=18 * kN, E=8 * MPa, nu=0.3,
                        c=5 * kPa, phi=math.radians(25), drainage=geo.Drainage.UNDRAINED_A,
                        nu_u=0.495, POP=30 * kPa)
mesh = geo.mesh_layered_rectangle((0, 15), (-6, 0), element_size=0.5)
water = geo.PhreaticLevel([(0, 0)])
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay}, phreatic_level=water)
embankment = geo.Phase("embankment", parent=initial, soil={1: clay}, phreatic_level=water,
                       line_loads=[geo.LineLoad((0, 0), (3, 0), qy=-30 * kPa)], reset_displacements=True)
steps: list[int] = []


def follow(p: geo.CalculationProgress) -> bool:
    steps.append(p.step)
    return True  # False would stop the calculation


results = geo.run(geo.Project("embankment", mesh=mesh, phases=[initial, embankment]),
                  progress=follow)
r = results["embankment"]
print(r, "-", len(steps), "progress calls")
s = r.stress_points
print(f"largest excess pressure: {s.p_excess.max() / kPa:.1f} kPa")
under_axis = s.x < 0.5
near = under_axis & (s.y > -1)
print(f"under the axis, between 0 and -1 m: p_excess / q = {np.mean(s.p_excess[near]) / (30 * kPa):.3f}")
# mean total stress = effective - p_w: its change since the initial phase
s0 = results["initial"].stress_points
dp = (s.sxx + s.syy + s.szz - s0.sxx - s0.syy - s0.szz) / 3 - s.p_excess
print(f"excess pressure / change of the mean total stress: {np.mean(s.p_excess[near]) / np.mean(-dp[near]):.3f}")
top = mesh.nodes[:, 1] == 0
print(f"immediate settlement under the axis: {-r.displacement[top & (mesh.nodes[:, 0] == 0), 1][0] * 1e3:.2f} mm")

# 2. 2:1 slope 10 m high (Griffiths and Lane 1999): self weight, then a safety phase
soil = geo.SoilMaterial("silt", gamma_unsat=20 * kN, E=100 * MPa, nu=0.3, c=10 * kPa,
                        phi=math.radians(20))
slope = geo.Geometry([geo.SoilPolygon([(0, 0), (40, 0), (40, 10), (20, 10)])])
m = geo.mesh_geometry(slope, options=geo.MeshOptions(coarseness=geo.Coarseness.COARSE)).mesh
weight = geo.Phase("self weight", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: soil})
safety = geo.Phase("safety", kind=geo.PhaseKind.SAFETY, parent=weight, reset_displacements=True)
res = geo.run(geo.Project("slope", mesh=m, phases=[weight, safety]),
              options=geo.CalculationOptions(tolerance=1e-3))
fs = res["safety"]
print(fs)
print(f"factor of safety: {fs.factor_of_safety:.3f} (Griffiths and Lane: 1.4)")
last = fs.history[-3:]
print("last steps (Sum Msf, largest displacement in mm):",
      [(round(h.sum_msf, 4), round(h.max_displacement * 1e3, 1)) for h in last])
