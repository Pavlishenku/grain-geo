# Reading the results at the stress points: a 2 m footing on a clayey sand, under 150 kPa.
import math

import numpy as np

from grain import geo
from grain.units import kPa

soil = geo.SoilMaterial("clayey sand", E=25e6, nu=0.3, c=5 * kPa, phi=math.radians(28), K0=0.55,
                        gamma_unsat=18e3, gamma_sat=20e3)
mesh = geo.mesh_layered_rectangle((0, 8), (0, 6), element_size=0.5, vertical_cuts=[1])
water = geo.PhreaticLevel([(0, 3), (8, 3)])
in_place = geo.Phase("state in place", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: soil, 2: soil}, phreatic_level=water)
footing = geo.Phase("footing", parent=in_place, soil={1: soil, 2: soil}, phreatic_level=water,
                    line_loads=[geo.LineLoad((0, 6), (1, 6), qy=-150 * kPa)])
r = geo.run(geo.Project("footing", mesh=mesh, phases=[in_place, footing]))["footing"]

points = r.stress_points
effective, strain = points.effective_stress(), points.strain()
k = int(np.argmin(np.hypot(points.x, points.y - 4)))  # the point nearest to the axis, 2 m deep
print(f"point ({points.x[k]:.2f}, {points.y[k]:.2f}) m")
print(f"sigma'1 = {effective.s1[k] / 1e3:.1f} kPa, sigma'3 = {effective.s3[k] / 1e3:.1f} kPa, "
      f"direction of sigma'1: {math.degrees(effective.direction[k]):.0f} degrees")
print(f"p' = {effective.p[k] / 1e3:.1f} kPa, q = {effective.q[k] / 1e3:.1f} kPa")
print(f"relative shear stress: {points.relative_shear[k]:.2f}")
print(f"volumetric strain: {strain.volumetric[k] * 1e3:.2f} per mille, "
      f"shear strain gamma_s: {strain.shear[k] * 1e3:.2f} per mille")
print(f"share of the points at failure: {np.mean(points.relative_shear > 0.999):.1%}")
