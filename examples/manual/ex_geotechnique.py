# 2D geotechnical project in plane strain: two layers (sand over clay), water table 4 m below the
# surface, initial stresses by the K0 procedure, excavation of the sand layer over the whole
# width, then a 40 kPa strip load on the excavation floor.
import math
import grain
from grain import geo
from grain.units import kN, kPa, MPa

sand = geo.SoilMaterial("sand", gamma_unsat=17 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3, c=1 * kPa,
                        phi=math.radians(32))
clay = geo.SoilMaterial("clay", gamma_unsat=18 * kN, gamma_sat=19 * kN, E=15 * MPa, nu=0.35, c=12 * kPa,
                        phi=math.radians(24))
mesh = geo.mesh_layered_rectangle((0, 12), (-10, 0), element_size=0.5, layer_boundaries=[-2.0])
print(mesh)                                         # cluster 1: clay (-10 to -2 m), cluster 2: sand
water = geo.PhreaticLevel([(0, -4)])

initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay, 2: sand},
                    phreatic_level=water)
excavation = geo.Phase("excavation", parent=initial, soil={1: clay}, phreatic_level=water)
load = geo.Phase("load", parent=excavation, soil={1: clay}, phreatic_level=water,
                 line_loads=[geo.LineLoad((0, -2), (2, -2), qy=-40 * kPa)])
project = geo.Project("excavation", mesh=mesh, phases=[initial, excavation, load])
results = geo.run(project)
for r in results:
    print(r)

# K0 procedure: at every Gauss point of the clay, sigma'_v = overburden weight - p_w and
# sigma'_h = (1 - sin phi) sigma'_v (Jaky)
s = results["initial"].stress_points
clay_pts = s.y < -2
y = s.y[clay_pts]
pw = 9.81 * kN * (-4 - y).clip(min=0)
sv = -(17 * kN * 2 + 18 * kN * (-2 - y).clip(max=2) + 19 * kN * (-4 - y).clip(min=0)) + pw
assert abs(s.p_w[clay_pts] - pw).max() < 1e-6
assert abs(s.syy[clay_pts] - sv).max() < 1e-6
assert abs(s.sxx[clay_pts] - (1 - math.sin(math.radians(24))) * sv).max() < 1e-6
i = int(abs(s.y + 7.0).argmin())
print(f"K0 at y = {s.y[i]:.3f} m: p_w = {s.p_w[i] / kPa:.2f} kPa, sigma'_v = {s.syy[i] / kPa:.2f} kPa, "
      f"sigma'_h = {s.sxx[i] / kPa:.2f} kPa")

# heave of the excavation floor and settlement under the load (axis x = 0, plane of symmetry)
axis = (mesh.nodes[:, 0] == 0) & (mesh.nodes[:, 1] == -2)
u_excavation = results["excavation"].displacement[axis, 1][0]
u_load = results["load"].displacement[axis, 1][0] - u_excavation
plastic = int((results["load"].stress_points.status != geo.PlasticStatus.ELASTIC).sum())
# the clay stays elastic: oedometric heave (weight of the removed sand) x H / E_oed
E_oed = clay.E * (1 - clay.nu) / ((1 + clay.nu) * (1 - 2 * clay.nu))
assert abs(u_excavation - 17 * kN * 2 * 8 / E_oed) < 1e-8 * u_excavation
print(f"heave of the excavation floor: {u_excavation * 1e3:.2f} mm "
      f"(closed form {17 * kN * 2 * 8 / E_oed * 1e3:.2f} mm)")
print(f"settlement under the load: {u_load * 1e3:.2f} mm, plastic points: {plastic}")
