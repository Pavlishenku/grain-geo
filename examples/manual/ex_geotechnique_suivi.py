# Points followed step by step under a footing: load-settlement curve and p'-q stress path.
import math

from grain import geo
from grain.units import kPa

clay = geo.SoilMaterial("sandy clay", E=20e6, nu=0.3, c=10 * kPa, phi=math.radians(25), K0=0.58, gamma_unsat=18e3)
mesh = geo.mesh_layered_rectangle((0, 8), (0, 6), element_size=0.5, vertical_cuts=[1])
in_place = geo.Phase("in place", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay, 2: clay})
footing = geo.Phase("footing", parent=in_place, soil=in_place.soil,
                    line_loads=[geo.LineLoad((0, 6), (1, 6), qy=-160 * kPa)])
tracked = geo.TrackedPoints(nodes=[(0, 6)], stress_points=[(0.2, 5)])
r = geo.run(geo.Project("strip footing", mesh=mesh, phases=[in_place, footing], tracked=tracked))["footing"]

node, point = r.tracked_nodes[0], r.tracked_stress_points[0]
print(f"node followed ({node.position[0]:.2f}, {node.position[1]:.2f}), "
      f"stress point ({point.position[0]:.2f}, {point.position[1]:.2f})")
path = point.states.effective_stress()
print("load (kPa)  settlement (mm)  p' (kPa)  q (kPa)  tau_rel")
for i, step in enumerate(r.history):
    print(f"{160 * step.sum_m_stage:10.1f}  {-1000 * node.displacement[i, 1]:15.2f}  {path.p[i] / kPa:8.1f}  "
          f"{path.q[i] / kPa:7.1f}  {point.states.relative_shear[i]:7.2f}")
