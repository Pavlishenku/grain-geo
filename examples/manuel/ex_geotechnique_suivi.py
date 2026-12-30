# Points suivis pas à pas sous une semelle : courbe charge-tassement et chemin de contraintes p'-q.
import math

from grain import geo
from grain.units import kPa

argile = geo.SoilMaterial("argile sableuse", E=20e6, nu=0.3, c=10 * kPa, phi=math.radians(25), K0=0.58, gamma_unsat=18e3)
maillage = geo.mesh_layered_rectangle((0, 8), (0, 6), element_size=0.5, vertical_cuts=[1])
place = geo.Phase("mise en place", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile, 2: argile})
semelle = geo.Phase("semelle", parent=place, soil=place.soil, line_loads=[geo.LineLoad((0, 6), (1, 6), qy=-160 * kPa)])
suivi = geo.TrackedPoints(nodes=[(0, 6)], stress_points=[(0.2, 5)])
r = geo.run(geo.Project("semelle filante", mesh=maillage, phases=[place, semelle], tracked=suivi))["semelle"]

noeud, point = r.tracked_nodes[0], r.tracked_stress_points[0]
print(f"nœud suivi ({noeud.position[0]:.2f} ; {noeud.position[1]:.2f}), "
      f"point de contrainte ({point.position[0]:.2f} ; {point.position[1]:.2f})")
chemin = point.states.effective_stress()
print("charge (kPa)  tassement (mm)  p' (kPa)  q (kPa)  tau_rel")
for i, pas in enumerate(r.history):
    print(f"{160 * pas.sum_m_stage:12.1f}  {-1000 * noeud.displacement[i, 1]:14.2f}  {chemin.p[i] / kPa:8.1f}  "
          f"{chemin.q[i] / kPa:7.1f}  {point.states.relative_shear[i]:7.2f}")
