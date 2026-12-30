# Lecture des résultats aux points de contrainte : une semelle de 2 m sur un sable argileux, sous 150 kPa.
import math

import numpy as np

from grain import geo
from grain.units import kPa

sol = geo.SoilMaterial("sable argileux", E=25e6, nu=0.3, c=5 * kPa, phi=math.radians(28), K0=0.55,
                       gamma_unsat=18e3, gamma_sat=20e3)
maillage = geo.mesh_layered_rectangle((0, 8), (0, 6), element_size=0.5, vertical_cuts=[1])
nappe = geo.PhreaticLevel([(0, 3), (8, 3)])
place = geo.Phase("état en place", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sol, 2: sol}, phreatic_level=nappe)
semelle = geo.Phase("semelle", parent=place, soil={1: sol, 2: sol}, phreatic_level=nappe,
                    line_loads=[geo.LineLoad((0, 6), (1, 6), qy=-150 * kPa)])
r = geo.run(geo.Project("semelle", mesh=maillage, phases=[place, semelle]))["semelle"]

points = r.stress_points
effectif, deformation = points.effective_stress(), points.strain()
k = int(np.argmin(np.hypot(points.x, points.y - 4)))  # le point le plus proche de l'axe, à 2 m de profondeur
print(f"point ({points.x[k]:.2f} ; {points.y[k]:.2f}) m")
print(f"sigma'1 = {effectif.s1[k] / 1e3:.1f} kPa, sigma'3 = {effectif.s3[k] / 1e3:.1f} kPa, "
      f"direction de sigma'1 : {math.degrees(effectif.direction[k]):.0f} degrés")
print(f"p' = {effectif.p[k] / 1e3:.1f} kPa, q = {effectif.q[k] / 1e3:.1f} kPa")
print(f"cisaillement relatif : {points.relative_shear[k]:.2f}")
print(f"déformation volumique : {deformation.volumetric[k] * 1e3:.2f} pour mille, "
      f"cisaillement gamma_s : {deformation.shear[k] * 1e3:.2f} pour mille")
print(f"part des points à la rupture : {np.mean(points.relative_shear > 0.999):.1%}")
