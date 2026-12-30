# Côtés en arc : le cylindre épais de Lamé en déformations planes, quart d'anneau a = 1 m, b = 4 m
# dessiné par deux côtés droits et deux arcs, pression intérieure p = 100 kPa portée par l'arc
# intérieur. Le déplacement radial des nœuds des deux arcs est comparé à la forme fermée
# u_r = (1 + nu) p a² / (E (b² - a²)) ((1 - 2 nu) r + b² / r).
import math

import numpy as np
from grain import geo
from grain.units import kPa, MPa

a, b, p, E, nu = 1.0, 4.0, 100 * kPa, 10 * MPa, 0.3
anneau = geo.SoilPolygon([(a, 0), (b, 0), (0, b), (0, a)], arc_angles=[0, 90, 0, -90])
m = geo.mesh_geometry(geo.Geometry([anneau]))
print(f"aire du cluster {m.partition.clusters[0].area:.12f} m², pi (b² - a²) / 4 = {math.pi * (b*b - a*a) / 4:.12f} m²")

sol = geo.SoilMaterial("élastique", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu, gamma_unsat=0, gamma_sat=0)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sol})
pression = geo.Phase("pression", parent=k0, soil={1: sol},
                     line_loads=[geo.LocalLineLoad((a, 0), (0, a), q_normal=-p, arc_angle=90)])
symetries = geo.BoundaryConditions(x_min=geo.Fixity.NORMAL, x_max=geo.Fixity.FREE,
                                   y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.FREE)
r = geo.run(geo.Project("Lamé", mesh=m.mesh, phases=[k0, pression], boundary=symetries))["pression"]

x = m.mesh.nodes
rayon = np.hypot(x[:, 0], x[:, 1])
for R in (a, b):
    sur = np.abs(rayon - R) < 1e-9
    ur = np.sum(r.displacement[sur] * x[sur], axis=1) / R
    lame = (1 + nu) * p * a * a / (E * (b * b - a * a)) * ((1 - 2 * nu) * R + b * b / R)
    print(f"r = {R:.0f} m : {int(sur.sum())} nœuds, u_r = {ur.mean() * 1e3:.6f} mm, Lamé {lame * 1e3:.6f} mm, "
          f"écart maximal {np.max(np.abs(ur - lame)) / lame:.1e}")
    assert np.max(np.abs(ur - lame)) < 2e-5 * lame
