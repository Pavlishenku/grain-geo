# Géométrie libre et maillage T15 : un talus de sable sur une couche d'argile, dessinés par leurs
# polygones, une charge en bande sur la crête ; partition, maillage de Delaunay raffiné, chargement
# gravitaire puis charge de 50 kPa.
import math
import numpy as np
from grain import geo
from grain.units import kN, kPa, MPa

argile_p = geo.SoilPolygon([(0, 0), (40, 0), (40, 6), (0, 6)])
sable_p = geo.SoilPolygon([(0, 6), (40, 6), (40, 10), (25, 10), (15, 16), (0, 16)])
crete = geo.GeometryLine((4, 16), (10, 16), refinement=0.5)       # la charge, maillage plus fin
geometrie = geo.Geometry([argile_p, sable_p], lines=[crete])

# partition : deux clusters, d'aires 40 x 6 = 240 m² et 40 x 4 + 15 x 6 + 10 x 6 / 2 = 280 m²
p = geo.partition(geometrie)
print(p)
argile = p.cluster_at((20, 3))
sable = p.cluster_at((5, 12))
assert abs(argile.area - 240) < 1e-9 and abs(sable.area - 280) < 1e-9
assert sable.polygon is sable_p

m = geo.mesh_geometry(geometrie, options=geo.MeshOptions(coarseness=geo.Coarseness.COARSE))
maillage = m.mesh
print(maillage)
print(m.report)
# vérifications indépendantes du maillage : aire des triangles = aire de la géométrie, angle minimal
a, b, c = (maillage.nodes[maillage.elements[:, k]] for k in range(3))
aires = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
assert abs(aires.sum() - 520) < 1e-9
assert m.report.min_angle >= math.radians(25) and len(m.report.small_angle_elements) == 0

mat_sable = geo.SoilMaterial("sable", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3, c=2 * kPa,
                             phi=math.radians(33))
mat_argile = geo.SoilMaterial("argile", gamma_unsat=19 * kN, gamma_sat=19 * kN, E=15 * MPa, nu=0.35, c=20 * kPa,
                              phi=math.radians(22))
sol = {argile.number: mat_argile, sable.number: mat_sable}
poids = geo.Phase("poids propre", kind=geo.PhaseKind.GRAVITY_LOADING, soil=sol)
charge = geo.Phase("charge", parent=poids, soil=sol, reset_displacements=True,
                   line_loads=[geo.LineLoad((4, 16), (10, 16), qy=-50 * kPa)])
resultats = geo.run(geo.Project("talus", mesh=maillage, phases=[poids, charge]))
for r in resultats:
    print(r)
r = resultats["charge"]
assert len(r.stress_points.x) == 12 * len(maillage.elements)     # 12 points de contrainte par T15
milieu = int(np.argmin(np.hypot(maillage.nodes[:, 0] - 7, maillage.nodes[:, 1] - 16)))
plastiques = int((r.stress_points.status != geo.PlasticStatus.ELASTIC).sum())
print(f"tassement au milieu de la charge : {-r.displacement[milieu, 1] * 1e3:.2f} mm, "
      f"points plastiques : {plastiques}")
# sans le contrôle de l'erreur locale aux points de contrainte : des pas encore loin de l'équilibre
# des points sont acceptés dans la tolérance globale de 1 %
sans = geo.run(geo.Project("talus", mesh=maillage, phases=[poids, charge]),
               options=geo.CalculationOptions(local_error=False))["charge"]
plastiques_sans = int((sans.stress_points.status != geo.PlasticStatus.ELASTIC).sum())
print(f"sans l'erreur locale : {-sans.displacement[milieu, 1] * 1e3:.2f} mm, "
      f"points plastiques : {plastiques_sans}")
assert -sans.displacement[milieu, 1] < -r.displacement[milieu, 1] and plastiques_sans > plastiques
