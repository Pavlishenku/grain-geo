# Free geometry and T15 mesh: a sand slope on a clay layer, drawn as their polygons, a strip load
# on the crest; partition, refined Delaunay mesh, gravity loading, then a 50 kPa load.
import math
import numpy as np
from grain import geo
from grain.units import kN, kPa, MPa

clay_p = geo.SoilPolygon([(0, 0), (40, 0), (40, 6), (0, 6)])
sand_p = geo.SoilPolygon([(0, 6), (40, 6), (40, 10), (25, 10), (15, 16), (0, 16)])
crest = geo.GeometryLine((4, 16), (10, 16), refinement=0.5)       # the load, finer mesh
geometry = geo.Geometry([clay_p, sand_p], lines=[crest])

# partition: two clusters, of areas 40 x 6 = 240 m² and 40 x 4 + 15 x 6 + 10 x 6 / 2 = 280 m²
p = geo.partition(geometry)
print(p)
clay = p.cluster_at((20, 3))
sand = p.cluster_at((5, 12))
assert abs(clay.area - 240) < 1e-9 and abs(sand.area - 280) < 1e-9
assert sand.polygon is sand_p

m = geo.mesh_geometry(geometry, options=geo.MeshOptions(coarseness=geo.Coarseness.COARSE))
mesh = m.mesh
print(mesh)
print(m.report)
# independent checks of the mesh: area of the triangles = area of the geometry, minimum angle
a, b, c = (mesh.nodes[mesh.elements[:, k]] for k in range(3))
areas = 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
assert abs(areas.sum() - 520) < 1e-9
assert m.report.min_angle >= math.radians(25) and len(m.report.small_angle_elements) == 0

sand_mat = geo.SoilMaterial("sand", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3, c=2 * kPa,
                            phi=math.radians(33))
clay_mat = geo.SoilMaterial("clay", gamma_unsat=19 * kN, gamma_sat=19 * kN, E=15 * MPa, nu=0.35, c=20 * kPa,
                            phi=math.radians(22))
soil = {clay.number: clay_mat, sand.number: sand_mat}
weight = geo.Phase("self-weight", kind=geo.PhaseKind.GRAVITY_LOADING, soil=soil)
load = geo.Phase("load", parent=weight, soil=soil, reset_displacements=True,
                 line_loads=[geo.LineLoad((4, 16), (10, 16), qy=-50 * kPa)])
results = geo.run(geo.Project("slope", mesh=mesh, phases=[weight, load]))
for r in results:
    print(r)
r = results["load"]
assert len(r.stress_points.x) == 12 * len(mesh.elements)         # 12 stress points per T15
middle = int(np.argmin(np.hypot(mesh.nodes[:, 0] - 7, mesh.nodes[:, 1] - 16)))
plastic = int((r.stress_points.status != geo.PlasticStatus.ELASTIC).sum())
print(f"settlement at the middle of the load: {-r.displacement[middle, 1] * 1e3:.2f} mm, "
      f"plastic points: {plastic}")
# without the check of the local error at the stress points: steps still far from the
# equilibrium of the points are accepted within the 1 % global tolerance
without = geo.run(geo.Project("slope", mesh=mesh, phases=[weight, load]),
                  options=geo.CalculationOptions(local_error=False))["load"]
plastic_without = int((without.stress_points.status != geo.PlasticStatus.ELASTIC).sum())
print(f"without the local error: {-without.displacement[middle, 1] * 1e3:.2f} mm, "
      f"plastic points: {plastic_without}")
assert -without.displacement[middle, 1] < -r.displacement[middle, 1] and plastic_without > plastic
