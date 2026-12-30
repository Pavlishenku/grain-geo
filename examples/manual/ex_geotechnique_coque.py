# Shell of revolution: in axisymmetry, a circular slab of radius a = 3 m (d = 0.3 m) under its
# weight q, resting at its edge on a point spring k_y (per radian), above an inactive block;
# compared with the simply supported Mindlin plate:
# w(0) = q a^4 (5 + nu) / (64 D (1 + nu)) + q a^2 / (4 kGA) + (q a^2 / 2) / k_y,
# M_r(0) = M_theta(0) = (3 + nu) q a^2 / 16, M_theta(a) = (1 - nu) q a^2 / 8.
from grain import geo
from grain.units import kN, MPa

a, ky = 3.0, 1e9
line = geo.GeometryLine((0, 0), (a, 0), refinement=0.25)
centre, edge = geo.GeometryPoint((0, 0)), geo.GeometryPoint((a, 0))
block = geo.SoilPolygon([(0, -1), (a, -1), (a, 0), (0, 0)])
below = geo.SoilPolygon([(0, -2), (a, -2), (a, -1), (0, -1)])
m = geo.mesh_geometry(geo.Geometry([block, below], lines=[line], points=[centre, edge]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T15))
bottom = next(c.number for c in m.partition.clusters if c.interior[1] < -1)
soil = {bottom: geo.SoilMaterial("soil", model=geo.SoilModel.LINEAR_ELASTIC, E=10 * MPa, nu=0.3,
                                 gamma_unsat=0, gamma_sat=0)}
E, d, nu = 30e3 * MPa, 0.3, 0.25
slab = geo.Plate("slab", line, geo.PlateMaterial("concrete", EA=E * d, EI=E * d**3 / 12, nu=nu, w=7.5 * kN))
support = geo.PointSpring("support", edge, k_y=ky)
structures: list[geo.Structure] = [slab, support]

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
weight = geo.Phase("weight", parent=k0, soil=soil, structures=structures)
r = geo.run(geo.Project("circular slab", mesh=m.mesh, phases=[k0, weight], structures=structures,
                        model_type=geo.ModelType.AXISYMMETRY))["weight"]

mat = slab.material
q, D, kGA = mat.w, mat.EI, 5 * mat.EA / (12 * (1 + nu))
w0 = q * a**4 * (5 + nu) / (64 * D * (1 + nu)) + q * a**2 / (4 * kGA) + q * a**2 / 2 / ky
nc, nb = m.mesh.node_of(centre), m.mesh.node_of(edge)
f, h = r.structures.plate_forces(slab), r.structures.plate_hoop_forces(slab)
print(f"deflection at the centre {-r.displacement[nc, 1] * 1e3:.5f} mm (Mindlin {w0 * 1e3:.5f})")
print(f"M_r(0) = {f.M[f.nodes == nc][0] / kN:.4f}, M_theta(0) = {h.M[h.nodes == nc][0] / kN:.4f} kN m/m "
      f"(Mindlin {(3 + nu) * q * a**2 / 16 / kN:.4f})")
print(f"M_theta(a) = {h.M[h.nodes == nb][0] / kN:.4f} kN m/m (Mindlin {(1 - nu) * q * a**2 / 8 / kN:.4f}), "
      f"reaction {-r.structures.point_spring_force(support).Fy / kN:.3f} kN/rad (q a²/2 = {q * a**2 / 2 / kN:.3f})")
assert abs(-r.displacement[nc, 1] / w0 - 1) < 1e-6
