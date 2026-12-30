# Coque de révolution : en axisymétrie, une dalle circulaire de rayon a = 3 m (d = 0,3 m) sous son
# poids q, posée en son bord sur un ressort ponctuel k_y (par radian), au-dessus d'un bloc inactif ;
# comparée à la plaque de Mindlin simplement appuyée :
# w(0) = q a^4 (5 + nu) / (64 D (1 + nu)) + q a^2 / (4 kGA) + (q a^2 / 2) / k_y,
# M_r(0) = M_theta(0) = (3 + nu) q a^2 / 16, M_theta(a) = (1 - nu) q a^2 / 8.
from grain import geo
from grain.units import kN, MPa

a, ky = 3.0, 1e9
ligne = geo.GeometryLine((0, 0), (a, 0), refinement=0.25)
centre, bord = geo.GeometryPoint((0, 0)), geo.GeometryPoint((a, 0))
bloc = geo.SoilPolygon([(0, -1), (a, -1), (a, 0), (0, 0)])
dessous = geo.SoilPolygon([(0, -2), (a, -2), (a, -1), (0, -1)])
m = geo.mesh_geometry(geo.Geometry([bloc, dessous], lines=[ligne], points=[centre, bord]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T15))
fond = next(c.number for c in m.partition.clusters if c.interior[1] < -1)
sol = {fond: geo.SoilMaterial("sol", model=geo.SoilModel.LINEAR_ELASTIC, E=10 * MPa, nu=0.3,
                              gamma_unsat=0, gamma_sat=0)}
E, d, nu = 30e3 * MPa, 0.3, 0.25
dalle = geo.Plate("dalle", ligne, geo.PlateMaterial("béton", EA=E * d, EI=E * d**3 / 12, nu=nu, w=7.5 * kN))
appui = geo.PointSpring("appui", bord, k_y=ky)
structures: list[geo.Structure] = [dalle, appui]

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
poids = geo.Phase("poids", parent=k0, soil=sol, structures=structures)
r = geo.run(geo.Project("dalle circulaire", mesh=m.mesh, phases=[k0, poids], structures=structures,
                        model_type=geo.ModelType.AXISYMMETRY))["poids"]

mat = dalle.material
q, D, kGA = mat.w, mat.EI, 5 * mat.EA / (12 * (1 + nu))
w0 = q * a**4 * (5 + nu) / (64 * D * (1 + nu)) + q * a**2 / (4 * kGA) + q * a**2 / 2 / ky
nc, nb = m.mesh.node_of(centre), m.mesh.node_of(bord)
f, h = r.structures.plate_forces(dalle), r.structures.plate_hoop_forces(dalle)
print(f"flèche au centre {-r.displacement[nc, 1] * 1e3:.5f} mm (Mindlin {w0 * 1e3:.5f})")
print(f"M_r(0) = {f.M[f.nodes == nc][0] / kN:.4f}, M_theta(0) = {h.M[h.nodes == nc][0] / kN:.4f} kN m/m "
      f"(Mindlin {(3 + nu) * q * a**2 / 16 / kN:.4f})")
print(f"M_theta(a) = {h.M[h.nodes == nb][0] / kN:.4f} kN m/m (Mindlin {(1 - nu) * q * a**2 / 8 / kN:.4f}), "
      f"réaction {-r.structures.point_spring_force(appui).Fy / kN:.3f} kN/rad (q a²/2 = {q * a**2 / 2 / kN:.3f})")
assert abs(-r.displacement[nc, 1] / w0 - 1) < 1e-6
