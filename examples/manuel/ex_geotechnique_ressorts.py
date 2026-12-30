# Ressorts : un radier de 30 m sur une fondation de Winkler (ressort linéique de raideur k), chargé en
# son milieu par une force P, au-dessus d'un bloc inactif ; comparé à la poutre infinie de Hetényi,
# w_0 = P λ / (2 k) et M_0 = P / (4 λ), λ = (k / (4 EI))^(1/4), qui néglige la déformation d'effort
# tranchant de la plaque (environ 1 % ici). Un ressort ponctuel retient ensuite seul l'extrémité A
# d'une poussée horizontale P en B.
from grain import geo
from grain.units import kN, MPa

L, k, P = 30.0, 20 * MPa, 100 * kN
ligne = geo.GeometryLine((0, 0), (L, 0), refinement=0.5)
A, C, B = geo.GeometryPoint((0, 0)), geo.GeometryPoint((L / 2, 0)), geo.GeometryPoint((L, 0))
bloc = geo.SoilPolygon([(-5, -1), (L + 5, -1), (L + 5, 0), (-5, 0)])
dessous = geo.SoilPolygon([(-5, -2), (L + 5, -2), (L + 5, -1), (-5, -1)])
m = geo.mesh_geometry(geo.Geometry([bloc, dessous], lines=[ligne], points=[A, C, B]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T15))
fond = next(c.number for c in m.partition.clusters if c.interior[1] < -1)
sol = {fond: geo.SoilMaterial("sol", model=geo.SoilModel.LINEAR_ELASTIC, E=10 * MPa, nu=0.3,
                              gamma_unsat=0, gamma_sat=0)}
E, d = 30e3 * MPa, 0.5
radier = geo.Plate("radier", ligne, geo.PlateMaterial("béton", EA=E * d, EI=E * d**3 / 12, nu=0.2))
winkler = geo.LineSpring("Winkler", ligne, k_n=k)
appui = geo.PointSpring("appui", A, k_x=1e12)
structures: list[geo.Structure] = [radier, winkler, appui]

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
charge = geo.Phase("charge", parent=k0, soil=sol, structures=[radier, winkler], point_loads=[geo.PointLoad(C, Fy=-P)])
poussee = geo.Phase("appui", parent=charge, soil=sol, structures=structures,
                     point_loads=[geo.PointLoad(C, Fy=-P), geo.PointLoad(B, Fx=-P)])
res = geo.run(geo.Project("radier", mesh=m.mesh, phases=[k0, charge, poussee], structures=structures))

EI = radier.material.EI
lam = (k / (4 * EI)) ** 0.25
r = res["charge"]
w0 = -r.displacement[m.mesh.node_of(C), 1]
f = r.structures.plate_forces(radier)
M0 = f.M[f.nodes == m.mesh.node_of(C)].max()
t = r.structures.line_spring_tractions(winkler)
print(f"lambda L = {lam * L:.2f} ; w_0 = {w0 * 1e3:.4f} mm (Hetényi {P * lam / (2 * k) * 1e3:.4f}) ; "
      f"M_0 = {M0 / kN:.2f} kN m/m (Hetényi {P / (4 * lam) / kN:.2f})")
print(f"t_n sous la charge = {t.t_n[t.nodes == m.mesh.node_of(C)].min() / kN:.2f} kN/m² (-k w_0 = {-k * w0 / kN:.2f})")
a = res["appui"].structures.point_spring_force(appui)
print(f"phase appui : ressort en A, Fx = {a.Fx / kN:.2f} kN/m (poussée en B : {-P / kN:.0f} kN/m)")
assert abs(w0 / (P * lam / (2 * k)) - 1) < 2e-2 and abs(M0 / (P / (4 * lam)) - 1) < 1e-2 and abs(a.Fx + P) < 1e-6 * P
