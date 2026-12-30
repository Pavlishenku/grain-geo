# Springs: a 30 m raft on a Winkler foundation (line spring of stiffness k), loaded at its middle by a
# force P, above an inactive block; compared with Hetényi's infinite beam, w_0 = P λ / (2 k) and
# M_0 = P / (4 λ), λ = (k / (4 EI))^(1/4), which neglects the shear deformation of the plate (about
# 1 % here). A point spring then alone holds the end A against a horizontal thrust P at B.
from grain import geo
from grain.units import kN, MPa

L, k, P = 30.0, 20 * MPa, 100 * kN
line = geo.GeometryLine((0, 0), (L, 0), refinement=0.5)
A, C, B = geo.GeometryPoint((0, 0)), geo.GeometryPoint((L / 2, 0)), geo.GeometryPoint((L, 0))
block = geo.SoilPolygon([(-5, -1), (L + 5, -1), (L + 5, 0), (-5, 0)])
below = geo.SoilPolygon([(-5, -2), (L + 5, -2), (L + 5, -1), (-5, -1)])
m = geo.mesh_geometry(geo.Geometry([block, below], lines=[line], points=[A, C, B]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T15))
bottom = next(c.number for c in m.partition.clusters if c.interior[1] < -1)
soil = {bottom: geo.SoilMaterial("soil", model=geo.SoilModel.LINEAR_ELASTIC, E=10 * MPa, nu=0.3,
                                 gamma_unsat=0, gamma_sat=0)}
E, d = 30e3 * MPa, 0.5
raft = geo.Plate("raft", line, geo.PlateMaterial("concrete", EA=E * d, EI=E * d**3 / 12, nu=0.2))
winkler = geo.LineSpring("Winkler", line, k_n=k)
support = geo.PointSpring("support", A, k_x=1e12)
structures: list[geo.Structure] = [raft, winkler, support]

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
load = geo.Phase("load", parent=k0, soil=soil, structures=[raft, winkler], point_loads=[geo.PointLoad(C, Fy=-P)])
thrust = geo.Phase("thrust", parent=load, soil=soil, structures=structures,
                   point_loads=[geo.PointLoad(C, Fy=-P), geo.PointLoad(B, Fx=-P)])
res = geo.run(geo.Project("raft", mesh=m.mesh, phases=[k0, load, thrust], structures=structures))

EI = raft.material.EI
lam = (k / (4 * EI)) ** 0.25
r = res["load"]
w0 = -r.displacement[m.mesh.node_of(C), 1]
f = r.structures.plate_forces(raft)
M0 = f.M[f.nodes == m.mesh.node_of(C)].max()
t = r.structures.line_spring_tractions(winkler)
print(f"lambda L = {lam * L:.2f} ; w_0 = {w0 * 1e3:.4f} mm (Hetényi {P * lam / (2 * k) * 1e3:.4f}) ; "
      f"M_0 = {M0 / kN:.2f} kN m/m (Hetényi {P / (4 * lam) / kN:.2f})")
print(f"t_n under the load = {t.t_n[t.nodes == m.mesh.node_of(C)].min() / kN:.2f} kN/m² (-k w_0 = {-k * w0 / kN:.2f})")
a = res["thrust"].structures.point_spring_force(support)
print(f"thrust phase: spring at A, Fx = {a.Fx / kN:.2f} kN/m (thrust at B: {-P / kN:.0f} kN/m)")
assert abs(w0 / (P * lam / (2 * k)) - 1) < 2e-2 and abs(M0 / (P / (4 * lam)) - 1) < 1e-2 and abs(a.Fx + P) < 1e-6 * P
