# Tie-back: a free length of 4 m (node-to-node anchor, prestressed) from the head A, above the
# ground, to a grout body of 5 m (embedded beam without foot), inclined by 15 degrees in an elastic
# layer; a service prestress, then a prestress above the pull-out resistance T_max L_g.
import math
from grain import geo
from grain.units import kN, MPa

theta, Lf, Lg, Ls = math.radians(15), 4.0, 5.0, 2.0
d = (math.cos(theta), -math.sin(theta))
A = geo.GeometryPoint((0.0, 0.5))
head = (A.position[0] + Lf * d[0], A.position[1] + Lf * d[1])
foot = (head[0] + Lg * d[0], head[1] + Lg * d[1])
layer = geo.SoilPolygon([(-1, -10), (12, -10), (12, 0), (-1, 0)], refinement=0.8)
air = geo.SoilPolygon([(-1, 0), (12, 0), (12, 1), (-1, 1)], refinement=0.8)
m = geo.mesh_geometry(geo.Geometry([layer, air], points=[A]), options=geo.MeshOptions(element_type=geo.ElementType.T6))
ground = next(c.number for c in m.partition.clusters if c.interior[1] < 0)
soil = {ground: geo.SoilMaterial("stiff clay", model=geo.SoilModel.LINEAR_ELASTIC, E=60 * MPa, nu=0.3,
                                 gamma_unsat=0, gamma_sat=0)}
D = 0.15
bond = geo.PileResistance(T_max_head=60 * kN, T_max_foot=60 * kN)
grout = geo.EmbeddedBeamMaterial("grout", E=30e3 * MPa, A=math.pi * D**2 / 4, I=math.pi * D**4 / 64, D=D,
                                  spacing=Ls, nu=0.2, behaviour=geo.EmbeddedBeamBehaviour.GROUT_BODY,
                                  resistance=bond)
body = geo.EmbeddedBeam("grout body", head, foot, grout)
tie_back = geo.Anchor("tie-back", A, body, geo.AnchorMaterial("free length", EA=200e3 * kN, spacing=Ls))
structures: list[geo.Structure] = [tie_back, body]

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
service = geo.Phase("service", parent=k0, soil=soil, structures=structures, prestress={tie_back: 200 * kN})
pull_out = geo.Phase("pull-out", parent=k0, soil=soil, structures=structures, prestress={tie_back: 375 * kN})
res = geo.run(geo.Project("tie-back", mesh=m.mesh, phases=[k0, service, pull_out], structures=structures))

f = res["service"].structures.embedded_beam_forces(body)
u_head = f.displacement[0, 0, 0] * d[0] + f.displacement[0, 0, 1] * d[1]
print(f"service (P0 = 200 kN): tie-back force {res['service'].structures.anchor_force(tie_back) * Ls / kN:.1f} kN, "
      f"head of the grout body moved by {-u_head * 1e3:.3f} mm towards A, N at the head {f.N[0, 0] * Ls / kN:.1f} kN")
capacity = bond.T_max_head * Lg
r = res["pull-out"]
print(f"pull-out (P0 = 375 kN): Sigma M_stage = {r.sum_m_stage:.4f} "
      f"(T_max L_g / P0 = {capacity / (375 * kN):.4f})")
assert abs(r.sum_m_stage - capacity / (375 * kN)) < 5e-3
