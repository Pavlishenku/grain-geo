# Tirant d'ancrage : partie libre de 4 m (ancrage nœud à nœud, précontraint) depuis la tête A, au-dessus
# du terrain, jusqu'à un bulbe de scellement de 5 m (pieu ancré sans pointe), incliné de 15° dans une
# couche élastique ; précontrainte de service, puis précontrainte supérieure à la résistance à
# l'arrachement T_max L_g.
import math
from grain import geo
from grain.units import kN, MPa

theta, Lf, Lg, Ls = math.radians(15), 4.0, 5.0, 2.0
d = (math.cos(theta), -math.sin(theta))
A = geo.GeometryPoint((0.0, 0.5))
tete = (A.position[0] + Lf * d[0], A.position[1] + Lf * d[1])
pied = (tete[0] + Lg * d[0], tete[1] + Lg * d[1])
couche = geo.SoilPolygon([(-1, -10), (12, -10), (12, 0), (-1, 0)], refinement=0.8)
air = geo.SoilPolygon([(-1, 0), (12, 0), (12, 1), (-1, 1)], refinement=0.8)
m = geo.mesh_geometry(geo.Geometry([couche, air], points=[A]), options=geo.MeshOptions(element_type=geo.ElementType.T6))
terrain = next(c.number for c in m.partition.clusters if c.interior[1] < 0)
sol = {terrain: geo.SoilMaterial("argile raide", model=geo.SoilModel.LINEAR_ELASTIC, E=60 * MPa, nu=0.3,
                                 gamma_unsat=0, gamma_sat=0)}
D = 0.15
adherence = geo.PileResistance(T_max_head=60 * kN, T_max_foot=60 * kN)
coulis = geo.EmbeddedBeamMaterial("coulis", E=30e3 * MPa, A=math.pi * D**2 / 4, I=math.pi * D**4 / 64, D=D,
                                  spacing=Ls, nu=0.2, behaviour=geo.EmbeddedBeamBehaviour.GROUT_BODY,
                                  resistance=adherence)
scellement = geo.EmbeddedBeam("scellement", tete, pied, coulis)
tirant = geo.Anchor("tirant", A, scellement, geo.AnchorMaterial("partie libre", EA=200e3 * kN, spacing=Ls))
structures: list[geo.Structure] = [tirant, scellement]

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
service = geo.Phase("service", parent=k0, soil=sol, structures=structures, prestress={tirant: 200 * kN})
arrachement = geo.Phase("arrachement", parent=k0, soil=sol, structures=structures, prestress={tirant: 375 * kN})
res = geo.run(geo.Project("tirant", mesh=m.mesh, phases=[k0, service, arrachement], structures=structures))

f = res["service"].structures.embedded_beam_forces(scellement)
u_tete = f.displacement[0, 0, 0] * d[0] + f.displacement[0, 0, 1] * d[1]
print(f"service (P0 = 200 kN) : effort du tirant {res['service'].structures.anchor_force(tirant) * Ls / kN:.1f} kN, "
      f"tête du scellement déplacée de {-u_tete * 1e3:.3f} mm vers A, N en tête {f.N[0, 0] * Ls / kN:.1f} kN")
capacite = adherence.T_max_head * Lg
r = res["arrachement"]
print(f"arrachement (P0 = 375 kN) : Sigma M_stage = {r.sum_m_stage:.4f} "
      f"(T_max L_g / P0 = {capacite / (375 * kN):.4f})")
assert abs(r.sum_m_stage - capacite / (375 * kN)) < 5e-3
