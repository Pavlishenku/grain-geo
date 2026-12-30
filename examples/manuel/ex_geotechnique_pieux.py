# Rangée de pieux ancrés : pieux de 0,5 m espacés de 2 m, de 10 m de long, dans une couche élastique,
# dépassant de 0,5 m du terrain (dans un cluster inactif) et chargés en tête par un point de la
# géométrie ; raideurs d'interface par défaut (ISF G / L_s), puis une charge supérieure à la
# capacité (T_max L + F_max) / L_s.
import math
from grain import geo
from grain.units import kN, MPa

L, D, Ls = 10.0, 0.5, 2.0
e = 0.5
tete = geo.GeometryPoint((0.0, e))
couche = geo.SoilPolygon([(-6, -16), (6, -16), (6, 0), (-6, 0)], refinement=0.6)
air = geo.SoilPolygon([(-6, 0), (6, 0), (6, e), (-6, e)], refinement=0.6)
m = geo.mesh_geometry(geo.Geometry([couche, air], points=[tete]), options=geo.MeshOptions(element_type=geo.ElementType.T6))
terrain = next(c.number for c in m.partition.clusters if c.interior[1] < 0)
sol = {terrain: geo.SoilMaterial("sable", model=geo.SoilModel.LINEAR_ELASTIC, E=40 * MPa, nu=0.3,
                           gamma_unsat=0, gamma_sat=0)}
resistance = geo.PileResistance(T_max_head=40 * kN, T_max_foot=120 * kN, F_max=500 * kN)
beton = geo.EmbeddedBeamMaterial("pieu", E=30e3 * MPa, A=math.pi * D**2 / 4, I=math.pi * D**4 / 64, D=D,
                                 spacing=Ls, nu=0.2, resistance=resistance)
pieu = geo.EmbeddedBeam("pieu", (0.0, e), (0.0, -L), beton, head_point=tete)

# T_max varie de la tête (y = e) au pied ; le frottement agit sur la partie dans le sol
T0 = resistance.T_max_head + (resistance.T_max_foot - resistance.T_max_head) * e / (L + e)
Q = ((T0 + resistance.T_max_foot) / 2 * L + resistance.F_max) / Ls  # capacité par mètre
G = 40 * MPa / (2 * 1.3)
R_S = 2.5 * (Ls / D) ** -0.75 * G / Ls
print(f"capacité Q = {Q / kN:.1f} kN/m ; raideur de frottement par défaut R_S = {R_S / MPa:.3f} MPa/m")

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
service = geo.Phase("service", parent=k0, soil=sol, structures=[pieu],
                    point_loads=[geo.PointLoad(tete, Fy=-0.4 * Q)])
rupture = geo.Phase("rupture", parent=k0, soil=sol, structures=[pieu],
                    point_loads=[geo.PointLoad(tete, Fy=-1.25 * Q)])
res = geo.run(geo.Project("pieux", mesh=m.mesh, phases=[k0, service, rupture], structures=[pieu]))

f = res["service"].structures.embedded_beam_forces(pieu)
print(f"service (0,4 Q) : tassement de tête {-f.displacement[0, 0, 1] * 1e3:.2f} mm, "
      f"N en tête {f.N[0, 0] / kN:.1f} kN/m, effort de pied {f.foot_force / kN:.1f} kN/m")
r = res["rupture"]
pied = r.structures.embedded_beam_forces(pieu).foot_force
print(f"rupture (1,25 Q) : Sigma M_stage = {r.sum_m_stage:.4f} (Q / P = 0,8), "
      f"effort de pied {pied / kN:.1f} kN/m (F_max / L_s = {resistance.F_max / Ls / kN:.1f})")
assert abs(r.sum_m_stage - 0.8) < 5e-3
