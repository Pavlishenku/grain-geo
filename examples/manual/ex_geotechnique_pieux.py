# Embedded beam row: piles of 0.5 m at a spacing of 2 m, 10 m long, in an elastic layer, standing
# 0.5 m above the ground (in an inactive cluster) and loaded at their head by a geometry point;
# default interface stiffnesses (ISF G / L_s), then a load above the capacity (T_max L + F_max) / L_s.
import math
from grain import geo
from grain.units import kN, MPa

L, D, Ls = 10.0, 0.5, 2.0
e = 0.5
head = geo.GeometryPoint((0.0, e))
layer = geo.SoilPolygon([(-6, -16), (6, -16), (6, 0), (-6, 0)], refinement=0.6)
air = geo.SoilPolygon([(-6, 0), (6, 0), (6, e), (-6, e)], refinement=0.6)
m = geo.mesh_geometry(geo.Geometry([layer, air], points=[head]), options=geo.MeshOptions(element_type=geo.ElementType.T6))
ground = next(c.number for c in m.partition.clusters if c.interior[1] < 0)
soil = {ground: geo.SoilMaterial("sand", model=geo.SoilModel.LINEAR_ELASTIC, E=40 * MPa, nu=0.3,
                           gamma_unsat=0, gamma_sat=0)}
resistance = geo.PileResistance(T_max_head=40 * kN, T_max_foot=120 * kN, F_max=500 * kN)
concrete = geo.EmbeddedBeamMaterial("pile", E=30e3 * MPa, A=math.pi * D**2 / 4, I=math.pi * D**4 / 64, D=D,
                                 spacing=Ls, nu=0.2, resistance=resistance)
pile = geo.EmbeddedBeam("pile", (0.0, e), (0.0, -L), concrete, head_point=head)

# T_max varies from the head (y = e) to the foot; the skin acts on the part in the soil
T0 = resistance.T_max_head + (resistance.T_max_foot - resistance.T_max_head) * e / (L + e)
Q = ((T0 + resistance.T_max_foot) / 2 * L + resistance.F_max) / Ls  # capacity per metre
G = 40 * MPa / (2 * 1.3)
R_S = 2.5 * (Ls / D) ** -0.75 * G / Ls
print(f"capacity Q = {Q / kN:.1f} kN/m; default skin stiffness R_S = {R_S / MPa:.3f} MPa/m")

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
service = geo.Phase("service", parent=k0, soil=soil, structures=[pile],
                    point_loads=[geo.PointLoad(head, Fy=-0.4 * Q)])
failure = geo.Phase("failure", parent=k0, soil=soil, structures=[pile],
                    point_loads=[geo.PointLoad(head, Fy=-1.25 * Q)])
res = geo.run(geo.Project("piles", mesh=m.mesh, phases=[k0, service, failure], structures=[pile]))

f = res["service"].structures.embedded_beam_forces(pile)
print(f"service (0.4 Q): head settlement {-f.displacement[0, 0, 1] * 1e3:.2f} mm, "
      f"N at the head {f.N[0, 0] / kN:.1f} kN/m, foot force {f.foot_force / kN:.1f} kN/m")
r = res["failure"]
foot = r.structures.embedded_beam_forces(pile).foot_force
print(f"failure (1.25 Q): Sigma M_stage = {r.sum_m_stage:.4f} (Q / P = 0.8), "
      f"foot force {foot / kN:.1f} kN/m (F_max / L_s = {resistance.F_max / Ls / kN:.1f})")
assert abs(r.sum_m_stage - 0.8) < 5e-3
