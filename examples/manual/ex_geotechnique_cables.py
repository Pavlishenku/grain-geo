# Cable grouted along its whole length (6 m, inclined by 30 degrees) in a stiff ground: a tension given
# when it is installed, then a growing pull by a bar from the air, beyond the bond of the grout
# c_b + p' tan phi_b, p' the confinement of the ground around the cable.
import math
from grain import geo
from grain.units import GPa, kN, kPa

angle, L, Ls = math.radians(30), 6.0, 2.0
d = (math.cos(angle), -math.sin(angle))
head = (0.0, -1.0)
hold = geo.GeometryPoint((head[0] - 3.0 * d[0], head[1] - 3.0 * d[1]))  # in the air, on the cable's axis
ground = geo.SoilPolygon([(-5, -9), (8, -9), (8, 0), (-5, 0)], refinement=0.8)
air = geo.SoilPolygon([(-5, 0), (8, 0), (8, 1), (-5, 1)], refinement=0.8)
m = geo.mesh_geometry(geo.Geometry([ground, air], points=[hold]))
number = next(c.number for c in m.partition.clusters if c.interior[1] < 0)
soil = {number: geo.SoilMaterial("marl", model=geo.SoilModel.LINEAR_ELASTIC, E=2 * GPa, nu=0.3,
                                 gamma_unsat=21e3, gamma_sat=21e3, K0=0.8)}
strand = geo.CableMaterial("strand", E=195 * GPa, A=5.6e-4, D=0.12, spacing=Ls, F_max_tension=900 * kN,
                           bond=geo.BondResistance(c=100 * kPa, phi=math.radians(25)))
cable = geo.EmbeddedBeam("cable", head, (head[0] + L * d[0], head[1] + L * d[1]), strand)
bar = geo.Anchor("bar", hold, cable, geo.AnchorMaterial("bar", EA=200e3 * kN, spacing=Ls))
structures: list[geo.Structure] = [cable, bar]

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
installed = geo.Phase("installed", parent=k0, soil=soil, structures=[cable], prestress={cable: 100 * kN})
pulled = geo.Phase("pulled", parent=k0, soil=soil, structures=structures, prestress={bar: 400 * kN})
res = geo.run(geo.Project("cable", mesh=m.mesh, phases=[k0, installed, pulled], structures=structures))

f = res["installed"].structures.embedded_beam_forces(cable)
print(f"installed (P0 = 100 kN): force of {f.N.max() * Ls / kN:.1f} kN at most, zero at both ends")
r = res["pulled"]
f = r.structures.embedded_beam_forces(cable)
print(f"bond of the grout: {f.skin_limit.min() * Ls / kN:.1f} to {f.skin_limit.max() * Ls / kN:.1f} kN/m with the depth")
print(f"pulled: out of the ground at {r.sum_m_stage * 400:.0f} kN of the 400 asked for")
assert not r.completed
