# Câble scellé sur toute sa longueur (6 m, incliné de 30°) dans un terrain raide : tension donnée à la
# pose, puis traction croissante par une barre depuis l'air, au-delà de l'adhérence du coulis
# c_b + p' tan φ_b, où p' est le confinement du terrain autour du câble.
import math
from grain import geo
from grain.units import GPa, kN, kPa

angle, L, Ls = math.radians(30), 6.0, 2.0
d = (math.cos(angle), -math.sin(angle))
tete = (0.0, -1.0)
prise = geo.GeometryPoint((tete[0] - 3.0 * d[0], tete[1] - 3.0 * d[1]))  # dans l'air, sur l'axe du câble
terrain = geo.SoilPolygon([(-5, -9), (8, -9), (8, 0), (-5, 0)], refinement=0.8)
air = geo.SoilPolygon([(-5, 0), (8, 0), (8, 1), (-5, 1)], refinement=0.8)
m = geo.mesh_geometry(geo.Geometry([terrain, air], points=[prise]))
numero = next(c.number for c in m.partition.clusters if c.interior[1] < 0)
sol = {numero: geo.SoilMaterial("marne", model=geo.SoilModel.LINEAR_ELASTIC, E=2 * GPa, nu=0.3,
                                gamma_unsat=21e3, gamma_sat=21e3, K0=0.8)}
toron = geo.CableMaterial("toron", E=195 * GPa, A=5.6e-4, D=0.12, spacing=Ls, F_max_tension=900 * kN,
                          bond=geo.BondResistance(c=100 * kPa, phi=math.radians(25)))
cable = geo.EmbeddedBeam("câble", tete, (tete[0] + L * d[0], tete[1] + L * d[1]), toron)
barre = geo.Anchor("barre", prise, cable, geo.AnchorMaterial("barre", EA=200e3 * kN, spacing=Ls))
structures: list[geo.Structure] = [cable, barre]

k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
pose = geo.Phase("pose", parent=k0, soil=sol, structures=[cable], prestress={cable: 100 * kN})
traction = geo.Phase("traction", parent=k0, soil=sol, structures=structures, prestress={barre: 400 * kN})
res = geo.run(geo.Project("câble", mesh=m.mesh, phases=[k0, pose, traction], structures=structures))

f = res["pose"].structures.embedded_beam_forces(cable)
print(f"pose (P0 = 100 kN) : effort {f.N.max() * Ls / kN:.1f} kN au plus, nul aux deux bouts")
r = res["traction"]
f = r.structures.embedded_beam_forces(cable)
print(f"adhérence du coulis : {f.skin_limit.min() * Ls / kN:.1f} à {f.skin_limit.max() * Ls / kN:.1f} kN/m selon la profondeur")
print(f"traction : arrachement à {r.sum_m_stage * 400:.0f} kN sur les 400 demandés")
assert not r.completed
