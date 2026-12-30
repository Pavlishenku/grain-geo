# Fouille de 4 m butonnée (demi-coupe, axe de symétrie à gauche) : le buton s'échauffe de 25 K en
# été, puis la face de la paroi côté fouille se refroidit de 10 K en hiver.
import math

import numpy as np

from grain import geo
from grain.units import kN, kPa, MPa

ALPHA = 1.2e-5  # acier [1/K]


def rectangle(x0: float, y0: float, x1: float, y1: float) -> geo.SoilPolygon:
    return geo.SoilPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


ligne = geo.GeometryLine((5, 12), (5, 4), refinement=0.5, interface_left=True, interface_right=True)
appui = geo.GeometryPoint((5, 11))
m = geo.mesh_geometry(geo.Geometry([rectangle(0, 8, 5, 12), rectangle(5, 8, 20, 12), rectangle(0, 0, 20, 8)],
                                   lines=[ligne], points=[appui]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6))
sable = geo.SoilMaterial("sable", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3,
                         c=5 * kPa, phi=math.radians(32), psi=math.radians(2))
tout = {c.number: sable for c in m.partition.clusters}
fouille = m.partition.cluster_at((2, 10)).number
paroi = geo.Plate("paroi", ligne, geo.PlateMaterial("palplanches", EA=3.8e9, EI=7.6e7, w=1.4 * kN, expansion=ALPHA,
                                                    thermal_thickness=0.4))
interfaces = [geo.Interface("fouille", ligne, side=geo.InterfaceSide.RIGHT, R_inter=0.67),
              geo.Interface("terre", ligne, side=geo.InterfaceSide.LEFT, R_inter=0.67)]
tube = geo.AnchorMaterial("tube", EA=2.5e9, spacing=4.0, expansion=ALPHA)
buton = geo.Anchor("buton", appui, geo.FixedEnd((-1, 0), 5.0), tube)  # demi-longueur : jusqu'à l'axe
structures: list[geo.Structure] = [paroi, *interfaces, buton]

initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=tout)
ecran = geo.Phase("paroi et buton", parent=initiale, soil=tout, structures=structures)
creusee = geo.Phase("fouille", parent=ecran, soil={n: s for n, s in tout.items() if n != fouille}, structures=structures)
ete = geo.Phase("été", parent=creusee, soil=creusee.soil, structures=structures,
                heating={buton: geo.TemperatureChange(25.0)})
# la ligne descend : sa gauche est côté terre ; la face de droite, côté fouille, perd 10 K, la moyenne 5 K
hiver = geo.Phase("hiver", parent=creusee, soil=creusee.soil, structures=structures,
                  heating={paroi: geo.TemperatureChange(-5.0, difference=10.0)})
phases = [initiale, ecran, creusee, ete, hiver]
r = geo.run(geo.Project("fouille butonnée", mesh=m.mesh, phases=phases, structures=structures))
for p in (creusee, ete, hiver):
    s = r[p].structures
    print(f"{p.name:8s}: buton {s.anchor_force(buton) * tube.spacing / kN:7.1f} kN, "
          f"|M| max {np.abs(s.plate_forces(paroi).M).max() / kN:5.1f} kN m/m")
gain = (r[creusee].structures.anchor_force(buton) - r[ete].structures.anchor_force(buton)) * tube.spacing
bloque = tube.EA * ALPHA * 25
print(f"l'échauffement ajoute {gain / kN:.0f} kN, {100 * gain / bloque:.0f} % de E A alpha dT = {bloque / kN:.0f} kN")
assert 0 < gain < bloque
