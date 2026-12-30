# Empêcher le poinçonnement : une couche de Mohr-Coulomb sans poids (phi = 10°) tassée de 2 cm en
# œdomètre, traversée par une paroi souple jusqu'à 2 m de profondeur (d_eq = 0,6 m). L'état élastique
# œdométrique (sigma_h / sigma_v = 0,43) dépasse le critère (K_a = 0,70) : avec l'option, les points
# du sol sous le pied de la paroi, à moins de d_eq, restent élastiques.
import math

import numpy as np
from grain import geo
from grain.units import kPa, MPa

paroi_ligne = geo.GeometryLine((2, 0), (2, -2), refinement=0.5)
surface = geo.GeometryLine((0, 0), (4, 0))
m = geo.mesh_geometry(geo.Geometry([geo.SoilPolygon([(0, -4), (4, -4), (4, 0), (0, 0)])],
                                   lines=[paroi_ligne, surface]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6))
sable = geo.SoilMaterial("sable lâche", E=20 * MPa, nu=0.3, c=1 * kPa, phi=math.radians(10), psi=0.0,
                         gamma_unsat=0, gamma_sat=0)
d_eq, EA = 0.6, 1e-2
for option in (False, True):
    paroi = geo.Plate("paroi", paroi_ligne, geo.PlateMaterial("souple", EA=EA, EI=EA * d_eq**2 / 12),
                      prevent_punching=option)
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sable})
    tassement = geo.Phase("tassement", parent=k0, soil={1: sable}, structures=[paroi],
                          prescribed_displacements=[geo.PrescribedDisplacement(surface, uy=-0.02)])
    r = geo.run(geo.Project("poinçonnement", mesh=m.mesh, phases=[k0, tassement], structures=[paroi]))
    sp = r["tassement"].stress_points
    zone = (sp.y <= -2) & (np.hypot(sp.x - 2, sp.y + 2) <= d_eq)
    elastiques = int(np.sum(sp.status[zone] == geo.PlasticStatus.ELASTIC))
    print(f"prevent_punching={option} : {elastiques} points élastiques sur {int(zone.sum())} dans la zone "
          f"sous le pied, {int(np.sum(sp.status != geo.PlasticStatus.ELASTIC))} points plastiques en tout")
    assert elastiques == (zone.sum() if option else 0)
