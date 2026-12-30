# Prevent punching: a weightless Mohr-Coulomb layer (phi = 10 degrees) settled by 2 cm in an
# oedometer, crossed by a flexible wall down to 2 m (d_eq = 0.6 m). The elastic oedometric state
# (sigma_h / sigma_v = 0.43) lies beyond the criterion (K_a = 0.70): with the option, the soil
# points below the wall's foot, within d_eq, stay elastic.
import math

import numpy as np
from grain import geo
from grain.units import kPa, MPa

wall_line = geo.GeometryLine((2, 0), (2, -2), refinement=0.5)
surface = geo.GeometryLine((0, 0), (4, 0))
m = geo.mesh_geometry(geo.Geometry([geo.SoilPolygon([(0, -4), (4, -4), (4, 0), (0, 0)])],
                                   lines=[wall_line, surface]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6))
sand = geo.SoilMaterial("loose sand", E=20 * MPa, nu=0.3, c=1 * kPa, phi=math.radians(10), psi=0.0,
                        gamma_unsat=0, gamma_sat=0)
d_eq, EA = 0.6, 1e-2
for option in (False, True):
    wall = geo.Plate("wall", wall_line, geo.PlateMaterial("flexible", EA=EA, EI=EA * d_eq**2 / 12),
                     prevent_punching=option)
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sand})
    settlement = geo.Phase("settlement", parent=k0, soil={1: sand}, structures=[wall],
                           prescribed_displacements=[geo.PrescribedDisplacement(surface, uy=-0.02)])
    r = geo.run(geo.Project("punching", mesh=m.mesh, phases=[k0, settlement], structures=[wall]))
    sp = r["settlement"].stress_points
    zone = (sp.y <= -2) & (np.hypot(sp.x - 2, sp.y + 2) <= d_eq)
    elastic = int(np.sum(sp.status[zone] == geo.PlasticStatus.ELASTIC))
    print(f"prevent_punching={option} : {elastic} elastic points out of {int(zone.sum())} in the zone "
          f"below the foot, {int(np.sum(sp.status != geo.PlasticStatus.ELASTIC))} plastic points in all")
    assert elastic == (zone.sum() if option else 0)
