# Remblai de 6 m sur 10 m d'argile molle, la nappe à la surface du terrain : le même calcul en petits déplacements, en
# maillage actualisé, puis avec les pressions de l'eau prises à la position du sol. Demi-modèle, axe du remblai en x = 0.
import math

import numpy as np

from grain import geo
from grain.units import kPa

argile = geo.SoilMaterial("argile molle", gamma_unsat=15e3, gamma_sat=15e3, E=1000 * kPa, nu=0.3, c=25 * kPa, phi=math.radians(24))
sable = geo.SoilMaterial("remblai", gamma_unsat=18e3, gamma_sat=20e3, E=10e6, nu=0.3, c=1 * kPa, phi=math.radians(32))
terrain = geo.SoilPolygon([(0, 0), (40, 0), (40, 10), (0, 10)])
remblai = geo.SoilPolygon([(0, 10), (20, 10), (8, 16), (0, 16)])
maillage = geo.mesh_geometry(geo.Geometry([terrain, remblai]), options=geo.MeshOptions(element_type=geo.ElementType.T6)).mesh
nappe = geo.PhreaticLevel([(0, 10), (40, 10)])

k0 = geo.Phase("terrain", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile}, phreatic_level=nappe)
sols = {1: argile, 2: sable}
petits = geo.Phase("petits déplacements", parent=k0, soil=sols, phreatic_level=nappe)
actualise = geo.Phase("maillage actualisé", parent=k0, soil=sols, phreatic_level=nappe, updated_mesh=True)
noye = geo.Phase("pressions actualisées", parent=k0, soil=sols, phreatic_level=nappe, updated_mesh=True,
                 updated_water_pressures=True)
resultats = geo.run(geo.Project("remblai sur argile molle", mesh=maillage, phases=[k0, petits, actualise, noye]))

axe = int(np.argmin(np.hypot(*(maillage.nodes - (0, 10)).T)))
for phase in (petits, actualise, noye):
    r = resultats[phase]
    assert r.completed, r.message
    print(f"{phase.name} : tassement du terrain sur l'axe {-r.displacement[axe, 1]:.3f} m")
