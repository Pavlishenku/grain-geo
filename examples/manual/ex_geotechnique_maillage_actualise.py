# Fill of 6 m on 10 m of soft clay, the water level at the surface of the ground: the same calculation in small displacements,
# with the updated mesh, then with the water pressures at the position of the soil. Half model, axis of the fill at x = 0.
import math

import numpy as np

from grain import geo
from grain.units import kPa

clay = geo.SoilMaterial("soft clay", gamma_unsat=15e3, gamma_sat=15e3, E=1000 * kPa, nu=0.3, c=25 * kPa, phi=math.radians(24))
sand = geo.SoilMaterial("fill", gamma_unsat=18e3, gamma_sat=20e3, E=10e6, nu=0.3, c=1 * kPa, phi=math.radians(32))
ground = geo.SoilPolygon([(0, 0), (40, 0), (40, 10), (0, 10)])
fill = geo.SoilPolygon([(0, 10), (20, 10), (8, 16), (0, 16)])
mesh = geo.mesh_geometry(geo.Geometry([ground, fill]), options=geo.MeshOptions(element_type=geo.ElementType.T6)).mesh
water = geo.PhreaticLevel([(0, 10), (40, 10)])

k0 = geo.Phase("ground", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay}, phreatic_level=water)
soils = {1: clay, 2: sand}
small = geo.Phase("small displacements", parent=k0, soil=soils, phreatic_level=water)
updated = geo.Phase("updated mesh", parent=k0, soil=soils, phreatic_level=water, updated_mesh=True)
drowned = geo.Phase("updated pressures", parent=k0, soil=soils, phreatic_level=water, updated_mesh=True,
                    updated_water_pressures=True)
results = geo.run(geo.Project("fill on soft clay", mesh=mesh, phases=[k0, small, updated, drowned]))

axis = int(np.argmin(np.hypot(*(mesh.nodes - (0, 10)).T)))
for phase in (small, updated, drowned):
    r = results[phase]
    assert r.completed, r.message
    print(f"{phase.name}: settlement of the ground on the axis {-r.displacement[axis, 1]:.3f} m")
