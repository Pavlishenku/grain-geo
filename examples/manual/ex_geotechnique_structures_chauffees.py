# A strutted excavation of 4 m (half section, axis of symmetry on the left): the strut warms by 25 K
# in summer, then the face of the wall on the excavation side cools by 10 K in winter.
import math

import numpy as np

from grain import geo
from grain.units import kN, kPa, MPa

ALPHA = 1.2e-5  # steel [1/K]


def rectangle(x0: float, y0: float, x1: float, y1: float) -> geo.SoilPolygon:
    return geo.SoilPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


line = geo.GeometryLine((5, 12), (5, 4), refinement=0.5, interface_left=True, interface_right=True)
head = geo.GeometryPoint((5, 11))
m = geo.mesh_geometry(geo.Geometry([rectangle(0, 8, 5, 12), rectangle(5, 8, 20, 12), rectangle(0, 0, 20, 8)],
                                   lines=[line], points=[head]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6))
sand = geo.SoilMaterial("sand", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3,
                        c=5 * kPa, phi=math.radians(32), psi=math.radians(2))
everything = {c.number: sand for c in m.partition.clusters}
dug_cluster = m.partition.cluster_at((2, 10)).number
wall = geo.Plate("wall", line, geo.PlateMaterial("sheet piles", EA=3.8e9, EI=7.6e7, w=1.4 * kN, expansion=ALPHA,
                                                  thermal_thickness=0.4))
interfaces = [geo.Interface("excavation", line, side=geo.InterfaceSide.RIGHT, R_inter=0.67),
              geo.Interface("soil side", line, side=geo.InterfaceSide.LEFT, R_inter=0.67)]
pipe = geo.AnchorMaterial("pipe", EA=2.5e9, spacing=4.0, expansion=ALPHA)
strut = geo.Anchor("strut", head, geo.FixedEnd((-1, 0), 5.0), pipe)  # half length: to the axis
structures: list[geo.Structure] = [wall, *interfaces, strut]

initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=everything)
placed = geo.Phase("wall and strut", parent=initial, soil=everything, structures=structures)
dug = geo.Phase("excavation", parent=placed, soil={n: s for n, s in everything.items() if n != dug_cluster}, structures=structures)
summer = geo.Phase("summer", parent=dug, soil=dug.soil, structures=structures,
                   heating={strut: geo.TemperatureChange(25.0)})
# the line goes down: its left is the soil side; the right face, excavation side, loses 10 K, the mean 5 K
winter = geo.Phase("winter", parent=dug, soil=dug.soil, structures=structures,
                   heating={wall: geo.TemperatureChange(-5.0, difference=10.0)})
phases = [initial, placed, dug, summer, winter]
r = geo.run(geo.Project("strutted excavation", mesh=m.mesh, phases=phases, structures=structures))
for p in (dug, summer, winter):
    s = r[p].structures
    print(f"{p.name:8s}: strut {s.anchor_force(strut) * pipe.spacing / kN:7.1f} kN, "
          f"|M| max {np.abs(s.plate_forces(wall).M).max() / kN:5.1f} kN m/m")
added = (r[dug].structures.anchor_force(strut) - r[summer].structures.anchor_force(strut)) * pipe.spacing
held = pipe.EA * ALPHA * 25
print(f"warming adds {added / kN:.0f} kN, {100 * added / held:.0f} % of E A alpha dT = {held / kN:.0f} kN")
assert 0 < added < held
