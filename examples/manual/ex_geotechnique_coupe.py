# Sections in a gravity wall 4 m high modelled in volume: earth thrust on its back, forces in the wall.
import math

from grain import geo, geo_post
from grain.units import kPa

concrete = geo.SoilMaterial("concrete", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=24e3, E=20e9, nu=0.2)
sand = geo.SoilMaterial("sand", E=30e6, nu=0.3, c=1 * kPa, phi=math.radians(32), K0=0.47, gamma_unsat=18e3)
# clusters 1 to 3: the foundation, under the front, the wall and the fill; 4: the air in front; 5: the wall; 6: the fill
mesh = geo.mesh_layered_rectangle((0, 14), (0, 7), element_size=0.5, layer_boundaries=[3], vertical_cuts=[4, 6])
foundation = {1: sand, 2: sand, 3: sand}
in_place = geo.Phase("foundation", kind=geo.PhaseKind.K0_PROCEDURE, soil=foundation)
wall = geo.Phase("wall and fill", parent=in_place, soil=foundation | {5: concrete, 6: sand})
r = geo.run(geo.Project("gravity wall", mesh=mesh, phases=[in_place, wall]))["wall and fill"]
print(f"calculation completed: {r.completed}")

# the back of the wall, upwards: the line reads the stresses on its left, in the wall
f = geo_post.section(r, (6, 3), (6, 7)).total_forces()
print(f"fill on the back of the wall: thrust {-f.normal / 1e3:.1f} kN/m, friction {abs(f.shear) / 1e3:.1f} kN/m")
for z in (1.0, 2.0, 3.5):
    f = geo_post.section(r, (4, 7 - z), (6, 7 - z)).total_forces()
    print(f"wall, {z} m below the crest: N = {f.normal / 1e3:.1f} kN/m, V = {f.shear / 1e3:.1f} kN/m, "
          f"M = {f.moment / 1e3:.1f} kN.m/m; weight above: {24 * 2 * z:.1f} kN/m")
