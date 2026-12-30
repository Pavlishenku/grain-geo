# From a cone penetration sounding to the model: classification, layers, parameters, then section and materials.
# The sounding is made up; with a file: (test,) = cpt.read("sounding.gef")
import math

from grain import cpt, geo
from grain.units import kPa

depth = [0.05 * i for i in range(1, 241)]                          # 12 m, a reading every 5 cm
sand = [z <= 5.0 for z in depth]
q_c = [(7000 + 900 * z) * kPa if s else (450 + 40 * z) * kPa for z, s in zip(depth, sand)]
f_s = [0.006 * q if s else 0.035 * q for q, s in zip(q_c, sand)]
u_2 = [9.81 * kPa * max(0.0, z - 2.0) * (1.0 if s else 3.0) for z, s in zip(depth, sand)]

test = cpt.ConePenetrationTest(depth, q_c, f_s, u_2, area_ratio=0.80, name="S1", ground_level=0.0)
result = test.interpret(cpt.Settings(water_depth=2.0, N_kt=15.0))
for layer in result.layers:
    print(f"{layer.top:4.1f} to {layer.base:4.1f} m: zone {layer.zone} (Ic = {layer.I_c:.2f})")
    if layer.phi is not None:
        print(f"    friction angle {math.degrees(layer.phi.mean):.0f}°")
    if layer.s_u is not None:
        print(f"    undrained strength {layer.s_u.mean / kPa:.0f} kPa, standard deviation {layer.s_u.deviation / kPa:.0f} kPa")

# the materials and the section of the model, to be reviewed with the tests of the site
materials = [layer.material(f"layer {i + 1}") for i, layer in enumerate(result.layers)]
for m in materials:
    print(f"{m.name}: E' = {m.E / 1e6:.0f} MPa, {m.drainage.value}, k = {m.k_x:.1e} m/s")
section = geo.Stratigraphy([result.borehole(x=0.0)], x_range=(0.0, 30.0), base=-12.0)
print(f"{len(section.layers())} layers in the section, water table at {section.boreholes[0].phreatic_level:.1f} m")
