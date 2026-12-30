# Heat in the ground. 1) A saturated soil at 4 °C whose surface is held at -6 °C: the freezing
# front after 30 days, compared with Neumann's solution (Carslaw and Jaeger 1959, 11.2). 2) An
# energy pile of 20 m (axisymmetry): the heat its fluid takes from the ground in winter.
import math

import numpy as np

from grain import geo
from grain import geo_thermal as gt

day = 86400.0

# 1) freezing: the water changes phase between -0.05 and +0.05 °C
mesh = geo.mesh_layered_rectangle((0, 5), (0, 0.1), element_size=0.1)
soil = geo.GroundwaterFlow(mesh, {1: geo.FlowMaterial(k_x=1e-9, porosity=0.4)})
silt = gt.ThermalMaterial(conductivity=3.0, specific_heat=800.0, density=2650.0,
                           freezing=gt.TableFreezing([(-0.05, 0.0), (0.05, 1.0)]))
freezing = gt.HeatTransfer(soil, {1: silt}, [gt.TemperatureBoundary((0, 0), (0, 0.1), -6.0)],
                      water=gt.ConstantWater())
times = [30 * day * (k / 100) ** 1.5 for k in range(101)]
state = freezing.transient(4.0, times)[-1]

frozen = silt.at(-6.0, porosity=0.4, water=gt.ConstantWater())
liquid = silt.at(4.0, porosity=0.4, water=gt.ConstantWater())
a_f = frozen.conductivity_x / frozen.heat_capacity  # diffusivities [m²/s]
a_u = liquid.conductivity_x / liquid.heat_capacity
latent = 334e3 * 917 * 0.4  # [J/m³]


def neumann(g: float) -> float:
    r = math.sqrt(a_f / a_u)
    return (math.exp(-g * g) / math.erf(g)
            - liquid.conductivity_x / frozen.conductivity_x * r * 4 * math.exp(-(g * r) ** 2) / (6 * math.erfc(g * r))
            - g * latent * math.sqrt(math.pi) / (frozen.heat_capacity * 6))


low, high = 1e-3, 2.0
while high - low > 1e-10:
    middle = (low + high) / 2
    low, high = (middle, high) if neumann(middle) > 0 else (low, middle)
front = 2 * low * math.sqrt(a_f * times[-1])
points = state.points()
computed = points.x[points.ice_saturation > 0.5].max()
print(f"freezing front after 30 days: {computed:.2f} m (Neumann: {front:.2f} m)")
assert abs(computed - front) < 0.05

# 2) the energy pile: radius 0.5 m; the pipe goes down along the axis
geometry = geo.Geometry([geo.SoilPolygon([(0, 0), (15, 0), (15, 30), (0, 30)]),
                          geo.SoilPolygon([(0, 10), (0.5, 10), (0.5, 30), (0, 30)])])
mesh = geo.mesh_geometry(geometry, options=geo.MeshOptions(element_type=geo.ElementType.T6)).mesh
ground = geo.GroundwaterFlow(mesh, {c: geo.FlowMaterial(k_x=1e-9, porosity=0.3) for c in (1, 2)},
                              axisymmetric=True)
clay = gt.ThermalMaterial(conductivity=2.4, specific_heat=900.0)
concrete = gt.ThermalMaterial(conductivity=2.8, specific_heat=950.0)
pipe = gt.HeatExchanger([(0, 30), (0, 10)], inlet_temperature=2.0, heat_flow=400.0, conductance=15.0,
                        heat_content=3000.0)
pile = gt.HeatTransfer(ground, {1: clay, 2: concrete}, [gt.TemperatureBoundary((0, 30), (15, 30), 12.0),
                                                       gt.TemperatureBoundary((15, 0), (15, 30), 12.0)],
                       exchangers=[pipe])
days = np.concatenate([np.linspace(0, 1, 11), np.linspace(1, 10, 19)[1:], np.linspace(10, 90, 41)[1:]])
for state in pile.transient(12.0, (days * day).tolist()):
    if round(state.time / day, 6) in (1, 10, 30, 90):
        fluid = state.exchangers[0]
        print(f"{state.time / day:4.0f} d: {fluid.extracted:4.0f} W, outlet at {fluid.outlet_temperature:.2f} °C")
