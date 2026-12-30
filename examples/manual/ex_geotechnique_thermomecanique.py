# Temperatures in the phases. 1) A layer of silt freezes: the swelling of the water lifts it,
# compared with the formula. 2) A point heat source in a saturated stiff clay (axisymmetry):
# the excess pressure rises then dissipates, compared with Booker and Savvidou (1985).
import math

from grain import geo
from grain import geo_thermal as gt

# 1) freezing, eps_x = eps_z = 0 and sigma_y = 0: eps_y = eps_free (1 + nu) / (1 - nu)
nu, porosity, residual = 0.3, 0.4, 0.2
silt = geo.SoilMaterial(
    "silt", model=geo.SoilModel.LINEAR_ELASTIC, E=30e6, nu=nu, porosity=porosity,
    thermal=gt.ThermalMaterial(conductivity=3.0, specific_heat=800.0, expansion=1e-5,
                               freezing=gt.TableFreezing([(-1.0, residual), (0.0, 1.0)])))
mesh = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=0.5)
water_table = geo.PhreaticLevel([(0, 2), (1, 2)])
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: silt}, phreatic_level=water_table,
                     temperature=gt.GeothermalGradient(4.0, 2, 0))
freezing = geo.Phase("freezing", parent=initial, soil={1: silt}, phreatic_level=water_table,
                temperature=gt.GeothermalGradient(-6.0, 2, 0))
result = geo.run(geo.Project("freezing", mesh=mesh, phases=[initial, freezing], water=gt.ConstantWater()))[freezing]
free = 1e-5 * -10 + porosity * (1 - residual) * (1000 / 917 - 1) / 3  # contraction, then ice
heave = float(result.displacement[:, 1].max())
print(f"heave by freezing: {1e3 * heave:.2f} mm (formula: {2e3 * free * (1 + nu) / (1 - nu):.2f} mm)")
assert abs(heave - 2 * free * (1 + nu) / (1 - nu)) < 1e-6

# 2) the source of 300 W; the half space above it receives half of it
clay = geo.SoilMaterial(
    "stiff clay", model=geo.SoilModel.LINEAR_ELASTIC, E=5e9, nu=0.3, nu_u=0.4999, porosity=0.16, k_x=1.962e-13,
    thermal=gt.ThermalMaterial(conductivity=1.838, specific_heat=917.654, density=2290.0, expansion=1.5e-5))
radius = 20.0
ground = geo.Geometry([geo.SoilPolygon([(0, 0), (radius, 0), (radius, radius), (0, radius)])],
                      points=[geo.GeometryPoint((0, 0), 0.1)])
mesh = geo.mesh_geometry(ground, options=geo.MeshOptions(coarseness=geo.Coarseness.VERY_COARSE)).mesh
water_table = geo.PhreaticLevel([(0, radius), (radius, radius)])
rest = geo.Phase("rest", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay}, phreatic_level=water_table,
                  temperature=gt.GeothermalGradient(0.0, 0, 0))
years = 0.3
duration = years * 365.25 * 86400
heating = geo.Phase(
    "heating", kind=geo.PhaseKind.FULLY_COUPLED, parent=rest, soil={1: clay}, phreatic_level=water_table,
    temperature=gt.TransientTemperature(sources=[gt.PointHeatSource((0, 0), 150.0)]),
    flow_deformation=geo.FlowDeformation(
        duration=duration, first_time_step=2e3, max_time_step=2e5,
        conditions=[geo.HeadBoundary((radius, 0), (radius, radius), radius), geo.HeadBoundary((0, radius), (radius, radius), radius)]))
project = geo.Project("heat source", mesh=mesh, phases=[rest, heating], model_type=geo.ModelType.AXISYMMETRY,
                     boundary=geo.BoundaryConditions(y_min=geo.Fixity.NORMAL),  # plane of symmetry
                     water=gt.ConstantWater(density=1000.0, specific_heat=4280.0, expansion=4e-4),
                     tracked=geo.TrackedPoints(stress_points=[(1, 0)]))
result = geo.run(project)[heating]
tracked = result.tracked_stress_points[0]

conductivity = 0.84 * 1.838 + 0.16 * 0.6
capacity = 0.84 * 2290 * 917.654 + 0.16 * 1000 * 4280
diffusivity = conductivity / capacity
modulus = 5e9 * 0.7 / (1.3 * 0.4)  # oedometric
consolidation = 1.962e-13 / 9810 * modulus
pore_expansion = 0.84 * 4.5e-5 + 0.16 * 4e-4  # of the grains and the water
skeleton = 5e9 / (3 * 0.4) * 4.5e-5


def excess_pressure(r: float, t: float) -> float:
    def f(a: float) -> float:
        return math.erfc(r / (2 * math.sqrt(a * t)))
    x = (pore_expansion * modulus - skeleton) / (1 - consolidation / diffusivity)
    return x * 300 / (4 * math.pi * conductivity * r) * (f(diffusivity) - f(consolidation))


times = [step.time for step in result.history]
x, y = tracked.position
distance = math.hypot(x, y)
for days in (20, 40, 60, 100):
    i = min(range(len(times)), key=lambda k: abs(times[k] - days * 86400))
    computed = float(tracked.states.p_water[i]) - 9810 * (radius - y)
    exact = excess_pressure(distance, times[i])
    print(f"{times[i] / 86400:4.0f} d at 1 m: {tracked.states.temperature[i]:5.1f} °C, excess pressure {computed / 1e3:5.0f} kPa "
          f"(solution: {exact / 1e3:.0f})")
    assert abs(computed - exact) < 0.04 * exact
