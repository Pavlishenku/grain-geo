# Creep of salt (Norton's law): a circular gallery whose walls close with time.
import math

from grain import geo
from grain.units import MPa

DAY, YEAR = 86400.0, 365 * 86400.0
norton = geo.CreepMechanism(rate=0.2, exponent=5, reference_stress=10 * MPa, activation_energy=54e3)
creep = geo.RockCreep(norton, temperature=35)
for celsius in (20, 35, 60):
    print(f"at {celsius} °C, q = 10 MPa: {100 * YEAR * creep.strain_rate(10 * MPa, temperature=celsius):.2f} % per year")
salt = geo.SoilMaterial("salt", model=geo.SoilModel.LINEAR_ELASTIC, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0,
                       gamma_sat=0.0, E=25e9, nu=0.27, rock_creep=creep)

# an axisymmetric slice: the wall at 2.5 m from the axis, the pressure of the ground, 20 MPa, at 42.5 m
radius, far, pressure = 2.5, 42.5, 20 * MPa
grid = geo.mesh_layered_rectangle((radius, far), (0, 0.5), element_size=0.5)
sides = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
ground = geo.LineLoad((far, 0), (far, 0.5), qx=-pressure)
phases = [geo.Phase("initial", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: salt})]
phases.append(geo.Phase("excavation", parent=phases[-1], soil={1: salt}, line_loads=[ground]))
for name, duration in (("30 days", 30 * DAY), ("1 year", YEAR - 30 * DAY), ("5 years", 4 * YEAR), ("10 years", 5 * YEAR)):
    phases.append(geo.Phase(name, parent=phases[-1], soil={1: salt}, line_loads=[ground], duration=duration))
results = geo.run(geo.Project("gallery", mesh=grid, phases=phases, boundary=sides, model_type=geo.ModelType.AXISYMMETRY))

wall = int(grid.nodes[:, 0].argmin())
for phase in phases[1:]:
    r = results[phase]
    near = r.stress_points.x.argmin()
    print(f"{phase.name:10}: convergence {-1000 * r.displacement[wall, 0]:5.1f} mm, at the wall "
          f"q = {r.stress_points.effective_stress().q[near] / MPa:4.1f} MPa, creep {100 * r.stress_points.creep_strain[near]:.2f} %")

# the steady state of a thick tube: q in r^(-2/n), velocity of the wall
n = norton.exponent
q = math.sqrt(3) / n * pressure / (1 - (radius / far) ** (2 / n))
velocity = math.sqrt(3) / 2 * creep.strain_rate(q) * radius
calculated = (results["5 years"].displacement[wall, 0] - results["10 years"].displacement[wall, 0]) / (5 * YEAR)
print(f"velocity of the wall from 5 to 10 years: {1000 * YEAR * calculated:.2f} mm per year, steady state {1000 * YEAR * velocity:.2f}")
