# Delayed closure of a circular tunnel: one Kelvin-Voigt unit and the strength of Mohr-Coulomb.
import math

from grain import geo
from grain.units import GPa, MPa

DAY = 86400.0
unit = geo.KelvinUnit(G=500 * MPa, viscosity=500 * MPa * 15 * DAY)
delayed = geo.Viscoelasticity([unit])
after = delayed.long_term(E=2 * GPa, nu=0.25)
print(f"retardation time {unit.retardation_time / DAY:.0f} days, in the long term E = {after.E / GPa:.2f} GPa and nu = {after.nu:.3f}")
rock = geo.SoilMaterial("rock", model=geo.SoilModel.MOHR_COULOMB, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0, gamma_sat=0.0,
                        E=2 * GPa, nu=0.25, c=1 * MPa, phi=math.radians(30), viscoelasticity=delayed)

# an axisymmetric slice: the wall at 3 m from the axis, the ground pressure, 6 MPa, at 45 m
radius, far, ground = 3.0, 45.0, 6 * MPa
mesh = geo.mesh_layered_rectangle((radius, far), (0, 0.5), element_size=0.25)
sides = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
wall = int(mesh.nodes[:, 0].argmin())
for support in (0.0, 0.5 * MPa):
    loads = [geo.LineLoad((far, 0), (far, 0.5), qx=-ground), geo.LineLoad((radius, 0), (radius, 0.5), qx=support)]
    phases = [geo.Phase("initial", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: rock})]
    phases.append(geo.Phase("excavation", parent=phases[-1], soil={1: rock}, line_loads=loads))
    for name, duration in (("15 days", 15 * DAY), ("60 days", 45 * DAY)):
        phases.append(geo.Phase(name, parent=phases[-1], soil={1: rock}, line_loads=loads, duration=duration))
    results = geo.run(geo.Project("tunnel", mesh=mesh, phases=phases, boundary=sides, model_type=geo.ModelType.AXISYMMETRY))
    closures = [-1000 * results[phase].displacement[wall, 0] for phase in phases[1:]]
    print(f"support {support / MPa:.1f} MPa: the wall moves by {closures[0]:.1f} mm at the excavation, "
          f"{closures[1]:.1f} mm after 15 days, {closures[2]:.1f} mm after 60 days")
