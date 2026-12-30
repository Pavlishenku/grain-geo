# Closure of a circular tunnel in a brittle rock: the strength falls with the plastic strain.
import dataclasses

from grain import geo
from grain.units import GPa, MPa

softening = geo.RockSoftening(plastic_strain=0.01, residual_GSI=30)
brittle = geo.HoekBrown(sigma_ci=40 * MPa, m_i=10, GSI=60, softening=softening)
for eta in (0.0, 0.005, 0.01):
    c = brittle.constants(plastic_strain=eta)
    print(f"plastic strain {100 * eta:.1f} %: m_b = {c.m_b:.2f}, unconfined strength {brittle.sigma_ci * c.s**c.a / MPa:.2f} MPa")

# an axisymmetric slice: the wall at 3 m from the axis, the ground pressure, 25 MPa, at 60 m
radius, far, ground, support = 3.0, 60.0, 25 * MPa, 1 * MPa
mesh = geo.mesh_layered_rectangle((radius, far), (0, 0.5), element_size=0.25)
sides = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
wall = int(mesh.nodes[:, 0].argmin())
for name, criterion in (("without softening", dataclasses.replace(brittle, softening=None)), ("with softening", brittle)):
    rock = geo.SoilMaterial("rock", model=geo.SoilModel.HOEK_BROWN, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0, gamma_sat=0.0,
                            E=8 * GPa, nu=0.25, hoek_brown=criterion)
    phases = [geo.Phase("initial", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: rock})]
    for stage, pressure in (("in place", ground), ("excavation", support)):
        loads = [geo.LineLoad((far, 0), (far, 0.5), qx=-ground), geo.LineLoad((radius, 0), (radius, 0.5), qx=pressure)]
        phases.append(geo.Phase(stage, parent=phases[-1], soil={1: rock}, line_loads=loads))
    phases[-1] = dataclasses.replace(phases[-1], reset_displacements=True)
    end = geo.run(geo.Project("tunnel", mesh=mesh, phases=phases, boundary=sides, model_type=geo.ModelType.AXISYMMETRY))["excavation"]
    points = end.stress_points
    broken = points.x[points.status == geo.PlasticStatus.MOHR_COULOMB].max()
    print(f"{name}: the wall moves in by {-1000 * end.displacement[wall, 0]:.0f} mm, broken rock up to {broken:.1f} m from the axis")
