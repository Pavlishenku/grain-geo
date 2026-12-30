# Swelling of a marl (Grob's law) around a circular tunnel: the closure and the effect of the support.
from grain import geo
from grain.units import MPa, kPa

DAY = 86400.0
swelling = geo.RockSwelling(potential=0.03, largest_pressure=1500 * kPa, rate=2.5e-3 / DAY)
for p in (10, 100, 500, 1500):
    print(f"under {p:4} kPa: final swelling {100 * swelling.final_strain(p * kPa):.2f} %")
marl = geo.SoilMaterial("marl", model=geo.SoilModel.LINEAR_ELASTIC, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0,
                        gamma_sat=0.0, E=250 * MPa, nu=0.35, rock_swelling=swelling)

# an axisymmetric slice: the wall 5 m from the axis, the ground pressure, 1.2 MPa, at 50 m
radius, far, ground = 5.0, 50.0, 1.2 * MPa
mesh = geo.mesh_layered_rectangle((radius, far), (0, 0.5), element_size=0.5)
edges = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
wall = int(mesh.nodes[:, 0].argmin())
for support in (0.0, 100 * kPa, 300 * kPa):
    loads = [geo.LineLoad((far, 0), (far, 0.5), qx=-ground), geo.LineLoad((radius, 0), (radius, 0.5), qx=support)]
    phases = [geo.Phase("initial", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: marl})]
    phases.append(geo.Phase("excavation", parent=phases[-1], soil={1: marl}, line_loads=loads))
    for name, duration in (("100 days", 100 * DAY), ("10 years", 3550 * DAY)):
        phases.append(geo.Phase(name, parent=phases[-1], soil={1: marl}, line_loads=loads, duration=duration))
    results = geo.run(geo.Project("tunnel", mesh=mesh, phases=phases, boundary=edges, model_type=geo.ModelType.AXISYMMETRY))
    start = results["excavation"].displacement[wall, 0]
    closures = [1000 * (start - results[name].displacement[wall, 0]) for name in ("100 days", "10 years")]
    points = results["10 years"].stress_points
    reach = points.x[points.swelling_strain > 0.01].max() - radius
    print(f"support {support / kPa:3.0f} kPa: the wall moves in by {closures[0]:4.1f} mm in 100 days "
          f"and by {closures[1]:4.1f} mm in 10 years, the swelling exceeds 1 % over {reach:.1f} m")
