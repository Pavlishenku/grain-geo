# Cylindrical cavity under pressure in axisymmetry (thick cylinder of Lamé): x is the radius, the
# top and bottom sides are on rollers (zero axial strain), the outer side is free.
from grain import geo
from grain.units import MPa

a, b, h, p, E, nu = 1.5, 4.0, 1.0, 1 * MPa, 100 * MPa, 0.3
wall = geo.GeometryLine((a, 0), (a, h))
geometry = geo.Geometry([geo.SoilPolygon([(a, 0), (b, 0), (b, h), (a, h)], refinement=0.5)], lines=[wall])
mesh = geo.mesh_geometry(geometry).mesh  # T15 by default
soil = geo.SoilMaterial("soil", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu, gamma_unsat=0, gamma_sat=0)
initial = geo.Phase("initial", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: soil})
pressure = geo.Phase("pressure", parent=initial, soil={1: soil},
                     line_loads=[geo.LineLoad((a, 0), (a, h), qx=p)])  # pushes the wall outwards
sides = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE,
                               y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
project = geo.Project("cavity", mesh=mesh, phases=[initial, pressure], boundary=sides,
                      model_type=geo.ModelType.AXISYMMETRY)
r = geo.run(project)["pressure"]

A = p * a * a / (b * b - a * a)
on_wall = abs(mesh.nodes[:, 0] - a) < 1e-9
u = r.displacement[on_wall, 0].mean()
expected = (1 + nu) * A / E * ((1 - 2 * nu) * a + b * b / a)
print(f"expansion of the wall: {u * 1e3:.5f} mm (Lamé {expected * 1e3:.5f} mm)")
assert abs(u - expected) < 1e-6 * expected
top = abs(mesh.nodes[:, 1] - h) < 1e-9
Ry = r.reaction[top, 1].sum()  # top rollers: sigma_z = 2 nu A over r dr from a to b, per radian
print(f"vertical reaction of the top: {abs(Ry) / 1e3:.3f} kN/rad (closed form nu p a² = {nu * p * a * a / 1e3:.3f})")
assert abs(abs(Ry) - nu * p * a * a) < 1e-6 * nu * p * a * a
