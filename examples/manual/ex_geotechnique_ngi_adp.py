# Clay of anisotropic strength (NGI-ADP), s_u^A = 40 kPa: the strengths read on three elementary
# tests, then the bearing capacity of a 2 m strip footing, compared with that of the slip lines
# (Booker and Davis, 1972; Rice, 1973):
#   q = s_A + s_P + half the perimeter of the ellipse of semi-axes (s_A + s_P) / 2 and s_DSS.
import math

from grain import geo, lab
from grain.units import kPa

s_A = 40 * kPa
law = geo.NgiAdp(shear_modulus_ratio=500, failure_strain_compression=0.01, failure_strain_extension=0.04,
                 failure_strain_simple_shear=0.02, passive_ratio=0.4, simple_shear_ratio=0.65)
clay = geo.SoilMaterial("clay", model=geo.SoilModel.NGI_ADP, ngi_adp=law, c=s_A,
                        drainage=geo.Drainage.UNDRAINED_C, gamma_unsat=0.0, gamma_sat=0.0)

# the tests, from the state in place: (σv - σh) / 2 = 0.7 s_A
in_place = lab.InitialState(-100 * kPa + 1.4 * s_A, -100 * kPa, -100 * kPa + 1.4 * s_A)
free = lab.Stress()
tests = {"triaxial compression": lab.Stage(xx=free, yy=lab.Strain(-0.05), zz=free, undrained=True),
         "triaxial extension": lab.Stage(xx=free, yy=lab.Strain(0.06), zz=free, undrained=True),
         "simple shear": lab.Stage(xy=lab.Strain(0.05), undrained=True)}
print("test                     s_u / s_A")
for name, stage in tests.items():
    r = lab.run(clay, lab.StressPath(in_place, [stage]))
    s_u = r.sxy[-1] if name == "simple shear" else abs(r.deviator[-1]) / 2
    print(f"{name:24s} {s_u / s_A:8.3f}")

# the footing, half model of 5 m by 4 m
mesh = geo.mesh_geometry(geo.Geometry(
    polygons=[geo.SoilPolygon([(0, 0), (5, 0), (5, 4), (0, 4)])],
    lines=[geo.GeometryLine((0, 4), (1, 4), refinement=0.3)]),
    options=geo.MeshOptions(coarseness=geo.Coarseness.VERY_COARSE)).mesh
soil = {k: clay for k in range(1, mesh.cluster_count + 1)}
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
load = geo.Phase("footing", parent=initial, soil=soil, arc_length=True,
                 line_loads=[geo.LineLoad((0, 4), (1, 4), qy=-4 * s_A)])
project = geo.Project("footing", mesh=mesh, phases=[initial, load])
failure = geo.run(project, options=geo.CalculationOptions(tolerance=1e-3))["footing"]
q = 4 * failure.sum_m_stage

n = 2000
semi_axis = (1 + law.passive_ratio) / 2
angles = [math.pi * (i + 0.5) / n for i in range(n)]
arc = math.pi / n * sum(math.hypot(semi_axis * math.sin(b), law.simple_shear_ratio * math.cos(b))
                        for b in angles)
reference = 1 + law.passive_ratio + arc
print(f"bearing capacity q / s_A: {q:.3f}; slip lines {reference:.3f}; isotropic {math.pi + 2:.3f}")
assert abs(q / reference - 1) < 0.01
