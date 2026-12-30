# K0-consolidated clay (Sekiguchi-Ohta): the blue marine clay of Ladd (1973), φ' = 33°, K0 = 0.5.
# The undrained strengths of five tests, against those Ohta, Nishihara and Morita (1985) derive from the
# model, then the effect of the rate and the delayed settlement with the viscid version.
import dataclasses
import math

from grain import geo, lab
from grain.units import kPa

day = 86400.0
phi = math.radians(33)
M = 6 * math.sin(phi) / (3 - math.sin(phi))
law = geo.SekiguchiOhta(lambda_star=0.10, kappa_star=0.0238, M=M, nu_ur=0.2, K0_nc=0.5)


def clay(parameters: geo.SekiguchiOhta) -> geo.SoilMaterial:
    return geo.SoilMaterial("clay", model=geo.SoilModel.SEKIGUCHI_OHTA, sekiguchi_ohta=parameters,
                            gamma_unsat=16e3, gamma_sat=16e3)


# undrained strengths from the K0 state
s_v = 100 * kPa
in_place = lab.InitialState(-0.5 * s_v, -s_v, -0.5 * s_v)
e = lab.Strain(0.3)
tests = {"compression, plane strain": (lab.Stage(xx=e, yy=lab.Strain(-0.3), steps=200), 0.347),
         "triaxial compression": (lab.Stage(xx=e, yy=lab.Strain(-0.6), zz=e, steps=200), 0.318),
         "shear box": (lab.Stage(xy=lab.Strain(0.6), steps=200), 0.239),
         "extension, plane strain": (lab.Stage(xx=lab.Strain(-0.3), yy=e, steps=200), 0.165),
         "triaxial extension": (lab.Stage(xx=lab.Strain(-0.3), yy=lab.Strain(0.6), zz=lab.Strain(-0.3),
                                         steps=200), 0.135)}
print("test                              s_u / σ'v0   published")
for name, (stage, published) in tests.items():
    r = lab.run(clay(law), lab.StressPath(in_place, [stage]))
    sheared = name == "shear box"
    s_u = r.sxy[-1] if sheared else abs(r.sxx[-1] - r.syy[-1]) / 2
    print(f"{name:32s} {s_u / s_v:10.3f} {published:11.3f}")
    assert abs(s_u / s_v - published) < 1e-3

# viscid version: the rate of the triaxial compression
viscid = dataclasses.replace(law, viscosity=geo.Viscosity(alpha_star=0.004, reference_rate=0.004 / day))
for duration in (0.1, 1, 10):
    test = lab.Triaxial(0.5 * s_v, axial_pressure=s_v, axial_strain=0.05, undrained=True,
                        duration=duration * day, steps=200)
    r = lab.run(clay(viscid), test)
    print(f"shearing to 5% in {duration:4} d: s_u / σ'v0 = {(r.sxx[-1] - r.syy[-1]) / 2 / s_v:.3f}")

# a layer of 4 m, normally consolidated under 1 m of fill, left for ten years
fill = geo.SoilMaterial("fill", model=geo.SoilModel.LINEAR_ELASTIC, E=50e6, nu=0.3, gamma_unsat=20e3,
                        gamma_sat=20e3)
soil = {1: clay(viscid), 2: fill}
mesh = geo.mesh_layered_rectangle((0, 0.5), (0, 5), element_size=0.5, layer_boundaries=[4])
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
wait = geo.Phase("ten years", parent=initial, soil=soil, duration=3650 * day)
project = geo.Project("layer", mesh=mesh, phases=[initial, wait])
result = geo.run(project, options=geo.CalculationOptions(tolerance=1e-4))["ten years"]
top = abs(mesh.nodes[:, 1] - 4) < 1e-9
settlement = -float(result.displacement[top, 1].mean())
expected = 4 * 0.004 * math.log(1 + 3650)
print(f"delayed settlement: {1e3 * settlement:.1f} mm, H α* ln(1 + v0 t / α*) = {1e3 * expected:.1f} mm")
assert abs(settlement / expected - 1) < 1e-3
