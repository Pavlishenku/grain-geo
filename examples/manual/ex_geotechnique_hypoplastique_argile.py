# London clay at several overconsolidation ratios with a single set of parameters (hypoplasticity of clays):
# undrained triaxial tests, K0 in compression, then a strip loaded on 5 m of clay.
import dataclasses
import math

from grain import geo, lab
from grain.units import kPa

# table 2.1 of Mašín (2006)
london = geo.HypoplasticClay(phi_c=math.radians(22.6), lambda_star=0.11, kappa_star=0.016, N=1.375, r=0.4, OCR=1.0)


def clay(overconsolidation: float) -> geo.SoilMaterial:
    """The clay at a given overconsolidation ratio, that of the mean pressures."""
    law = dataclasses.replace(london, OCR=overconsolidation)
    return geo.SoilMaterial("clay", model=geo.SoilModel.HYPOPLASTIC, hypoplastic=law, gamma_unsat=18e3, gamma_sat=20e3)


print("undrained triaxial test under 100 kPa: strength and mean pressure at 30%")
for ocr in (1.0, 2.0, 5.0):
    r = lab.run(clay(ocr), lab.Triaxial(100 * kPa, undrained=True, axial_strain=0.3, steps=300))
    expected = dataclasses.replace(london, OCR=ocr).undrained_strength(100 * kPa)
    print(f"overconsolidation {ocr:.0f}: s_u = {r.q[-1] / 2 / kPa:5.1f} kPa (critical state {expected / kPa:5.1f}), "
          f"p = {r.p[-1] / kPa:5.1f} kPa")

# the test starts from K0 = 1 - sin(phi_c): the overconsolidation is that of the state surface under this ratio
surface = london.normally_consolidated_ratio(1 - math.sin(london.phi_c))
r = lab.run(clay(surface), lab.Oedometer(lab.LoadSteps([800 * kPa], steps=200), initial_pressure=50 * kPa))
K0 = r.sxx[-1] / r.syy[-1]
print(f"normally consolidated clay: K0 = {K0:.3f}, p_e/p = {london.normally_consolidated_ratio(K0):.2f}")

# put in place by a K0 procedure and a cover of 40 kPa with a Mohr-Coulomb, then a strip of 4 m loaded to 60 kPa;
# x = 0 is an axis of symmetry
in_place = {1: geo.SoilMaterial("in place", c=1e3, phi=math.radians(22.6), K0=0.7, gamma_unsat=18e3, gamma_sat=20e3)}
mesh = geo.mesh_layered_rectangle((0, 10), (0, 5), element_size=1.0)
cover, strip = geo.LineLoad((0, 5), (10, 5), qy=-40 * kPa), geo.LineLoad((0, 5), (2, 5), qy=-60 * kPa)
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=in_place)
covered = geo.Phase("cover", parent=initial, soil=in_place, line_loads=[cover])
print("settlement of the strip under 60 kPa [mm]")
for ocr in (1.2, 3.0):
    loaded = geo.Phase("load", parent=covered, soil={1: clay(ocr)}, line_loads=[cover, strip], reset_displacements=True)
    result = geo.run(geo.Project("layer", mesh=mesh, phases=[initial, covered, loaded]))
    print(f"overconsolidation {ocr:.1f}: {-1e3 * result['load'].displacement[:, 1].min():.0f}")
