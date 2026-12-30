# One sand at two densities (NorSand): drained and undrained triaxial tests, then the load of a strip 4 m
# wide that a saturated layer of 5 m carries undrained, by its state parameter.
import math

from grain import geo, lab
from grain.units import kPa


def sand(psi: float, drainage: geo.Drainage = geo.Drainage.DRAINED) -> geo.SoilMaterial:
    """The sand of initial state parameter psi."""
    law = geo.NorSand(Gamma=0.86, lambda_=0.022, G_ref=30e6, H_0=140, H_psi=100, state_parameter=psi, M_tc=1.17,
                      N=0.45, chi_tc=5.5, R=1.15)
    return geo.SoilMaterial("sand", model=geo.SoilModel.NORSAND, norsand=law, gamma_unsat=20e3, gamma_sat=20e3,
                            drainage=drainage)


print("triaxial test at 100 kPa, deviator in kPa: peak, then at 20%")
for name, psi in (("loose", 0.03), ("dense", -0.10)):
    for test, undrained in (("drained", False), ("undrained", True)):
        r = lab.run(sand(psi), lab.Triaxial(100 * kPa, undrained=undrained, axial_strain=0.2, steps=400))
        print(f"{name}, {test:10}: {r.q.max() / kPa:6.1f} {r.q[-1] / kPa:6.1f}")
# undrained critical state in closed form: q = M p0 exp(-psi / lambda)
print(f"loose, undrained, critical state: {1.17 * 100 * math.exp(-0.03 / 0.022):.1f} kPa")

# put in place by a K0 procedure and a cover of 20 kPa with a Mohr-Coulomb, then the strip of 100 kPa;
# x = 0 is an axis of symmetry
placed = {1: geo.SoilMaterial("placed", c=100.0, phi=math.radians(30), K0=0.5, gamma_unsat=20e3, gamma_sat=20e3)}
water = geo.PhreaticLevel([(0, 5), (10, 5)])
mesh = geo.mesh_layered_rectangle((0, 10), (0, 5), element_size=1.0)
cover, strip = geo.LineLoad((0, 5), (10, 5), qy=-20 * kPa), geo.LineLoad((0, 5), (2, 5), qy=-100 * kPa)
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=placed, phreatic_level=water)
covered = geo.Phase("cover", parent=initial, soil=placed, phreatic_level=water, line_loads=[cover])
for psi, drainage in ((0.03, geo.Drainage.DRAINED), (0.03, geo.Drainage.UNDRAINED_A),
                      (0.01, geo.Drainage.UNDRAINED_A), (-0.05, geo.Drainage.UNDRAINED_A)):
    loaded = geo.Phase("load", parent=covered, soil={1: sand(psi, drainage)}, phreatic_level=water,
                        line_loads=[cover, strip])
    project = geo.Project("layer", mesh=mesh, phases=[initial, covered, loaded])
    share = geo.run(project)["load"].sum_m_stage
    print(f"psi = {psi:+.2f}, {drainage.value:11}: load carried {100 * share:.0f} kPa of 100")
