# One sand at two densities with a single set of parameters (hypoplasticity): drained triaxial tests, undrained
# cycles with and without intergranular strain, then a strip loaded and unloaded.
import dataclasses
import math

from grain import geo, lab
from grain.units import kPa

# Zbraslav sand, table 1 of Mugele, Stutz and Mašín (2024)
small_strains = geo.IntergranularStrain(R=1e-4, m_R=5, m_T=2.5, beta_R=0.1, chi=4)
law = geo.Hypoplastic(phi_c=math.radians(34), h_s=111.746e6, n=0.346, e_d0=0.520, e_c0=0.893, e_i0=1.027, alpha=0.15,
                      beta=2.2, void_ratio=0.80, intergranular=small_strains)


def sand(e: float, with_grains: bool = True, mobilisation: geo.StrainMobilisation = geo.StrainMobilisation.NONE) -> geo.SoilMaterial:
    """The sand of void ratio e, brought to zero pressure, with or without intergranular strain."""
    parameters = dataclasses.replace(law, void_ratio=e, intergranular=small_strains if with_grains else None, mobilisation=mobilisation)
    return geo.SoilMaterial("sand", model=geo.SoilModel.HYPOPLASTIC, hypoplastic=parameters, gamma_unsat=17e3, gamma_sat=20e3)


print("drained triaxial test, q / p: peak, then at 40 %")
for name, e in (("loose", 0.90), ("dense", 0.60)):
    for cell in (50, 800):
        r = lab.run(sand(e), lab.Triaxial(cell * kPa, axial_strain=0.4, steps=400))
        ratio = r.q / r.p
        print(f"{name}, {cell:3d} kPa: {ratio.max():.3f} {ratio[-1]:.3f}")
sine = math.sin(law.phi_c)
print(f"critical state, 6 sin / (3 - sin): {6 * sine / (3 - sine):.3f}")

print("five undrained cycles of 0.05 % at 200 kPa, mean pressure left")
for with_grains in (False, True):
    r = lab.run(sand(0.80, with_grains), lab.Triaxial(200 * kPa, undrained=True, cycles=lab.Cycles(5e-4, count=5), steps=20))
    print(f"intergranular strain: {'yes' if with_grains else 'no'}, {r.p[-1] / kPa:.0f} kPa")

# put in place by a K0 procedure and a surcharge of 20 kPa with a Mohr-Coulomb, then a strip 4 m wide loaded
# to 100 kPa, and unloaded; x = 0 is an axis of symmetry
in_place = {1: geo.SoilMaterial("in place", c=100.0, phi=math.radians(30), K0=0.5, gamma_unsat=17e3, gamma_sat=20e3)}
mesh = geo.mesh_layered_rectangle((0, 10), (0, 5), element_size=1.0)
surcharge, strip = geo.LineLoad((0, 5), (10, 5), qy=-20 * kPa), geo.LineLoad((0, 5), (2, 5), qy=-100 * kPa)
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=in_place)
covered = geo.Phase("surcharge", parent=initial, soil=in_place, line_loads=[surcharge])
print("settlement of the strip under 100 kPa, then unloaded [mm]")
cases = {"without intergranular strain": sand(0.65, with_grains=False), "with it, null at the start": sand(0.65),
         "with it, mobilised vertically": sand(0.65, mobilisation=geo.StrainMobilisation.VERTICAL)}
for name, soil in cases.items():
    loaded = geo.Phase("load", parent=covered, soil={1: soil}, line_loads=[surcharge, strip], reset_displacements=True)
    unloaded = geo.Phase("unloading", parent=loaded, soil={1: soil}, line_loads=[surcharge])
    results = geo.run(geo.Project("layer", mesh=mesh, phases=[initial, covered, loaded, unloaded]))
    s = [-1e3 * results[phase].displacement[:, 1].min() for phase in ("load", "unloading")]
    print(f"{name:32}: {s[0]:.1f} then {s[1]:.1f}")
