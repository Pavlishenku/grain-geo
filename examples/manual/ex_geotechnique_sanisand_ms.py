# A sand under drained cycles (SANISAND-MS): the strain accumulated by a triaxial test according to the
# ratcheting parameter, then the settlement of a strip loaded and unloaded five times.
import dataclasses
import math

from grain import geo, lab
from grain.units import kPa

quartz = geo.SanisandMs(G_0=110, lambda_c=0.049, e_0=0.845, xi=0.27, h_0=5.95, c_h=1.01, n_b=2.0, A_0=1.06, n_d=1.17,
                        mu_0=260, void_ratio=0.684, M=1.27, beta=1.0)


def sand(law: geo.SanisandMs) -> geo.SoilMaterial:
    """The sand that follows this law."""
    return geo.SoilMaterial("sand", model=geo.SoilModel.SANISAND_MS, sanisand_ms=law, gamma_unsat=20e3, gamma_sat=20e3)


def axial(change: float, steps: int) -> lab.Stage:
    """A drained change of the axial stress, the radial stress held."""
    return lab.Stage(xx=lab.Stress(), yy=lab.Stress(-change), zz=lab.Stress(), steps=steps)


# sheared at p = 200 kPa up to q = 150 kPa, then 100 cycles of 60 kPa
sheared = lab.Stage(xx=lab.Stress(50 * kPa), yy=lab.Stress(-100 * kPa), zz=lab.Stress(50 * kPa), steps=50)
cycle = [axial(60 * kPa, 20), axial(-120 * kPa, 40), axial(60 * kPa, 20)]
test = lab.StressPath(lab.InitialState(-200 * kPa, -200 * kPa, -200 * kPa), [sheared, *cycle * 100])
print("strain accumulated since the first cycle, in %:")
for mu_0 in (60, 260, 560):
    r = lab.run(sand(dataclasses.replace(quartz, mu_0=mu_0)), test)
    gained = [100 * math.sqrt(sum((e[50 + 80 * n] - e[130]) ** 2 for e in (r.exx, r.eyy, r.ezz))) for n in (10, 100)]
    print(f"mu_0 = {mu_0:3}: {gained[0]:.3f} after 10 cycles, {gained[1]:.3f} after 100")

# a strip of 4 m (x = 0 is an axis of symmetry) on 5 m of sand, loaded to 50 kPa and unloaded five times
in_place = {1: geo.SoilMaterial("in place", c=100.0, phi=math.radians(30), K0=0.5, gamma_unsat=20e3, gamma_sat=20e3)}
layer = {1: sand(dataclasses.replace(quartz, void_ratio=0.75))}
surcharge, strip = geo.LineLoad((0, 5), (10, 5), qy=-20 * kPa), geo.LineLoad((0, 5), (2, 5), qy=-50 * kPa)
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=in_place)
phases = [initial, geo.Phase("surcharge", parent=initial, soil=in_place, line_loads=[surcharge])]
for n in range(1, 6):
    phases.append(geo.Phase(f"loading {n}", parent=phases[-1], soil=layer, line_loads=[surcharge, strip], reset_displacements=n == 1))
    phases.append(geo.Phase(f"unloading {n}", parent=phases[-1], soil=layer, line_loads=[surcharge]))
mesh = geo.mesh_layered_rectangle((0, 10), (0, 5), element_size=1.0)
results = geo.run(geo.Project("layer", mesh=mesh, phases=phases))
print("largest settlement, loaded then unloaded, in mm:")
for n in range(1, 6):
    loaded, unloaded = (1e3 * results[f"{name} {n}"].displacement[:, 1].min() for name in ("loading", "unloading"))
    print(f"cycle {n}: {-loaded:.2f}, {-unloaded:.2f}")
