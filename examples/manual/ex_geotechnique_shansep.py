# Undrained strength from the consolidation (SHANSEP): an embankment 10 m wide on 5 m of soft clay below a crust
# of 1 m, built at once, then in two lifts two years of consolidation apart.
import math

import numpy as np

from grain import geo
from grain.units import kPa

year = 365 * 86400.0
gamma_w, gamma_sat = 9.81e3, 16e3
S, m, POP, s_min = 0.25, 0.8, 5 * kPa, 4 * kPa
clay = geo.SoilMaterial("clay", drainage=geo.Drainage.UNDRAINED_B, E=3e6, nu=0.3, K0=0.6, POP=POP,
                        gamma_unsat=gamma_sat, gamma_sat=gamma_sat, k_x=4e-9, k_y=2e-9,
                        shansep=geo.Shansep(S=S, m=m, minimum_strength=s_min))
crust = geo.SoilMaterial("crust", drainage=geo.Drainage.UNDRAINED_B, E=10e6, nu=0.3, K0=1.0, c=20 * kPa,
                         gamma_unsat=gamma_sat, gamma_sat=gamma_sat, k_x=1e-8, k_y=1e-8)
mesh = geo.mesh_layered_rectangle((0, 20), (0, 6), element_size=1.0, layer_boundaries=[5])
soil, water = {1: clay, 2: crust}, geo.PhreaticLevel([(0, 6), (20, 6)])


def fill(q: float) -> list[geo.LineLoad]:
    return [geo.LineLoad((0, 6), (5, 6), qy=-q)]


def stage(name: str, parent: geo.Phase, q: float, waiting: float = 0.0) -> geo.Phase:
    if waiting == 0:
        return geo.Phase(name, parent=parent, soil=soil, phreatic_level=water, line_loads=fill(q))
    closed = (geo.ModelSide.X_MIN, geo.ModelSide.X_MAX, geo.ModelSide.Y_MIN)
    return geo.Phase(name, kind=geo.PhaseKind.CONSOLIDATION, parent=parent, soil=soil, phreatic_level=water,
                     line_loads=fill(q),
                     consolidation=geo.Consolidation(geo.TimeInterval(waiting), closed_sides=closed))


initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil, phreatic_level=water)
at_once = stage("at once", initial, 36 * kPa)
lift_1 = stage("lift 1", initial, 25 * kPa)
waiting = stage("waiting", lift_1, 25 * kPa, 2 * year)
lift_2 = stage("lift 2", waiting, 36 * kPa)
safeties = [geo.Phase(f"safety, {p.name}", kind=geo.PhaseKind.SAFETY, parent=p)
             for p in (at_once, lift_1, lift_2)]
project = geo.Project("staged embankment", mesh=mesh, gamma_w=gamma_w,
                      phases=[initial, at_once, lift_1, waiting, lift_2, *safeties])
results = geo.run(project)

# the strength in place: s_u = S σ'v0 OCR^m, σ'p = σ'v0 + POP
p = results["initial"].stress_points
in_clay = p.y < 5
s_v = (gamma_sat - gamma_w) * (6 - p.y[in_clay])
assert np.allclose(p.undrained_strength[in_clay], np.maximum(S * s_v * ((s_v + POP) / s_v) ** m, s_min))

print("phase        mean s_u below the fill      factor of safety")
for name in ("at once", "lift 1", "lift 2"):
    p = results[name].stress_points
    s_u = p.undrained_strength[in_clay & (p.x < 5)].mean()
    print(f"{name:12s} {s_u / kPa:15.1f} kPa {results[f'safety, {name}'].factor_of_safety:22.2f}")
assert math.isclose(results["lift 1"].stress_points.undrained_strength.mean(),
                    results["at once"].stress_points.undrained_strength.mean())
assert results["safety, lift 2"].factor_of_safety > 1.15 * results["safety, at once"].factor_of_safety
