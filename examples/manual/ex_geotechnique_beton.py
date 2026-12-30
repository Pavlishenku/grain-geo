# Sprayed concrete (Concrete model): strength with the age, cracking, then a block loaded young that creeps.
import dataclasses

from grain import geo, lab
from grain.units import MPa, kPa

HOUR, DAY = 3600.0, 86400.0
sprayed = geo.Concrete(
    E=30e9, compressive_strength=30 * MPa, tensile_strength=2.5 * MPa, compressive_energy=30e3, tensile_energy=100,
    aging=geo.ConcreteAging(modulus_ratio=0.6, strength_growth=geo.StrengthGrowth.J2, peak_strains=(0.03, 0.001, 0.001)),
    creep=geo.ConcreteCreep(factor=2.6, half_time=1.5 * DAY), shrinkage=geo.ConcreteShrinkage(5e-4, half_time=45 * DAY))


def concrete(law: geo.Concrete) -> geo.SoilMaterial:
    return geo.SoilMaterial("sprayed concrete", model=geo.SoilModel.CONCRETE, drainage=geo.Drainage.NON_POROUS,
                            gamma_unsat=24 * kPa, gamma_sat=24 * kPa, concrete=law)


# uniaxial tests at three ages, over an equivalent length of 10 cm
free = lab.InitialState(0, 0, 0)
for age in (12 * HOUR, DAY, 28 * DAY):
    material = concrete(dataclasses.replace(sprayed, initial_age=age, equivalent_length=0.1))
    peaks = []
    for strain in (-4e-3, 4e-4):
        test = lab.run(material, lab.StressPath(free, [
            lab.Stage(xx=lab.Stress(), zz=lab.Stress(), yy=lab.Strain(strain), steps=100)]))
        peaks.append(abs(test.syy).max() / MPa)
    print(f"{age / DAY:4.1f} d: compression {peaks[0]:5.1f} MPa, tension {peaks[1]:.2f} MPa")

# a block of 1 m x 2 m cast on the ground, loaded at two days, then left for sixty days
mesh = geo.mesh_layered_rectangle((0, 6), (-4, 2), element_size=1.0, layer_boundaries=[0], vertical_cuts=[1])
ground = geo.SoilMaterial("ground", model=geo.SoilModel.LINEAR_ELASTIC, E=200 * MPa, nu=0.3)
block = concrete(dataclasses.replace(sprayed, initial_age=0))
soils = {1: ground, 2: ground}
initial = geo.Phase("initial", kind=geo.PhaseKind.GRAVITY_LOADING, soil=soils)
with_block = soils | {3: block}
setting = geo.Phase("setting", kind=geo.PhaseKind.PLASTIC, parent=initial, soil=with_block, duration=2 * DAY)
load = geo.LineLoad((0, 2), (1, 2), qy=-3 * MPa)
loading = geo.Phase("loading", kind=geo.PhaseKind.PLASTIC, parent=setting, soil=with_block, line_loads=[load], duration=HOUR)
waiting = geo.Phase("waiting", kind=geo.PhaseKind.PLASTIC, parent=loading, soil=with_block, line_loads=[load], duration=60 * DAY)
results = geo.run(geo.Project("block", mesh=mesh, phases=[initial, setting, loading, waiting]))
nodes = mesh.nodes
top, base = (int(((nodes - [0, y]) ** 2).sum(axis=1).argmin()) for y in (2, 0))


def shortening(phase: geo.PhaseResults) -> float:
    """Shortening of the block since the setting [mm]."""
    before = results["setting"].displacement
    return float(1000 * ((phase.displacement[base, 1] - phase.displacement[top, 1]) - (before[base, 1] - before[top, 1])))


for name in ("loading", "waiting"):
    phase = results[name]
    values = phase.stress_points.concrete
    inside = values.age > 0
    print(f"{name}: age {values.age[inside][0] / DAY:.1f} d, E {values.modulus[inside][0] / 1e9:.1f} GPa, "
          f"shortening {shortening(phase):.2f} mm, utilisation {values.compressive_utilisation[inside].max():.2f}, "
          f"cracking {values.softening[inside].max():.2f}")
