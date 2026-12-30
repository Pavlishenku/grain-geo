# A monopile of an offshore wind turbine: ultimate load in a soft clay over a dense sand, largest moment under
# a service load, natural frequencies with the tower and the nacelle.
from grain import monopile
from grain.units import kPa

pile = monopile.Pile(D=8.75, L=35.0, h=50.0, wall=[(-50.0, 0.08), (0.0, 0.10), (20.0, 0.08)])
clay = monopile.Layer("soft clay", 6.2e3, monopile.bothkennar_clay(),
                      s_u=[(0.0, 15 * kPa), (35.0, 80 * kPa)], G_0=[(0.0, 5e6), (35.0, 85e6)])
sand = monopile.Layer("dense sand", 10.1e3, monopile.dunkirk_sand(0.9), top=17.5,
                      G_0=[(17.5, 170e6), (35.0, 240e6)])

alone, layered = monopile.Monopile(pile, [clay]), monopile.Monopile(pile, [clay, sand])
for name, model in (("clay alone", alone), ("clay over sand", layered)):
    ultimate = model.pushover([pile.D / 10])[0]
    print(f"{name:14}: ultimate load {ultimate.H / 1e6:5.1f} MN (displacement of D/10 at the ground surface)")

service = layered.under_load(H=4e6, M=60e6)[0]
section = service.largest_moment
print(f"under 4 MN and 60 MN.m: head {service.v_head:.2f} m, rotation at the ground {1e3 * service.psi_ground:.1f} mrad,")
print(f"largest moment {section.M / 1e6:.0f} MN.m at a depth of {section.z:.1f} m")

# the soil pressure at 10 m: initial slope, and value for 10 cm
(_, _), (v, p) = layered.reaction_curve(monopile.Component.P, 1e-6, z=10.0, points=2)
print(f"at 10 m: initial stiffness {p / v / 1e6:.0f} MN/m², reaction at 10 cm "
      f"{layered.reaction_curve(monopile.Component.P, 0.1, z=10.0, points=2)[-1][1] / 1e3:.0f} kN/m")

tower = [monopile.TowerSegment(60.0, 8.0, 6.5, 0.045), monopile.TowerSegment(40.0, 6.5, 5.0, 0.035)]
turbine = monopile.WindTurbine(nacelle_mass=600e3, tower=tower, nacelle_inertia=4e7, nacelle_height=3.0, density=8500.0)
for name, support in (("on the soil", monopile.Support.SOIL_STIFFNESS), ("clamped at the ground", monopile.Support.CLAMPED_AT_GROUND)):
    modes = layered.modes(turbine, 2, support=support)
    print(f"{name:21}: " + ", ".join(f"{mode.frequency:.3f} Hz" for mode in modes))
