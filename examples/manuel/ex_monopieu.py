# Un monopieu d'éolienne en mer : charge ultime dans une argile molle posée sur un sable dense, moment le plus
# grand sous une charge de service, fréquences propres avec la tour et la nacelle.
from grain import monopile
from grain.units import kPa

pieu = monopile.Pile(D=8.75, L=35.0, h=50.0, wall=[(-50.0, 0.08), (0.0, 0.10), (20.0, 0.08)])
argile = monopile.Layer("argile molle", 6.2e3, monopile.bothkennar_clay(),
                        s_u=[(0.0, 15 * kPa), (35.0, 80 * kPa)], G_0=[(0.0, 5e6), (35.0, 85e6)])
sable = monopile.Layer("sable dense", 10.1e3, monopile.dunkirk_sand(0.9), top=17.5,
                       G_0=[(17.5, 170e6), (35.0, 240e6)])

seule, posee = monopile.Monopile(pieu, [argile]), monopile.Monopile(pieu, [argile, sable])
for nom, modele in (("argile seule", seule), ("argile sur sable", posee)):
    ultime = modele.pushover([pieu.D / 10])[0]
    print(f"{nom:16} : charge ultime {ultime.H / 1e6:5.1f} MN (déplacement de D/10 au niveau du sol)")

service = posee.under_load(H=4e6, M=60e6)[0]
section = service.largest_moment
print(f"sous 4 MN et 60 MN.m : tête {service.v_head:.2f} m, rotation au sol {1e3 * service.psi_ground:.1f} mrad,")
print(f"moment le plus grand {section.M / 1e6:.0f} MN.m à {section.z:.1f} m de profondeur")

# la pression du sol à 10 m : pente initiale, et valeur pour 10 cm
(_, _), (v, p) = posee.reaction_curve(monopile.Component.P, 1e-6, z=10.0, points=2)
print(f"à 10 m : raideur initiale {p / v / 1e6:.0f} MN/m², réaction à 10 cm "
      f"{posee.reaction_curve(monopile.Component.P, 0.1, z=10.0, points=2)[-1][1] / 1e3:.0f} kN/m")

tour = [monopile.TowerSegment(60.0, 8.0, 6.5, 0.045), monopile.TowerSegment(40.0, 6.5, 5.0, 0.035)]
eolienne = monopile.WindTurbine(nacelle_mass=600e3, tower=tour, nacelle_inertia=4e7, nacelle_height=3.0, density=8500.0)
for nom, appui in (("sur le sol", monopile.Support.SOIL_STIFFNESS), ("encastré au sol", monopile.Support.CLAMPED_AT_GROUND)):
    modes = posee.modes(eolienne, 2, support=appui)
    print(f"{nom:15} : " + ", ".join(f"{mode.frequency:.3f} Hz" for mode in modes))
