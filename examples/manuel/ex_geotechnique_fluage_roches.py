# Fluage du sel (loi de Norton) : une galerie circulaire dont les parois se referment avec le temps.
import math

from grain import geo
from grain.units import MPa

JOUR, AN = 86400.0, 365 * 86400.0
norton = geo.CreepMechanism(rate=0.2, exponent=5, reference_stress=10 * MPa, activation_energy=54e3)
fluage = geo.RockCreep(norton, temperature=35)
for celsius in (20, 35, 60):
    print(f"à {celsius} °C, q = 10 MPa : {100 * AN * fluage.strain_rate(10 * MPa, temperature=celsius):.2f} % par an")
sel = geo.SoilMaterial("sel", model=geo.SoilModel.LINEAR_ELASTIC, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0,
                       gamma_sat=0.0, E=25e9, nu=0.27, rock_creep=fluage)

# une tranche axisymétrique : la paroi à 2,5 m de l'axe, la pression des terrains, 20 MPa, à 42,5 m
rayon, loin, pression = 2.5, 42.5, 20 * MPa
maillage = geo.mesh_layered_rectangle((rayon, loin), (0, 0.5), element_size=0.5)
bords = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
terrains = geo.LineLoad((loin, 0), (loin, 0.5), qx=-pression)
phases = [geo.Phase("initiale", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: sel})]
phases.append(geo.Phase("creusement", parent=phases[-1], soil={1: sel}, line_loads=[terrains]))
for nom, duree in (("30 jours", 30 * JOUR), ("1 an", AN - 30 * JOUR), ("5 ans", 4 * AN), ("10 ans", 5 * AN)):
    phases.append(geo.Phase(nom, parent=phases[-1], soil={1: sel}, line_loads=[terrains], duration=duree))
resultats = geo.run(geo.Project("galerie", mesh=maillage, phases=phases, boundary=bords, model_type=geo.ModelType.AXISYMMETRY))

paroi = int(maillage.nodes[:, 0].argmin())
for phase in phases[1:]:
    r = resultats[phase]
    pres = r.stress_points.x.argmin()
    print(f"{phase.name:10} : convergence {-1000 * r.displacement[paroi, 0]:5.1f} mm, à la paroi "
          f"q = {r.stress_points.effective_stress().q[pres] / MPa:4.1f} MPa, fluage {100 * r.stress_points.creep_strain[pres]:.2f} %")

# le régime permanent d'un tube épais : q en r^(-2/n), vitesse de la paroi
n = norton.exponent
q = math.sqrt(3) / n * pression / (1 - (rayon / loin) ** (2 / n))
vitesse = math.sqrt(3) / 2 * fluage.strain_rate(q) * rayon
calculee = (resultats["5 ans"].displacement[paroi, 0] - resultats["10 ans"].displacement[paroi, 0]) / (5 * AN)
print(f"vitesse de la paroi de 5 à 10 ans : {1000 * AN * calculee:.2f} mm par an, régime permanent {1000 * AN * vitesse:.2f}")
