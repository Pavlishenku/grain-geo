# Convergence différée d'un tunnel circulaire : un élément de Kelvin-Voigt et la résistance de Mohr-Coulomb.
import math

from grain import geo
from grain.units import GPa, MPa

JOUR = 86400.0
element = geo.KelvinUnit(G=500 * MPa, viscosity=500 * MPa * 15 * JOUR)
differe = geo.Viscoelasticity([element])
apres = differe.long_term(E=2 * GPa, nu=0.25)
print(f"temps de retard {element.retardation_time / JOUR:.0f} jours, à long terme E = {apres.E / GPa:.2f} GPa et nu = {apres.nu:.3f}")
roche = geo.SoilMaterial("roche", model=geo.SoilModel.MOHR_COULOMB, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0, gamma_sat=0.0,
                         E=2 * GPa, nu=0.25, c=1 * MPa, phi=math.radians(30), viscoelasticity=differe)

# une tranche axisymétrique : la paroi à 3 m de l'axe, la pression des terrains, 6 MPa, à 45 m
rayon, loin, terrains = 3.0, 45.0, 6 * MPa
maillage = geo.mesh_layered_rectangle((rayon, loin), (0, 0.5), element_size=0.25)
bords = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
paroi = int(maillage.nodes[:, 0].argmin())
for soutien in (0.0, 0.5 * MPa):
    charges = [geo.LineLoad((loin, 0), (loin, 0.5), qx=-terrains), geo.LineLoad((rayon, 0), (rayon, 0.5), qx=soutien)]
    phases = [geo.Phase("initiale", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: roche})]
    phases.append(geo.Phase("creusement", parent=phases[-1], soil={1: roche}, line_loads=charges))
    for nom, duree in (("15 jours", 15 * JOUR), ("60 jours", 45 * JOUR)):
        phases.append(geo.Phase(nom, parent=phases[-1], soil={1: roche}, line_loads=charges, duration=duree))
    resultats = geo.run(geo.Project("tunnel", mesh=maillage, phases=phases, boundary=bords, model_type=geo.ModelType.AXISYMMETRY))
    convergences = [-1000 * resultats[phase].displacement[paroi, 0] for phase in phases[1:]]
    print(f"soutènement {soutien / MPa:.1f} MPa : la paroi avance de {convergences[0]:.1f} mm au creusement, "
          f"{convergences[1]:.1f} mm après 15 jours, {convergences[2]:.1f} mm après 60 jours")
