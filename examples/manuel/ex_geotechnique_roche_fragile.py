# Convergence d'un tunnel circulaire dans une roche fragile : la résistance tombe avec la déformation plastique.
import dataclasses

from grain import geo
from grain.units import GPa, MPa

adoucissement = geo.RockSoftening(plastic_strain=0.01, residual_GSI=30)
fragile = geo.HoekBrown(sigma_ci=40 * MPa, m_i=10, GSI=60, softening=adoucissement)
for eta in (0.0, 0.005, 0.01):
    c = fragile.constants(plastic_strain=eta)
    print(f"déformation plastique {100 * eta:.1f} % : m_b = {c.m_b:.2f}, compression simple {fragile.sigma_ci * c.s**c.a / MPa:.2f} MPa")

# une tranche axisymétrique : la paroi à 3 m de l'axe, la pression des terrains, 25 MPa, à 60 m
rayon, loin, terrains, soutien = 3.0, 60.0, 25 * MPa, 1 * MPa
maillage = geo.mesh_layered_rectangle((rayon, loin), (0, 0.5), element_size=0.25)
bords = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
paroi = int(maillage.nodes[:, 0].argmin())
for nom, critere in (("sans adoucissement", dataclasses.replace(fragile, softening=None)), ("avec adoucissement", fragile)):
    roche = geo.SoilMaterial("roche", model=geo.SoilModel.HOEK_BROWN, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0, gamma_sat=0.0,
                             E=8 * GPa, nu=0.25, hoek_brown=critere)
    phases = [geo.Phase("initiale", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: roche})]
    for etape, pression in (("en place", terrains), ("creusement", soutien)):
        charges = [geo.LineLoad((loin, 0), (loin, 0.5), qx=-terrains), geo.LineLoad((rayon, 0), (rayon, 0.5), qx=pression)]
        phases.append(geo.Phase(etape, parent=phases[-1], soil={1: roche}, line_loads=charges))
    phases[-1] = dataclasses.replace(phases[-1], reset_displacements=True)
    fin = geo.run(geo.Project("tunnel", mesh=maillage, phases=phases, boundary=bords, model_type=geo.ModelType.AXISYMMETRY))["creusement"]
    points = fin.stress_points
    rompue = points.x[points.status == geo.PlasticStatus.MOHR_COULOMB].max()
    print(f"{nom} : la paroi avance de {-1000 * fin.displacement[paroi, 0]:.0f} mm, roche rompue jusqu'à {rompue:.1f} m de l'axe")
