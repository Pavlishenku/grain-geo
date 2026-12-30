# Gonflement d'une marne (loi de Grob) autour d'un tunnel circulaire : la convergence et l'effet du soutènement.
from grain import geo
from grain.units import MPa, kPa

JOUR = 86400.0
gonflement = geo.RockSwelling(potential=0.03, largest_pressure=1500 * kPa, rate=2.5e-3 / JOUR)
for p in (10, 100, 500, 1500):
    print(f"sous {p:4} kPa : gonflement final {100 * gonflement.final_strain(p * kPa):.2f} %")
marne = geo.SoilMaterial("marne", model=geo.SoilModel.LINEAR_ELASTIC, drainage=geo.Drainage.NON_POROUS, gamma_unsat=0.0,
                         gamma_sat=0.0, E=250 * MPa, nu=0.35, rock_swelling=gonflement)

# une tranche axisymétrique : la paroi à 5 m de l'axe, la pression des terrains, 1,2 MPa, à 50 m
rayon, loin, terrains = 5.0, 50.0, 1.2 * MPa
maillage = geo.mesh_layered_rectangle((rayon, loin), (0, 0.5), element_size=0.5)
bords = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL, y_max=geo.Fixity.NORMAL)
paroi = int(maillage.nodes[:, 0].argmin())
for soutien in (0.0, 100 * kPa, 300 * kPa):
    charges = [geo.LineLoad((loin, 0), (loin, 0.5), qx=-terrains), geo.LineLoad((rayon, 0), (rayon, 0.5), qx=soutien)]
    phases = [geo.Phase("initiale", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: marne})]
    phases.append(geo.Phase("creusement", parent=phases[-1], soil={1: marne}, line_loads=charges))
    for nom, duree in (("100 jours", 100 * JOUR), ("10 ans", 3550 * JOUR)):
        phases.append(geo.Phase(nom, parent=phases[-1], soil={1: marne}, line_loads=charges, duration=duree))
    resultats = geo.run(geo.Project("tunnel", mesh=maillage, phases=phases, boundary=bords, model_type=geo.ModelType.AXISYMMETRY))
    depart = resultats["creusement"].displacement[paroi, 0]
    convergences = [1000 * (depart - resultats[nom].displacement[paroi, 0]) for nom in ("100 jours", "10 ans")]
    points = resultats["10 ans"].stress_points
    touches = points.x[points.swelling_strain > 0.01].max() - rayon
    print(f"soutènement {soutien / kPa:3.0f} kPa : la paroi avance de {convergences[0]:4.1f} mm en 100 jours "
          f"et de {convergences[1]:4.1f} mm en 10 ans, le gonflement dépasse 1 % sur {touches:.1f} m")
