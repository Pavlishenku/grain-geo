# Béton projeté (modèle Concrete) : résistance selon l'âge, fissuration, puis un massif chargé jeune qui flue.
import dataclasses

from grain import geo, lab
from grain.units import MPa, kPa

HEURE, JOUR = 3600.0, 86400.0
projete = geo.Concrete(
    E=30e9, compressive_strength=30 * MPa, tensile_strength=2.5 * MPa, compressive_energy=30e3, tensile_energy=100,
    aging=geo.ConcreteAging(modulus_ratio=0.6, strength_growth=geo.StrengthGrowth.J2, peak_strains=(0.03, 0.001, 0.001)),
    creep=geo.ConcreteCreep(factor=2.6, half_time=1.5 * JOUR), shrinkage=geo.ConcreteShrinkage(5e-4, half_time=45 * JOUR))


def beton(loi: geo.Concrete) -> geo.SoilMaterial:
    return geo.SoilMaterial("béton projeté", model=geo.SoilModel.CONCRETE, drainage=geo.Drainage.NON_POROUS,
                            gamma_unsat=24 * kPa, gamma_sat=24 * kPa, concrete=loi)


# essais uniaxiaux à trois âges, sur une longueur équivalente de 10 cm
libre = lab.InitialState(0, 0, 0)
for age in (12 * HEURE, JOUR, 28 * JOUR):
    materiau = beton(dataclasses.replace(projete, initial_age=age, equivalent_length=0.1))
    pics = []
    for deformation in (-4e-3, 4e-4):
        essai = lab.run(materiau, lab.StressPath(libre, [
            lab.Stage(xx=lab.Stress(), zz=lab.Stress(), yy=lab.Strain(deformation), steps=100)]))
        pics.append(abs(essai.syy).max() / MPa)
    print(f"{age / JOUR:4.1f} j : compression {pics[0]:5.1f} MPa, traction {pics[1]:.2f} MPa")

# un massif de 1 m x 2 m coulé sur le terrain, chargé à deux jours, puis laissé soixante jours
maillage = geo.mesh_layered_rectangle((0, 6), (-4, 2), element_size=1.0, layer_boundaries=[0], vertical_cuts=[1])
terrain = geo.SoilMaterial("terrain", model=geo.SoilModel.LINEAR_ELASTIC, E=200 * MPa, nu=0.3)
massif = beton(dataclasses.replace(projete, initial_age=0))
sols = {1: terrain, 2: terrain}
initiale = geo.Phase("initiale", kind=geo.PhaseKind.GRAVITY_LOADING, soil=sols)
en_place = sols | {3: massif}
prise = geo.Phase("prise", kind=geo.PhaseKind.PLASTIC, parent=initiale, soil=en_place, duration=2 * JOUR)
poussee = geo.LineLoad((0, 2), (1, 2), qy=-3 * MPa)
charge = geo.Phase("chargement", kind=geo.PhaseKind.PLASTIC, parent=prise, soil=en_place, line_loads=[poussee], duration=HEURE)
attente = geo.Phase("attente", kind=geo.PhaseKind.PLASTIC, parent=charge, soil=en_place, line_loads=[poussee], duration=60 * JOUR)
resultats = geo.run(geo.Project("massif", mesh=maillage, phases=[initiale, prise, charge, attente]))
noeuds = maillage.nodes
tete, pied = (int(((noeuds - [0, y]) ** 2).sum(axis=1).argmin()) for y in (2, 0))


def raccourci(phase: geo.PhaseResults) -> float:
    """Raccourcissement du massif depuis la prise [mm]."""
    avant = resultats["prise"].displacement
    return float(1000 * ((phase.displacement[pied, 1] - phase.displacement[tete, 1]) - (avant[pied, 1] - avant[tete, 1])))


for nom in ("chargement", "attente"):
    phase = resultats[nom]
    valeurs = phase.stress_points.concrete
    dans = valeurs.age > 0
    print(f"{nom} : âge {valeurs.age[dans][0] / JOUR:.1f} j, E {valeurs.modulus[dans][0] / 1e9:.1f} GPa, "
          f"raccourcissement {raccourci(phase):.2f} mm, utilisation {valeurs.compressive_utilisation[dans].max():.2f}, "
          f"fissuration {valeurs.softening[dans].max():.2f}")
