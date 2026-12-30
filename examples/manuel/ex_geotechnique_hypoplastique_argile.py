# Argile de Londres à plusieurs surconsolidations avec un seul jeu de paramètres (hypoplasticité des argiles) :
# essais triaxiaux non drainés, K0 en compression, puis une bande chargée sur 5 m d'argile.
import dataclasses
import math

from grain import geo, lab
from grain.units import kPa

# tableau 2.1 de Mašín (2006)
londres = geo.HypoplasticClay(phi_c=math.radians(22.6), lambda_star=0.11, kappa_star=0.016, N=1.375, r=0.4, OCR=1.0)


def argile(surconsolidation: float) -> geo.SoilMaterial:
    """L'argile à un rapport de surconsolidation donné, celui des pressions moyennes."""
    loi = dataclasses.replace(londres, OCR=surconsolidation)
    return geo.SoilMaterial("argile", model=geo.SoilModel.HYPOPLASTIC, hypoplastic=loi, gamma_unsat=18e3, gamma_sat=20e3)


print("essai triaxial non drainé sous 100 kPa : résistance et pression moyenne à 30 %")
for ocr in (1.0, 2.0, 5.0):
    r = lab.run(argile(ocr), lab.Triaxial(100 * kPa, undrained=True, axial_strain=0.3, steps=300))
    attendue = dataclasses.replace(londres, OCR=ocr).undrained_strength(100 * kPa)
    print(f"surconsolidation {ocr:.0f} : s_u = {r.q[-1] / 2 / kPa:5.1f} kPa (état critique {attendue / kPa:5.1f}), "
          f"p = {r.p[-1] / kPa:5.1f} kPa")

# l'essai part de K0 = 1 - sin(phi_c) : la surconsolidation est celle de la surface d'état sous ce rapport
surface = londres.normally_consolidated_ratio(1 - math.sin(londres.phi_c))
r = lab.run(argile(surface), lab.Oedometer(lab.LoadSteps([800 * kPa], steps=200), initial_pressure=50 * kPa))
K0 = r.sxx[-1] / r.syy[-1]
print(f"argile normalement consolidée : K0 = {K0:.3f}, p_e/p = {londres.normally_consolidated_ratio(K0):.2f}")

# mise en place par une procédure K0 et une recharge de 40 kPa avec un Mohr-Coulomb, puis une bande de 4 m chargée
# à 60 kPa ; x = 0 est un axe de symétrie
en_place = {1: geo.SoilMaterial("en place", c=1e3, phi=math.radians(22.6), K0=0.7, gamma_unsat=18e3, gamma_sat=20e3)}
maillage = geo.mesh_layered_rectangle((0, 10), (0, 5), element_size=1.0)
recharge, bande = geo.LineLoad((0, 5), (10, 5), qy=-40 * kPa), geo.LineLoad((0, 5), (2, 5), qy=-60 * kPa)
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=en_place)
couverte = geo.Phase("recharge", parent=initiale, soil=en_place, line_loads=[recharge])
print("tassement de la bande sous 60 kPa [mm]")
for ocr in (1.2, 3.0):
    chargee = geo.Phase("charge", parent=couverte, soil={1: argile(ocr)}, line_loads=[recharge, bande], reset_displacements=True)
    calcul = geo.run(geo.Project("couche", mesh=maillage, phases=[initiale, couverte, chargee]))
    print(f"surconsolidation {ocr:.1f} : {-1e3 * calcul['charge'].displacement[:, 1].min():.0f}")
