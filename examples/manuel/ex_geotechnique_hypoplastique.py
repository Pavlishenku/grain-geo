# Un même sable à deux densités avec un seul jeu de paramètres (hypoplasticité) : essais triaxiaux drainés,
# cycles non drainés avec et sans déformation intergranulaire, puis une bande chargée et déchargée.
import dataclasses
import math

from grain import geo, lab
from grain.units import kPa

# sable de Zbraslav, tableau 1 de Mugele, Stutz et Mašín (2024)
petites_deformations = geo.IntergranularStrain(R=1e-4, m_R=5, m_T=2.5, beta_R=0.1, chi=4)
loi = geo.Hypoplastic(phi_c=math.radians(34), h_s=111.746e6, n=0.346, e_d0=0.520, e_c0=0.893, e_i0=1.027, alpha=0.15,
                      beta=2.2, void_ratio=0.80, intergranular=petites_deformations)


def sable(e: float, avec: bool = True, mobilisation: geo.StrainMobilisation = geo.StrainMobilisation.NONE) -> geo.SoilMaterial:
    """Le sable d'indice des vides e, ramené à une pression nulle, avec ou sans déformation intergranulaire."""
    parametres = dataclasses.replace(loi, void_ratio=e, intergranular=petites_deformations if avec else None, mobilisation=mobilisation)
    return geo.SoilMaterial("sable", model=geo.SoilModel.HYPOPLASTIC, hypoplastic=parametres, gamma_unsat=17e3, gamma_sat=20e3)


print("essai triaxial drainé, q / p : pic, puis à 40 %")
for nom, e in (("lâche", 0.90), ("dense", 0.60)):
    for cellule in (50, 800):
        r = lab.run(sable(e), lab.Triaxial(cellule * kPa, axial_strain=0.4, steps=400))
        rapport = r.q / r.p
        print(f"{nom}, {cellule:3d} kPa : {rapport.max():.3f} {rapport[-1]:.3f}")
sinus = math.sin(loi.phi_c)
print(f"état critique, 6 sin / (3 - sin) : {6 * sinus / (3 - sinus):.3f}")

print("cinq cycles non drainés de 0,05 % sous 200 kPa, pression moyenne restante")
for avec in (False, True):
    r = lab.run(sable(0.80, avec), lab.Triaxial(200 * kPa, undrained=True, cycles=lab.Cycles(5e-4, count=5), steps=20))
    print(f"déformation intergranulaire : {'oui' if avec else 'non'}, {r.p[-1] / kPa:.0f} kPa")

# mise en place par une procédure K0 et une recharge de 20 kPa avec un Mohr-Coulomb, puis une bande de 4 m chargée
# à 100 kPa, et déchargée ; x = 0 est un axe de symétrie
en_place = {1: geo.SoilMaterial("en place", c=100.0, phi=math.radians(30), K0=0.5, gamma_unsat=17e3, gamma_sat=20e3)}
maillage = geo.mesh_layered_rectangle((0, 10), (0, 5), element_size=1.0)
recharge, bande = geo.LineLoad((0, 5), (10, 5), qy=-20 * kPa), geo.LineLoad((0, 5), (2, 5), qy=-100 * kPa)
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=en_place)
couverte = geo.Phase("recharge", parent=initiale, soil=en_place, line_loads=[recharge])
print("tassement de la bande sous 100 kPa, puis après déchargement [mm]")
cas = {"sans déformation intergranulaire": sable(0.65, avec=False), "avec, nulle au départ": sable(0.65),
       "avec, mobilisée verticalement": sable(0.65, mobilisation=geo.StrainMobilisation.VERTICAL)}
for nom, sol in cas.items():
    chargee = geo.Phase("charge", parent=couverte, soil={1: sol}, line_loads=[recharge, bande], reset_displacements=True)
    dechargee = geo.Phase("décharge", parent=chargee, soil={1: sol}, line_loads=[recharge])
    calcul = geo.run(geo.Project("couche", mesh=maillage, phases=[initiale, couverte, chargee, dechargee]))
    s = [-1e3 * calcul[phase].displacement[:, 1].min() for phase in ("charge", "décharge")]
    print(f"{nom:32} : {s[0]:.1f} puis {s[1]:.1f}")
