# Argile consolidée sous K0 (Sekiguchi-Ohta) : l'argile marine bleue de Ladd (1973), φ' = 33°, K0 = 0,5.
# Les résistances non drainées de cinq essais, comparées à celles qu'Ohta, Nishihara et Morita (1985)
# tirent du modèle, puis l'effet de la vitesse et le tassement différé avec la version visqueuse.
import dataclasses
import math

from grain import geo, lab
from grain.units import kPa

jour = 86400.0
phi = math.radians(33)
M = 6 * math.sin(phi) / (3 - math.sin(phi))
loi = geo.SekiguchiOhta(lambda_star=0.10, kappa_star=0.0238, M=M, nu_ur=0.2, K0_nc=0.5)


def argile(parametres: geo.SekiguchiOhta) -> geo.SoilMaterial:
    return geo.SoilMaterial("argile", model=geo.SoilModel.SEKIGUCHI_OHTA, sekiguchi_ohta=parametres,
                            gamma_unsat=16e3, gamma_sat=16e3)


# résistances non drainées depuis l'état K0
s_v = 100 * kPa
en_place = lab.InitialState(-0.5 * s_v, -s_v, -0.5 * s_v)
e = lab.Strain(0.3)
essais = {"compression, déformation plane": (lab.Stage(xx=e, yy=lab.Strain(-0.3), steps=200), 0.347),
          "compression triaxiale": (lab.Stage(xx=e, yy=lab.Strain(-0.6), zz=e, steps=200), 0.318),
          "boîte de cisaillement": (lab.Stage(xy=lab.Strain(0.6), steps=200), 0.239),
          "extension, déformation plane": (lab.Stage(xx=lab.Strain(-0.3), yy=e, steps=200), 0.165),
          "extension triaxiale": (lab.Stage(xx=lab.Strain(-0.3), yy=lab.Strain(0.6), zz=lab.Strain(-0.3),
                                            steps=200), 0.135)}
print("essai                             s_u / σ'v0   publié")
for nom, (etape, publie) in essais.items():
    r = lab.run(argile(loi), lab.StressPath(en_place, [etape]))
    cisaille = nom == "boîte de cisaillement"
    s_u = r.sxy[-1] if cisaille else abs(r.sxx[-1] - r.syy[-1]) / 2
    print(f"{nom:32s} {s_u / s_v:10.3f} {publie:9.3f}")
    assert abs(s_u / s_v - publie) < 1e-3

# version visqueuse : la vitesse de la compression triaxiale
visqueuse = dataclasses.replace(loi, viscosity=geo.Viscosity(alpha_star=0.004, reference_rate=0.004 / jour))
for duree in (0.1, 1, 10):
    essai = lab.Triaxial(0.5 * s_v, axial_pressure=s_v, axial_strain=0.05, undrained=True,
                         duration=duree * jour, steps=200)
    r = lab.run(argile(visqueuse), essai)
    print(f"cisaillement à 5 % en {duree:4} j : s_u / σ'v0 = {(r.sxx[-1] - r.syy[-1]) / 2 / s_v:.3f}")

# une couche de 4 m, normalement consolidée sous 1 m de remblai, laissée dix ans
remblai = geo.SoilMaterial("remblai", model=geo.SoilModel.LINEAR_ELASTIC, E=50e6, nu=0.3, gamma_unsat=20e3,
                           gamma_sat=20e3)
sol = {1: argile(visqueuse), 2: remblai}
maillage = geo.mesh_layered_rectangle((0, 0.5), (0, 5), element_size=0.5, layer_boundaries=[4])
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
attente = geo.Phase("dix ans", parent=initiale, soil=sol, duration=3650 * jour)
projet = geo.Project("couche", mesh=maillage, phases=[initiale, attente])
resultat = geo.run(projet, options=geo.CalculationOptions(tolerance=1e-4))["dix ans"]
toit = abs(maillage.nodes[:, 1] - 4) < 1e-9
tassement = -float(resultat.displacement[toit, 1].mean())
attendu = 4 * 0.004 * math.log(1 + 3650)
print(f"tassement différé : {1e3 * tassement:.1f} mm, H α* ln(1 + v0 t / α*) = {1e3 * attendu:.1f} mm")
assert abs(tassement / attendu - 1) < 1e-3
