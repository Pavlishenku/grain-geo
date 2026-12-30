# Argile et sable à l'état critique (CASM) : résistance non drainée, pic et dilatance d'un sable selon sa densité,
# puis le tassement d'une bande sur une couche d'argile.
import dataclasses

from grain import geo, lab
from grain.units import kPa

# argile de Weald et sable d'Erksak, Yu, Zhuang et Mo (2019)
weald = geo.Casm(lambda_=0.093, kappa=0.025, M=0.9, n=4.5, r=2.714, void_ratio=0.632, Gamma=2.06)
erksak = geo.Casm(lambda_=0.0135, kappa=0.005, M=1.2, n=4, r=6792, void_ratio=0.59, Gamma=1.8167,
                  dilatancy=geo.CasmDilatancy.ROWE)

argile = geo.SoilMaterial("argile", model=geo.SoilModel.CASM, casm=weald, drainage=geo.Drainage.UNDRAINED_A)
print("argile non drainée : cellule, plus grand q, q à 20 % [kPa]")
for cellule in (207 * kPa, 34.5 * kPa):
    r = lab.run(argile, lab.Triaxial(cellule, undrained=True, axial_strain=0.20))
    print(f"{cellule / kPa:6.1f} {max(r.q) / kPa:6.1f} {r.q[-1] / kPa:6.1f}")
print(f"à l'état critique, q = 2 su = {2 * weald.undrained_strength / kPa:.1f} kPa")

print("sable drainé sous 100 kPa : e, plus grand q/p', variation de volume à 5 % [%]")
for e in (0.59, 0.70, 0.80):
    sable = geo.SoilMaterial("sable", model=geo.SoilModel.CASM, casm=dataclasses.replace(erksak, void_ratio=e))
    r = lab.run(sable, lab.Triaxial(100 * kPa, axial_strain=0.05))
    print(f"{e:.2f} {max(r.q / r.p):5.2f} {100 * (r.exx + r.eyy + r.ezz)[-1]:6.2f}")

# une bande de 4 m chargée à 40 kPa sur 6 m d'argile, préconsolidée par l'OCR ; x = 0 est un axe de symétrie
maillage = geo.mesh_layered_rectangle((0, 12), (0, 6), element_size=1.0)
bande = [geo.LineLoad((0, 6), (2, 6), qy=-40 * kPa)]
print("tassement de la bande [mm]")
for ocr in (1.5, 4.0):
    sol = geo.SoilMaterial("argile", model=geo.SoilModel.CASM, casm=dataclasses.replace(weald, Gamma=None), OCR=ocr,
                           gamma_unsat=18e3, gamma_sat=20e3)
    initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sol})
    chargee = geo.Phase("chargement", parent=initiale, soil={1: sol}, line_loads=bande)
    calcul = geo.run(geo.Project("bande sur argile", mesh=maillage, phases=[initiale, chargee]))
    print(f"OCR {ocr:.1f} {-1e3 * calcul[chargee].displacement[:, 1].min():6.1f}")
