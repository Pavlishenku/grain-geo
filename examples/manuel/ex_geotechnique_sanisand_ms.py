# Un sable sous des cycles drainés (SANISAND-MS) : la déformation accumulée d'un essai triaxial selon le
# paramètre de rochet, puis le tassement d'une bande chargée et déchargée cinq fois.
import dataclasses
import math

from grain import geo, lab
from grain.units import kPa

quartz = geo.SanisandMs(G_0=110, lambda_c=0.049, e_0=0.845, xi=0.27, h_0=5.95, c_h=1.01, n_b=2.0, A_0=1.06, n_d=1.17,
                        mu_0=260, void_ratio=0.684, M=1.27, beta=1.0)


def sable(loi: geo.SanisandMs) -> geo.SoilMaterial:
    """Le sable qui suit cette loi."""
    return geo.SoilMaterial("sable", model=geo.SoilModel.SANISAND_MS, sanisand_ms=loi, gamma_unsat=20e3, gamma_sat=20e3)


def axial(variation: float, pas: int) -> lab.Stage:
    """Une variation drainée de la contrainte axiale, la contrainte radiale tenue."""
    return lab.Stage(xx=lab.Stress(), yy=lab.Stress(-variation), zz=lab.Stress(), steps=pas)


# cisaillement à p = 200 kPa jusqu'à q = 150 kPa, puis 100 cycles de 60 kPa
cisaille = lab.Stage(xx=lab.Stress(50 * kPa), yy=lab.Stress(-100 * kPa), zz=lab.Stress(50 * kPa), steps=50)
cycle = [axial(60 * kPa, 20), axial(-120 * kPa, 40), axial(60 * kPa, 20)]
essai = lab.StressPath(lab.InitialState(-200 * kPa, -200 * kPa, -200 * kPa), [cisaille, *cycle * 100])
print("déformation accumulée depuis le premier cycle, en % :")
for mu_0 in (60, 260, 560):
    r = lab.run(sable(dataclasses.replace(quartz, mu_0=mu_0)), essai)
    gains = [100 * math.sqrt(sum((e[50 + 80 * n] - e[130]) ** 2 for e in (r.exx, r.eyy, r.ezz))) for n in (10, 100)]
    print(f"mu_0 = {mu_0:3} : {gains[0]:.3f} après 10 cycles, {gains[1]:.3f} après 100")

# une bande de 4 m (x = 0 est un axe de symétrie) sur 5 m de sable, chargée à 50 kPa et déchargée cinq fois
en_place = {1: geo.SoilMaterial("en place", c=100.0, phi=math.radians(30), K0=0.5, gamma_unsat=20e3, gamma_sat=20e3)}
couche = {1: sable(dataclasses.replace(quartz, void_ratio=0.75))}
recharge, bande = geo.LineLoad((0, 5), (10, 5), qy=-20 * kPa), geo.LineLoad((0, 5), (2, 5), qy=-50 * kPa)
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=en_place)
phases = [initiale, geo.Phase("recharge", parent=initiale, soil=en_place, line_loads=[recharge])]
for n in range(1, 6):
    phases.append(geo.Phase(f"charge {n}", parent=phases[-1], soil=couche, line_loads=[recharge, bande], reset_displacements=n == 1))
    phases.append(geo.Phase(f"retrait {n}", parent=phases[-1], soil=couche, line_loads=[recharge]))
maillage = geo.mesh_layered_rectangle((0, 10), (0, 5), element_size=1.0)
resultats = geo.run(geo.Project("couche", mesh=maillage, phases=phases))
print("tassement le plus grand, chargée puis déchargée, en mm :")
for n in range(1, 6):
    charge, retrait = (1e3 * resultats[f"{nom} {n}"].displacement[:, 1].min() for nom in ("charge", "retrait"))
    print(f"cycle {n} : {-charge:.2f}, {-retrait:.2f}")
