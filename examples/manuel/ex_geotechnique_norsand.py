# Un sable de même nature à deux densités (NorSand) : l'essai triaxial drainé et non drainé, puis la charge
# d'une bande de 4 m qu'une couche saturée de 5 m supporte sans drainage selon son paramètre d'état.
import math

from grain import geo, lab
from grain.units import kPa


def sable(psi: float, drainage: geo.Drainage = geo.Drainage.DRAINED) -> geo.SoilMaterial:
    """Le sable de paramètre d'état initial psi."""
    loi = geo.NorSand(Gamma=0.86, lambda_=0.022, G_ref=30e6, H_0=140, H_psi=100, state_parameter=psi, M_tc=1.17,
                      N=0.45, chi_tc=5.5, R=1.15)
    return geo.SoilMaterial("sable", model=geo.SoilModel.NORSAND, norsand=loi, gamma_unsat=20e3, gamma_sat=20e3,
                            drainage=drainage)


print("essai triaxial sous 100 kPa, déviateur en kPa : pic, puis à 20 %")
for nom, psi in (("lâche", 0.03), ("dense", -0.10)):
    for essai, sans_drainage in (("drainé", False), ("non drainé", True)):
        r = lab.run(sable(psi), lab.Triaxial(100 * kPa, undrained=sans_drainage, axial_strain=0.2, steps=400))
        print(f"{nom}, {essai:10} : {r.q.max() / kPa:6.1f} {r.q[-1] / kPa:6.1f}")
# état critique non drainé en forme fermée : q = M p0 exp(-psi / lambda)
print(f"lâche, non drainé, état critique : {1.17 * 100 * math.exp(-0.03 / 0.022):.1f} kPa")

# mise en place par une procédure K0 et une recharge de 20 kPa avec un Mohr-Coulomb, puis la bande de 100 kPa ;
# x = 0 est un axe de symétrie
en_place = {1: geo.SoilMaterial("en place", c=100.0, phi=math.radians(30), K0=0.5, gamma_unsat=20e3, gamma_sat=20e3)}
nappe = geo.PhreaticLevel([(0, 5), (10, 5)])
maillage = geo.mesh_layered_rectangle((0, 10), (0, 5), element_size=1.0)
recharge, bande = geo.LineLoad((0, 5), (10, 5), qy=-20 * kPa), geo.LineLoad((0, 5), (2, 5), qy=-100 * kPa)
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=en_place, phreatic_level=nappe)
couverte = geo.Phase("recharge", parent=initiale, soil=en_place, phreatic_level=nappe, line_loads=[recharge])
for psi, drainage in ((0.03, geo.Drainage.DRAINED), (0.03, geo.Drainage.UNDRAINED_A),
                      (0.01, geo.Drainage.UNDRAINED_A), (-0.05, geo.Drainage.UNDRAINED_A)):
    chargee = geo.Phase("charge", parent=couverte, soil={1: sable(psi, drainage)}, phreatic_level=nappe,
                        line_loads=[recharge, bande])
    projet = geo.Project("couche", mesh=maillage, phases=[initiale, couverte, chargee])
    part = geo.run(projet)["charge"].sum_m_stage
    print(f"psi = {psi:+.2f}, {drainage.value:11} : charge portée {100 * part:.0f} kPa sur 100")
