# Un limon compacté, non saturé (modèle de Barcelone) : compression à deux succions, effondrement au mouillage,
# puis une semelle sur ce limon, mouillée par le haut une fois chargée.
from grain import geo, lab
from grain.units import kPa

# paramètres d'un limon compacté, D'Onza et al. (2015), tableau 2, colonne UNITN
limon = geo.Barcelona(lambda_0=0.097, kappa=0.0104, M=1.1333, r=0.8293, beta=0.0144e-3, p_c=4 * kPa, void_ratio=0.80, nu=0.25,
                      k=0.449, kappa_s=0.0021, saturated_preconsolidation=60 * kPa, stress=geo.UnsaturatedStress.NET)
sol = geo.SoilMaterial("limon compacté", model=geo.SoilModel.BARCELONA, barcelona=limon, gamma_unsat=18e3, gamma_sat=20e3)

print("succion [kPa], indice de compression, pression de plastification [kPa]")
for s in (0, 100, 300):
    print(f"{s:4d} {limon.compressibility(s * kPa):.4f} {limon.yield_pressure(60 * kPa, s * kPa) / kPa:6.1f}")


def isotrope(increment: float, succion: float | None = None) -> lab.Stage:
    """Un palier isotrope : une variation de la contrainte nette moyenne, et la succion de la fin du palier."""
    pas = lab.Stress(-increment)
    return lab.Stage(xx=pas, yy=pas, zz=pas, suction=succion, steps=40)


depart = lab.InitialState(-20 * kPa, -20 * kPa, -20 * kPa, suction=300 * kPa)
print("indice des vides sous 20 kPa, sous 400 kPa, puis mouillé sous 400 kPa")
r = lab.run(sol, lab.StressPath(depart, [isotrope(380 * kPa), isotrope(0.0, succion=0.0)]))
print(f"{r.void_ratio[0]:.4f} {r.void_ratio[40]:.4f} {r.void_ratio[-1]:.4f}")
print("mouillé sous 20 kPa, puis chargé à 400 kPa")
r = lab.run(sol, lab.StressPath(depart, [isotrope(0.0, succion=0.0), isotrope(380 * kPa)]))
print(f"{r.void_ratio[40]:.4f} {r.void_ratio[-1]:.4f}")

# une bande de 4 m chargée à 150 kPa sur 6 m de limon à 300 kPa de succion ; l'eau atteint ensuite les 2 m du haut,
# puis toute la couche ; x = 0 est un axe de symétrie
maillage = geo.mesh_layered_rectangle((0, 12), (0, 6), element_size=1.0, layer_boundaries=[4])
couches = {1: sol, 2: sol}
bande = [geo.LineLoad((0, 6), (2, 6), qy=-150 * kPa)]
sec = {1: 300 * kPa, 2: 300 * kPa}
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=couches, suction=sec)
chargee = geo.Phase("chargement", parent=initiale, soil=couches, line_loads=bande, suction=sec)
haut = geo.Phase("2 m mouillés", parent=chargee, soil=couches, line_loads=bande, suction={1: 300 * kPa, 2: 0.0})
tout = geo.Phase("6 m mouillés", parent=haut, soil=couches, line_loads=bande, suction={1: 0.0, 2: 0.0})
calcul = geo.run(geo.Project("semelle sur limon", mesh=maillage, phases=[initiale, chargee, haut, tout]))
print("tassement de la bande [mm]")
for phase in (chargee, haut, tout):
    print(f"{phase.name:12} {-1e3 * calcul[phase].displacement[:, 1].min():6.1f}")

# le même chargement sur un sol mis en place sans succion
initiale_sans = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=couches)
chargee_sans = geo.Phase("chargement", parent=initiale_sans, soil=couches, line_loads=bande)
sans = geo.run(geo.Project("semelle", mesh=maillage, phases=[initiale_sans, chargee_sans]))
print(f"sans succion {-1e3 * sans[chargee_sans].displacement[:, 1].min():6.1f}")
