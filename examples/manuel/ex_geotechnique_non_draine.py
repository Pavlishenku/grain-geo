# Argile molle sous un remblai en bande, chargée sans drainage (non drainé A), puis calcul de
# sécurité par réduction de c et de tan(phi) d'un talus ; une fonction de suivi compte les étapes.
import math
import numpy as np
from grain import geo
from grain.units import kN, kPa, MPa

# 1. Couche d'argile saturée de 6 m (nappe en surface), procédure K0 avec POP = 30 kPa,
#    puis une charge en bande de 30 kPa sur 3 m appliquée sans drainage
argile = geo.SoilMaterial("argile", gamma_unsat=17 * kN, gamma_sat=18 * kN, E=8 * MPa, nu=0.3,
                          c=5 * kPa, phi=math.radians(25), drainage=geo.Drainage.UNDRAINED_A,
                          nu_u=0.495, POP=30 * kPa)
maillage = geo.mesh_layered_rectangle((0, 15), (-6, 0), element_size=0.5)
nappe = geo.PhreaticLevel([(0, 0)])
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile}, phreatic_level=nappe)
remblai = geo.Phase("remblai", parent=initial, soil={1: argile}, phreatic_level=nappe,
                    line_loads=[geo.LineLoad((0, 0), (3, 0), qy=-30 * kPa)], reset_displacements=True)
etapes: list[int] = []


def suivre(p: geo.CalculationProgress) -> bool:
    etapes.append(p.step)
    return True  # False arrêterait le calcul


resultats = geo.run(geo.Project("remblai", mesh=maillage, phases=[initial, remblai]),
                    progress=suivre)
r = resultats["remblai"]
print(r, "-", len(etapes), "appels de suivi")
s = r.stress_points
print(f"surpression maximale : {s.p_excess.max() / kPa:.1f} kPa")
sous_axe = s.x < 0.5
proche = sous_axe & (s.y > -1)
print(f"sous l'axe, entre 0 et -1 m : p_excess / q = {np.mean(s.p_excess[proche]) / (30 * kPa):.3f}")
# contrainte moyenne totale = effective - p_w : sa variation depuis la phase initiale
s0 = resultats["initial"].stress_points
dp = (s.sxx + s.syy + s.szz - s0.sxx - s0.syy - s0.szz) / 3 - s.p_excess
print(f"surpression / variation de la contrainte moyenne totale : {np.mean(s.p_excess[proche]) / np.mean(-dp[proche]):.3f}")
haut = maillage.nodes[:, 1] == 0
print(f"tassement immédiat sous l'axe : {-r.displacement[haut & (maillage.nodes[:, 0] == 0), 1][0] * 1e3:.2f} mm")

# 2. Talus 2:1 de 10 m (Griffiths et Lane 1999) : poids propre, puis phase de sécurité
sol = geo.SoilMaterial("limon", gamma_unsat=20 * kN, E=100 * MPa, nu=0.3, c=10 * kPa,
                       phi=math.radians(20))
talus = geo.Geometry([geo.SoilPolygon([(0, 0), (40, 0), (40, 10), (20, 10)])])
m = geo.mesh_geometry(talus, options=geo.MeshOptions(coarseness=geo.Coarseness.COARSE)).mesh
poids = geo.Phase("poids propre", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: sol})
securite = geo.Phase("sécurité", kind=geo.PhaseKind.SAFETY, parent=poids, reset_displacements=True)
res = geo.run(geo.Project("talus", mesh=m, phases=[poids, securite]),
              options=geo.CalculationOptions(tolerance=1e-3))
fs = res["sécurité"]
print(fs)
print(f"coefficient de sécurité : {fs.factor_of_safety:.3f} (Griffiths et Lane : 1,4)")
derniers = fs.history[-3:]
print("dernières étapes (ΣMsf, déplacement max en mm) :",
      [(round(h.sum_msf, 4), round(h.max_displacement * 1e3, 1)) for h in derniers])
