# Résistance non drainée issue de la consolidation (SHANSEP) : un remblai large de 10 m sur 5 m d'argile molle sous
# une croûte de 1 m, monté en une fois, puis en deux levées séparées par deux ans de consolidation.
import math

import numpy as np

from grain import geo
from grain.units import kPa

an = 365 * 86400.0
gamma_w, gamma_sat = 9.81e3, 16e3
S, m, POP, s_min = 0.25, 0.8, 5 * kPa, 4 * kPa
argile = geo.SoilMaterial("argile", drainage=geo.Drainage.UNDRAINED_B, E=3e6, nu=0.3, K0=0.6, POP=POP,
                          gamma_unsat=gamma_sat, gamma_sat=gamma_sat, k_x=4e-9, k_y=2e-9,
                          shansep=geo.Shansep(S=S, m=m, minimum_strength=s_min))
croute = geo.SoilMaterial("croûte", drainage=geo.Drainage.UNDRAINED_B, E=10e6, nu=0.3, K0=1.0, c=20 * kPa,
                          gamma_unsat=gamma_sat, gamma_sat=gamma_sat, k_x=1e-8, k_y=1e-8)
maillage = geo.mesh_layered_rectangle((0, 20), (0, 6), element_size=1.0, layer_boundaries=[5])
sol, nappe = {1: argile, 2: croute}, geo.PhreaticLevel([(0, 6), (20, 6)])


def remblai(q: float) -> list[geo.LineLoad]:
    return [geo.LineLoad((0, 6), (5, 6), qy=-q)]


def phase(nom: str, parent: geo.Phase, q: float, attente: float = 0.0) -> geo.Phase:
    if attente == 0:
        return geo.Phase(nom, parent=parent, soil=sol, phreatic_level=nappe, line_loads=remblai(q))
    fermes = (geo.ModelSide.X_MIN, geo.ModelSide.X_MAX, geo.ModelSide.Y_MIN)
    return geo.Phase(nom, kind=geo.PhaseKind.CONSOLIDATION, parent=parent, soil=sol, phreatic_level=nappe,
                     line_loads=remblai(q),
                     consolidation=geo.Consolidation(geo.TimeInterval(attente), closed_sides=fermes))


initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol, phreatic_level=nappe)
une_fois = phase("une fois", initiale, 36 * kPa)
levee_1 = phase("levée 1", initiale, 25 * kPa)
attente = phase("attente", levee_1, 25 * kPa, 2 * an)
levee_2 = phase("levée 2", attente, 36 * kPa)
securites = [geo.Phase(f"sécurité, {p.name}", kind=geo.PhaseKind.SAFETY, parent=p)
             for p in (une_fois, levee_1, levee_2)]
projet = geo.Project("remblai par étapes", mesh=maillage, gamma_w=gamma_w,
                     phases=[initiale, une_fois, levee_1, attente, levee_2, *securites])
resultats = geo.run(projet)

# la résistance en place : s_u = S σ'v0 OCR^m, σ'p = σ'v0 + POP
p = resultats["initiale"].stress_points
dans_argile = p.y < 5
s_v = (gamma_sat - gamma_w) * (6 - p.y[dans_argile])
assert np.allclose(p.undrained_strength[dans_argile], np.maximum(S * s_v * ((s_v + POP) / s_v) ** m, s_min))

print("phase        s_u moyen sous le remblai   coefficient de sécurité")
for nom in ("une fois", "levée 1", "levée 2"):
    p = resultats[nom].stress_points
    s_u = p.undrained_strength[dans_argile & (p.x < 5)].mean()
    print(f"{nom:12s} {s_u / kPa:15.1f} kPa {resultats[f'sécurité, {nom}'].factor_of_safety:22.2f}")
assert math.isclose(resultats["levée 1"].stress_points.undrained_strength.mean(),
                    resultats["une fois"].stress_points.undrained_strength.mean())
assert resultats["sécurité, levée 2"].factor_of_safety > 1.15 * resultats["sécurité, une fois"].factor_of_safety
