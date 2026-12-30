# Premier calcul : un remblai de 2 m (36 kPa) posé sur une couche d'argile de 10 m, chargée sur toute
# sa largeur ; le tassement suit la formule œdométrique q H / E_oed.
import math
from grain import geo
from grain.units import kN, kPa, MPa, mm

argile = geo.SoilMaterial("argile", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=10 * MPa, nu=0.3,
                          c=5 * kPa, phi=math.radians(25))
maillage = geo.mesh_layered_rectangle((0, 20), (-10, 0), element_size=1.0)

initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile})
remblai = geo.Phase("remblai", parent=initial, soil={1: argile},
                    line_loads=[geo.LineLoad((0, 0), (20, 0), qy=-36 * kPa)])
r = geo.run(geo.Project("premier calcul", mesh=maillage, phases=[initial, remblai]))["remblai"]

E_oed = argile.E * (1 - argile.nu) / ((1 + argile.nu) * (1 - 2 * argile.nu))
attendu = 36 * kPa * 10 / E_oed
tassement = -r.displacement[:, 1].min()
print(f"phase terminée : {r.completed}")
print(f"tassement : {tassement / mm:.2f} mm (formule : {attendu / mm:.2f} mm)")
assert math.isclose(tassement, attendu, rel_tol=1e-6)
