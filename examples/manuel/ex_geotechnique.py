# Projet géotechnique 2D en déformations planes : deux couches (sable sur argile), nappe à 4 m de
# profondeur, contraintes initiales par la procédure K0, excavation de la couche de sable sur
# toute la largeur, puis une charge en bande de 40 kPa au fond de fouille.
import math
import grain
from grain import geo
from grain.units import kN, kPa, MPa

sable = geo.SoilMaterial("sable", gamma_unsat=17 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3, c=1 * kPa,
                         phi=math.radians(32))
argile = geo.SoilMaterial("argile", gamma_unsat=18 * kN, gamma_sat=19 * kN, E=15 * MPa, nu=0.35, c=12 * kPa,
                          phi=math.radians(24))
maillage = geo.mesh_layered_rectangle((0, 12), (-10, 0), element_size=0.5, layer_boundaries=[-2.0])
print(maillage)                                     # groupe 1 : argile (-10 à -2 m), groupe 2 : sable
nappe = geo.PhreaticLevel([(0, -4)])

initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile, 2: sable},
                    phreatic_level=nappe)
fouille = geo.Phase("excavation", parent=initial, soil={1: argile}, phreatic_level=nappe)
charge = geo.Phase("charge", parent=fouille, soil={1: argile}, phreatic_level=nappe,
                   line_loads=[geo.LineLoad((0, -2), (2, -2), qy=-40 * kPa)])
projet = geo.Project("fouille", mesh=maillage, phases=[initial, fouille, charge])
resultats = geo.run(projet)
for r in resultats:
    print(r)

# procédure K0 : à chaque point de Gauss de l'argile, sigma'_v = poids des terres - p_w et
# sigma'_h = (1 - sin phi) sigma'_v (Jaky)
s = resultats["initial"].stress_points
argile_pts = s.y < -2
y = s.y[argile_pts]
pw = 9.81 * kN * (-4 - y).clip(min=0)
sv = -(17 * kN * 2 + 18 * kN * (-2 - y).clip(max=2) + 19 * kN * (-4 - y).clip(min=0)) + pw
assert abs(s.p_w[argile_pts] - pw).max() < 1e-6
assert abs(s.syy[argile_pts] - sv).max() < 1e-6
assert abs(s.sxx[argile_pts] - (1 - math.sin(math.radians(24))) * sv).max() < 1e-6
i = int(abs(s.y + 7.0).argmin())
print(f"K0 à y = {s.y[i]:.3f} m : p_w = {s.p_w[i] / kPa:.2f} kPa, sigma'_v = {s.syy[i] / kPa:.2f} kPa, "
      f"sigma'_h = {s.sxx[i] / kPa:.2f} kPa")

# soulèvement du fond de fouille et tassement sous la charge (axe x = 0, plan de symétrie)
axe = (maillage.nodes[:, 0] == 0) & (maillage.nodes[:, 1] == -2)
u_fouille = resultats["excavation"].displacement[axe, 1][0]
u_charge = resultats["charge"].displacement[axe, 1][0] - u_fouille
plastiques = int((resultats["charge"].stress_points.status != geo.PlasticStatus.ELASTIC).sum())
# l'argile reste élastique : soulèvement œdométrique (poids du sable retiré) x H / E_oed
E_oed = argile.E * (1 - argile.nu) / ((1 + argile.nu) * (1 - 2 * argile.nu))
assert abs(u_fouille - 17 * kN * 2 * 8 / E_oed) < 1e-8 * u_fouille
print(f"soulèvement du fond de fouille : {u_fouille * 1e3:.2f} mm (forme fermée {17 * kN * 2 * 8 / E_oed * 1e3:.2f} mm)")
print(f"tassement sous la charge : {u_charge * 1e3:.2f} mm, points plastiques : {plastiques}")
