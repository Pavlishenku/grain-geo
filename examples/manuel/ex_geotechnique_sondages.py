# Stratigraphie par sondages : trois sondages sur une coupe de 24 m, un remblai, une lentille
# d'argile qui disparaît au premier sondage et un sable jusqu'à la base, à -12 m. La nappe passe
# par les niveaux relevés. Après la procédure K0, la contrainte verticale effective en chaque point
# de contrainte est comparée au poids de la colonne de sol, toits interpolés entre les sondages.
import numpy as np
from grain import geo
from grain.units import kN, MPa

sondages = [geo.Borehole(0, [0, -2, -2], phreatic_level=-1.5),
            geo.Borehole(12, [0, -3, -5], phreatic_level=-1.5),
            geo.Borehole(24, [0, -2, -6], phreatic_level=-2.5)]
coupe = geo.Stratigraphy(sondages, (0, 24), -12)
couches = coupe.layers()
nappe = coupe.phreatic_level()
assert nappe is not None  # les trois sondages donnent un niveau
for nom, couche in zip(("remblai", "argile", "sable"), couches):
    print(f"{nom} : {len(couche)} polygone(s), sommets {[len(p.vertices) for p in couche]}")

materiaux = [geo.SoilMaterial("remblai", gamma_unsat=17 * kN, gamma_sat=19 * kN, E=20 * MPa, nu=0.3),
             geo.SoilMaterial("argile", gamma_unsat=18 * kN, gamma_sat=18.5 * kN, E=8 * MPa, nu=0.35),
             geo.SoilMaterial("sable", gamma_unsat=19 * kN, gamma_sat=21 * kN, E=50 * MPa, nu=0.3)]
m = geo.mesh_geometry(geo.Geometry([p for couche in couches for p in couche]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6))
sol = coupe.soil(m.partition, materiaux)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol, phreatic_level=nappe)
s = geo.run(geo.Project("sondages", mesh=m.mesh, phases=[k0]))["K0"].stress_points

# colonne de sol au-dessus de chaque point : toits linéaires entre sondages, gamma_unsat au-dessus
# de la nappe, gamma_sat en dessous ; p_w = gamma_w (y_nappe - y)
xs = [b.x for b in sondages]
toits = [np.interp(s.x, xs, [b.layer_tops[k] for b in sondages]) for k in range(3)] + [np.full_like(s.x, -12.0)]
y_nappe = np.interp(s.x, [x for x, _ in nappe.points], [y for _, y in nappe.points])
poids = np.zeros_like(s.x)
for k, mat in enumerate(materiaux):
    haut, bas = toits[k], np.maximum(toits[k + 1], s.y)
    epaisseur = np.clip(haut - bas, 0, None)
    sec = np.clip(haut - np.maximum(bas, y_nappe), 0, epaisseur)
    poids += mat.gamma_unsat * sec + mat.gamma_sat * (epaisseur - sec)
p_w = geo.GAMMA_W * np.clip(y_nappe - s.y, 0, None)
ecart = np.max(np.abs(s.syy - (-poids + p_w)))
print(f"{len(s.x)} points de contrainte, écart maximal sur sigma'_v : {ecart:.1e} Pa")
assert ecart < 1e-6 * np.max(poids) and np.max(np.abs(s.p_w - p_w)) < 1e-6 * np.max(p_w)
