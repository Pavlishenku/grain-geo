# Stratigraphy from boreholes: three boreholes on a 24 m section, a fill, a clay lens that
# vanishes at the first borehole and a sand down to the base, at -12 m. The water table passes
# through the measured levels. After the K0 procedure, the vertical effective stress at every
# stress point is compared with the weight of the soil column, tops interpolated between boreholes.
import numpy as np
from grain import geo
from grain.units import kN, MPa

sondages = [geo.Borehole(0, [0, -2, -2], phreatic_level=-1.5),
            geo.Borehole(12, [0, -3, -5], phreatic_level=-1.5),
            geo.Borehole(24, [0, -2, -6], phreatic_level=-2.5)]
coupe = geo.Stratigraphy(sondages, (0, 24), -12)
couches = coupe.layers()
nappe = coupe.phreatic_level()
assert nappe is not None  # the three boreholes give a level
for nom, couche in zip(("fill", "clay", "sand"), couches):
    print(f"{nom}: {len(couche)} polygon(s), vertices {[len(p.vertices) for p in couche]}")

materiaux = [geo.SoilMaterial("remblai", gamma_unsat=17 * kN, gamma_sat=19 * kN, E=20 * MPa, nu=0.3),
             geo.SoilMaterial("argile", gamma_unsat=18 * kN, gamma_sat=18.5 * kN, E=8 * MPa, nu=0.35),
             geo.SoilMaterial("sable", gamma_unsat=19 * kN, gamma_sat=21 * kN, E=50 * MPa, nu=0.3)]
m = geo.mesh_geometry(geo.Geometry([p for couche in couches for p in couche]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6))
sol = coupe.soil(m.partition, materiaux)
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol, phreatic_level=nappe)
s = geo.run(geo.Project("sondages", mesh=m.mesh, phases=[k0]))["K0"].stress_points

# soil column above every point: tops linear between boreholes, gamma_unsat above the water
# table, gamma_sat below; p_w = gamma_w (y_water - y)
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
print(f"{len(s.x)} stress points, largest deviation of sigma'_v: {ecart:.1e} Pa")
assert ecart < 1e-6 * np.max(poids) and np.max(np.abs(s.p_w - p_w)) < 1e-6 * np.max(p_w)
