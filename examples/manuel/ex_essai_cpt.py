# D'un sondage au pénétromètre au modèle : classification, couches, paramètres, puis coupe et matériaux.
# Le sondage est fictif ; avec un fichier : (essai,) = cpt.read("sondage.gef")
import math

from grain import cpt, geo
from grain.units import kPa

profondeur = [0.05 * i for i in range(1, 241)]                     # 12 m, une mesure tous les 5 cm
sable = [z <= 5.0 for z in profondeur]
q_c = [(7000 + 900 * z) * kPa if s else (450 + 40 * z) * kPa for z, s in zip(profondeur, sable)]
f_s = [0.006 * q if s else 0.035 * q for q, s in zip(q_c, sable)]
u_2 = [9.81 * kPa * max(0.0, z - 2.0) * (1.0 if s else 3.0) for z, s in zip(profondeur, sable)]

essai = cpt.ConePenetrationTest(profondeur, q_c, f_s, u_2, area_ratio=0.80, name="S1", ground_level=0.0)
resultat = essai.interpret(cpt.Settings(water_depth=2.0, N_kt=15.0))
for couche in resultat.layers:
    print(f"{couche.top:4.1f} à {couche.base:4.1f} m : zone {couche.zone}, {couche.zone_name} (Ic = {couche.I_c:.2f})")
    if couche.phi is not None:
        print(f"    angle de frottement {math.degrees(couche.phi.mean):.0f}°")
    if couche.s_u is not None:
        print(f"    résistance non drainée {couche.s_u.mean / kPa:.0f} kPa, écart type {couche.s_u.deviation / kPa:.0f} kPa")

# les matériaux et la coupe du modèle, à revoir avec les essais du site
materiaux = [couche.material(f"couche {i + 1}") for i, couche in enumerate(resultat.layers)]
for m in materiaux:
    print(f"{m.name} : E' = {m.E / 1e6:.0f} MPa, {m.drainage.value}, k = {m.k_x:.1e} m/s")
coupe = geo.Stratigraphy([resultat.borehole(x=0.0)], x_range=(0.0, 30.0), base=-12.0)
print(f"{len(coupe.layers())} couches dans la coupe, nappe à {coupe.boreholes[0].phreatic_level:.1f} m")
