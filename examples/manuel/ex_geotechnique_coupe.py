# Coupes dans un mur-poids de 4 m modélisé en volume : poussée des terres sur son parement, efforts dans le mur.
import math

from grain import geo, geo_post
from grain.units import kPa

beton = geo.SoilMaterial("béton", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=24e3, E=20e9, nu=0.2)
sable = geo.SoilMaterial("sable", E=30e6, nu=0.3, c=1 * kPa, phi=math.radians(32), K0=0.47, gamma_unsat=18e3)
# clusters 1 à 3 : la fondation, sous l'aval, le mur et le remblai ; 4 : l'air à l'aval ; 5 : le mur ; 6 : le remblai
maillage = geo.mesh_layered_rectangle((0, 14), (0, 7), element_size=0.5, layer_boundaries=[3], vertical_cuts=[4, 6])
fondation = {1: sable, 2: sable, 3: sable}
place = geo.Phase("fondation", kind=geo.PhaseKind.K0_PROCEDURE, soil=fondation)
mur = geo.Phase("mur et remblai", parent=place, soil=fondation | {5: beton, 6: sable})
r = geo.run(geo.Project("mur-poids", mesh=maillage, phases=[place, mur]))["mur et remblai"]
print(f"calcul terminé : {r.completed}")

# le parement, de bas en haut : la droite lit les contraintes à sa gauche, dans le mur
f = geo_post.section(r, (6, 3), (6, 7)).total_forces()
print(f"remblai sur le parement : poussée {-f.normal / 1e3:.1f} kN/m, frottement {abs(f.shear) / 1e3:.1f} kN/m")
for z in (1.0, 2.0, 3.5):
    f = geo_post.section(r, (4, 7 - z), (6, 7 - z)).total_forces()
    print(f"mur, {z} m sous la crête : N = {f.normal / 1e3:.1f} kN/m, V = {f.shear / 1e3:.1f} kN/m, "
          f"M = {f.moment / 1e3:.1f} kN.m/m ; poids au-dessus : {24 * 2 * z:.1f} kN/m")
