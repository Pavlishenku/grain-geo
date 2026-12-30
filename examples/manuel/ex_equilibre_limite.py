# Équilibre limite, surface donnée : la pente 2:1 de Fredlund et Krahn (1977), ici en mètres
# (1 pied = 0,3048 m, 1 psf = 47,88 Pa, 1 pcf = 157,09 N/m3), c' = 600 psf, φ' = 20°, 120 pcf,
# cercle de rayon 80 pieds. Le coefficient de sécurité ne dépend pas des unités : les valeurs
# publiées servent telles quelles. La même pente reçoit ensuite une nappe, puis trois clous.
import dataclasses
import math

from grain import geo, lem

pied, psf, pcf = 0.3048, 47.88026, 157.08746


def m(*points: tuple[float, float]) -> list[tuple[float, float]]:
    return [(x * pied, y * pied) for x, y in points]


sol = lem.SlopeMaterial("argile sableuse", lem.MohrCoulomb(c=600 * psf, phi=math.radians(20)),
                        gamma_unsat=120 * pcf)
terrain = geo.Geometry([geo.SoilPolygon(m((0, 0), (180, 0), (180, 20), (140, 20), (60, 60), (0, 60)))])
pente = lem.SlopeModel(terrain, [sol])
cercle = lem.CircularSurface((120 * pied, 90 * pied), 80 * pied)

publie = {"fellenius": 1.928, "bishop_simplified": 2.080, "spencer": 2.073, "morgenstern_price": 2.076}
print("méthode                     F   publié")
for methode in lem.Method:
    F = lem.analyse(pente, cercle, method=methode).factor
    print(f"{methode:22} {F:6.3f}" + (f"   {publie[methode]:.3f}" if methode in publie else ""))
    assert abs(F - publie.get(methode, F)) < 0.008

r = lem.analyse(pente, cercle, method="spencer")
tranches = r.slices
print(f"\nSpencer : λ = {r.scaling:.3f}, masse {r.weight / 1e3:.0f} kN/m, {len(tranches)} tranches")
print(f"base la plus chargée : N/l = {(tranches.N / tranches.length).max() / 1e3:.1f} kPa")
for a in r.warnings:
    print("avertissement :", a.kind)

nappe = geo.PhreaticLevel(m((0, 45), (60, 40), (140, 20), (180, 20)))
humide = dataclasses.replace(pente, phreatic_level=nappe)
clous = [lem.Reinforcement(f"clou {k + 1}", head=m((140 - 2 * h, 20 + h))[0], tip=m((85 - 2 * h, 5 + h))[0],
                           tensile_strength=250e3, bond_strength=25e3, head_strength=100e3, spacing=1.5,
                           action=lem.ReinforcementAction.PASSIVE) for k, h in enumerate((8, 16, 24))]
cloue = dataclasses.replace(humide, reinforcements=clous)
print(f"\nBishop, avec la nappe : {lem.analyse(humide, cercle, method='bishop_simplified').factor:.3f}")
r = lem.analyse(cloue, cercle, method="bishop_simplified")
print(f"avec la nappe et trois clous : {r.factor:.3f}")
for f in r.reinforcements:
    print(f"  {f.reinforcement.name} : T = {f.tension / 1e3:.1f} kN/m, limite : {f.limit}")
