# Limit equilibrium, given surface: the 2:1 slope of Fredlund and Krahn (1977), here in metres
# (1 foot = 0.3048 m, 1 psf = 47.88 Pa, 1 pcf = 157.09 N/m3), c' = 600 psf, φ' = 20°, 120 pcf,
# circle of radius 80 feet. The factor of safety does not depend on the units: the published
# values are used as they are. The same slope then receives a water table, then three nails.
import dataclasses
import math

from grain import geo, lem

foot, psf, pcf = 0.3048, 47.88026, 157.08746


def m(*points: tuple[float, float]) -> list[tuple[float, float]]:
    return [(x * foot, y * foot) for x, y in points]


soil = lem.SlopeMaterial("sandy clay", lem.MohrCoulomb(c=600 * psf, phi=math.radians(20)),
                         gamma_unsat=120 * pcf)
ground = geo.Geometry([geo.SoilPolygon(m((0, 0), (180, 0), (180, 20), (140, 20), (60, 60), (0, 60)))])
slope = lem.SlopeModel(ground, [soil])
circle = lem.CircularSurface((120 * foot, 90 * foot), 80 * foot)

published = {"fellenius": 1.928, "bishop_simplified": 2.080, "spencer": 2.073, "morgenstern_price": 2.076}
print("method                      F   published")
for method in lem.Method:
    F = lem.analyse(slope, circle, method=method).factor
    print(f"{method:22} {F:6.3f}" + (f"   {published[method]:.3f}" if method in published else ""))
    assert abs(F - published.get(method, F)) < 0.008

r = lem.analyse(slope, circle, method="spencer")
slices = r.slices
print(f"\nSpencer: λ = {r.scaling:.3f}, mass {r.weight / 1e3:.0f} kN/m, {len(slices)} slices")
print(f"most loaded base: N/l = {(slices.N / slices.length).max() / 1e3:.1f} kPa")
for w in r.warnings:
    print("warning:", w.kind)

table = geo.PhreaticLevel(m((0, 45), (60, 40), (140, 20), (180, 20)))
wet = dataclasses.replace(slope, phreatic_level=table)
nails = [lem.Reinforcement(f"nail {k + 1}", head=m((140 - 2 * h, 20 + h))[0], tip=m((85 - 2 * h, 5 + h))[0],
                           tensile_strength=250e3, bond_strength=25e3, head_strength=100e3, spacing=1.5,
                           action=lem.ReinforcementAction.PASSIVE) for k, h in enumerate((8, 16, 24))]
nailed = dataclasses.replace(wet, reinforcements=nails)
print(f"\nBishop, with the water table: {lem.analyse(wet, circle, method='bishop_simplified').factor:.3f}")
r = lem.analyse(nailed, circle, method="bishop_simplified")
print(f"with the water table and three nails: {r.factor:.3f}")
for f in r.reinforcements:
    print(f"  {f.reinforcement.name}: T = {f.tension / 1e3:.1f} kN/m, limit: {f.limit}")
