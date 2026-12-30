# Surface critique et fiabilité : la pente de Yamagami et Ueta (1988), c = 9,8 kPa, φ = 10°,
# γ = 17,64 kN/m3. Publié : cercles, Bishop 1,348 ; polylignes, Spencer 1,339 (Greco, 1996 : 1,33).
# Puis la probabilité de défaillance de la surface trouvée, c et φ étant aléatoires.
import math

from grain import geo, lem

terrain = geo.Geometry([geo.SoilPolygon([(0, 0), (25, 0), (25, 10), (15, 10), (5, 5), (0, 5)])])
sol = lem.SlopeMaterial("sol", lem.MohrCoulomb(c=9.8e3, phi=math.radians(10)), gamma_unsat=17.64e3)
pente = lem.SlopeModel(terrain, [sol])

cercles = lem.EntryExit(left=lem.Span(0.5, 7, 8), right=lem.Span(15.5, 24, 10))
bishop = lem.search(pente, cercles, method="bishop_simplified")
assert isinstance(bishop.surface, lem.CircularSurface)
x, y = bishop.surface.centre
print(f"cercles, Bishop : F = {bishop.factor:.3f}, centre ({x:.1f} ; {y:.1f}), rayon {bishop.surface.radius:.1f} m")
print(f"  {bishop.evaluated} surfaces essayées, dont {bishop.without_mass} sans masse")
assert abs(bishop.factor - 1.348) < 0.01

spencer = lem.search(pente, cercles, method="spencer")
polyligne = lem.search(pente, lem.VertexSearch(spencer.surface, vertices=10), method="spencer")
print(f"Spencer : cercles {spencer.factor:.3f}, polylignes {polyligne.factor:.3f}")
assert abs(polyligne.factor - 1.33) < 0.01

profonde = lem.search(pente, cercles, method="bishop_simplified",
                      constraints=lem.SurfaceConstraints(minimum_depth=6))
print(f"profondeur d'au moins 6 m : F = {profonde.factor:.3f}")

c = lem.RandomParameter(lem.RandomQuantity.COHESION,
                        lem.Distribution(lem.Law.LOGNORMAL, mean=9.8e3, standard_deviation=2.5e3), sol)
phi = lem.RandomParameter(lem.RandomQuantity.FRICTION,
                          lem.Distribution(lem.Law.NORMAL, mean=math.radians(10),
                                           standard_deviation=math.radians(1.5)), sol)
tirages = lem.SamplingOptions(lem.Sampling.LATIN_HYPERCUBE, samples=4000, seed=1,
                              correlation=[(1, -0.3), (-0.3, 1)])
f = lem.reliability(pente, bishop.surface, [c, phi], sampling=tirages, method="bishop_simplified")
print(f"F : moyenne {f.mean:.2f}, écart type {f.standard_deviation:.2f}")
print(f"P_f = {f.failure_probability:.1%} à {f.coefficient_of_variation:.0%} près, β = {f.beta:.2f}")
