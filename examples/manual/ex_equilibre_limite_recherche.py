# Critical surface and reliability: the slope of Yamagami and Ueta (1988), c = 9.8 kPa, φ = 10°,
# γ = 17.64 kN/m3. Published: circles, Bishop 1.348; polylines, Spencer 1.339 (Greco, 1996: 1.33).
# Then the probability of failure of the surface found, c and φ being random.
import math

from grain import geo, lem

ground = geo.Geometry([geo.SoilPolygon([(0, 0), (25, 0), (25, 10), (15, 10), (5, 5), (0, 5)])])
soil = lem.SlopeMaterial("soil", lem.MohrCoulomb(c=9.8e3, phi=math.radians(10)), gamma_unsat=17.64e3)
slope = lem.SlopeModel(ground, [soil])

circles = lem.EntryExit(left=lem.Span(0.5, 7, 8), right=lem.Span(15.5, 24, 10))
bishop = lem.search(slope, circles, method="bishop_simplified")
assert isinstance(bishop.surface, lem.CircularSurface)
x, y = bishop.surface.centre
print(f"circles, Bishop: F = {bishop.factor:.3f}, centre ({x:.1f}, {y:.1f}), radius {bishop.surface.radius:.1f} m")
print(f"  {bishop.evaluated} surfaces tried, {bishop.without_mass} of them without mass")
assert abs(bishop.factor - 1.348) < 0.01

spencer = lem.search(slope, circles, method="spencer")
polyline = lem.search(slope, lem.VertexSearch(spencer.surface, vertices=10), method="spencer")
print(f"Spencer: circles {spencer.factor:.3f}, polylines {polyline.factor:.3f}")
assert abs(polyline.factor - 1.33) < 0.01

deep = lem.search(slope, circles, method="bishop_simplified",
                  constraints=lem.SurfaceConstraints(minimum_depth=6))
print(f"at least 6 m deep: F = {deep.factor:.3f}")

c = lem.RandomParameter(lem.RandomQuantity.COHESION,
                        lem.Distribution(lem.Law.LOGNORMAL, mean=9.8e3, standard_deviation=2.5e3), soil)
phi = lem.RandomParameter(lem.RandomQuantity.FRICTION,
                          lem.Distribution(lem.Law.NORMAL, mean=math.radians(10),
                                           standard_deviation=math.radians(1.5)), soil)
draws = lem.SamplingOptions(lem.Sampling.LATIN_HYPERCUBE, samples=4000, seed=1,
                            correlation=[(1, -0.3), (-0.3, 1)])
f = lem.reliability(slope, bishop.surface, [c, phi], sampling=draws, method="bishop_simplified")
print(f"F: mean {f.mean:.2f}, standard deviation {f.standard_deviation:.2f}")
print(f"P_f = {f.failure_probability:.1%} within {f.coefficient_of_variation:.0%}, β = {f.beta:.2f}")
