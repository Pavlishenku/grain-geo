# Surface libre d'une digue rectangulaire : 10 m de long, 8 m de haut, sur une base imperméable,
# l'eau à 6 m à l'amont et à 1 m à l'aval, le parement aval au-dessus de l'eau en surface de
# suintement. La surface libre (p_w = 0) part de la retenue amont et rejoint le parement aval
# au-dessus du niveau aval : la surface de suintement débite. Le débit suit la formule de Dupuit,
# exacte pour cette géométrie (Charny), augmentée de l'écoulement dans la frange capillaire.
import numpy as np

from grain import geo

L, H, h1, h2, k = 10.0, 8.0, 6.0, 1.0, 1e-5
g = geo.Geometry([geo.SoilPolygon([(0, 0), (L, 0), (L, H), (0, H)])], [],
                 [geo.GeometryPoint((0, h1)), geo.GeometryPoint((L, h2))])
m = geo.mesh_geometry(g, options=geo.MeshOptions(coarseness=geo.Coarseness.FINE)).mesh
sol = geo.FlowMaterial(k_x=k, hydraulic=geo.LinearisedVanGenuchten(h_ps=1.0, h_pk=0.5, S_res=0.05))
digue = geo.GroundwaterFlow(m, {1: sol}, [geo.HeadBoundary((0, 0), (0, h1), h1),
                                          geo.HeadBoundary((L, 0), (L, h2), h2),
                                          geo.SeepageBoundary((L, h2), (L, H))])
r = digue.steady(options=geo.FlowOptions(max_iterations=400, tolerance=1e-7))
surface = r.free_surface()


def hauteur(x: float) -> float:
    """La hauteur de la surface libre à l'abscisse x (le plus haut segment qui la traverse)."""
    (xa, ya), (xb, yb) = surface[:, 0].T, surface[:, 1].T
    pris = (np.minimum(xa, xb) <= x) & (x <= np.maximum(xa, xb)) & (xa != xb)
    return float(np.max(ya[pris] + (x - xa[pris]) * (yb[pris] - ya[pris]) / (xb[pris] - xa[pris])))


print(f"{len(surface)} segments de surface libre")
for x in (0.0, 2.5, 5.0, 7.5, 10.0):
    print(f"  x = {x:5.2f} m : surface libre à y = {hauteur(x):.3f} m")
sortie = hauteur(L)
print(f"sortie sur le parement aval à y = {sortie:.3f} m, au-dessus de l'aval ({h2} m)")
assert abs(hauteur(0.0) - h1) < 1e-6 and sortie > h2 + 0.5
dupuit = k * (h1 ** 2 - h2 ** 2) / (2 * L)
q = r.boundary_outflow((L, 0), (L, H))
print(f"débit {q:.4e} m²/s par mètre, Dupuit {dupuit:.4e} ({100 * (q / dupuit - 1):+.1f} % de frange capillaire)")
