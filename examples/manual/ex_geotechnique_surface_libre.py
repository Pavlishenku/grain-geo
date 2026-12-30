# Free surface of a rectangular dam: 10 m long, 8 m high, on an impervious base, the water at 6 m
# upstream and 1 m downstream, the downstream face above the water a seepage face. The free surface
# (p_w = 0) leaves the upstream reservoir and meets the downstream face above the tailwater: the
# seepage face discharges. The discharge follows Dupuit's formula, exact for this geometry
# (Charnyi), increased by the flow in the capillary fringe.
import numpy as np

from grain import geo

L, H, h1, h2, k = 10.0, 8.0, 6.0, 1.0, 1e-5
g = geo.Geometry([geo.SoilPolygon([(0, 0), (L, 0), (L, H), (0, H)])], [],
                 [geo.GeometryPoint((0, h1)), geo.GeometryPoint((L, h2))])
m = geo.mesh_geometry(g, options=geo.MeshOptions(coarseness=geo.Coarseness.FINE)).mesh
soil = geo.FlowMaterial(k_x=k, hydraulic=geo.LinearisedVanGenuchten(h_ps=1.0, h_pk=0.5, S_res=0.05))
dam = geo.GroundwaterFlow(m, {1: soil}, [geo.HeadBoundary((0, 0), (0, h1), h1),
                                         geo.HeadBoundary((L, 0), (L, h2), h2),
                                         geo.SeepageBoundary((L, h2), (L, H))])
r = dam.steady(options=geo.FlowOptions(max_iterations=400, tolerance=1e-7))
surface = r.free_surface()


def height(x: float) -> float:
    """The height of the free surface at the abscissa x (the highest segment crossing it)."""
    (xa, ya), (xb, yb) = surface[:, 0].T, surface[:, 1].T
    taken = (np.minimum(xa, xb) <= x) & (x <= np.maximum(xa, xb)) & (xa != xb)
    return float(np.max(ya[taken] + (x - xa[taken]) * (yb[taken] - ya[taken]) / (xb[taken] - xa[taken])))


print(f"{len(surface)} free surface segments")
for x in (0.0, 2.5, 5.0, 7.5, 10.0):
    print(f"  x = {x:5.2f} m: free surface at y = {height(x):.3f} m")
exit_height = height(L)
print(f"exit on the downstream face at y = {exit_height:.3f} m, above the tailwater ({h2} m)")
assert abs(height(0.0) - h1) < 1e-6 and exit_height > h2 + 0.5
dupuit = k * (h1 ** 2 - h2 ** 2) / (2 * L)
q = r.boundary_outflow((L, 0), (L, H))
print(f"discharge {q:.4e} m²/s per metre, Dupuit {dupuit:.4e} ({100 * (q / dupuit - 1):+.1f} % capillary fringe)")
