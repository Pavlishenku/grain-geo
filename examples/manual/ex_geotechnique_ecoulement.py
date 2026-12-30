# Flow under a sheet pile: a permeable layer 10 m thick on an impervious base, a sheet pile driven
# 6 m, a head difference of 4 m between upstream and downstream. The sheet pile is a line with
# interfaces on both sides: its nodes are doubled, it cuts the flow. The discharge is compared with
# Harr's solution by conformal mapping, q = k Δh K(m') / (2 K(m)), m = sin(π s / (2 T)), K the
# complete elliptic integral of the first kind, computed here by the arithmetic-geometric mean.
import math

from grain import geo

T, s, dh, k = 10.0, 6.0, 4.0, 1e-5
demi = 6 * T  # the layer cut at 6 T on each side, closed ends


def K(m: float) -> float:
    a, b = 1.0, math.sqrt(1 - m * m)
    while abs(a - b) > 1e-15 * a:
        a, b = (a + b) / 2, math.sqrt(a * b)
    return math.pi / (2 * a)


couche = geo.SoilPolygon([(-demi, -T), (demi, -T), (demi, 0), (-demi, 0)])
palplanche = geo.GeometryLine((0, 0), (0, -s), refinement=0.05, interface_left=True, interface_right=True)
m = geo.mesh_geometry(geo.Geometry([couche], [palplanche]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T15))
ecoulement = geo.GroundwaterFlow(m.mesh, {c.number: geo.FlowMaterial(k_x=k) for c in m.partition.clusters},
                                 [geo.HeadBoundary((-demi, 0), (0, 0), dh), geo.HeadBoundary((0, 0), (demi, 0), 0.0)])
r = ecoulement.steady()
q = r.boundary_outflow((0, 0), (demi, 0))
mod = math.sin(math.pi * s / (2 * T))
harr = k * dh * K(math.sqrt(1 - mod * mod)) / (2 * K(mod))
print(f"{len(m.mesh.nodes)} nodes, {r.iterations} iteration(s), balance error {r.mass_balance_error:.1e}")
print(f"discharge {q:.6e} m²/s per metre, Harr {harr:.6e} m²/s ({100 * (q / harr - 1):+.2f} %)")
assert abs(q / harr - 1) < 2e-3

points = r.points()
pied = min(range(len(points.x)), key=lambda i: math.hypot(points.x[i], points.y[i] + s))
print(f"at the toe of the sheet pile: head {points.head[pied]:.3f} m, "
      f"Darcy velocity ({points.qx[pied]:.2e}, {points.qy[pied]:.2e}) m/s")
