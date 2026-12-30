# Écoulement sous une palplanche : une couche perméable de 10 m d'épaisseur sur un substratum
# imperméable, une palplanche fichée de 6 m, 4 m de différence de charge entre l'amont et l'aval.
# La palplanche est une ligne à interfaces des deux côtés : ses nœuds sont dédoublés, elle coupe
# l'écoulement. Le débit est comparé à la solution de Harr par transformation conforme,
# q = k Δh K(m') / (2 K(m)), m = sin(π s / (2 T)), K l'intégrale elliptique complète de première
# espèce, calculée ici par la moyenne arithmético-géométrique.
import math

from grain import geo

T, s, dh, k = 10.0, 6.0, 4.0, 1e-5
demi = 6 * T  # la couche coupée à 6 T de part et d'autre, extrémités fermées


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
print(f"{len(m.mesh.nodes)} nœuds, {r.iterations} itération(s), erreur de bilan {r.mass_balance_error:.1e}")
print(f"débit {q:.6e} m²/s par mètre, Harr {harr:.6e} m²/s ({100 * (q / harr - 1):+.2f} %)")
assert abs(q / harr - 1) < 2e-3

points = r.points()
pied = min(range(len(points.x)), key=lambda i: math.hypot(points.x[i], points.y[i] + s))
print(f"au pied de la palplanche : charge {points.head[pied]:.3f} m, "
      f"vitesse de Darcy ({points.qx[pied]:.2e}, {points.qy[pied]:.2e}) m/s")
