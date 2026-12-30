# Bounded infiltration: a column 2 m high of a Gardner soil (K_s = 1e-5 m/s, α = 1 /m) above the
# water table. A rain of 2 K_s exceeds what the soil absorbs: the surface ponds under the depth
# h_max = 0.1 m and the soil takes K_s (1 + h_max/L), the rest runs off. A rain of 0.5 K_s is
# absorbed entirely. An evaporation of 0.5 K_s is bounded by the suction s_max = 3 m: the soil
# gives only (e^(−αL) − e^(−α s_max)) / (1 − e^(−αL)) K_s.
import math

from grain import geo

L, Ks = 2.0, 1e-5
mesh = geo.mesh_layered_rectangle((0, 1), (0, L), element_size=0.05)
soil = {1: geo.FlowMaterial(k_x=Ks, hydraulic=geo.Gardner(alpha=1.0))}
water_table = geo.HeadBoundary((0, 0), (1, 0), 0.0)
evaporation_max = (math.exp(-L) - math.exp(-3.0)) / (1 - math.exp(-L)) * Ks
cases = [("rain 2 K_s", -2 * Ks, -Ks * (1 + 0.1 / L)),
         ("rain 0.5 K_s", -0.5 * Ks, -0.5 * Ks),
         ("evaporation 0.5 K_s", 0.5 * Ks, evaporation_max)]
for name, flux, expected in cases:
    surface = geo.InfiltrationBoundary((0, L), (1, L), flux, h_max=0.1, s_max=3.0)
    r = geo.GroundwaterFlow(mesh, soil, [water_table, surface]).steady()
    q = r.boundary_outflow((0, L), (1, L))
    p_top = r.p_w[[i for i, (x, y) in enumerate(mesh.nodes) if x == 0 and y == L][0]]
    print(f"{name:20s}: the soil takes {-q / Ks:+.6f} K_s (closed form {-expected / Ks:+.6f}),"
          f" surface p_w {p_top / 1e3:+.3f} kPa")
    assert abs(q - expected) < 1e-6 * abs(expected)
