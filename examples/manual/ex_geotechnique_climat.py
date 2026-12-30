# Steady evaporation: a column 1 m high of a Gardner soil (K_s = 2e-11 m/s, α = 5e-4 /m) above
# the water table, under a potential evaporation PE = 5e-8 m/s, the air at h_a = 0.5 and 20 °C.
# The actual evaporation AE = PE f(p_w) of Wilson, Fredlund and Barbour (1997) drops as the
# surface dries: the column evaporates the rate q that equals both PE f(p_top) and what Gardner
# lets rise under the suction p_top. q is found by bisection and compared with the computation.
import math

from grain import geo

L, Ks, alpha, PE, h_a, T = 1.0, 2e-11, 5e-4, 5e-8, 0.5, 20.0
M_w, R, rho_w = 0.018015, 8.314462618, 1000.0


def limiting_function(p_w: float) -> float:
    """f = (h_s - h_a) / (1 - h_a), h_s by Kelvin's law, bounded to [0, 1]."""
    h_s = math.exp(p_w * M_w / (rho_w * R * (T + 273.15))) if p_w < 0 else 1.0
    return min(1.0, max(0.0, (h_s - h_a) / (1 - h_a)))


def p_top(q: float) -> float:
    """Pressure at the top of a Gardner column evaporating q steadily."""
    e = math.exp(-alpha * L)
    return geo.GAMMA_W * math.log(-q / Ks + (1 + q / Ks) * e) / alpha


low, high = 0.0, Ks * math.exp(-alpha * L) / (1 - math.exp(-alpha * L)) * (1 - 1e-15)
for _ in range(200):
    q = (low + high) / 2
    low, high = (q, high) if q < PE * limiting_function(p_top(q)) else (low, q)

mesh = geo.mesh_layered_rectangle((0, 1), (0, L), element_size=0.05)
soil = {1: geo.FlowMaterial(k_x=Ks, hydraulic=geo.Gardner(alpha=alpha))}
sky = geo.ClimateBoundary((0, L), (1, L), potential_evaporation=PE,
                           atmosphere=geo.Atmosphere(relative_humidity=h_a, temperature=T))
r = geo.GroundwaterFlow(mesh, soil, [geo.HeadBoundary((0, 0), (1, 0), 0.0), sky]).steady()
q_computed = r.boundary_outflow((0, L), (1, L))
top = mesh.nodes[:, 1] == L
print(f"actual evaporation: {q_computed / PE:.6f} PE (closed form {low / PE:.6f} PE)")
print(f"suction at the surface: {-r.p_w[top].mean() / 1e3:.1f} kPa (closed form {-p_top(low) / 1e3:.1f} kPa)")
assert abs(q_computed / low - 1) < 1e-4
