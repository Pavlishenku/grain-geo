# Évaporation permanente : une colonne de 1 m d'un sol de Gardner (K_s = 2e-11 m/s,
# α = 5e-4 /m) au-dessus de la nappe, sous une évaporation potentielle PE = 5e-8 m/s, l'air à
# h_a = 0,5 et 20 °C. L'évaporation réelle AE = PE f(p_w) de Wilson, Fredlund et Barbour (1997)
# baisse à mesure que la surface se dessèche : la colonne évapore le débit q qui égale à la fois
# PE f(p_surface) et ce que Gardner laisse monter sous la succion p_surface. q est trouvé par
# dichotomie et comparé au calcul.
import math

from grain import geo

L, Ks, alpha, PE, h_a, T = 1.0, 2e-11, 5e-4, 5e-8, 0.5, 20.0
M_w, R, rho_w = 0.018015, 8.314462618, 1000.0


def fonction_limite(p_w: float) -> float:
    """f = (h_s - h_a) / (1 - h_a), h_s par la loi de Kelvin, bornée à [0, 1]."""
    h_s = math.exp(p_w * M_w / (rho_w * R * (T + 273.15))) if p_w < 0 else 1.0
    return min(1.0, max(0.0, (h_s - h_a) / (1 - h_a)))


def p_surface(q: float) -> float:
    """Pression en tête d'une colonne de Gardner qui évapore q en permanence."""
    e = math.exp(-alpha * L)
    return geo.GAMMA_W * math.log(-q / Ks + (1 + q / Ks) * e) / alpha


bas, haut = 0.0, Ks * math.exp(-alpha * L) / (1 - math.exp(-alpha * L)) * (1 - 1e-15)
for _ in range(200):
    q = (bas + haut) / 2
    bas, haut = (q, haut) if q < PE * fonction_limite(p_surface(q)) else (bas, q)

maillage = geo.mesh_layered_rectangle((0, 1), (0, L), element_size=0.05)
sol = {1: geo.FlowMaterial(k_x=Ks, hydraulic=geo.Gardner(alpha=alpha))}
ciel = geo.ClimateBoundary((0, L), (1, L), potential_evaporation=PE,
                           atmosphere=geo.Atmosphere(relative_humidity=h_a, temperature=T))
r = geo.GroundwaterFlow(maillage, sol, [geo.HeadBoundary((0, 0), (1, 0), 0.0), ciel]).steady()
q_calcul = r.boundary_outflow((0, L), (1, L))
tete = maillage.nodes[:, 1] == L
print(f"évaporation réelle : {q_calcul / PE:.6f} PE (forme fermée {bas / PE:.6f} PE)")
print(f"succion en surface : {-r.p_w[tete].mean() / 1e3:.1f} kPa (forme fermée {-p_surface(bas) / 1e3:.1f} kPa)")
assert abs(q_calcul / bas - 1) < 1e-4
