# Infiltration bornée : une colonne de 2 m d'un sol de Gardner (K_s = 1e-5 m/s, α = 1 /m) au-dessus
# de la nappe. Une pluie de 2 K_s dépasse ce que le sol absorbe : la surface se met en charge sous
# la lame h_max = 0,1 m et le sol prend K_s (1 + h_max/L), le reste ruisselle. Une pluie de 0,5 K_s
# est absorbée en entier. Une évaporation de 0,5 K_s est bornée par la succion s_max = 3 m : le
# sol ne rend que (e^(−αL) − e^(−α s_max)) / (1 − e^(−αL)) K_s.
import math

from grain import geo

L, Ks = 2.0, 1e-5
maillage = geo.mesh_layered_rectangle((0, 1), (0, L), element_size=0.05)
sol = {1: geo.FlowMaterial(k_x=Ks, hydraulic=geo.Gardner(alpha=1.0))}
nappe = geo.HeadBoundary((0, 0), (1, 0), 0.0)
evaporation_max = (math.exp(-L) - math.exp(-3.0)) / (1 - math.exp(-L)) * Ks
cas = [("pluie 2 K_s", -2 * Ks, -Ks * (1 + 0.1 / L)),
       ("pluie 0,5 K_s", -0.5 * Ks, -0.5 * Ks),
       ("évaporation 0,5 K_s", 0.5 * Ks, evaporation_max)]
for nom, flux, attendu in cas:
    surface = geo.InfiltrationBoundary((0, L), (1, L), flux, h_max=0.1, s_max=3.0)
    r = geo.GroundwaterFlow(maillage, sol, [nappe, surface]).steady()
    q = r.boundary_outflow((0, L), (1, L))
    p_haut = r.p_w[[i for i, (x, y) in enumerate(maillage.nodes) if x == 0 and y == L][0]]
    print(f"{nom:20s} : le sol prend {-q / Ks:+.6f} K_s (forme fermée {-attendu / Ks:+.6f}),"
          f" p_w en surface {p_haut / 1e3:+.3f} kPa")
    assert abs(q - attendu) < 1e-6 * abs(attendu)
