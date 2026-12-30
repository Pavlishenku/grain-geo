# Transport d'un soluté : une colonne de 1 m traversée par un écoulement uniforme de vitesse de
# pore v = 1e-3 m/s (n = 0,3), de dispersivité longitudinale α_L = 0,01 m (D = α_L v = 1e-5 m²/s).
# La concentration vaut 1 kg/m³ à l'entrée dès t = 0 ; à t = 500 s, le front est à mi-colonne.
# Le calcul (Crank-Nicolson avec démarrage de Rannacher, SUPG) est comparé à la solution d'Ogata
# et Banks (1961), puis, avec un retard R = 2 et une décroissance λ = 1e-3 /s, à celle de
# van Genuchten et Alves (1982).
import math

import numpy as np

from grain import geo

n, v = 0.3, 1e-3
maillage = geo.mesh_layered_rectangle((0, 1), (0, 0.02), element_size=0.01)
ecoulement = geo.GroundwaterFlow(maillage, {1: geo.FlowMaterial(k_x=v * n, porosity=n)},
                                 [geo.HeadBoundary((0, 0), (0, 0.02), 10.0),
                                  geo.HeadBoundary((1, 0), (1, 0.02), 9.0)])
etat = ecoulement.steady()
entree = geo.ConcentrationBoundary((0, 0), (0, 0.02), 1.0)
options = geo.TransportOptions(theta=0.5, startup_steps=4)


def solution(x: float, t: float, v: float, d: float, mu: float) -> float:
    """van Genuchten et Alves (1982, A1) ; mu = 0 : Ogata et Banks (1961)."""
    u, s = v * math.sqrt(1 + 4 * mu * d / v ** 2), 2 * math.sqrt(d * t)
    return 0.5 * (math.exp((v - u) * x / (2 * d)) * math.erfc((x - u * t) / s) +
                  math.exp((v + u) * x / (2 * d)) * math.erfc((x + u * t) / s))


bas = maillage.nodes[:, 1] == 0
for nom, sol, R, lam in (("sans retard", geo.TransportMaterial(longitudinal_dispersivity=0.01), 1.0, 0.0),
                         ("R = 2, λ = 1e-3 /s",
                          geo.TransportMaterial(longitudinal_dispersivity=0.01, retardation=2, decay=1e-3), 2.0, 1e-3)):
    r = geo.SoluteTransport(ecoulement, etat, {1: sol}, [entree]).transient(
        0.0, np.linspace(0, 500, 201).tolist(), options=options)[-1]
    print(nom)
    for x in (0.2, 0.3, 0.4, 0.5):
        i = int(np.flatnonzero(bas & np.isclose(maillage.nodes[:, 0], x))[0])
        exacte = solution(x, 500, v / R, 1e-5 / R, lam / R)
        print(f"  x = {x:.1f} m : c = {r.concentration[i]:.5f} (forme fermée {exacte:.5f})")
        assert abs(r.concentration[i] - exacte) < 1e-3
    print(f"  masse dans la colonne : {r.mass * 1e3:.4f} g par mètre")
