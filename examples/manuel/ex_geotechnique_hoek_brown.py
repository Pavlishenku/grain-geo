# Hoek-Brown généralisé : un tunnel circulaire (R = 1 m) dans un massif rocheux (σ_ci = 50 MPa,
# m_i = 10, GSI = 45) sous une contrainte hydrostatique de 20 MPa, déconfiné jusqu'à une pression de
# soutènement de 2 MPa, en quart de modèle. La solution fermée est celle de Carranza-Torres (2004) :
# dans la zone plastique u = m_b σ_r / σ_ci + s suit u^(1-a) = u_i^(1-a) + m_b (1-a) ln(r / R), au-delà
# le champ élastique de Kirsch ; sans dilatance, le déplacement de la paroi s'intègre en rayon. L'arc
# extérieur porte la contrainte radiale du milieu infini.
import math

import numpy as np

from grain import geo
from grain.units import GPa, MPa

R, Rext, s0, pi, E, nu = 1.0, 8.0, 20 * MPa, 2 * MPa, 5 * GPa, 0.3
hb = geo.HoekBrown(sigma_ci=50 * MPa, m_i=10, GSI=45)
roche = geo.SoilMaterial("roche", model=geo.SoilModel.HOEK_BROWN, E=E, nu=nu, gamma_unsat=0, gamma_sat=0,
                         drainage=geo.Drainage.NON_POROUS, hoek_brown=hb)

# solution fermée, compression positive
k = hb.constants()
m, s, a, sci = k.m_b, k.s, k.a, hb.sigma_ci
bas, haut = 0.0, s0  # pression critique p_cr : 2 (σ_0 - p) = σ_ci (m p / σ_ci + s)^a, par bissection
for _ in range(200):
    p = (bas + haut) / 2
    bas, haut = (p, haut) if 2 * (s0 - p) > sci * (m * p / sci + s) ** a else (bas, p)
p_cr = (bas + haut) / 2
u_i, u_cr = m * pi / sci + s, m * p_cr / sci + s
Rpl = R * math.exp((u_cr ** (1 - a) - u_i ** (1 - a)) / (m * (1 - a)))
r = np.linspace(R, Rpl, 2001)
sr = ((u_i ** (1 - a) + m * (1 - a) * np.log(r / R)) ** (1 / (1 - a)) - s) * sci / m
st = sr + sci * (m * sr / sci + s) ** a
f = r * (1 + nu) * (1 - 2 * nu) / E * (2 * s0 - sr - st)
integrale = (r[1] - r[0]) / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())  # Simpson
ferme = -((s0 - p_cr) * (1 + nu) * Rpl ** 2 / E + integrale) / R

# modèle : contrainte initiale par les pressions des deux arcs, puis déconfinement
anneau = geo.SoilPolygon([(R, 0), (Rext, 0), (0, Rext), (0, R)], arc_angles=[0, 90, 0, -90])
maillage = geo.mesh_geometry(geo.Geometry([anneau]),
                             options=geo.MeshOptions(coarseness=geo.Coarseness.VERY_FINE)).mesh


def pressions(interieure: float, exterieure: float) -> list[geo.LocalLineLoad]:
    """Les pressions sur la paroi (vers l'extérieur) et sur l'arc extérieur (vers l'intérieur)."""
    return [geo.LocalLineLoad((R, 0), (0, R), q_normal=-interieure, arc_angle=90),
            geo.LocalLineLoad((Rext, 0), (0, Rext), q_normal=exterieure, arc_angle=90)]


sol = {1: roche}
vide = geo.Phase("sans contrainte", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
initiale = geo.Phase("état initial", parent=vide, soil=sol, line_loads=pressions(s0, s0))
tunnel = geo.Phase("déconfinement", parent=initiale, soil=sol, reset_displacements=True,
                   line_loads=pressions(pi, s0 - (s0 - p_cr) * (Rpl / Rext) ** 2))
bords = geo.BoundaryConditions(x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL)
res = geo.run(geo.Project("tunnel", mesh=maillage, phases=[vide, initiale, tunnel], boundary=bords))["déconfinement"]

rayon = np.hypot(*maillage.nodes.T)
paroi = abs(rayon - R) < 1e-9
u = (res.displacement[paroi] * maillage.nodes[paroi]).sum(axis=1).mean() / R
points = res.stress_points
plastique = np.hypot(points.x, points.y)[points.status != geo.PlasticStatus.ELASTIC].max()
print(f"m_b = {m:.4f}, s = {s:.3e}, a = {a:.4f}, σ_t = {k.sigma_t / 1e3:.1f} kPa")
print(f"convergence de la paroi : {-u * 1e3:.3f} mm (forme fermée {-ferme * 1e3:.3f} mm)")
print(f"rayon plastique : {plastique:.2f} m (forme fermée {Rpl:.2f} m)")
assert abs(u / ferme - 1) < 2e-3 and abs(plastique / Rpl - 1) < 1e-2
