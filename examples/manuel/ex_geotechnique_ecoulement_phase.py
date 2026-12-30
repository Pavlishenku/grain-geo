# Pressions d'un écoulement dans une phase : une couche de sable de 6 m sous un écoulement
# ascendant (charge 6 m en surface, 8,4 m à la base : gradient i = 0,4), le cas du fond d'une
# fouille alimentée par en dessous. L'écoulement permanent donne les pressions interstitielles de
# la procédure K0 ; la contrainte effective verticale suit Terzaghi avec la force d'écoulement,
# σ'_v = −(H − y)(γ' − i γ_w), et le coefficient de sécurité vis-à-vis de la boulance est le
# rapport du gradient critique i_c = γ'/γ_w au gradient i.
import math

from grain import geo

H, dh, g_sat = 6.0, 2.4, 20e3
i = dh / H
m = geo.mesh_geometry(geo.Geometry([geo.SoilPolygon([(0, 0), (2, 0), (2, H), (0, H)])]))
ecoulement = geo.GroundwaterFlow(m.mesh, {1: geo.FlowMaterial(k_x=1e-4)},
                                 [geo.HeadBoundary((0, H), (2, H), H), geo.HeadBoundary((0, 0), (2, 0), H + dh)])
sable = geo.SoilMaterial("sable", gamma_unsat=17e3, gamma_sat=g_sat, E=40e6, nu=0.3, c=1e3, phi=math.radians(35), K0=0.45)
k0 = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sable}, groundwater_flow=ecoulement.steady())
r = geo.run(geo.Project("fond de fouille", mesh=m.mesh, phases=[k0]))["initiale"]
s = r.stress_points
terzaghi = -(H - s.y) * (g_sat - geo.GAMMA_W - i * geo.GAMMA_W)
ecart = float(abs(s.syy - terzaghi).max())
print(f"{len(s.y)} points de contrainte, σ'_v écart à Terzaghi {ecart:.1e} Pa")
assert ecart < 1e-6 * g_sat * H
print(f"à la base : p_w = {s.p_w[s.y.argmin()] / 1e3:.2f} kPa, σ'_v = {s.syy[s.y.argmin()] / 1e3:.2f} kPa")
i_c = (g_sat - geo.GAMMA_W) / geo.GAMMA_W
print(f"gradient i = {i:.2f}, gradient critique i_c = {i_c:.3f}, sécurité à la boulance {i_c / i:.2f}")
