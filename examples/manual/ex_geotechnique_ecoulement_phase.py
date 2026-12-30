# Pore pressures of a flow in a phase: a sand layer 6 m thick under an upward flow (head 6 m at the
# surface, 8.4 m at the base: gradient i = 0.4), the bottom of an excavation fed from below. The
# steady flow gives the pore pressures of the K0 procedure; the vertical effective stress follows
# Terzaghi with the seepage force, σ'_v = −(H − y)(γ' − i γ_w), and the factor of safety against
# heave is the ratio of the critical gradient i_c = γ'/γ_w to the gradient i.
import math

from grain import geo

H, dh, g_sat = 6.0, 2.4, 20e3
i = dh / H
m = geo.mesh_geometry(geo.Geometry([geo.SoilPolygon([(0, 0), (2, 0), (2, H), (0, H)])]))
flow = geo.GroundwaterFlow(m.mesh, {1: geo.FlowMaterial(k_x=1e-4)},
                           [geo.HeadBoundary((0, H), (2, H), H), geo.HeadBoundary((0, 0), (2, 0), H + dh)])
sand = geo.SoilMaterial("sand", gamma_unsat=17e3, gamma_sat=g_sat, E=40e6, nu=0.3, c=1e3, phi=math.radians(35), K0=0.45)
k0 = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sand}, groundwater_flow=flow.steady())
r = geo.run(geo.Project("excavation bottom", mesh=m.mesh, phases=[k0]))["initial"]
s = r.stress_points
terzaghi = -(H - s.y) * (g_sat - geo.GAMMA_W - i * geo.GAMMA_W)
deviation = float(abs(s.syy - terzaghi).max())
print(f"{len(s.y)} stress points, σ'_v deviation from Terzaghi {deviation:.1e} Pa")
assert deviation < 1e-6 * g_sat * H
print(f"at the base: p_w = {s.p_w[s.y.argmin()] / 1e3:.2f} kPa, σ'_v = {s.syy[s.y.argmin()] / 1e3:.2f} kPa")
i_c = (g_sat - geo.GAMMA_W) / geo.GAMMA_W
print(f"gradient i = {i:.2f}, critical gradient i_c = {i_c:.3f}, safety against heave {i_c / i:.2f}")
