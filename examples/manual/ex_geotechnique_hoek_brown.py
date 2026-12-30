# Generalised Hoek-Brown: a circular tunnel (R = 1 m) in a rock mass (σ_ci = 50 MPa, m_i = 10,
# GSI = 45) under a hydrostatic stress of 20 MPa, deconfined to a support pressure of 2 MPa, as a
# quarter model. The closed form is that of Carranza-Torres (2004): in the plastic zone
# u = m_b σ_r / σ_ci + s follows u^(1-a) = u_i^(1-a) + m_b (1-a) ln(r / R), beyond it Kirsch's
# elastic field; without dilatancy the wall displacement is integrated along the radius. The outer
# arc carries the radial stress of the infinite medium.
import math

import numpy as np

from grain import geo
from grain.units import GPa, MPa

R, Rext, s0, pi, E, nu = 1.0, 8.0, 20 * MPa, 2 * MPa, 5 * GPa, 0.3
hb = geo.HoekBrown(sigma_ci=50 * MPa, m_i=10, GSI=45)
rock = geo.SoilMaterial("rock", model=geo.SoilModel.HOEK_BROWN, E=E, nu=nu, gamma_unsat=0, gamma_sat=0,
                        drainage=geo.Drainage.NON_POROUS, hoek_brown=hb)

# closed form, compression positive
k = hb.constants()
m, s, a, sci = k.m_b, k.s, k.a, hb.sigma_ci
low, high = 0.0, s0  # critical pressure p_cr: 2 (σ_0 - p) = σ_ci (m p / σ_ci + s)^a, by bisection
for _ in range(200):
    p = (low + high) / 2
    low, high = (p, high) if 2 * (s0 - p) > sci * (m * p / sci + s) ** a else (low, p)
p_cr = (low + high) / 2
u_i, u_cr = m * pi / sci + s, m * p_cr / sci + s
Rpl = R * math.exp((u_cr ** (1 - a) - u_i ** (1 - a)) / (m * (1 - a)))
r = np.linspace(R, Rpl, 2001)
sr = ((u_i ** (1 - a) + m * (1 - a) * np.log(r / R)) ** (1 / (1 - a)) - s) * sci / m
st = sr + sci * (m * sr / sci + s) ** a
f = r * (1 + nu) * (1 - 2 * nu) / E * (2 * s0 - sr - st)
integral = (r[1] - r[0]) / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())  # Simpson
exact = -((s0 - p_cr) * (1 + nu) * Rpl ** 2 / E + integral) / R

# model: initial stress by the pressures on the two arcs, then deconfinement
ring = geo.SoilPolygon([(R, 0), (Rext, 0), (0, Rext), (0, R)], arc_angles=[0, 90, 0, -90])
mesh = geo.mesh_geometry(geo.Geometry([ring]),
                         options=geo.MeshOptions(coarseness=geo.Coarseness.VERY_FINE)).mesh


def pressures(inner: float, outer: float) -> list[geo.LocalLineLoad]:
    """The pressures on the wall (outwards) and on the outer arc (inwards)."""
    return [geo.LocalLineLoad((R, 0), (0, R), q_normal=-inner, arc_angle=90),
            geo.LocalLineLoad((Rext, 0), (0, Rext), q_normal=outer, arc_angle=90)]


ground = {1: rock}
empty = geo.Phase("unstressed", kind=geo.PhaseKind.K0_PROCEDURE, soil=ground)
initial = geo.Phase("initial state", parent=empty, soil=ground, line_loads=pressures(s0, s0))
tunnel = geo.Phase("deconfinement", parent=initial, soil=ground, reset_displacements=True,
                   line_loads=pressures(pi, s0 - (s0 - p_cr) * (Rpl / Rext) ** 2))
sides = geo.BoundaryConditions(x_max=geo.Fixity.FREE, y_min=geo.Fixity.NORMAL)
res = geo.run(geo.Project("tunnel", mesh=mesh, phases=[empty, initial, tunnel], boundary=sides))["deconfinement"]

radius = np.hypot(*mesh.nodes.T)
wall = abs(radius - R) < 1e-9
u = (res.displacement[wall] * mesh.nodes[wall]).sum(axis=1).mean() / R
points = res.stress_points
plastic = np.hypot(points.x, points.y)[points.status != geo.PlasticStatus.ELASTIC].max()
print(f"m_b = {m:.4f}, s = {s:.3e}, a = {a:.4f}, σ_t = {k.sigma_t / 1e3:.1f} kPa")
print(f"wall convergence: {-u * 1e3:.3f} mm (closed form {-exact * 1e3:.3f} mm)")
print(f"plastic radius: {plastic:.2f} m (closed form {Rpl:.2f} m)")
assert abs(u / exact - 1) < 2e-3 and abs(plastic / Rpl - 1) < 1e-2
