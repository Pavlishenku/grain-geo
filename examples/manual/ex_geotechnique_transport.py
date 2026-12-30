# Solute transport: a column 1 m long crossed by a uniform flow of pore velocity v = 1e-3 m/s
# (n = 0.3), of longitudinal dispersivity α_L = 0.01 m (D = α_L v = 1e-5 m²/s). The concentration
# is 1 kg/m³ at the inlet from t = 0; at t = 500 s the front is at mid-column. The computation
# (Crank-Nicolson with Rannacher's start, SUPG) is compared with the solution of Ogata and
# Banks (1961), then, with a retardation R = 2 and a decay λ = 1e-3 /s, with that of
# van Genuchten and Alves (1982).
import math

import numpy as np

from grain import geo

n, v = 0.3, 1e-3
mesh = geo.mesh_layered_rectangle((0, 1), (0, 0.02), element_size=0.01)
flow = geo.GroundwaterFlow(mesh, {1: geo.FlowMaterial(k_x=v * n, porosity=n)},
                                 [geo.HeadBoundary((0, 0), (0, 0.02), 10.0),
                                  geo.HeadBoundary((1, 0), (1, 0.02), 9.0)])
state = flow.steady()
inlet = geo.ConcentrationBoundary((0, 0), (0, 0.02), 1.0)
options = geo.TransportOptions(theta=0.5, startup_steps=4)


def closed_form(x: float, t: float, v: float, d: float, mu: float) -> float:
    """van Genuchten and Alves (1982, A1); mu = 0: Ogata and Banks (1961)."""
    u, s = v * math.sqrt(1 + 4 * mu * d / v ** 2), 2 * math.sqrt(d * t)
    return 0.5 * (math.exp((v - u) * x / (2 * d)) * math.erfc((x - u * t) / s) +
                  math.exp((v + u) * x / (2 * d)) * math.erfc((x + u * t) / s))


bottom = mesh.nodes[:, 1] == 0
for name, soil, R, lam in (("no retardation", geo.TransportMaterial(longitudinal_dispersivity=0.01), 1.0, 0.0),
                         ("R = 2, λ = 1e-3 /s",
                          geo.TransportMaterial(longitudinal_dispersivity=0.01, retardation=2, decay=1e-3), 2.0, 1e-3)):
    r = geo.SoluteTransport(flow, state, {1: soil}, [inlet]).transient(
        0.0, np.linspace(0, 500, 201).tolist(), options=options)[-1]
    print(name)
    for x in (0.2, 0.3, 0.4, 0.5):
        i = int(np.flatnonzero(bottom & np.isclose(mesh.nodes[:, 0], x))[0])
        exact = closed_form(x, 500, v / R, 1e-5 / R, lam / R)
        print(f"  x = {x:.1f} m : c = {r.concentration[i]:.5f} (closed form {exact:.5f})")
        assert abs(r.concentration[i] - exact) < 1e-3
    print(f"  mass in the column: {r.mass * 1e3:.4f} g per metre")
