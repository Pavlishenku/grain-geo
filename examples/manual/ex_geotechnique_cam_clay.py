# Modified Cam-Clay: a 4 m clay column (λ = 0.2, κ = 0.04, M = 1.2, e0 = 1, ν = 0.25), under a
# 0.5 m elastic layer weighing 20 kPa, normally consolidated by the K0 procedure at the model's own
# K0nc, receives 50 kPa at its top, then 50 kPa more (displacements reset), without lateral
# displacement. Every point follows a proportional path, where p_c / p' stays constant:
# v = v0 - λ ln(σ'_v / σ'_v0), ε = ln(v2 / v1), and the closed-form settlement is integrated over
# the height.
import math

from grain import geo

H, top, B, gamma, surcharge = 4.0, 0.5, 0.5, 16e3, 20e3
cc = geo.ModifiedCamClay(lambda_=0.2, kappa=0.04, M=1.2, e0=1.0)
nu = 0.25


def k0nc(p: geo.ModifiedCamClay) -> float:
    """K0 of the proportional oedometric path: root of the flow rule (bisection in η)."""
    def r(eta: float) -> float:
        return (eta * p.kappa * 2 * (1 + nu) / (9 * (1 - 2 * nu))
                + (p.lambda_ - p.kappa) * 2 * eta / (p.M ** 2 - eta ** 2) - 2 * p.lambda_ / 3)
    lo, hi = 0.0, p.M * (1 - 1e-12)
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if r(mid) < 0 else (lo, mid)
    eta = (lo + hi) / 2
    return (3 - eta) / (3 + 2 * eta)


K0 = k0nc(cc)
clay = geo.SoilMaterial("clay", model=geo.SoilModel.MODIFIED_CAM_CLAY, nu=nu, gamma_unsat=gamma,
                          gamma_sat=gamma, modified_cam_clay=cc, K0=K0)
top_layer = geo.SoilMaterial("surcharge layer", model=geo.SoilModel.LINEAR_ELASTIC, E=50e6, nu=0.3,
                          gamma_unsat=surcharge / top, gamma_sat=surcharge / top)
mesh = geo.mesh_layered_rectangle((0, B), (0, H + top), element_size=0.25, layer_boundaries=[H])
soils = {1: clay, 2: top_layer}
q1, q2 = 50e3, 50e3
initial = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soils)
first = geo.Phase("q1", parent=initial, soil=soils,
                     line_loads=[geo.LineLoad((0, H + top), (B, H + top), qy=-q1)])
second = geo.Phase("q2", parent=first, soil=soils, reset_displacements=True,
                    line_loads=[geo.LineLoad((0, H + top), (B, H + top), qy=-(q1 + q2))])
r = geo.run(geo.Project("MCC column", mesh=mesh, phases=[initial, first, second]))["q2"]


def v(y: float, q: float) -> float:
    sv0 = surcharge + gamma * (H - y)
    return 1 + cc.e0 - cc.lambda_ * math.log((sv0 + q) / sv0)


n = 200  # Simpson over the height of the clay
f = [math.log(v(H * i / n, q1 + q2) / v(H * i / n, q1)) for i in range(n + 1)]
closed = H / (3 * n) * (f[0] + f[n] + sum((4 if i % 2 else 2) * f[i] for i in range(1, n)))
settlement = r.displacement[abs(mesh.nodes[:, 1] - H) < 1e-9, 1].mean()
print(f"K0nc of the model: {K0:.4f}")
print(f"settlement under q2: {settlement * 1e3:.3f} mm (closed form {closed * 1e3:.3f} mm)")
points = r.stress_points
in_clay = mesh.element_cluster[points.element] == 1
print(f"points of the clay on the yield surface: {(points.status[in_clay] == geo.PlasticStatus.CAP).mean():.0%}")
print(f"σ'_h / σ'_v in the clay: {(points.sxx[in_clay] / points.syy[in_clay]).mean():.4f}")
assert abs(settlement / closed - 1) < 2e-4
