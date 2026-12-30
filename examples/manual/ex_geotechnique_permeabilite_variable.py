# Consolidation of a clay whose permeability falls as it settles (Davis and Raymond, 1965).
# A layer 5 m thick, normally consolidated under 100 kPa, receives 300 kPa and drains by its top.
# The index c_k is chosen so that the permeability falls in inverse proportion to the effective
# stress: c_v stays constant and the solution is closed, u = σ'f (1 − (σ'0/σ'f)^S), S being
# Terzaghi's series. The settlement follows Terzaghi's degree, but the excess pressures stay
# higher; with a constant permeability the layer would consolidate faster.
import math

import numpy as np

from grain import geo

H, gamma_w, sigma_0, q = 5.0, 9.81e3, 100e3, 300e3
sigma_f, k, n, lambda_star = sigma_0 + q, 1e-9, 0.55, 0.08
c_k = math.log(10) * lambda_star / (1 - n)  # d ln k / d eps_v = ln 10 (1 + e_0) / c_k = 1 / lambda*
c_v = k * sigma_0 / (gamma_w * lambda_star)


def terzaghi(z: np.ndarray, tv: float) -> np.ndarray:
    """Terzaghi's series at the depth z under the drained top."""
    terms = [math.pi * (2 * j + 1) / 2 for j in range(100)]
    return sum((2 / M * np.sin(M * z / H) * math.exp(-M * M * tv) for M in terms), np.zeros_like(z))


def consolidate(index: float | None, tv: float) -> tuple[geo.StressPoints, float]:
    """The points of the layer and the settlement of its top at the time T_v = c_v t / H²."""
    clay = geo.SoilMaterial("clay", model=geo.SoilModel.SOFT_SOIL, gamma_unsat=0, gamma_sat=0, c=0,
                            phi=math.radians(25), nu_u=0.4999, k_x=k, porosity=n,
                            soft_soil=geo.SoftSoil(lambda_star=lambda_star, kappa_star=0.01),
                            permeability_change_index=index)
    # a heavy, stiff bed 0.5 m thick gives the stress in place, uniform
    bed = geo.SoilMaterial("bed", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=sigma_0 / 0.5,
                           gamma_sat=sigma_0 / 0.5, E=1e9, nu=0.2, k_x=1e-3)
    soils = {1: clay, 2: bed}
    m = geo.mesh_layered_rectangle((0, 0.25), (0, H + 0.5), layer_boundaries=[H], element_size=0.25)
    load = [geo.LineLoad((0, H + 0.5), (0.25, H + 0.5), qy=-q)]
    closed = (geo.ModelSide.X_MIN, geo.ModelSide.X_MAX, geo.ModelSide.Y_MIN)
    duration = tv * H ** 2 / c_v
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soils)
    loaded = geo.Phase("loading", kind=geo.PhaseKind.CONSOLIDATION, parent=k0, soil=soils, line_loads=load,
                       consolidation=geo.Consolidation(closed_sides=closed))
    drained = geo.Phase("consolidation", kind=geo.PhaseKind.CONSOLIDATION, parent=loaded, soil=soils, line_loads=load,
                        consolidation=geo.Consolidation(stop=geo.TimeInterval(duration), closed_sides=closed,
                                                        first_time_step=duration / 200, max_time_step=duration / 100),
                        control=geo.PhaseControl(max_steps=500, tolerance=1e-3))
    r = geo.run(geo.Project("Davis and Raymond", mesh=m, phases=[k0, loaded, drained]))[drained]
    top = int(np.argmin(np.hypot(m.nodes[:, 0], m.nodes[:, 1] - H)))
    return r.stress_points, -float(r.displacement[top, 1])


s_final = lambda_star * math.log(sigma_f / sigma_0) * H
print(f"c_k = {c_k:.3f}, c_v = {c_v:.2e} m²/s, final settlement {100 * s_final:.1f} cm")
for tv in (0.2, 0.5):
    points, settlement = consolidate(c_k, tv)
    layer = points.y < H
    z, u = H - points.y[layer], points.p_excess[layer]
    exact = sigma_f * (1 - (sigma_0 / sigma_f) ** terzaghi(z, tv))
    U = 1 - sum(2 / M ** 2 * math.exp(-M * M * tv) for M in (math.pi * (2 * j + 1) / 2 for j in range(100)))
    constant, constant_settlement = consolidate(None, tv)
    print(f"T_v = {tv}: u max {u.max() / 1e3:.1f} kPa (closed form {exact.max() / 1e3:.1f}), "
          f"settlement {100 * settlement:.1f} cm (closed form {100 * U * s_final:.1f}), "
          f"k/k0 from {points.permeability_ratio[layer].min():.2f} to {points.permeability_ratio[layer].max():.2f}; "
          f"constant k: u max {constant.p_excess[layer].max() / 1e3:.1f} kPa, {100 * constant_settlement:.1f} cm")
    assert np.max(np.abs(u - exact)) < 0.01 * q and abs(settlement / (U * s_final) - 1) < 0.005
