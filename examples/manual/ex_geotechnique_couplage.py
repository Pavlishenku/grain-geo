# Drawdown of an unsaturated silt column (Gardner, 1958): the water table is at the top of a 5 m
# column, then the base is held at the head h = 0 and the water flows out at the bottom; the
# other boundaries are closed. At the end the suction is hydrostatic, p_w = -gamma_w y, the degree
# of saturation is S = exp(-alpha y), and the skeleton settles under Bishop's active pressure
# chi p_w = S_e p_w: s = -(gamma_w / E_oed) [(1 - e^{-a H} (1 + a H)) / a^2 + H^2 / 2].
import math

import numpy as np

from grain import geo

E, nu, H, alpha, gamma_w = 10e6, 0.3, 5.0, 0.5, 9.81e3
silt = geo.SoilMaterial("silt", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=20e3, gamma_sat=20e3,
                        E=E, nu=nu, nu_u=0.495, k_x=1e-5, hydraulic=geo.Gardner(alpha=alpha), porosity=0.3)
m = geo.mesh_layered_rectangle((0, 1), (0, H), element_size=0.25)
water = geo.PhreaticLevel([(0, H)])
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: silt}, phreatic_level=water)
drawdown = geo.Phase("drawdown", kind=geo.PhaseKind.FULLY_COUPLED, parent=k0, soil={1: silt},
                     phreatic_level=water, reset_displacements=True,
                     flow_deformation=geo.FlowDeformation(
                         duration=1e8, conditions=(geo.HeadBoundary((0, 0), (1, 0), head=0.0),)),
                     control=geo.PhaseControl(max_steps=3000))
r = geo.run(geo.Project("column", mesh=m, phases=[k0, drawdown]))["drawdown"]

s = r.stress_points
e_oed = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
closed = -gamma_w / e_oed * ((1 - math.exp(-alpha * H) * (1 + alpha * H)) / alpha ** 2 + H ** 2 / 2)
settlement = r.displacement[m.nodes[:, 1] == H, 1].mean()
gap_p = np.max(np.abs(s.p_water + gamma_w * s.y)) / (gamma_w * H)
gap_s = np.max(np.abs(s.saturation - np.exp(-alpha * s.y)))
print(f"{r.steps} steps, time {r.time / 86400:.0f} days")
suction = r.pore_pressure[m.nodes[:, 1] == H].mean()
print(f"suction at the top {suction / 1e3:.3f} kPa (formula {-gamma_w * H / 1e3:.3f} kPa)")
print(f"largest gap to p_w = -gamma_w y: {gap_p:.1e} gamma_w H; to S = exp(-alpha y): {gap_s:.1e}")
print(f"settlement {-1e3 * settlement:.4f} mm (formula {-1e3 * closed:.4f} mm)")
assert gap_p < 1e-6 and gap_s < 1e-6 and abs(settlement / closed - 1) < 2e-3
