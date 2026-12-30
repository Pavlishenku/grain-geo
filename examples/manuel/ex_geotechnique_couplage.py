# Rabattement d'une colonne de limon non saturé (Gardner, 1958) : la nappe est en tête d'une
# colonne de 5 m, puis la base est tenue à la charge h = 0 et l'eau s'écoule par le bas ; les
# autres bords sont fermés. À la fin, la succion est hydrostatique, p_w = -gamma_w y, le degré de
# saturation vaut S = exp(-alpha y), et le squelette se tasse sous la pression active de Bishop
# chi p_w = S_e p_w : s = -(gamma_w / E_oed) [(1 - e^{-a H} (1 + a H)) / a^2 + H^2 / 2].
import math

import numpy as np

from grain import geo

E, nu, H, alpha, gamma_w = 10e6, 0.3, 5.0, 0.5, 9.81e3
limon = geo.SoilMaterial("limon", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=20e3, gamma_sat=20e3,
                         E=E, nu=nu, nu_u=0.495, k_x=1e-5, hydraulic=geo.Gardner(alpha=alpha), porosity=0.3)
m = geo.mesh_layered_rectangle((0, 1), (0, H), element_size=0.25)
nappe = geo.PhreaticLevel([(0, H)])
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: limon}, phreatic_level=nappe)
rabattement = geo.Phase("rabattement", kind=geo.PhaseKind.FULLY_COUPLED, parent=k0, soil={1: limon},
                        phreatic_level=nappe, reset_displacements=True,
                        flow_deformation=geo.FlowDeformation(
                            duration=1e8, conditions=(geo.HeadBoundary((0, 0), (1, 0), head=0.0),)),
                        control=geo.PhaseControl(max_steps=3000))
r = geo.run(geo.Project("colonne", mesh=m, phases=[k0, rabattement]))["rabattement"]

s = r.stress_points
e_oed = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
ferme = -gamma_w / e_oed * ((1 - math.exp(-alpha * H) * (1 + alpha * H)) / alpha ** 2 + H ** 2 / 2)
tassement = r.displacement[m.nodes[:, 1] == H, 1].mean()
ecart_p = np.max(np.abs(s.p_water + gamma_w * s.y)) / (gamma_w * H)
ecart_s = np.max(np.abs(s.saturation - np.exp(-alpha * s.y)))
print(f"{r.steps} pas, temps {r.time / 86400:.0f} jours")
succion = r.pore_pressure[m.nodes[:, 1] == H].mean()
print(f"succion en tête {succion / 1e3:.3f} kPa (formule {-gamma_w * H / 1e3:.3f} kPa)")
print(f"écart max à p_w = -gamma_w y : {ecart_p:.1e} gamma_w H ; à S = exp(-alpha y) : {ecart_s:.1e}")
print(f"tassement {-1e3 * tassement:.4f} mm (formule {-1e3 * ferme:.4f} mm)")
assert ecart_p < 1e-6 and ecart_s < 1e-6 and abs(tassement / ferme - 1) < 2e-3
