# Consolidation d'un œdomètre (Terzaghi, 1943) : une couche d'argile saturée de 5 m, drainée en
# tête seulement, reçoit 100 kPa sans drainage (consolidation de durée nulle, tous côtés fermés),
# puis consolide. La surpression initiale vaut q K_w/n / (K_w/n + E_oed) et se dissipe selon la
# série de Terzaghi, avec c_v = k / (gamma_w (1 / E_oed + n / K_w)) qui tient compte de la
# compressibilité de l'eau ; le degré de consolidation se lit sur le tassement de la tête.
import math

import numpy as np

from grain import geo

E, nu, nu_u, k, q, H = 10e6, 0.3, 0.495, 1e-8, 100e3, 5.0
argile = geo.SoilMaterial("argile", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu, nu_u=nu_u, k_x=k)
m = geo.mesh_layered_rectangle((0, 1), (0, H), element_size=0.25)
nappe, charge = geo.PhreaticLevel([(0, H)]), [geo.LineLoad((0, H), (1, H), qy=-q)]
lateraux = (geo.ModelSide.X_MIN, geo.ModelSide.X_MAX, geo.ModelSide.Y_MIN)
e_oed = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
kw = 3 * (nu_u - nu) / ((1 - 2 * nu_u) * (1 + nu)) * E / (3 * (1 - 2 * nu))
c_v = k / (9.81e3 * (1 / e_oed + 1 / kw))
t_ref = H ** 2 / c_v  # T_v = 1
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile}, phreatic_level=nappe)
chargement = geo.Phase("chargement", kind=geo.PhaseKind.CONSOLIDATION, parent=k0, soil={1: argile},
                       phreatic_level=nappe, line_loads=charge, reset_displacements=True,
                       consolidation=geo.Consolidation(closed_sides=(*lateraux, geo.ModelSide.Y_MAX)))
phases = [k0, chargement]
tv_precedent = 0.0
for tv in (0.05, 0.2, 0.5):
    duree, tv_precedent = (tv - tv_precedent) * t_ref, tv
    phases.append(geo.Phase(f"T_v = {tv}", kind=geo.PhaseKind.CONSOLIDATION, parent=phases[-1], soil={1: argile},
                            phreatic_level=nappe, line_loads=charge,
                            consolidation=geo.Consolidation(stop=geo.TimeInterval(duree), theta=0.5,
                                                            max_time_step=0.005 * t_ref, closed_sides=lateraux),
                            control=geo.PhaseControl(max_steps=500)))
res = geo.run(geo.Project("œdomètre", mesh=m, phases=phases))


def terzaghi(z: np.ndarray, tv: float) -> np.ndarray:
    """La surpression de Terzaghi à la profondeur z sous la tête drainée."""
    termes = [math.pi * (2 * j + 1) / 2 for j in range(100)]
    return sum((2 * p0 / M * np.sin(M * z / H) * math.exp(-M * M * tv) for M in termes), np.zeros_like(z))


p0 = q * kw / (kw + e_oed)
tete = m.nodes[:, 1] == H
s0, s_inf = -q * H / (e_oed + kw), -q * H / e_oed
print(f"surpression non drainée {res['chargement'].stress_points.p_excess.mean() / 1e3:.3f} kPa "
      f"(formule {p0 / 1e3:.3f} kPa), c_v = {c_v:.4e} m²/s")
for tv in (0.05, 0.2, 0.5):
    r = res[f"T_v = {tv}"]
    s = r.stress_points
    ecart = np.max(np.abs(s.p_excess - terzaghi(H - s.y, tv))) / p0
    U = (r.displacement[tete, 1].mean() - s0) / (s_inf - s0)
    U_t = 1 - sum(2 / M ** 2 * math.exp(-M * M * tv) for M in (math.pi * (2 * j + 1) / 2 for j in range(100)))
    print(f"T_v = {tv:4.2f} ({r.time / 86400:6.1f} jours) : écart max à Terzaghi {ecart:.1e} p0, "
          f"U = {U:.4f} (Terzaghi {U_t:.4f})")
    assert ecart < 2e-3 and abs(U - U_t) < 5e-4
