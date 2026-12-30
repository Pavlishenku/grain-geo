# Consolidation d'une argile dont la perméabilité baisse en se tassant (Davis et Raymond, 1965).
# Une couche de 5 m normalement consolidée sous 100 kPa reçoit 300 kPa et se draine par sa tête.
# L'indice c_k est choisi pour que la perméabilité baisse en proportion inverse de la contrainte
# effective : c_v reste constant et la solution est fermée, u = σ'f (1 − (σ'0/σ'f)^S), S étant la
# série de Terzaghi. Le tassement suit le degré de Terzaghi, mais les surpressions restent plus
# fortes ; avec une perméabilité constante, la couche se consoliderait plus vite.
import math

import numpy as np

from grain import geo

H, gamma_w, sigma_0, q = 5.0, 9.81e3, 100e3, 300e3
sigma_f, k, n, lambda_star = sigma_0 + q, 1e-9, 0.55, 0.08
c_k = math.log(10) * lambda_star / (1 - n)  # d ln k / d eps_v = ln 10 (1 + e_0) / c_k = 1 / lambda*
c_v = k * sigma_0 / (gamma_w * lambda_star)


def terzaghi(z: np.ndarray, tv: float) -> np.ndarray:
    """La série de Terzaghi à la profondeur z sous la tête drainée."""
    termes = [math.pi * (2 * j + 1) / 2 for j in range(100)]
    return sum((2 / M * np.sin(M * z / H) * math.exp(-M * M * tv) for M in termes), np.zeros_like(z))


def consolide(indice: float | None, tv: float) -> tuple[geo.StressPoints, float]:
    """Les points de la couche et le tassement de sa tête à la date T_v = c_v t / H²."""
    argile = geo.SoilMaterial("argile", model=geo.SoilModel.SOFT_SOIL, gamma_unsat=0, gamma_sat=0, c=0,
                              phi=math.radians(25), nu_u=0.4999, k_x=k, porosity=n,
                              soft_soil=geo.SoftSoil(lambda_star=lambda_star, kappa_star=0.01),
                              permeability_change_index=indice)
    # une assise lourde et raide de 0,5 m donne la contrainte en place, uniforme
    assise = geo.SoilMaterial("assise", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=sigma_0 / 0.5,
                              gamma_sat=sigma_0 / 0.5, E=1e9, nu=0.2, k_x=1e-3)
    sols = {1: argile, 2: assise}
    m = geo.mesh_layered_rectangle((0, 0.25), (0, H + 0.5), layer_boundaries=[H], element_size=0.25)
    charge = [geo.LineLoad((0, H + 0.5), (0.25, H + 0.5), qy=-q)]
    fermes = (geo.ModelSide.X_MIN, geo.ModelSide.X_MAX, geo.ModelSide.Y_MIN)
    duree = tv * H ** 2 / c_v
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sols)
    chargee = geo.Phase("chargement", kind=geo.PhaseKind.CONSOLIDATION, parent=k0, soil=sols, line_loads=charge,
                        consolidation=geo.Consolidation(closed_sides=fermes))
    drainee = geo.Phase("consolidation", kind=geo.PhaseKind.CONSOLIDATION, parent=chargee, soil=sols, line_loads=charge,
                        consolidation=geo.Consolidation(stop=geo.TimeInterval(duree), closed_sides=fermes,
                                                        first_time_step=duree / 200, max_time_step=duree / 100),
                        control=geo.PhaseControl(max_steps=500, tolerance=1e-3))
    r = geo.run(geo.Project("Davis et Raymond", mesh=m, phases=[k0, chargee, drainee]))[drainee]
    tete = int(np.argmin(np.hypot(m.nodes[:, 0], m.nodes[:, 1] - H)))
    return r.stress_points, -float(r.displacement[tete, 1])


s_final = lambda_star * math.log(sigma_f / sigma_0) * H
print(f"c_k = {c_k:.3f}, c_v = {c_v:.2e} m²/s, tassement final {100 * s_final:.1f} cm")
for tv in (0.2, 0.5):
    points, tassement = consolide(c_k, tv)
    couche = points.y < H
    z, u = H - points.y[couche], points.p_excess[couche]
    ferme = sigma_f * (1 - (sigma_0 / sigma_f) ** terzaghi(z, tv))
    U = 1 - sum(2 / M ** 2 * math.exp(-M * M * tv) for M in (math.pi * (2 * j + 1) / 2 for j in range(100)))
    constante, tassement_constante = consolide(None, tv)
    print(f"T_v = {tv} : u max {u.max() / 1e3:.1f} kPa (fermée {ferme.max() / 1e3:.1f}), "
          f"tassement {100 * tassement:.1f} cm (fermé {100 * U * s_final:.1f}), "
          f"k/k0 de {points.permeability_ratio[couche].min():.2f} à {points.permeability_ratio[couche].max():.2f} ; "
          f"à k constante : u max {constante.p_excess[couche].max() / 1e3:.1f} kPa, {100 * tassement_constante:.1f} cm")
    assert np.max(np.abs(u - ferme)) < 0.01 * q and abs(tassement / (U * s_final) - 1) < 0.005
