# Cam-Clay modifié : une colonne d'argile de 4 m (λ = 0,2, κ = 0,04, M = 1,2, e0 = 1, ν = 0,25),
# sous une couche élastique de 0,5 m pesant 20 kPa, normalement consolidée par la procédure K0 au
# K0nc propre au modèle, reçoit en tête 50 kPa puis 50 kPa de plus (déplacements remis à zéro),
# sans déplacement latéral. Chaque point suit un chemin proportionnel, où p_c / p' reste constant :
# v = v0 - λ ln(σ'_v / σ'_v0), ε = ln(v2 / v1), et le tassement fermé s'intègre sur la hauteur.
import math

from grain import geo

H, haut, B, gamma, surcharge = 4.0, 0.5, 0.5, 16e3, 20e3
cc = geo.ModifiedCamClay(lambda_=0.2, kappa=0.04, M=1.2, e0=1.0)
nu = 0.25


def k0nc(p: geo.ModifiedCamClay) -> float:
    """K0 du chemin œdométrique proportionnel : racine de la règle d'écoulement (bissection en η)."""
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
argile = geo.SoilMaterial("argile", model=geo.SoilModel.MODIFIED_CAM_CLAY, nu=nu, gamma_unsat=gamma,
                          gamma_sat=gamma, modified_cam_clay=cc, K0=K0)
couche = geo.SoilMaterial("surcharge", model=geo.SoilModel.LINEAR_ELASTIC, E=50e6, nu=0.3,
                          gamma_unsat=surcharge / haut, gamma_sat=surcharge / haut)
maillage = geo.mesh_layered_rectangle((0, B), (0, H + haut), element_size=0.25, layer_boundaries=[H])
sols = {1: argile, 2: couche}
q1, q2 = 50e3, 50e3
initiale = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=sols)
premiere = geo.Phase("q1", parent=initiale, soil=sols,
                     line_loads=[geo.LineLoad((0, H + haut), (B, H + haut), qy=-q1)])
seconde = geo.Phase("q2", parent=premiere, soil=sols, reset_displacements=True,
                    line_loads=[geo.LineLoad((0, H + haut), (B, H + haut), qy=-(q1 + q2))])
r = geo.run(geo.Project("colonne MCC", mesh=maillage, phases=[initiale, premiere, seconde]))["q2"]


def v(y: float, q: float) -> float:
    sv0 = surcharge + gamma * (H - y)
    return 1 + cc.e0 - cc.lambda_ * math.log((sv0 + q) / sv0)


n = 200  # Simpson sur la hauteur de l'argile
f = [math.log(v(H * i / n, q1 + q2) / v(H * i / n, q1)) for i in range(n + 1)]
ferme = H / (3 * n) * (f[0] + f[n] + sum((4 if i % 2 else 2) * f[i] for i in range(1, n)))
tassement = r.displacement[abs(maillage.nodes[:, 1] - H) < 1e-9, 1].mean()
print(f"K0nc du modèle : {K0:.4f}")
print(f"tassement sous q2 : {tassement * 1e3:.3f} mm (forme fermée {ferme * 1e3:.3f} mm)")
points = r.stress_points
dans_argile = maillage.element_cluster[points.element] == 1
print(f"points de l'argile sur la surface de charge : {(points.status[dans_argile] == geo.PlasticStatus.CAP).mean():.0%}")
print(f"σ'_h / σ'_v dans l'argile : {(points.sxx[dans_argile] / points.syy[dans_argile]).mean():.4f}")
assert abs(tassement / ferme - 1) < 2e-4
