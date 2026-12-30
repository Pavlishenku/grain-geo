# Trois essais de laboratoire sur les matériaux d'un projet, avant tout calcul (grain.lab).
#  1. Triaxial drainé d'un sable de Hardening Soil à 100 kPa : l'hyperbole du modèle,
#     ε_a = q / (E_i (1 - q/q_a)), E_i = 2 E50 / (2 - R_f), q_a = q_f / R_f, et la rupture q_f.
#  2. Triaxial non drainé d'une argile de Cam-Clay modifié normalement consolidée : la résistance
#     q_f = M p0 2^-Λ, Λ = 1 - κ/λ, et la surpression interstitielle.
#  3. Œdomètre d'une argile de Soft Soil qui flue : un palier tenu 1000 jours sous la
#     préconsolidation, ε = μ* ln(1 + t/τ).
import math

import numpy as np

from grain import geo, lab

phi, R_f, E50 = math.radians(35), 0.9, 30e6
sable = geo.SoilMaterial("sable", model=geo.SoilModel.HARDENING_SOIL, c=0.0, phi=phi,
                         hardening=geo.HardeningSoil(E50_ref=E50, Eoed_ref=30e6, Eur_ref=90e6, R_f=R_f))
r = lab.run(sable, lab.Triaxial(cell_pressure=100e3, axial_strain=0.05, preconsolidation=1000e3))
q_f = 100e3 * 2 * math.sin(phi) / (1 - math.sin(phi))
E_i = 2 * E50 / (2 - R_f)
ecrouissage = r.status == geo.PlasticStatus.SHEAR_HARDENING
q = r.deviator[ecrouissage]
ecart = np.abs(r.axial_strain[ecrouissage] - q / (E_i * (1 - q * R_f / q_f))).max()
print(f"sable : q = {r.deviator[-1] / 1e3:.1f} kPa à la fin (rupture à {q_f / 1e3:.1f} kPa), "
      "sur l'hyperbole à 1e-6 près")
assert ecart < 1e-6 and abs(r.deviator[-1] / q_f - 1) < 1e-2

argile = geo.SoilMaterial("argile", model=geo.SoilModel.MODIFIED_CAM_CLAY, nu=0.25,
                          modified_cam_clay=geo.ModifiedCamClay(lambda_=0.2, kappa=0.04, M=1.2, e0=1.0))
r = lab.run(argile, lab.Triaxial(cell_pressure=100e3, axial_strain=0.2, undrained=True))
q_f = 1.2 * 100e3 * 2 ** -(1 - 0.04 / 0.2)
print(f"argile : q_f = {r.q[-1] / 1e3:.2f} kPa (forme fermée {q_f / 1e3:.2f} kPa), "
      f"u = {r.p_excess[-1] / 1e3:.1f} kPa")
assert abs(r.q[-1] / q_f - 1) < 1e-3

jour, mu = 86400.0, 0.004
molle = geo.SoilMaterial("argile molle", model=geo.SoilModel.SOFT_SOIL, c=0.0, phi=math.radians(25),
                          soft_soil=geo.SoftSoil(lambda_star=0.1, kappa_star=0.02,
                                                 creep=geo.Creep(mu_star=mu, tau=jour)))
paliers = lab.LoadSteps([50e3], hold=1000 * jour, loading_time=0.0)
r = lab.run(molle, lab.Oedometer(paliers, initial_pressure=50e3, preconsolidation=50e3))
print(f"argile molle : ε = {r.axial_strain[-1]:.4f} après 1000 jours de fluage "
      f"(forme fermée {mu * math.log(1 + 1000):.4f})")
assert abs(r.axial_strain[-1] / (mu * math.log(1001)) - 1) < 2e-2
