# Three laboratory tests on the materials of a project, before any calculation (grain.lab).
#  1. Drained triaxial test of a Hardening Soil sand at 100 kPa: the hyperbola of the model,
#     ε_a = q / (E_i (1 - q/q_a)), E_i = 2 E50 / (2 - R_f), q_a = q_f / R_f, and the failure q_f.
#  2. Undrained triaxial test of a normally consolidated Modified Cam-Clay: the strength
#     q_f = M p0 2^-Λ, Λ = 1 - κ/λ, and the excess pore pressure.
#  3. Oedometer of a creeping Soft Soil clay: a load held 1000 days at the preconsolidation,
#     ε = μ* ln(1 + t/τ).
import math

import numpy as np

from grain import geo, lab

phi, R_f, E50 = math.radians(35), 0.9, 30e6
sand = geo.SoilMaterial("sand", model=geo.SoilModel.HARDENING_SOIL, c=0.0, phi=phi,
                        hardening=geo.HardeningSoil(E50_ref=E50, Eoed_ref=30e6, Eur_ref=90e6, R_f=R_f))
r = lab.run(sand, lab.Triaxial(cell_pressure=100e3, axial_strain=0.05, preconsolidation=1000e3))
q_f = 100e3 * 2 * math.sin(phi) / (1 - math.sin(phi))
E_i = 2 * E50 / (2 - R_f)
hardening = r.status == geo.PlasticStatus.SHEAR_HARDENING
q = r.deviator[hardening]
difference = np.abs(r.axial_strain[hardening] - q / (E_i * (1 - q * R_f / q_f))).max()
print(f"sand: q = {r.deviator[-1] / 1e3:.1f} kPa at the end (failure at {q_f / 1e3:.1f} kPa), "
      "on the hyperbola to 1e-6")
assert difference < 1e-6 and abs(r.deviator[-1] / q_f - 1) < 1e-2

clay = geo.SoilMaterial("clay", model=geo.SoilModel.MODIFIED_CAM_CLAY, nu=0.25,
                        modified_cam_clay=geo.ModifiedCamClay(lambda_=0.2, kappa=0.04, M=1.2, e0=1.0))
r = lab.run(clay, lab.Triaxial(cell_pressure=100e3, axial_strain=0.2, undrained=True))
q_f = 1.2 * 100e3 * 2 ** -(1 - 0.04 / 0.2)
print(f"clay: q_f = {r.q[-1] / 1e3:.2f} kPa (closed form {q_f / 1e3:.2f} kPa), "
      f"u = {r.p_excess[-1] / 1e3:.1f} kPa")
assert abs(r.q[-1] / q_f - 1) < 1e-3

day, mu = 86400.0, 0.004
soft = geo.SoilMaterial("soft clay", model=geo.SoilModel.SOFT_SOIL, c=0.0, phi=math.radians(25),
                        soft_soil=geo.SoftSoil(lambda_star=0.1, kappa_star=0.02,
                                               creep=geo.Creep(mu_star=mu, tau=day)))
steps = lab.LoadSteps([50e3], hold=1000 * day, loading_time=0.0)
r = lab.run(soft, lab.Oedometer(steps, initial_pressure=50e3, preconsolidation=50e3))
print(f"soft clay: ε = {r.axial_strain[-1]:.4f} after 1000 days of creep "
      f"(closed form {mu * math.log(1 + 1000):.4f})")
assert abs(r.axial_strain[-1] / (mu * math.log(1001)) - 1) < 2e-2
