# Calibration of a Hardening Soil sand on three drained triaxial tests (grain.calibration).
# The measurements are made up: the hyperbola of the model for E50 = 30 MPa at 100 kPa, m = 0.5 and
# φ' = 35°, plus a known error of a few kPa, alternating. The calibration starts from wrong parameters
# and has to find them, to the precision the measurements give.
import math

from grain import calibration, geo, lab

E50_ref, m, phi, R_f = 30e6, 0.5, math.radians(35), 0.9


def measurements(cell: float, error: float) -> list[tuple[float, float]]:
    """The deviator measured at the given cell pressure, against ε_a."""
    q_f = cell * 2 * math.sin(phi) / (1 - math.sin(phi))
    E_i, q_a = 2 * E50_ref * (cell / 100e3) ** m / (2 - R_f), q_f / R_f
    strains = (0.001, 0.002, 0.004, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05)
    return [(e, min(q_f, E_i * e / (1 + E_i * e / q_a)) + error * (-1) ** k) for k, e in enumerate(strains)]


tests = [
    calibration.Experiment(lab.Triaxial(cell, axial_strain=0.05, preconsolidation=2000e3, steps=50),
                           [calibration.Curve(measurements(cell, 3e3), scale=3e3)], name=f"CD {cell / 1e3:.0f}")
    for cell in (50e3, 100e3, 300e3)]

start = geo.SoilMaterial("sand", model=geo.SoilModel.HARDENING_SOIL, c=0.0, phi=math.radians(30),
                         hardening=geo.HardeningSoil(E50_ref=15e6, Eoed_ref=15e6, Eur_ref=45e6, m=0.7, R_f=R_f))
fit = calibration.calibrate(start, tests, [
    calibration.Parameter("hardening.E50_ref", 15e6, 5e6, 80e6,
                          tied={"hardening.Eoed_ref": 1.0, "hardening.Eur_ref": 3.0}),
    calibration.Parameter("hardening.m", 0.7, 0.3, 1.0),
    calibration.Parameter("phi", math.radians(30), math.radians(25), math.radians(45))])

E, power, friction = fit.estimates
# the standard deviations; nan: the measurements do not determine the parameter
s_E, s_m, s_phi = (e.deviation or math.nan for e in fit.estimates)
print(f"E50 = {E.value / 1e6:.1f} ± {s_E / 1e6:.1f} MPa (30)")
print(f"m = {power.value:.2f} ± {s_m:.2f} (0.50)")
print(f"φ' = {math.degrees(friction.value):.1f} ± {math.degrees(s_phi):.1f}° (35)")
print(f"standard deviation of the residuals: {3 * math.sqrt(fit.variance):.1f} kPa (error put in: 3.0 kPa)")
print(f"correlation E50 - φ': {fit.correlation[0, 2]:.2f}")
assert fit.converged
assert abs(E.value - E50_ref) < 3 * s_E and abs(power.value - m) < 3 * s_m
assert abs(friction.value - phi) < 3 * s_phi
# the calibrated material serves in a project like any other
law = fit.material.hardening
assert law is not None and law.Eur_ref == 3 * law.E50_ref
