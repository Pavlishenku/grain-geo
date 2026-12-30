# Clayey silt of known undrained strength (PM4Silt): a monotonic test, then the calibration of the contraction on a
# measured cyclic strength.
import dataclasses

from grain import geo, lab, liquefaction
from grain.units import kPa

parameters = geo.Pm4Silt(strength_ratio=0.25, shear_coefficient=588, contraction_rate=20)


def silt(law: geo.Pm4Silt) -> geo.SoilMaterial:
    return geo.SoilMaterial("silt", model=geo.SoilModel.PM4SILT, pm4silt=law)


# undrained simple shear under 100 kPa: the strength tends to s_u = 25 kPa, with a more or less high peak
for n_b_wet in (0.8, 0.3):
    soil = silt(dataclasses.replace(parameters, n_b_wet=n_b_wet))
    test = lab.run(soil, lab.SimpleShear(100 * kPa, shear_strain=0.10, undrained=True, K0=0.5, steps=500))
    tau = abs(test.sxy) / kPa
    print(f"n_b_wet = {n_b_wet}: peak {tau.max():.1f} kPa, at 10 % {tau[-1]:.1f} kPa")
    assert abs(tau[-1] - 25) < 1.5

# h_p0: 3 % of shear strain in 25 cycles under CSR = 0.175
shearing = liquefaction.CyclicShear(vertical_pressure=100 * kPa, K0=0.5)
h_p0 = liquefaction.contraction_rate(parameters, 0.175, cycles=25, test=shearing)
print(f"h_p0 = {h_p0:.1f}")
calibrated = silt(dataclasses.replace(parameters, contraction_rate=h_p0))
for point in liquefaction.strength_curve(calibrated, [0.21, 0.175, 0.15], shearing):
    assert point.cycles_to_strain is not None
    print(f"CSR = {point.stress_ratio:.3f}: {point.cycles_to_strain:.1f} cycles to 3 %")
