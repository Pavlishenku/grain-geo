# Silt argileux de résistance non drainée connue (PM4Silt) : essai monotone, puis calage de la contraction sur une
# résistance cyclique mesurée.
import dataclasses

from grain import geo, lab, liquefaction
from grain.units import kPa

parametres = geo.Pm4Silt(strength_ratio=0.25, shear_coefficient=588, contraction_rate=20)


def silt(loi: geo.Pm4Silt) -> geo.SoilMaterial:
    return geo.SoilMaterial("silt", model=geo.SoilModel.PM4SILT, pm4silt=loi)


# cisaillement simple non drainé sous 100 kPa : la résistance tend vers s_u = 25 kPa, avec un pic plus ou moins haut
for n_b_wet in (0.8, 0.3):
    sol = silt(dataclasses.replace(parametres, n_b_wet=n_b_wet))
    essai = lab.run(sol, lab.SimpleShear(100 * kPa, shear_strain=0.10, undrained=True, K0=0.5, steps=500))
    tau = abs(essai.sxy) / kPa
    print(f"n_b_wet = {n_b_wet} : pic {tau.max():.1f} kPa, à 10 % {tau[-1]:.1f} kPa")
    assert abs(tau[-1] - 25) < 1.5

# h_p0 : 3 % de distorsion en 25 cycles sous CSR = 0,175
cisaillement = liquefaction.CyclicShear(vertical_pressure=100 * kPa, K0=0.5)
h_p0 = liquefaction.contraction_rate(parametres, 0.175, cycles=25, test=cisaillement)
print(f"h_p0 = {h_p0:.1f}")
cale = silt(dataclasses.replace(parametres, contraction_rate=h_p0))
for point in liquefaction.strength_curve(cale, [0.21, 0.175, 0.15], cisaillement):
    assert point.cycles_to_strain is not None
    print(f"CSR = {point.stress_ratio:.3f} : {point.cycles_to_strain:.1f} cycles jusqu'à 3 %")
