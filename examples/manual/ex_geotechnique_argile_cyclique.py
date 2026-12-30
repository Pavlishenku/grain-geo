"""A clay under a storm: equivalent cycles, curves and NGI-ADP material (fictitious values)."""
from grain import cyclic_clay, geo, lab

S_U = 80e3  # static strength in triaxial compression [Pa]
STRAINS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.15)
CYCLES = (1, 10, 100)
# cyclic stress / s_u of each contour after 1, 10 and 100 cycles
CONTOURS = ((0.0, 0.0, 0.0), (0.17, 0.16, 0.15), (0.31, 0.29, 0.25),
            (0.50, 0.45, 0.36), (0.70, 0.56, 0.42), (0.85, 0.62, 0.46))

# 1. the accumulation of the strain: (F / F_max, number of cycles)
contours = cyclic_clay.CyclicContours([cyclic_clay.StrainContour(g, CYCLES, t) for g, t in zip(STRAINS, CONTOURS)])
storm = [cyclic_clay.LoadParcel(f, n) for f, n in
         ((0.11, 2877), (0.26, 1079), (0.40, 163), (0.51, 64), (0.62, 25), (0.75, 10), (0.89, 3), (1.0, 1))]
failure = cyclic_clay.storm_at_failure(contours, storm)
print(f"cyclic strength: {failure.scale:.3f} s_u; N_eq = {failure.equivalent_cycles:.1f}")


# 2. the curves of the three tests in the diagrams of average and cyclic stresses
def diagrams(averages: tuple[float, ...], stresses: tuple[float, ...]) -> list[cyclic_clay.ContourDiagram]:
    """One diagram per number of cycles; the cyclic stress lowers the average one, and conversely."""
    return [cyclic_clay.ContourDiagram(
        n, averages, STRAINS,
        [[(a * (1 - 0.09 * j), CONTOURS[j][k] * (1 - 0.1 * abs(a))) for j in range(len(CONTOURS))] for a in stresses])
        for k, n in enumerate(CYCLES)]


triaxial = diagrams((-0.15, -0.03, -0.01, -0.003, 0.0, 0.003, 0.01, 0.03, 0.15),
                    (-0.56, -0.44, -0.30, -0.18, 0.0, 0.32, 0.55, 0.78, 1.0))
simple = diagrams(STRAINS, (0.0, 0.16, 0.29, 0.45, 0.60, 0.72))
n_eq = failure.equivalent_cycles
compression = cyclic_clay.stress_strain_curve(triaxial, n_eq, 1.3)
shear = cyclic_clay.stress_strain_curve(simple, n_eq, 1.1)
extension = cyclic_clay.stress_strain_curve(triaxial, n_eq, -6.0)

# 3. the parameters of the model
fitted = cyclic_clay.fit(compression, shear, extension)
print(f"G / s_u = {fitted.shear_modulus:.0f}; root mean square gap {fitted.gap:.3f} s_u")
for name, strength, strain in (("compression", fitted.strength_compression, fitted.gamma_f_compression),
                               ("simple shear", fitted.strength_simple_shear, fitted.gamma_f_simple_shear),
                               ("extension", fitted.strength_extension, fitted.gamma_f_extension)):
    print(f"{name:<20} s_u,cy / s_u = {strength:.3f}   gamma_f = {100 * strain:.1f} %")
clay = geo.SoilMaterial("clay, storm", model=geo.SoilModel.NGI_ADP, ngi_adp=fitted.ngi_adp(),
                        c=fitted.active_strength() * S_U, phi=0.0, nu=0.495, drainage=geo.Drainage.UNDRAINED_C)

# the material in the laboratory: an undrained triaxial compression to 10 % of axial strain
test = lab.StressPath(lab.InitialState(-100e3, -100e3, -100e3),
                      [lab.Stage(xx=lab.Strain(0.05), yy=lab.Strain(-0.10), zz=lab.Strain(0.05), steps=50, undrained=True)])
result = lab.run(clay, test)
print(f"triaxial compression: tau / s_u = {(result.sxx[-1] - result.syy[-1]) / 2 / S_U:.3f}")
