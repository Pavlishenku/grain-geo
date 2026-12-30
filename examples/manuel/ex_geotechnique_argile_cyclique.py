"""Une argile sous une tempête : cycles équivalents, courbes et matériau NGI-ADP (valeurs fictives)."""
from grain import cyclic_clay, geo, lab

S_U = 80e3  # résistance statique en compression triaxiale [Pa]
DEFORMATIONS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.15)
CYCLES = (1, 10, 100)
# contrainte cyclique / s_u de chaque contour après 1, 10 et 100 cycles
CONTOURS = ((0.0, 0.0, 0.0), (0.17, 0.16, 0.15), (0.31, 0.29, 0.25),
            (0.50, 0.45, 0.36), (0.70, 0.56, 0.42), (0.85, 0.62, 0.46))

# 1. l'accumulation de la déformation : (F / F_max, nombre de cycles)
contours = cyclic_clay.CyclicContours([cyclic_clay.StrainContour(g, CYCLES, t) for g, t in zip(DEFORMATIONS, CONTOURS)])
tempete = [cyclic_clay.LoadParcel(f, n) for f, n in
           ((0.11, 2877), (0.26, 1079), (0.40, 163), (0.51, 64), (0.62, 25), (0.75, 10), (0.89, 3), (1.0, 1))]
rupture = cyclic_clay.storm_at_failure(contours, tempete)
print(f"résistance cyclique : {rupture.scale:.3f} s_u ; N_eq = {rupture.equivalent_cycles:.1f}")


# 2. les courbes des trois essais dans les diagrammes de contraintes moyenne et cyclique
def diagrammes(moyennes: tuple[float, ...], contraintes: tuple[float, ...]) -> list[cyclic_clay.ContourDiagram]:
    """Un diagramme par nombre de cycles ; la contrainte cyclique abaisse la moyenne, et inversement."""
    return [cyclic_clay.ContourDiagram(
        n, moyennes, DEFORMATIONS,
        [[(a * (1 - 0.09 * j), CONTOURS[j][k] * (1 - 0.1 * abs(a))) for j in range(len(CONTOURS))] for a in contraintes])
        for k, n in enumerate(CYCLES)]


triaxial = diagrammes((-0.15, -0.03, -0.01, -0.003, 0.0, 0.003, 0.01, 0.03, 0.15),
                        (-0.56, -0.44, -0.30, -0.18, 0.0, 0.32, 0.55, 0.78, 1.0))
simple = diagrammes(DEFORMATIONS, (0.0, 0.16, 0.29, 0.45, 0.60, 0.72))
n_eq = rupture.equivalent_cycles
compression = cyclic_clay.stress_strain_curve(triaxial, n_eq, 1.3)
cisaillement = cyclic_clay.stress_strain_curve(simple, n_eq, 1.1)
extension = cyclic_clay.stress_strain_curve(triaxial, n_eq, -6.0)

# 3. les paramètres du modèle
calage = cyclic_clay.fit(compression, cisaillement, extension)
print(f"G / s_u = {calage.shear_modulus:.0f} ; écart quadratique moyen {calage.gap:.3f} s_u")
for nom, resistance, distorsion in (("compression", calage.strength_compression, calage.gamma_f_compression),
                                    ("cisaillement simple", calage.strength_simple_shear, calage.gamma_f_simple_shear),
                                    ("extension", calage.strength_extension, calage.gamma_f_extension)):
    print(f"{nom:<20} s_u,cy / s_u = {resistance:.3f}   gamma_f = {100 * distorsion:.1f} %")
argile = geo.SoilMaterial("argile, tempête", model=geo.SoilModel.NGI_ADP, ngi_adp=calage.ngi_adp(),
                          c=calage.active_strength() * S_U, phi=0.0, nu=0.495, drainage=geo.Drainage.UNDRAINED_C)

# le matériau au laboratoire : une compression triaxiale non drainée jusqu'à 10 % de déformation axiale
essai = lab.StressPath(lab.InitialState(-100e3, -100e3, -100e3),
                       [lab.Stage(xx=lab.Strain(0.05), yy=lab.Strain(-0.10), zz=lab.Strain(0.05), steps=50, undrained=True)])
resultat = lab.run(argile, essai)
print(f"compression triaxiale : tau / s_u = {(resultat.sxx[-1] - resultat.syy[-1]) / 2 / S_U:.3f}")
