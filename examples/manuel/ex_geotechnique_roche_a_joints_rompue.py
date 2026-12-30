# Roche à une famille de joints (c = 200 kPa, φ = 25°) dont la matrice se rompt par le critère de
# Mohr-Coulomb (c = 1 MPa, φ = 40°), comprimée sous une étreinte de 500 kPa. La résistance est la plus
# petite de deux formes fermées, en compression positive :
#   sur le joint (Jaeger, 1960)   σ1 - σ3 = 2 (c + σ3 tan φ) / ((1 - tan φ cot β) sin 2β), si φ < β < 90° ;
#   dans la roche                 σ1 = σ3 N + 2 c √N, avec N = tan²(45° + φ/2).
import math

from grain import geo, lab
from grain.units import GPa, MPa, kPa

etreinte = 500 * kPa
calcaire = geo.TransverseIsotropy.isotropic(E=5 * GPa, nu=0.25)
matrice = geo.RockMatrix(c=1 * MPa, phi=math.radians(40))


def resistance(beta: float) -> float:
    """Le déviateur σ1 - σ3 à la rupture, l'éprouvette libre de se cisailler [Pa]."""
    joint = geo.JointSet(dip=beta, c=200 * kPa, phi=math.radians(25))
    roche = geo.SoilMaterial("calcaire", model=geo.SoilModel.JOINTED_ROCK,
                             jointed_rock=geo.JointedRock(calcaire, [joint], matrix=matrice))
    ecrasement = lab.Stage(xx=lab.Stress(), yy=lab.Strain(-6e-3), zz=lab.Stress(), xy=lab.Stress())
    essai = lab.StressPath(lab.InitialState(-etreinte, -etreinte, -etreinte), [ecrasement])
    return float(lab.run(roche, essai).deviator[-1])


def jaeger(beta: float) -> float:
    """Le déviateur qui fait glisser le joint, infini hors de ]φ ; 90°[ [Pa]."""
    frottement = math.tan(math.radians(25))
    if not math.radians(25) < beta < math.radians(90):
        return math.inf
    return 2 * (200 * kPa + etreinte * frottement) / ((1 - frottement / math.tan(beta)) * math.sin(2 * beta))


n = math.tan(math.pi / 4 + matrice.phi / 2) ** 2
palier = etreinte * (n - 1) + 2 * matrice.c * math.sqrt(n)
print(" β (°)   calcul (MPa)   formes fermées (MPa)   rupture")
for degres in (0, 20, 30, 45, 57.5, 75, 85, 90):
    q, joint_seul = resistance(math.radians(degres)), jaeger(math.radians(degres))
    attendu = min(joint_seul, palier)
    print(f"{degres:6.1f} {q / 1e6:14.4f} {attendu / 1e6:22.4f}   {'joint' if joint_seul < palier else 'roche'}")
    assert abs(q / attendu - 1) < 1e-6
