# Roche à joints : la résistance d'une éprouvette coupée par une famille de joints (c = 100 kPa,
# φ = 25°), comprimée sous une étreinte de 200 kPa, selon l'inclinaison β des joints. Le glissement sur
# le joint donne (Jaeger, 1960), en compression positive,
#   σ1 - σ3 = 2 (c + σ3 tan φ) / ((1 - tan φ cot β) sin 2β),
# minimale à β = 45° + φ/2. La roche intacte, litée comme les joints, est élastique.
import math

from grain import geo, lab
from grain.units import GPa, kPa

c, phi, etreinte = 100 * kPa, math.radians(25), 200 * kPa
schiste = geo.TransverseIsotropy(E1=20 * GPa, nu1=0.2, E2=8 * GPa, nu2=0.25, G2=3 * GPa)


def resistance(beta: float) -> float:
    """Le déviateur σ1 - σ3 à la rupture, l'éprouvette libre de se cisailler [Pa]."""
    joint = geo.JointSet(dip=beta, c=c, phi=phi)
    roche = geo.SoilMaterial("roche", model=geo.SoilModel.JOINTED_ROCK,
                             jointed_rock=geo.JointedRock(schiste, [joint]))
    ecrasement = lab.Stage(xx=lab.Stress(), yy=lab.Strain(-2e-3), zz=lab.Stress(), xy=lab.Stress())
    essai = lab.StressPath(lab.InitialState(-etreinte, -etreinte, -etreinte), [ecrasement])
    r = lab.run(roche, essai)
    return float(r.deviator[-1])


print(" β (°)   calcul (kPa)   Jaeger (kPa)")
for degres in (40, 50, 57.5, 65, 75):
    beta = math.radians(degres)
    q = resistance(beta)
    jaeger = 2 * (c + etreinte * math.tan(phi)) / ((1 - math.tan(phi) / math.tan(beta)) * math.sin(2 * beta))
    print(f"{degres:6.1f} {q / 1e3:12.1f} {jaeger / 1e3:14.1f}")
    assert abs(q / jaeger - 1) < 1e-6
