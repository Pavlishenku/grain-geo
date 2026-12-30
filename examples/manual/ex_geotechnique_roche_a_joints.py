# Jointed Rock: the strength of a sample cut by a joint set (c = 100 kPa, φ = 25°), compressed under a
# confinement of 200 kPa, against the inclination β of the joints. Sliding on the joint gives (Jaeger,
# 1960), compression positive,
#   σ1 - σ3 = 2 (c + σ3 tan φ) / ((1 - tan φ cot β) sin 2β),
# least at β = 45° + φ/2. The intact rock, bedded like the joints, is elastic.
import math

from grain import geo, lab
from grain.units import GPa, kPa

c, phi, confinement = 100 * kPa, math.radians(25), 200 * kPa
shale = geo.TransverseIsotropy(E1=20 * GPa, nu1=0.2, E2=8 * GPa, nu2=0.25, G2=3 * GPa)


def strength(beta: float) -> float:
    """The deviator σ1 - σ3 at failure, the sample free to shear [Pa]."""
    joint = geo.JointSet(dip=beta, c=c, phi=phi)
    rock = geo.SoilMaterial("rock", model=geo.SoilModel.JOINTED_ROCK,
                            jointed_rock=geo.JointedRock(shale, [joint]))
    crushing = lab.Stage(xx=lab.Stress(), yy=lab.Strain(-2e-3), zz=lab.Stress(), xy=lab.Stress())
    test = lab.StressPath(lab.InitialState(-confinement, -confinement, -confinement), [crushing])
    r = lab.run(rock, test)
    return float(r.deviator[-1])


print(" β (°)   Grain (kPa)   Jaeger (kPa)")
for degrees in (40, 50, 57.5, 65, 75):
    beta = math.radians(degrees)
    q = strength(beta)
    jaeger = 2 * (c + confinement * math.tan(phi)) / ((1 - math.tan(phi) / math.tan(beta)) * math.sin(2 * beta))
    print(f"{degrees:6.1f} {q / 1e3:11.1f} {jaeger / 1e3:14.1f}")
    assert abs(q / jaeger - 1) < 1e-6
