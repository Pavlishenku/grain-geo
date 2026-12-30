# Rock with one joint set (c = 200 kPa, φ = 25°) whose matrix breaks by the Mohr-Coulomb criterion
# (c = 1 MPa, φ = 40°), compressed under a confinement of 500 kPa. The strength is the least of two
# closed forms, compression positive:
#   on the joint (Jaeger, 1960)   σ1 - σ3 = 2 (c + σ3 tan φ) / ((1 - tan φ cot β) sin 2β), if φ < β < 90°;
#   in the rock                   σ1 = σ3 N + 2 c √N, with N = tan²(45° + φ/2).
import math

from grain import geo, lab
from grain.units import GPa, MPa, kPa

confinement = 500 * kPa
limestone = geo.TransverseIsotropy.isotropic(E=5 * GPa, nu=0.25)
matrix = geo.RockMatrix(c=1 * MPa, phi=math.radians(40))


def strength(beta: float) -> float:
    """The deviator σ1 - σ3 at failure, the sample free to shear [Pa]."""
    joint = geo.JointSet(dip=beta, c=200 * kPa, phi=math.radians(25))
    rock = geo.SoilMaterial("limestone", model=geo.SoilModel.JOINTED_ROCK,
                            jointed_rock=geo.JointedRock(limestone, [joint], matrix=matrix))
    crushing = lab.Stage(xx=lab.Stress(), yy=lab.Strain(-6e-3), zz=lab.Stress(), xy=lab.Stress())
    test = lab.StressPath(lab.InitialState(-confinement, -confinement, -confinement), [crushing])
    return float(lab.run(rock, test).deviator[-1])


def jaeger(beta: float) -> float:
    """The deviator that makes the joint slide, infinite out of ]φ; 90°[ [Pa]."""
    friction = math.tan(math.radians(25))
    if not math.radians(25) < beta < math.radians(90):
        return math.inf
    return 2 * (200 * kPa + confinement * friction) / ((1 - friction / math.tan(beta)) * math.sin(2 * beta))


n = math.tan(math.pi / 4 + matrix.phi / 2) ** 2
shoulder = confinement * (n - 1) + 2 * matrix.c * math.sqrt(n)
print(" β (°)   computed (MPa)   closed forms (MPa)   failure")
for degrees in (0, 20, 30, 45, 57.5, 75, 85, 90):
    q, joint_alone = strength(math.radians(degrees)), jaeger(math.radians(degrees))
    expected = min(joint_alone, shoulder)
    print(f"{degrees:6.1f} {q / 1e6:14.4f} {expected / 1e6:22.4f}   {'joint' if joint_alone < shoulder else 'rock'}")
    assert abs(q / expected - 1) < 1e-6
