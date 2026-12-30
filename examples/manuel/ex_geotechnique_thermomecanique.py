# Températures dans les phases. 1) Une couche de limon gèle : le gonflement de l'eau la soulève,
# comparé à la formule. 2) Une source de chaleur ponctuelle dans une argile raide saturée (axisymétrie) :
# la surpression monte puis se dissipe, comparée à Booker et Savvidou (1985).
import math

from grain import geo
from grain import geo_thermal as gt

# 1) le gel, eps_x = eps_z = 0 et sigma_y = 0 : eps_y = eps_libre (1 + nu) / (1 - nu)
nu, porosite, reste = 0.3, 0.4, 0.2
limon = geo.SoilMaterial(
    "limon", model=geo.SoilModel.LINEAR_ELASTIC, E=30e6, nu=nu, porosity=porosite,
    thermal=gt.ThermalMaterial(conductivity=3.0, specific_heat=800.0, expansion=1e-5,
                               freezing=gt.TableFreezing([(-1.0, reste), (0.0, 1.0)])))
maillage = geo.mesh_layered_rectangle((0, 1), (0, 2), element_size=0.5)
nappe = geo.PhreaticLevel([(0, 2), (1, 2)])
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: limon}, phreatic_level=nappe,
                     temperature=gt.GeothermalGradient(4.0, 2, 0))
gel = geo.Phase("gel", parent=initiale, soil={1: limon}, phreatic_level=nappe,
                temperature=gt.GeothermalGradient(-6.0, 2, 0))
resultat = geo.run(geo.Project("gel", mesh=maillage, phases=[initiale, gel], water=gt.ConstantWater()))[gel]
libre = 1e-5 * -10 + porosite * (1 - reste) * (1000 / 917 - 1) / 3  # contraction, puis glace
souleve = float(resultat.displacement[:, 1].max())
print(f"soulèvement par le gel : {1e3 * souleve:.2f} mm (formule : {2e3 * libre * (1 + nu) / (1 - nu):.2f} mm)")
assert abs(souleve - 2 * libre * (1 + nu) / (1 - nu)) < 1e-6

# 2) la source de 300 W ; le demi-espace au-dessus d'elle en reçoit la moitié
argile = geo.SoilMaterial(
    "argile raide", model=geo.SoilModel.LINEAR_ELASTIC, E=5e9, nu=0.3, nu_u=0.4999, porosity=0.16, k_x=1.962e-13,
    thermal=gt.ThermalMaterial(conductivity=1.838, specific_heat=917.654, density=2290.0, expansion=1.5e-5))
rayon = 20.0
massif = geo.Geometry([geo.SoilPolygon([(0, 0), (rayon, 0), (rayon, rayon), (0, rayon)])],
                      points=[geo.GeometryPoint((0, 0), 0.1)])
maillage = geo.mesh_geometry(massif, options=geo.MeshOptions(coarseness=geo.Coarseness.VERY_COARSE)).mesh
nappe = geo.PhreaticLevel([(0, rayon), (rayon, rayon)])
repos = geo.Phase("repos", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile}, phreatic_level=nappe,
                  temperature=gt.GeothermalGradient(0.0, 0, 0))
annees = 0.3
duree = annees * 365.25 * 86400
chauffage = geo.Phase(
    "chauffage", kind=geo.PhaseKind.FULLY_COUPLED, parent=repos, soil={1: argile}, phreatic_level=nappe,
    temperature=gt.TransientTemperature(sources=[gt.PointHeatSource((0, 0), 150.0)]),
    flow_deformation=geo.FlowDeformation(
        duration=duree, first_time_step=2e3, max_time_step=2e5,
        conditions=[geo.HeadBoundary((rayon, 0), (rayon, rayon), rayon), geo.HeadBoundary((0, rayon), (rayon, rayon), rayon)]))
projet = geo.Project("source de chaleur", mesh=maillage, phases=[repos, chauffage], model_type=geo.ModelType.AXISYMMETRY,
                     boundary=geo.BoundaryConditions(y_min=geo.Fixity.NORMAL),  # plan de symétrie
                     water=gt.ConstantWater(density=1000.0, specific_heat=4280.0, expansion=4e-4),
                     tracked=geo.TrackedPoints(stress_points=[(1, 0)]))
resultat = geo.run(projet)[chauffage]
suivi = resultat.tracked_stress_points[0]

conductivite = 0.84 * 1.838 + 0.16 * 0.6
capacite = 0.84 * 2290 * 917.654 + 0.16 * 1000 * 4280
diffusivite = conductivite / capacite
module = 5e9 * 0.7 / (1.3 * 0.4)  # oedométrique
consolidation = 1.962e-13 / 9810 * module
dilatation = 0.84 * 4.5e-5 + 0.16 * 4e-4  # des grains et de l'eau
squelette = 5e9 / (3 * 0.4) * 4.5e-5


def surpression(r: float, t: float) -> float:
    def f(a: float) -> float:
        return math.erfc(r / (2 * math.sqrt(a * t)))
    x = (dilatation * module - squelette) / (1 - consolidation / diffusivite)
    return x * 300 / (4 * math.pi * conductivite * r) * (f(diffusivite) - f(consolidation))


temps = [pas.time for pas in resultat.history]
x, y = suivi.position
distance = math.hypot(x, y)
for jours in (20, 40, 60, 100):
    i = min(range(len(temps)), key=lambda k: abs(temps[k] - jours * 86400))
    calculee = float(suivi.states.p_water[i]) - 9810 * (rayon - y)
    exacte = surpression(distance, temps[i])
    print(f"{temps[i] / 86400:4.0f} j à 1 m : {suivi.states.temperature[i]:5.1f} °C, surpression {calculee / 1e3:5.0f} kPa "
          f"(solution : {exacte / 1e3:.0f})")
    assert abs(calculee - exacte) < 0.04 * exacte
