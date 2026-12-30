# Chaleur dans le sol. 1) Un sol saturé à 4 °C dont la surface est portée à -6 °C : le front de gel
# après 30 jours, comparé à la solution de Neumann (Carslaw et Jaeger 1959, 11.2). 2) Un pieu
# énergétique de 20 m (axisymétrie) : la chaleur que son fluide prend au sol en hiver.
import math

import numpy as np

from grain import geo
from grain import geo_thermal as gt

jour = 86400.0

# 1) le gel : l'eau change d'état entre -0,05 et +0,05 °C
maillage = geo.mesh_layered_rectangle((0, 5), (0, 0.1), element_size=0.1)
sol = geo.GroundwaterFlow(maillage, {1: geo.FlowMaterial(k_x=1e-9, porosity=0.4)})
limon = gt.ThermalMaterial(conductivity=3.0, specific_heat=800.0, density=2650.0,
                           freezing=gt.TableFreezing([(-0.05, 0.0), (0.05, 1.0)]))
gel = gt.HeatTransfer(sol, {1: limon}, [gt.TemperatureBoundary((0, 0), (0, 0.1), -6.0)],
                      water=gt.ConstantWater())
temps = [30 * jour * (k / 100) ** 1.5 for k in range(101)]
etat = gel.transient(4.0, temps)[-1]

gele = limon.at(-6.0, porosity=0.4, water=gt.ConstantWater())
liquide = limon.at(4.0, porosity=0.4, water=gt.ConstantWater())
a_f = gele.conductivity_x / gele.heat_capacity  # diffusivités [m²/s]
a_u = liquide.conductivity_x / liquide.heat_capacity
latente = 334e3 * 917 * 0.4  # [J/m³]


def neumann(g: float) -> float:
    r = math.sqrt(a_f / a_u)
    return (math.exp(-g * g) / math.erf(g)
            - liquide.conductivity_x / gele.conductivity_x * r * 4 * math.exp(-(g * r) ** 2) / (6 * math.erfc(g * r))
            - g * latente * math.sqrt(math.pi) / (gele.heat_capacity * 6))


bas, haut = 1e-3, 2.0
while haut - bas > 1e-10:
    milieu = (bas + haut) / 2
    bas, haut = (milieu, haut) if neumann(milieu) > 0 else (bas, milieu)
front = 2 * bas * math.sqrt(a_f * temps[-1])
points = etat.points()
calcule = points.x[points.ice_saturation > 0.5].max()
print(f"front de gel après 30 jours : {calcule:.2f} m (Neumann : {front:.2f} m)")
assert abs(calcule - front) < 0.05

# 2) le pieu énergétique : rayon 0,5 m ; le tube descend le long de l'axe
geometrie = geo.Geometry([geo.SoilPolygon([(0, 0), (15, 0), (15, 30), (0, 30)]),
                          geo.SoilPolygon([(0, 10), (0.5, 10), (0.5, 30), (0, 30)])])
maillage = geo.mesh_geometry(geometrie, options=geo.MeshOptions(element_type=geo.ElementType.T6)).mesh
terrain = geo.GroundwaterFlow(maillage, {c: geo.FlowMaterial(k_x=1e-9, porosity=0.3) for c in (1, 2)},
                              axisymmetric=True)
argile = gt.ThermalMaterial(conductivity=2.4, specific_heat=900.0)
beton = gt.ThermalMaterial(conductivity=2.8, specific_heat=950.0)
tube = gt.HeatExchanger([(0, 30), (0, 10)], inlet_temperature=2.0, heat_flow=400.0, conductance=15.0,
                        heat_content=3000.0)
pieu = gt.HeatTransfer(terrain, {1: argile, 2: beton}, [gt.TemperatureBoundary((0, 30), (15, 30), 12.0),
                                                       gt.TemperatureBoundary((15, 0), (15, 30), 12.0)],
                       exchangers=[tube])
jours = np.concatenate([np.linspace(0, 1, 11), np.linspace(1, 10, 19)[1:], np.linspace(10, 90, 41)[1:]])
for etat in pieu.transient(12.0, (jours * jour).tolist()):
    if round(etat.time / jour, 6) in (1, 10, 30, 90):
        fluide = etat.exchangers[0]
        print(f"{etat.time / jour:4.0f} j : {fluide.extracted:4.0f} W, sortie à {fluide.outlet_temperature:.2f} °C")
