# Séisme sur un remblai : 6 m de remblai sur 12 m de sol et le toit du rocher, entre des bords de champ libre,
# sur une base souple.
# Accélérations maximales au rocher, à la surface du champ libre et en crête.
import math

import numpy as np

from grain import geo
from grain import geo_dynamics as gd

# un accélérogramme synthétique au rocher affleurant : 0,1 g, 2,5 Hz, modulé sur 6 s
dt = 0.01
t = np.arange(601) * dt
a = 0.1 * 9.81 * np.sin(2 * math.pi * 2.5 * t) * np.sin(math.pi * t / 6) ** 2
rocher = gd.ImposedMotion(gd.TableSignal.sampled(dt, a.tolist()))

amortissement = gd.RayleighDamping.from_ratios(0.05, 2.0, 0.05, 10.0)
sol = geo.SoilMaterial("sable limoneux", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=19e3, E=200e6, nu=0.3,
                         rayleigh=amortissement)
roche = geo.SoilMaterial("rocher", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=24e3, E=3e9, nu=0.25)
remblai = geo.SoilMaterial("remblai", E=80e6, nu=0.3, c=10e3, phi=math.radians(35), gamma_unsat=20e3,
                           rayleigh=amortissement)
socle = geo.SoilPolygon([(0, -2), (60, -2), (60, 0), (0, 0)])
couche = geo.SoilPolygon([(0, 0), (60, 0), (60, 12), (0, 12)])
talus = geo.SoilPolygon([(18, 12), (42, 12), (33, 18), (27, 18)])
m = geo.mesh_geometry(geo.Geometry([socle, couche, talus]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6,
                                              coarseness=geo.Coarseness.VERY_FINE))
sols = {c.number: {id(socle): roche, id(couche): sol, id(talus): remblai}[id(c.polygon)] for c in m.partition.clusters}

seul = {k: v for k, v in sols.items() if v is not remblai}
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=seul)
construction = geo.Phase("remblai", parent=initiale, soil=sols)
bords = gd.DynamicBoundaries(x_min=gd.SideBoundary.FREE_FIELD, x_max=gd.SideBoundary.FREE_FIELD,
                             base=gd.CompliantBase(x=rocher.scaled(0.5)))
secousse = gd.Dynamics(duration=7.0, time_step=dt, substeps=1, boundaries=bords,
                       output=gd.DynamicOutput(points=[(0, 12), (30, 18)]))
seisme = geo.Phase("séisme", kind=geo.PhaseKind.DYNAMIC, parent=construction, soil=sols, reset_displacements=True,
                   dynamics=secousse)
r = geo.run(geo.Project("remblai sous séisme", mesh=m.mesh, phases=[initiale, construction, seisme]))["séisme"]

d = r.dynamics
libre, crete = d.nodes
print(f"maillage : fréquences transmises jusqu'à {d.max_frequency:.0f} Hz")
for nom, acceleration in (("rocher affleurant", a), ("champ libre", libre.acceleration[:, 0]),
                          ("crête", crete.acceleration[:, 0])):
    print(f"{nom} : accélération maximale {np.abs(acceleration).max():.2f} m/s²")
print(f"crête, déplacement horizontal restant : {1000 * crete.displacement[-1, 0]:.1f} mm")
