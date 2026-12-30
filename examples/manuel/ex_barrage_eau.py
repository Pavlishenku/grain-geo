# Barrage-poids en béton, parement amont incliné de 10° : fréquences propres selon la hauteur d'eau de la retenue.
import math

from grain import geo
from grain import geo_dynamics as gd

H = 40.0                      # m : hauteur du barrage

fruit = math.tan(math.radians(10))
barrage = geo.SoilPolygon([(0, 0), (32, 0), (14, H), (fruit * H, H)])
maillage = geo.mesh_geometry(geo.Geometry([barrage])).mesh
beton = geo.SoilMaterial("béton", model=geo.SoilModel.LINEAR_ELASTIC, E=30e9, nu=0.2, gamma_unsat=24e3)
poids = geo.Phase("poids propre", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: beton})
libres = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE)

print("eau [m]   f1 [Hz]   f2 [Hz]   masse horizontale [t/m]")
for eau in (0.0, 20.0, 30.0, 40.0):
    parement = [gd.ImmersedFace((0, 0), (fruit * H, H), water_level=eau, bottom_level=0.0,
                              formula=gd.AddedMassFormula.ZANGAR)] if eau > 0 else []
    modes = geo.Phase("modes", kind=geo.PhaseKind.MODAL, parent=poids,
                      modal=gd.ModalAnalysis(modes=3, immersed_faces=parement))
    r = geo.run(geo.Project("barrage", mesh=maillage, phases=[poids, modes], boundary=libres))["modes"].modal
    print(f"{eau:7.0f} {r.frequencies[0]:10.3f} {r.frequencies[1]:10.3f} {r.total_mass[0] / 1e3:16.0f}")
