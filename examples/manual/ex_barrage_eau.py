# Concrete gravity dam, upstream face inclined by 10°: natural frequencies by depth of water in the reservoir.
import math

from grain import geo
from grain import geo_dynamics as gd

H = 40.0                      # m: height of the dam

batter = math.tan(math.radians(10))
dam = geo.SoilPolygon([(0, 0), (32, 0), (14, H), (batter * H, H)])
mesh = geo.mesh_geometry(geo.Geometry([dam])).mesh
concrete = geo.SoilMaterial("concrete", model=geo.SoilModel.LINEAR_ELASTIC, E=30e9, nu=0.2, gamma_unsat=24e3)
weight = geo.Phase("self-weight", kind=geo.PhaseKind.GRAVITY_LOADING, soil={1: concrete})
free = geo.BoundaryConditions(x_min=geo.Fixity.FREE, x_max=geo.Fixity.FREE)

print("water [m]  f1 [Hz]   f2 [Hz]   horizontal mass [t/m]")
for water in (0.0, 20.0, 30.0, 40.0):
    face = [gd.ImmersedFace((0, 0), (batter * H, H), water_level=water, bottom_level=0.0,
                              formula=gd.AddedMassFormula.ZANGAR)] if water > 0 else []
    modes = geo.Phase("modes", kind=geo.PhaseKind.MODAL, parent=weight,
                      modal=gd.ModalAnalysis(modes=3, immersed_faces=face))
    r = geo.run(geo.Project("dam", mesh=mesh, phases=[weight, modes], boundary=free))["modes"].modal
    print(f"{water:7.0f} {r.frequencies[0]:10.3f} {r.frequencies[1]:10.3f} {r.total_mass[0] / 1e3:16.0f}")
