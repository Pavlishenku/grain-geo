# Earthquake on an embankment: 6 m of fill on 12 m of soil and the top of the rock, between free-field sides,
# on a compliant base.
# Largest accelerations at the rock, at the surface of the free field and at the crest.
import math

import numpy as np

from grain import geo
from grain import geo_dynamics as gd

# a synthetic accelerogram at the rock outcrop: 0.1 g, 2.5 Hz, modulated over 6 s
dt = 0.01
t = np.arange(601) * dt
a = 0.1 * 9.81 * np.sin(2 * math.pi * 2.5 * t) * np.sin(math.pi * t / 6) ** 2
rock = gd.ImposedMotion(gd.TableSignal.sampled(dt, a.tolist()))

damping = gd.RayleighDamping.from_ratios(0.05, 2.0, 0.05, 10.0)
soil = geo.SoilMaterial("silty sand", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=19e3, E=200e6, nu=0.3,
                        rayleigh=damping)
rock_soil = geo.SoilMaterial("rock", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=24e3, E=3e9, nu=0.25)
fill = geo.SoilMaterial("fill", E=80e6, nu=0.3, c=10e3, phi=math.radians(35), gamma_unsat=20e3, rayleigh=damping)
base = geo.SoilPolygon([(0, -2), (60, -2), (60, 0), (0, 0)])
layer = geo.SoilPolygon([(0, 0), (60, 0), (60, 12), (0, 12)])
slope = geo.SoilPolygon([(18, 12), (42, 12), (33, 18), (27, 18)])
m = geo.mesh_geometry(geo.Geometry([base, layer, slope]),
                      options=geo.MeshOptions(element_type=geo.ElementType.T6,
                                              coarseness=geo.Coarseness.VERY_FINE))
soils = {c.number: {id(base): rock_soil, id(layer): soil, id(slope): fill}[id(c.polygon)] for c in m.partition.clusters}

alone = {k: v for k, v in soils.items() if v is not fill}
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=alone)
construction = geo.Phase("fill", parent=initial, soil=soils)
boundaries = gd.DynamicBoundaries(x_min=gd.SideBoundary.FREE_FIELD, x_max=gd.SideBoundary.FREE_FIELD,
                                  base=gd.CompliantBase(x=rock.scaled(0.5)))
shaking = gd.Dynamics(duration=7.0, time_step=dt, substeps=1, boundaries=boundaries,
                      output=gd.DynamicOutput(points=[(0, 12), (30, 18)]))
quake = geo.Phase("quake", kind=geo.PhaseKind.DYNAMIC, parent=construction, soil=soils, reset_displacements=True,
                  dynamics=shaking)
r = geo.run(geo.Project("embankment under an earthquake", mesh=m.mesh, phases=[initial, construction, quake]))["quake"]

d = r.dynamics
free, crest = d.nodes
print(f"mesh: frequencies carried up to {d.max_frequency:.0f} Hz")
for name, acceleration in (("rock outcrop", a), ("free field", free.acceleration[:, 0]),
                          ("crest", crest.acceleration[:, 0])):
    print(f"{name}: largest acceleration {np.abs(acceleration).max():.2f} m/s²")
print(f"crest, remaining horizontal displacement: {1000 * crest.displacement[-1, 0]:.1f} mm")
