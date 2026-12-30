# Water held above the water table by class of soil: columns of 3 m, the water table at their
# base, at equilibrium. The Van Genuchten parameters come from the texture classes of the USDA
# (Carsel and Parrish 1988): a first estimate, before the tests of the site.
import numpy as np

from grain import geo

H = 3.0
mesh = geo.mesh_layered_rectangle((0, 1), (0, H), element_size=0.1)
classes = geo.hydraulic_sets("usda")
for key in ("sand", "sandy_loam", "silt_loam", "clay"):
    values = classes[key]
    soil = geo.FlowMaterial(k_x=values.permeability, hydraulic=values.retention, porosity=values.porosity)
    column = geo.GroundwaterFlow(mesh, {1: soil}, [geo.HeadBoundary((0, 0), (1, 0), 0.0)])
    points = column.steady().points()
    top = points.saturation[np.argmax(points.y)]
    print(f"{key:10s} k = {values.permeability:.1e} m/s, n = {values.porosity:.2f}: "
          f"S = {points.saturation.mean():.2f} on average, {top:.2f} at the top")
