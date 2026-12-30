# Eau retenue au-dessus de la nappe selon la classe du sol : colonnes de 3 m, la nappe à leur
# base, en équilibre. Les paramètres de Van Genuchten viennent des classes de texture de l'USDA
# (Carsel et Parrish 1988) : première estimation, avant les essais du site.
import numpy as np

from grain import geo

H = 3.0
maillage = geo.mesh_layered_rectangle((0, 1), (0, H), element_size=0.1)
classes = geo.hydraulic_sets("usda")
for cle in ("sand", "sandy_loam", "silt_loam", "clay"):
    jeu = classes[cle]
    sol = geo.FlowMaterial(k_x=jeu.permeability, hydraulic=jeu.retention, porosity=jeu.porosity)
    colonne = geo.GroundwaterFlow(maillage, {1: sol}, [geo.HeadBoundary((0, 0), (1, 0), 0.0)])
    points = colonne.steady().points()
    haut = points.saturation[np.argmax(points.y)]
    print(f"{jeu.name:14s} k = {jeu.permeability:.1e} m/s, n = {jeu.porosity:.2f} : "
          f"S = {points.saturation.mean():.2f} en moyenne, {haut:.2f} en tête")
