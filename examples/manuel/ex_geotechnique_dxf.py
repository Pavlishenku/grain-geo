# Import DXF : une coupe dessinée en millimètres, une lentille d'argile dans un massif de sable. La
# lentille est une polyligne fermée de deux sommets dont les deux côtés sont des arcs de 60°
# (renflement b = tan(θ/4)) ; une ligne de charge et un point de lecture complètent le dessin. Le
# fichier est écrit ici pour que l'exemple soit autonome ; les aires des clusters sont comparées aux
# aires calculées à la main : la lentille est faite de deux segments circulaires de corde 8 m,
# R = 8 / (2 sin 30°) = 8 m, d'aire R²/2 (θ - sin θ) chacun.
import math
import pathlib
import tempfile

from grain import geo
from grain.units import kN, MPa


def paire(code: int, valeur: object) -> str:
    return f"{code}\n{valeur}\n"


def sommet(x: float, y: float, renflement: float = 0.0) -> str:
    return paire(10, x * 1000) + paire(20, y * 1000) + (paire(42, renflement) if renflement else "")


b = math.tan(math.radians(60 / 4))
entites = (paire(0, "LWPOLYLINE") + paire(8, "sable") + paire(70, 1)
           + sommet(0, -10) + sommet(20, -10) + sommet(20, 0) + sommet(0, 0)
           + paire(0, "LWPOLYLINE") + paire(8, "argile") + paire(70, 1) + sommet(6, -5, b) + sommet(14, -5, b)
           + paire(0, "LINE") + paire(8, "charge") + sommet(8, 0) + paire(11, 12000) + paire(21, 0)
           + paire(0, "POINT") + paire(8, "mesures") + sommet(10, -5)
           + paire(0, "TEXT") + paire(8, "mesures") + sommet(0, 1) + paire(1, "coupe A-A"))
dxf = paire(0, "SECTION") + paire(2, "ENTITIES") + entites + paire(0, "ENDSEC") + paire(0, "EOF")
with tempfile.TemporaryDirectory() as dossier:
    chemin = pathlib.Path(dossier) / "coupe.dxf"
    chemin.write_text(dxf)
    dessin = geo.import_dxf(chemin, scale=1e-3)
print(f"calques : polygones {dessin.polygon_layers}, lignes {dessin.line_layers}, points {dessin.point_layers} ; "
      f"entités ignorées {dessin.skipped}")
print(f"côtés de la lentille : {[round(a, 12) for a in dessin.geometry.polygons[1].arc_angles]} degrés")

m = geo.mesh_geometry(dessin.geometry)
sable = geo.SoilMaterial("sable", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3)
argile = geo.SoilMaterial("argile", gamma_unsat=17 * kN, gamma_sat=18 * kN, E=8 * MPa, nu=0.35)
sol = dessin.soil(m.partition, {"sable": sable, "argile": argile})
lentille = 2 * 8**2 / 2 * (math.pi / 3 - math.sin(math.pi / 3))
for numero, materiau in sorted(sol.items()):
    aire = m.partition.clusters[numero - 1].area
    main = lentille if materiau is argile else 200 - lentille
    print(f"cluster {numero} ({materiau.name}) : aire {aire:.12f} m², à la main {main:.12f} m²")
    assert abs(aire - main) < 1e-9
print(f"{len(m.mesh.elements)} éléments {m.mesh.element_type.name}")
