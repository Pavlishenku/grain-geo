# DXF import: a section drawn in millimetres, a clay lens in a sand mass. The lens is a closed
# polyline of two vertices whose two sides are arcs of 60° (bulge b = tan(θ/4)); a load line and a
# reading point complete the drawing. The file is written here so that the example stands alone;
# the cluster areas are compared with the areas computed by hand: the lens is made of two circular
# segments of chord 8 m, R = 8 / (2 sin 30°) = 8 m, of area R²/2 (θ - sin θ) each.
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
print(f"layers: polygons {dessin.polygon_layers}, lines {dessin.line_layers}, points {dessin.point_layers}; "
      f"skipped entities {dessin.skipped}")
print(f"sides of the lens: {[round(a, 12) for a in dessin.geometry.polygons[1].arc_angles]} degrees")

m = geo.mesh_geometry(dessin.geometry)
sable = geo.SoilMaterial("sable", gamma_unsat=18 * kN, gamma_sat=20 * kN, E=40 * MPa, nu=0.3)
argile = geo.SoilMaterial("argile", gamma_unsat=17 * kN, gamma_sat=18 * kN, E=8 * MPa, nu=0.35)
sol = dessin.soil(m.partition, {"sable": sable, "argile": argile})
lentille = 2 * 8**2 / 2 * (math.pi / 3 - math.sin(math.pi / 3))
for numero, materiau in sorted(sol.items()):
    aire = m.partition.clusters[numero - 1].area
    main = lentille if materiau is argile else 200 - lentille
    print(f"cluster {numero} ({materiau.name}): area {aire:.12f} m², by hand {main:.12f} m²")
    assert abs(aire - main) < 1e-9
print(f"{len(m.mesh.elements)} elements {m.mesh.element_type.name}")
