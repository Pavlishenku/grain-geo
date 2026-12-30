# Les matériaux d'un projet gardés dans un fichier, repris dans un autre.
import math
import pathlib
import tempfile

from grain import geo, geo_library
from grain.units import kPa

sable = geo.SoilMaterial("Sable", E=30e6, c=1 * kPa, phi=math.radians(34), psi=math.radians(4), k_x=1e-4)
argile = geo.SoilMaterial("Argile", E=8e6, nu=0.35, c=40 * kPa, phi=0.0, drainage=geo.Drainage.UNDRAINED_B, K0=0.7)
paroi = geo.PlateMaterial("Paroi 60 cm", EA=1.8e10, EI=5.4e8, w=4.2e3)

chantier = geo_library.MaterialLibrary("Chantier A")
chantier.add(sable, comment="Triaxiaux drainés, forage F2")
chantier.add(argile, comment="Scissomètre, 4 à 9 m")
chantier.add(paroi)

with tempfile.TemporaryDirectory() as dossier:
    fichier = pathlib.Path(dossier, "chantier_a.json")
    chantier.write(fichier)
    relue = geo_library.read(fichier)
for nom, sol in relue.soils.items():
    print(f"{nom} : E' = {sol.E / 1e6:.0f} MPa, {sol.drainage.value} ({relue.soils.comment(nom)})")

# la bibliothèque du bureau a déjà un « Sable », plus raide : les deux sont gardés
bureau = geo_library.MaterialLibrary("Bureau")
bureau.add(geo.SoilMaterial("Sable", E=45e6, c=0.0, phi=math.radians(36)))
bilan = bureau.merge(relue, geo_library.NameConflict.RENAME)
print(f"{bilan.added} matériaux ajoutés, {bilan.renamed} renommé : {', '.join(bureau.soils)}")
