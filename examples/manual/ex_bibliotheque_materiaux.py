# The materials of a project kept in a file, and used in another one.
import math
import pathlib
import tempfile

from grain import geo, geo_library
from grain.units import kPa

sand = geo.SoilMaterial("Sand", E=30e6, c=1 * kPa, phi=math.radians(34), psi=math.radians(4), k_x=1e-4)
clay = geo.SoilMaterial("Clay", E=8e6, nu=0.35, c=40 * kPa, phi=0.0, drainage=geo.Drainage.UNDRAINED_B, K0=0.7)
wall = geo.PlateMaterial("Wall 60 cm", EA=1.8e10, EI=5.4e8, w=4.2e3)

site = geo_library.MaterialLibrary("Site A")
site.add(sand, comment="Drained triaxial tests, borehole F2")
site.add(clay, comment="Vane tests, 4 to 9 m")
site.add(wall)

with tempfile.TemporaryDirectory() as folder:
    file = pathlib.Path(folder, "site_a.json")
    site.write(file)
    read_back = geo_library.read(file)
for name, soil in read_back.soils.items():
    print(f"{name}: E' = {soil.E / 1e6:.0f} MPa, {soil.drainage.value} ({read_back.soils.comment(name)})")

# the library of the office already has a "Sand", stiffer: both are kept
office = geo_library.MaterialLibrary("Office")
office.add(geo.SoilMaterial("Sand", E=45e6, c=0.0, phi=math.radians(36)))
report = office.merge(read_back, geo_library.NameConflict.RENAME)
print(f"{report.added} materials added, {report.renamed} renamed: {', '.join(office.soils)}")
