"""Essai d'une roue installée : deux calculs comparés à leur forme fermée, les fichiers livrés avec elle,
et un programme qui se termine (processus séparé, arrêté au bout de deux minutes)."""

import math
import subprocess
import sys

import grain
from grain import geo, geo_user

if len(sys.argv) == 1:
    sys.exit(subprocess.run([sys.executable, __file__, "calcul"], timeout=120).returncode)

argile = geo.SoilMaterial("argile", gamma_unsat=18e3, gamma_sat=20e3, E=10e6, nu=0.3, c=5e3, phi=math.radians(25))
maillage = geo.mesh_layered_rectangle((0, 20), (-10, 0), element_size=1.0)
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: argile})
remblai = geo.Phase("remblai", parent=initial, soil={1: argile},
                    line_loads=[geo.LineLoad((0, 0), (20, 0), qy=-36e3)])
r = geo.run(geo.Project("remblai", mesh=maillage, phases=[initial, remblai]))["remblai"]
E_oed = 10e6 * 0.7 / (1.3 * 0.4)
tassement = -r.displacement[:, 1].min()
assert r.completed and math.isclose(tassement, 36e3 * 10 / E_oed, rel_tol=1e-6), tassement

m = grain.Model()
a, b = m.nodes.add(0, 0, 0), m.nodes.add(4, 0, 0)
m.bars.add(a, b, section=m.sections.props(A=0.01, Iy=2e-4, Iz=1e-4, J=1e-5), material=m.materials.add(E=2e11, nu=0.3))
m.supports.fix(a)
m.cases.add("P").point(b, fz=-1e3)
fleche = m.analyze()["P"].displacement(b).uz
assert math.isclose(fleche, -1e3 * 4**3 / (3 * 2e11 * 2e-4), rel_tol=1e-9), fleche
assert "udsm" in geo_user.interface_header().read_text(encoding="utf-8")
print("grain", grain.__version__, "tassement", tassement, "fleche", fleche)
