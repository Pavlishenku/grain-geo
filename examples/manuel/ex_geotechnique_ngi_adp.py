# Argile de résistance anisotrope (NGI-ADP), s_u^A = 40 kPa : les résistances lues sur trois essais
# élémentaires, puis la portance d'une semelle filante de 2 m, comparée à celle des lignes de
# glissement (Booker et Davis, 1972 ; Rice, 1973) :
#   q = s_A + s_P + demi-périmètre de l'ellipse de demi-axes (s_A + s_P) / 2 et s_DSS.
import math

from grain import geo, lab
from grain.units import kPa

s_A = 40 * kPa
loi = geo.NgiAdp(shear_modulus_ratio=500, failure_strain_compression=0.01, failure_strain_extension=0.04,
                 failure_strain_simple_shear=0.02, passive_ratio=0.4, simple_shear_ratio=0.65)
argile = geo.SoilMaterial("argile", model=geo.SoilModel.NGI_ADP, ngi_adp=loi, c=s_A,
                          drainage=geo.Drainage.UNDRAINED_C, gamma_unsat=0.0, gamma_sat=0.0)

# les essais, depuis l'état en place : (σv - σh) / 2 = 0,7 s_A
en_place = lab.InitialState(-100 * kPa + 1.4 * s_A, -100 * kPa, -100 * kPa + 1.4 * s_A)
libre = lab.Stress()
essais = {"compression triaxiale": lab.Stage(xx=libre, yy=lab.Strain(-0.05), zz=libre, undrained=True),
          "extension triaxiale": lab.Stage(xx=libre, yy=lab.Strain(0.06), zz=libre, undrained=True),
          "cisaillement simple": lab.Stage(xy=lab.Strain(0.05), undrained=True)}
print("essai                    s_u / s_A")
for nom, etape in essais.items():
    r = lab.run(argile, lab.StressPath(en_place, [etape]))
    s_u = r.sxy[-1] if nom == "cisaillement simple" else abs(r.deviator[-1]) / 2
    print(f"{nom:24s} {s_u / s_A:8.3f}")

# la semelle, demi-modèle de 5 m par 4 m
maillage = geo.mesh_geometry(geo.Geometry(
    polygons=[geo.SoilPolygon([(0, 0), (5, 0), (5, 4), (0, 4)])],
    lines=[geo.GeometryLine((0, 4), (1, 4), refinement=0.3)]),
    options=geo.MeshOptions(coarseness=geo.Coarseness.VERY_COARSE)).mesh
sol = {k: argile for k in range(1, maillage.cluster_count + 1)}
initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil=sol)
charge = geo.Phase("semelle", parent=initiale, soil=sol, arc_length=True,
                   line_loads=[geo.LineLoad((0, 4), (1, 4), qy=-4 * s_A)])
projet = geo.Project("semelle", mesh=maillage, phases=[initiale, charge])
rupture = geo.run(projet, options=geo.CalculationOptions(tolerance=1e-3))["semelle"]
q = 4 * rupture.sum_m_stage

n = 2000
demi_axe = (1 + loi.passive_ratio) / 2
angles = [math.pi * (i + 0.5) / n for i in range(n)]
arc = math.pi / n * sum(math.hypot(demi_axe * math.sin(b), loi.simple_shear_ratio * math.cos(b))
                        for b in angles)
reference = 1 + loi.passive_ratio + arc
print(f"portance q / s_A : {q:.3f} ; lignes de glissement {reference:.3f} ; isotrope {math.pi + 2:.3f}")
assert abs(q / reference - 1) < 0.01
