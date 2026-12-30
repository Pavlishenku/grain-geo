# Clay and sand at the critical state (CASM): undrained strength, peak and dilation of a sand from its density,
# then the settlement of a strip on a clay layer.
import dataclasses

from grain import geo, lab
from grain.units import kPa

# Weald clay and Erksak sand, Yu, Zhuang and Mo (2019)
weald = geo.Casm(lambda_=0.093, kappa=0.025, M=0.9, n=4.5, r=2.714, void_ratio=0.632, Gamma=2.06)
erksak = geo.Casm(lambda_=0.0135, kappa=0.005, M=1.2, n=4, r=6792, void_ratio=0.59, Gamma=1.8167,
                  dilatancy=geo.CasmDilatancy.ROWE)

clay = geo.SoilMaterial("clay", model=geo.SoilModel.CASM, casm=weald, drainage=geo.Drainage.UNDRAINED_A)
print("undrained clay: cell, largest q, q at 20% [kPa]")
for cell in (207 * kPa, 34.5 * kPa):
    r = lab.run(clay, lab.Triaxial(cell, undrained=True, axial_strain=0.20))
    print(f"{cell / kPa:6.1f} {max(r.q) / kPa:6.1f} {r.q[-1] / kPa:6.1f}")
print(f"at the critical state, q = 2 su = {2 * weald.undrained_strength / kPa:.1f} kPa")

print("drained sand under 100 kPa: e, largest q/p', volume change at 5% [%]")
for e in (0.59, 0.70, 0.80):
    sand = geo.SoilMaterial("sand", model=geo.SoilModel.CASM, casm=dataclasses.replace(erksak, void_ratio=e))
    r = lab.run(sand, lab.Triaxial(100 * kPa, axial_strain=0.05))
    print(f"{e:.2f} {max(r.q / r.p):5.2f} {100 * (r.exx + r.eyy + r.ezz)[-1]:6.2f}")

# a strip of 4 m loaded at 40 kPa on 6 m of clay, preconsolidated by its OCR; x = 0 is an axis of symmetry
mesh = geo.mesh_layered_rectangle((0, 12), (0, 6), element_size=1.0)
strip = [geo.LineLoad((0, 6), (2, 6), qy=-40 * kPa)]
print("settlement of the strip [mm]")
for ocr in (1.5, 4.0):
    soil = geo.SoilMaterial("clay", model=geo.SoilModel.CASM, casm=dataclasses.replace(weald, Gamma=None), OCR=ocr,
                            gamma_unsat=18e3, gamma_sat=20e3)
    initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: soil})
    loaded = geo.Phase("loading", parent=initial, soil={1: soil}, line_loads=strip)
    results = geo.run(geo.Project("strip on clay", mesh=mesh, phases=[initial, loaded]))
    print(f"OCR {ocr:.1f} {-1e3 * results[loaded].displacement[:, 1].min():6.1f}")
