# A compacted, unsaturated silt (Barcelona model): compression at two suctions, collapse on wetting,
# then a strip load on this silt, wetted from the top once loaded.
from grain import geo, lab
from grain.units import kPa

# parameters of a compacted silt, D'Onza et al. (2015), table 2, column UNITN
silt = geo.Barcelona(lambda_0=0.097, kappa=0.0104, M=1.1333, r=0.8293, beta=0.0144e-3, p_c=4 * kPa, void_ratio=0.80, nu=0.25,
                     k=0.449, kappa_s=0.0021, saturated_preconsolidation=60 * kPa, stress=geo.UnsaturatedStress.NET)
soil = geo.SoilMaterial("compacted silt", model=geo.SoilModel.BARCELONA, barcelona=silt, gamma_unsat=18e3, gamma_sat=20e3)

print("suction [kPa], compression index, yield pressure [kPa]")
for s in (0, 100, 300):
    print(f"{s:4d} {silt.compressibility(s * kPa):.4f} {silt.yield_pressure(60 * kPa, s * kPa) / kPa:6.1f}")


def isotropic(increment: float, suction: float | None = None) -> lab.Stage:
    """An isotropic stage: a change of the net mean stress, and the suction of the end of the stage."""
    step = lab.Stress(-increment)
    return lab.Stage(xx=step, yy=step, zz=step, suction=suction, steps=40)


start = lab.InitialState(-20 * kPa, -20 * kPa, -20 * kPa, suction=300 * kPa)
print("void ratio at 20 kPa, at 400 kPa, then wetted at 400 kPa")
r = lab.run(soil, lab.StressPath(start, [isotropic(380 * kPa), isotropic(0.0, suction=0.0)]))
print(f"{r.void_ratio[0]:.4f} {r.void_ratio[40]:.4f} {r.void_ratio[-1]:.4f}")
print("wetted at 20 kPa, then loaded to 400 kPa")
r = lab.run(soil, lab.StressPath(start, [isotropic(0.0, suction=0.0), isotropic(380 * kPa)]))
print(f"{r.void_ratio[40]:.4f} {r.void_ratio[-1]:.4f}")

# a strip of 4 m loaded at 150 kPa on 6 m of silt at a suction of 300 kPa; the water then reaches the upper 2 m,
# then the whole layer; x = 0 is an axis of symmetry
mesh = geo.mesh_layered_rectangle((0, 12), (0, 6), element_size=1.0, layer_boundaries=[4])
layers = {1: soil, 2: soil}
strip = [geo.LineLoad((0, 6), (2, 6), qy=-150 * kPa)]
dry = {1: 300 * kPa, 2: 300 * kPa}
initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=layers, suction=dry)
loaded = geo.Phase("loading", parent=initial, soil=layers, line_loads=strip, suction=dry)
top = geo.Phase("2 m wetted", parent=loaded, soil=layers, line_loads=strip, suction={1: 300 * kPa, 2: 0.0})
whole = geo.Phase("6 m wetted", parent=top, soil=layers, line_loads=strip, suction={1: 0.0, 2: 0.0})
results = geo.run(geo.Project("strip on silt", mesh=mesh, phases=[initial, loaded, top, whole]))
print("settlement of the strip [mm]")
for phase in (loaded, top, whole):
    print(f"{phase.name:12} {-1e3 * results[phase].displacement[:, 1].min():6.1f}")

# the same loading on a soil put in place without suction
initial_without = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil=layers)
loaded_without = geo.Phase("loading", parent=initial_without, soil=layers, line_loads=strip)
without = geo.run(geo.Project("strip", mesh=mesh, phases=[initial_without, loaded_without]))
print(f"no suction   {-1e3 * without[loaded_without].displacement[:, 1].min():6.1f}")
