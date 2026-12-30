# Export of a load on two layers: files for ParaView, steps of the load included, table read back with the csv module.
import csv
import tempfile

from grain import geo, geo_post

sand = geo.SoilMaterial("sand", E=30e6, nu=0.3, c=2e3, phi=0.6, gamma_unsat=18e3)
silt = geo.SoilMaterial("silt", E=10e6, nu=0.3, c=15e3, phi=0.45, gamma_unsat=17e3)
mesh = geo.mesh_layered_rectangle((0, 12), (0, 6), element_size=1.0, layer_boundaries=[3])
soils = {1: sand, 2: silt}
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soils)
load = geo.Phase("fill", parent=k0, soil=soils, line_loads=[geo.LineLoad((0, 6), (3, 6), qy=-40e3)])
results = geo.run(geo.Project("two layers", mesh=mesh, phases=[k0, load]),
                  options=geo.CalculationOptions(kept_steps=3))
for state in results["fill"].kept_steps:
    print(f"step {state.steps} of {results['fill'].steps}: ΣMstage = {state.sum_m_stage:.2f}, "
          f"largest settlement {-state.displacement[:, 1].min() * 1e3:.2f} mm")

with tempfile.TemporaryDirectory() as folder:
    for file in geo_post.write_paraview(results, f"{folder}/fill"):
        print(file.name)
    table = geo_post.write_csv(results, f"{folder}/fill.csv", phase="fill")
    with table.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

boundary = [row for row in rows if float(row["x [m]"]) == 0 and float(row["y [m]"]) == 3]
for row in boundary:  # two rows at the node on the boundary of the layers, one per soil
    print(f"cluster {row['cluster']}: sxx = {float(row['sxx [Pa]']) / 1e3:.1f} kPa, uy = "
          f"{float(row['displacement_y [m]']) * 1e3:.2f} mm")
