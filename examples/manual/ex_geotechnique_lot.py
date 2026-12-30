# Three excavation depths calculated at once: a project and a mesh for each, the heave of the bottom
# compared with its closed form.
from grain import geo, geo_batch
from grain.units import MPa, kN

E, nu, gamma, H_clay = 20 * MPa, 0.3, 18 * kN, 8.0
sand = geo.SoilMaterial("sand", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu, gamma_unsat=gamma)
clay = geo.SoilMaterial("clay", model=geo.SoilModel.LINEAR_ELASTIC, E=E, nu=nu, gamma_unsat=gamma)


def excavate(depth: float) -> geo.Project:
    """A layer of sand of this thickness, dug over the whole width above the clay."""
    mesh = geo.mesh_layered_rectangle((0, 1), (0, H_clay + depth), element_size=1.0,
                                      layer_boundaries=[H_clay])
    k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: clay, 2: sand})
    dug = geo.Phase("excavation", parent=k0, soil={1: clay})
    return geo.Project(f"excavation of {depth:g} m", mesh=mesh, phases=[k0, dug])


depths = [1.0, 2.0, 3.0]
batch = geo_batch.run_batch([excavate(p) for p in depths])
for depth, r in zip(depths, batch):
    assert r.completed and r.results is not None, r.error
    bottom = r.project.mesh.nodes[:, 1] == H_clay
    heave = r.results["excavation"].displacement[bottom, 1].mean()
    expected = gamma * depth * H_clay * (1 + nu) * (1 - 2 * nu) / (E * (1 - nu))
    print(f"{r.project.title}: heave {1e3 * heave:.2f} mm (closed form {1e3 * expected:.2f} mm)")
    assert abs(heave - expected) < 1e-6 * expected
