# Saturated sand under a vibrating footing: excess pore pressures and displacements by permeability, compared with
# the two calculations without flow (undrained soil, drained soil).
from grain import geo
from grain import geo_dynamics as gd

L, H, B = 12.0, 6.0, 2.0        # m: width of the model, thickness of sand, width of the footing
Q, FREQUENCY = 20e3, 5.0        # Pa, Hz

mesh = geo.mesh_layered_rectangle((0, L), (0, H), element_size=0.5)
water_table = geo.PhreaticLevel([(0, H)])


def calculate(drainage: geo.Drainage, k: float, flow: bool) -> tuple[float, float]:
    """Largest excess pore pressure 1 m below the footing [kPa], vertical amplitude at its axis [mm]."""
    sand = geo.SoilMaterial("sand", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=17e3, gamma_sat=20e3, E=40e6,
                            nu=0.3, drainage=drainage, k_x=k, k_y=k,
                            rayleigh=gd.RayleighDamping.from_ratios(0.03, 3.0, 0.03, 15.0))
    initial = geo.Phase("initial", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sand}, phreatic_level=water_table)
    footing = geo.LineLoad(((L - B) / 2, H), ((L + B) / 2, H), qy=-Q)
    vibration = geo.Phase(
        "vibration", kind=geo.PhaseKind.DYNAMIC, parent=initial, soil={1: sand}, phreatic_level=water_table,
        dynamics=gd.Dynamics(
            duration=1.0, time_step=0.005, loads=[gd.DynamicLoad(footing, gd.HarmonicSignal(FREQUENCY))],
            boundaries=gd.DynamicBoundaries(x_min=gd.SideBoundary.VISCOUS, x_max=gd.SideBoundary.VISCOUS,
                                            base=gd.ViscousBase()),
            output=gd.DynamicOutput(points=[(L / 2, H)], stress_points=[(L / 2, H - 1)]),
            consolidation=gd.DynamicConsolidation() if flow else None))
    r = geo.run(geo.Project("footing", mesh=mesh, phases=[initial, vibration]))["vibration"].dynamics
    steady = r.times > 1.0 - 1 / FREQUENCY
    u = r.nodes[0].displacement[steady, 1]
    return float(abs(r.stress_points[0].p_excess).max()) / 1e3, float(u.max() - u.min()) / 2 * 1e3


print("k [m/s]      p max [kPa]   amplitude [mm]")
for name, drainage, k, flow in [
        ("undrained", geo.Drainage.UNDRAINED_A, 0.0, False),
        ("1e-06", geo.Drainage.DRAINED, 1e-6, True),
        ("1e-04", geo.Drainage.DRAINED, 1e-4, True),
        ("1e-02", geo.Drainage.DRAINED, 1e-2, True),
        ("drained", geo.Drainage.DRAINED, 0.0, False)]:
    p_max, amplitude = calculate(drainage, k, flow)
    print(f"{name:11s} {p_max:10.2f} {amplitude:14.3f}")
