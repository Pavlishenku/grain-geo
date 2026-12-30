# Sable saturé sous une semelle vibrante : surpressions et déplacements selon la perméabilité, comparées
# aux deux calculs sans écoulement (sol non drainé, sol drainé).
from grain import geo
from grain import geo_dynamics as gd

L, H, B = 12.0, 6.0, 2.0        # m : largeur du modèle, épaisseur de sable, largeur de la semelle
Q, FREQUENCE = 20e3, 5.0        # Pa, Hz

maillage = geo.mesh_layered_rectangle((0, L), (0, H), element_size=0.5)
nappe = geo.PhreaticLevel([(0, H)])


def calcul(drainage: geo.Drainage, k: float, ecoulement: bool) -> tuple[float, float]:
    """Plus grande surpression à 1 m sous la semelle [kPa] et amplitude verticale de son axe [mm]."""
    sable = geo.SoilMaterial("sable", model=geo.SoilModel.LINEAR_ELASTIC, gamma_unsat=17e3, gamma_sat=20e3, E=40e6,
                             nu=0.3, drainage=drainage, k_x=k, k_y=k,
                             rayleigh=gd.RayleighDamping.from_ratios(0.03, 3.0, 0.03, 15.0))
    initiale = geo.Phase("initiale", kind=geo.PhaseKind.K0_PROCEDURE, soil={1: sable}, phreatic_level=nappe)
    semelle = geo.LineLoad(((L - B) / 2, H), ((L + B) / 2, H), qy=-Q)
    vibration = geo.Phase(
        "vibration", kind=geo.PhaseKind.DYNAMIC, parent=initiale, soil={1: sable}, phreatic_level=nappe,
        dynamics=gd.Dynamics(
            duration=1.0, time_step=0.005, loads=[gd.DynamicLoad(semelle, gd.HarmonicSignal(FREQUENCE))],
            boundaries=gd.DynamicBoundaries(x_min=gd.SideBoundary.VISCOUS, x_max=gd.SideBoundary.VISCOUS,
                                            base=gd.ViscousBase()),
            output=gd.DynamicOutput(points=[(L / 2, H)], stress_points=[(L / 2, H - 1)]),
            consolidation=gd.DynamicConsolidation() if ecoulement else None))
    r = geo.run(geo.Project("semelle", mesh=maillage, phases=[initiale, vibration]))["vibration"].dynamics
    regime = r.times > 1.0 - 1 / FREQUENCE
    u = r.nodes[0].displacement[regime, 1]
    return float(abs(r.stress_points[0].p_excess).max()) / 1e3, float(u.max() - u.min()) / 2 * 1e3


print("k [m/s]      p max [kPa]   amplitude [mm]")
for nom, drainage, k, ecoulement in [
        ("non drainé", geo.Drainage.UNDRAINED_A, 0.0, False),
        ("1e-06", geo.Drainage.DRAINED, 1e-6, True),
        ("1e-04", geo.Drainage.DRAINED, 1e-4, True),
        ("1e-02", geo.Drainage.DRAINED, 1e-2, True),
        ("drainé", geo.Drainage.DRAINED, 0.0, False)]:
    p_max, amplitude = calcul(drainage, k, ecoulement)
    print(f"{nom:11s} {p_max:10.2f} {amplitude:14.3f}")
