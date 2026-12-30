# Strutted wall: ultimate limit states of Eurocode 7 by partial factors.
import math

from grain import geo, geo_design as gd
from grain.units import kPa, kN, MPa, m

# 1. an excavation of 5 m, its wall of 9 m and a strut 1 m deep; a variable surcharge behind it
wall_line = geo.GeometryLine((0, 0), (0, -9), interface_left=True, interface_right=True)
head = geo.GeometryPoint((0, -1))
ground = geo.Geometry(
    [geo.SoilPolygon([(-10, -20), (0, -20), (0, 0), (-10, 0)]),
     geo.SoilPolygon([(0, -20), (25, -20), (25, 0), (0, 0)])],
    lines=[wall_line, geo.GeometryLine((-10, -2), (0, -2)), geo.GeometryLine((-10, -5), (0, -5))], points=[head])
meshed = geo.mesh_geometry(ground, options=geo.MeshOptions(element_type=geo.ElementType.T6))
sand = geo.SoilMaterial("silty sand", gamma_unsat=19 * kN / m**3, E=40 * MPa, nu=0.3,
                        c=5 * kPa, phi=math.radians(32))
sheet_pile = geo.PlateMaterial("sheet piles", EA=3e9, EI=4e7,
                               strength=geo.PlateStrength(Mp=330 * kN, Np_compression=3e6, Np_tension=3e6))
wall = geo.Plate("wall", wall_line, sheet_pile)
contacts = [geo.Interface(side.value, wall_line, side=side, R_inter=0.67) for side in geo.InterfaceSide]
strut = geo.Anchor("strut", head, geo.FixedEnd((-1, 0), 5.0),
                   geo.AnchorMaterial("tube", EA=5e8, spacing=3.0, F_max_compression=500 * kN))

# 2. the serviceability phases, with characteristic values; the surcharge is declared variable
soil = {c.number: sand for c in meshed.partition.clusters}
upper, lower = (meshed.partition.cluster_at((-5, y)).number for y in (-1, -3))
k0 = geo.Phase("K0", kind=geo.PhaseKind.K0_PROCEDURE, soil=soil)
surcharge = geo.LineLoad((1, 0), (8, 0), qy=-20 * kPa, category=geo.LoadCategory.VARIABLE_UNFAVOURABLE)
first_cut = geo.Phase("wall and first cut", parent=k0, soil={n: s for n, s in soil.items() if n != upper},
                      structures=[wall, *contacts], line_loads=[surcharge])
excavation = geo.Phase("excavation", parent=first_cut, soil={n: s for n, s in soil.items() if n not in (upper, lower)},
                       structures=[wall, *contacts, strut], line_loads=[surcharge])

# 3. a design phase per approach, after the serviceability phase
resistances = gd.ResistanceFactors(plate=1.0, anchor=1.1)
approaches = [gd.DesignApproach.eurocode_7(name, resistances=resistances) for name in ("da1_1", "da1_2", "da2")]
design = [a.phase(excavation) for a in approaches]
res = geo.run(geo.Project("strutted excavation", mesh=meshed.mesh, phases=[k0, first_cut, excavation, *design],
                          structures=[wall, *contacts, strut]))

# 4. the ground holds, what about the structures?
for approach, phase in zip(approaches, design):
    print(f"{phase.name:22s} {'verified' if res[phase].completed else 'the ground fails'}")
    for v in approach.structure_checks(res, phase):
        unit, force, value = ("kN m/m", "M", v.M) if v.structure is wall else ("kN", "N", v.N)
        print(f"  {v.structure.name:7s} {force} = {value / kN:6.0f} {unit:7s} E_d/R_d = {v.utilisation:.2f}")
assert all(res[p].completed for p in design)
