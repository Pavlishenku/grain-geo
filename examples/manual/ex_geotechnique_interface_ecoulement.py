# Interfaces and flow: a confined layer 4 m long (k = 1e-5 m/s) between the heads 10 m and 8 m,
# cut in its middle by a line carrying interfaces on both sides (a joint). Left out of the flow,
# the interface is impermeable: no discharge. Permeable, its faces share their pressures: Darcy's
# discharge k Δh / L. Semi-permeable, of leakance c = k_n/t: the resistances in series,
# q = Δh / (L/k + 1/c), and a head jump q/c at the joint.
from grain import geo

k, c = 1e-5, 2e-5
joint = geo.GeometryLine((2, 0), (2, 2), interface_left=True, interface_right=True)
geometry = geo.Geometry([geo.SoilPolygon([(0, 0), (4, 0), (4, 2), (0, 2)])], [joint])
mesh = geo.mesh_geometry(geometry).mesh
soil = {1: geo.FlowMaterial(k_x=k), 2: geo.FlowMaterial(k_x=k)}
heads = [geo.HeadBoundary((0, 0), (0, 2), 10.0), geo.HeadBoundary((4, 0), (4, 2), 8.0)]
cases = [("impermeable", (), 0.0),
         ("permeable", (geo.FlowInterface(joint),), k * 2 / 4),
         ("semi-permeable", (geo.FlowInterface(joint, leakance=c),), 2 / (4 / k + 1 / c))]
for name, interfaces, expected in cases:
    r = geo.GroundwaterFlow(mesh, soil, heads, interfaces=interfaces).steady()
    q = r.boundary_outflow((4, 0), (4, 2)) / 2
    print(f"{name:15s}: q = {q:.6e} m/s per metre of height (closed form {expected:.6e})")
    assert abs(q - expected) < 1e-10 * k
print(f"head jump at the semi-permeable joint: {2 / (4 / k + 1 / c) / c:.4f} m")
