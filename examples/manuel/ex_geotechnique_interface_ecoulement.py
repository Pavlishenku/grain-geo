# Interfaces et écoulement : une couche captive de 4 m (k = 1e-5 m/s) entre les charges 10 m et
# 8 m, coupée au milieu par une ligne portant des interfaces des deux côtés (un joint). Laissée
# hors de l'écoulement, l'interface est imperméable : aucun débit. Perméable, ses faces partagent
# leurs pressions : le débit de Darcy k Δh / L. Semi-perméable, de conductance c = k_n/t : les
# résistances en série, q = Δh / (L/k + 1/c), et un saut de charge q/c au joint.
from grain import geo

k, c = 1e-5, 2e-5
joint = geo.GeometryLine((2, 0), (2, 2), interface_left=True, interface_right=True)
geometrie = geo.Geometry([geo.SoilPolygon([(0, 0), (4, 0), (4, 2), (0, 2)])], [joint])
maillage = geo.mesh_geometry(geometrie).mesh
sol = {1: geo.FlowMaterial(k_x=k), 2: geo.FlowMaterial(k_x=k)}
charges = [geo.HeadBoundary((0, 0), (0, 2), 10.0), geo.HeadBoundary((4, 0), (4, 2), 8.0)]
cas = [("imperméable", (), 0.0),
       ("perméable", (geo.FlowInterface(joint),), k * 2 / 4),
       ("semi-perméable", (geo.FlowInterface(joint, leakance=c),), 2 / (4 / k + 1 / c))]
for nom, interfaces, attendu in cas:
    r = geo.GroundwaterFlow(maillage, sol, charges, interfaces=interfaces).steady()
    q = r.boundary_outflow((4, 0), (4, 2)) / 2
    print(f"{nom:15s} : q = {q:.6e} m/s par mètre de hauteur (forme fermée {attendu:.6e})")
    assert abs(q - attendu) < 1e-10 * k
print(f"saut de charge au joint semi-perméable : {2 / (4 / k + 1 / c) / c:.4f} m")
