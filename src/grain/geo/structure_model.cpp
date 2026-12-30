#include "grain/geo/structure_model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>

#include "grain/core.h"
#include "grain/geo/initial_stress.h"
#include "grain/geo/soil_point.h"
#include "grain/geo/structure_validation.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

namespace {

constexpr double kInterfacePoisson = 0.45;
constexpr double kPlateShearCorrection = 5.0 / 6.0;
constexpr double kAxisTolerance = 1e-9;
constexpr double kEmbeddedHeadTolerance = 1e-9;

void require_valid(bool ok, const std::string& msg) {
  if (!ok) throw Error("projet géotechnique : " + msg);
}

int order_of(const Mesh& mesh) { return triangle_element(mesh.element_type).order; }

const Point2& position(const Mesh& mesh, int node) { return mesh.nodes[static_cast<std::size_t>(node)]; }

std::vector<Point2> positions(const Mesh& mesh, const std::vector<int>& nodes) {
  std::vector<Point2> out;
  for (int n : nodes) out.push_back(position(mesh, n));
  return out;
}

double cross(const Point2& a, const Point2& b, const Point2& p) { return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x); }

Point2 corner_centroid(const Mesh& mesh, const std::vector<int>& element) {
  Point2 c{0, 0};
  for (int k = 0; k < 3; ++k) {
    c.x += position(mesh, element[static_cast<std::size_t>(k)]).x / 3;
    c.y += position(mesh, element[static_cast<std::size_t>(k)]).y / 3;
  }
  return c;
}

bool flag(const std::vector<bool>& flags, std::size_t i) { return i < flags.size() && flags[i]; }

std::vector<int> node_dofs(const std::vector<int>& nodes, int per_node) {
  std::vector<int> dofs;
  for (int n : nodes)
    for (int k = 0; k < per_node; ++k) dofs.push_back(node_dof(n, k));
  return dofs;
}

Eigen::VectorXd gather(const Eigen::VectorXd& u, const std::vector<int>& dofs) {
  Eigen::VectorXd ue(static_cast<Eigen::Index>(dofs.size()));
  for (std::size_t i = 0; i < dofs.size(); ++i) ue(static_cast<Eigen::Index>(i)) = u(dofs[i]);
  return ue;
}

void scatter_add(Eigen::VectorXd& f, const std::vector<int>& dofs, const Eigen::VectorXd& fe) {
  for (std::size_t i = 0; i < dofs.size(); ++i) f(dofs[i]) += fe(static_cast<Eigen::Index>(i));
}

Eigen::Matrix<double, 2, 4> interface_jump_matrix(const InterfaceElement& el, const InterfacePair& pair) {
  const Point2 &s = pair.s, &n = pair.n;
  const double k = el.side;
  Eigen::Matrix<double, 2, 4> B;
  B << -k * n.x, -k * n.y, k * n.x, k * n.y, -s.x, -s.y, s.x, s.y;
  return B;
}

InterfaceLaw interface_law(const InterfaceElement& el, const InterfacePair& pair, double msf) {
  const double m = el.reduced ? msf : 1.0;
  InterfaceLaw law;
  law.k_n = el.k_n, law.k_s = el.k_s;
  law.plastic = pair.strength.plastic;
  law.c = pair.strength.c / m;
  law.tan_phi = pair.strength.tan_phi / m;
  law.tan_psi = std::tan(std::min(pair.strength.psi, std::atan(law.tan_phi)));
  law.sigma_t = pair.strength.sigma_t / m;
  law.residual = pair.strength.residual;
  law.gap_closure = pair.strength.gap_closure;
  return law;
}

Eigen::VectorXd anchor_strain_vector(const AnchorElement& a) {
  Eigen::VectorXd B(static_cast<Eigen::Index>(a.dofs.size()));
  B(0) = -a.axis.x, B(1) = -a.axis.y;
  if (a.dofs.size() == 4) B(2) = a.axis.x, B(3) = a.axis.y;
  return B;
}

bool has_edges(const StructureMesh& sm, int line) {
  return line >= 0 && static_cast<std::size_t>(line) < sm.edges_of_line.size() &&
         !sm.edges_of_line[static_cast<std::size_t>(line)].empty();
}

bool valid_point(const Mesh& mesh, int point) {
  return point >= 0 && static_cast<std::size_t>(point) < mesh.point_nodes.size() &&
         mesh.point_nodes[static_cast<std::size_t>(point)] >= 0;
}

template <class T>
bool valid_index(int i, const std::vector<T>& v) {
  return i >= 0 && static_cast<std::size_t>(i) < v.size();
}

void validate_materials(const Structures& s) {
  const auto each = [](const auto& materials, const char* kind) {
    for (std::size_t i = 0; i < materials.size(); ++i)
      validate_structure_material(materials[i], "projet géotechnique : matériau " + std::string(kind) + " " + std::to_string(i) + " (" + materials[i].name + ")");
  };
  each(s.plate_materials, "de plaque");
  each(s.geogrid_materials, "de géogrille");
  each(s.anchor_materials, "d'ancrage");
  each(s.embedded_materials, "de pieu ancré");
}

void validate_embedded(const Project& p) {
  const Structures& s = p.structures;
  for (std::size_t i = 0; i < s.embedded_beams.size(); ++i) {
    const EmbeddedBeam& b = s.embedded_beams[i];
    const std::string who = "pieu ancré " + std::to_string(i) + " (" + b.name + ")";
    require_valid(valid_index(b.material, s.embedded_materials), who + " : matériau inexistant");
    const double L = std::hypot(b.foot.x - b.head.x, b.foot.y - b.head.y);
    require_valid(std::isfinite(L) && L > 0, who + " : tête et pied confondus ou non finis");
    if (b.head_point) {
      require_valid(valid_point(p.mesh, *b.head_point), who + " : point de tête inexistant ou hors du sol");
      const Point2& x = position(p.mesh, p.mesh.point_nodes[static_cast<std::size_t>(*b.head_point)]);
      require_valid(std::hypot(x.x - b.head.x, x.y - b.head.y) <= kEmbeddedHeadTolerance * L,
                    who + " : le point de tête n'est pas à la tête du pieu");
    }
  }
}

bool doubled_side(const Mesh& mesh, const StructureMesh& sm, int line, Interface::Side side) {
  for (int e : sm.edges_of_line[static_cast<std::size_t>(line)]) {
    const Mesh::LineEdge& le = mesh.line_edges[static_cast<std::size_t>(e)];
    if ((side == Interface::Side::Left ? le.left : le.right) != le.nodes) return true;
  }
  return false;
}

void validate_line_objects(const Project& p, const StructureMesh& sm) {
  const Structures& s = p.structures;
  for (std::size_t i = 0; i < s.plates.size(); ++i) {
    const std::string who = "plaque " + std::to_string(i) + " (" + s.plates[i].name + ")";
    require_valid(valid_index(s.plates[i].material, s.plate_materials), who + " : matériau inexistant");
    require_valid(has_edges(sm, s.plates[i].line), who + " : ligne sans arête dans le maillage");
    for (const auto& [hinge, end] : {std::pair{&s.plates[i].hinge_a, "a"}, std::pair{&s.plates[i].hinge_b, "b"}}) {
      if (!*hinge) continue;
      const PlateConnection& c = **hinge;
      require_valid(c.k_phi >= 0 && std::isfinite(c.k_phi),
                    who + " : raideur rotationnelle k_phi de la rotule " + end + " négative ou non finie");
      require_valid(c.M_max > 0, who + " : moment maximal M_max de la rotule " + end + " <= 0");
    }
    if (s.plates[i].prevent_punching) {
      const auto& edges = sm.edges_of_line[static_cast<std::size_t>(s.plates[i].line)];
      const Point2 a = position(p.mesh, p.mesh.line_edges[static_cast<std::size_t>(edges.front())].nodes.front());
      const Point2 b = position(p.mesh, p.mesh.line_edges[static_cast<std::size_t>(edges.back())].nodes.back());
      require_valid(std::fabs(a.y - b.y) > kAxisTolerance * std::hypot(b.x - a.x, b.y - a.y),
                    who + " : poinçonnement empêché sur une plaque horizontale, sans extrémité inférieure");
    }
  }
  for (std::size_t i = 0; i < s.geogrids.size(); ++i) {
    const std::string who = "géogrille " + std::to_string(i) + " (" + s.geogrids[i].name + ")";
    require_valid(valid_index(s.geogrids[i].material, s.geogrid_materials), who + " : matériau inexistant");
    require_valid(has_edges(sm, s.geogrids[i].line), who + " : ligne sans arête dans le maillage");
  }
  for (std::size_t i = 0; i < s.interfaces.size(); ++i) {
    const Interface& it = s.interfaces[i];
    const std::string who = "interface " + std::to_string(i) + " (" + it.name + ")";
    require_valid(has_edges(sm, it.line), who + " : ligne sans arête dans le maillage");
    require_valid(doubled_side(p.mesh, sm, it.line, it.side),
                  who + " : la ligne n'a pas de nœuds dédoublés de ce côté (interface_left / interface_right de la géométrie)");
    require_valid(it.R_inter > 0 && it.R_inter <= 1, who + " : R_inter hors de ]0, 1]");
    require_valid(!it.R_inter_res || (*it.R_inter_res > 0 && *it.R_inter_res <= 1), who + " : R_inter,res hors de ]0, 1]");
    require_valid(it.delta_v > 0 && std::isfinite(it.delta_v), who + " : facteur d'épaisseur virtuelle delta_v <= 0");
    require_valid(!it.material || valid_index(*it.material, p.materials), who + " : matériau inexistant");
  }
}

bool valid_spring_stiffness(std::initializer_list<double> k) {
  bool some = false;
  for (double v : k) {
    if (!(v >= 0 && std::isfinite(v))) return false;
    some = some || v > 0;
  }
  return some;
}

void validate_springs(const Project& p, const StructureMesh& sm) {
  const Structures& s = p.structures;
  for (std::size_t i = 0; i < s.point_springs.size(); ++i) {
    const PointSpring& o = s.point_springs[i];
    const std::string who = "ressort ponctuel " + std::to_string(i) + " (" + o.name + ")";
    require_valid(valid_point(p.mesh, o.point), who + " : point inexistant ou hors du sol");
    require_valid(valid_spring_stiffness({o.k_x, o.k_y, o.k_phi}), who + " : raideurs finies, >= 0 et non toutes nulles");
  }
  for (std::size_t i = 0; i < s.line_springs.size(); ++i) {
    const LineSpring& o = s.line_springs[i];
    const std::string who = "ressort linéique " + std::to_string(i) + " (" + o.name + ")";
    require_valid(has_edges(sm, o.line), who + " : ligne sans arête dans le maillage");
    require_valid(valid_spring_stiffness({o.k_s, o.k_n}), who + " : raideurs finies, >= 0 et non toutes nulles");
  }
}

void validate_anchors(const Project& p) {
  const Structures& s = p.structures;
  for (std::size_t i = 0; i < s.anchors.size(); ++i) {
    const Anchor& a = s.anchors[i];
    const std::string who = "ancrage " + std::to_string(i) + " (" + a.name + ")";
    require_valid(valid_index(a.material, s.anchor_materials), who + " : matériau inexistant");
    require_valid(valid_point(p.mesh, a.point_a), who + " : point a inexistant ou hors du sol");
    if (a.embedded_b) {
      require_valid(!a.point_b, who + " : point b et pieu ancré donnés ensemble (une seule extrémité b)");
      require_valid(valid_index(*a.embedded_b, s.embedded_beams), who + " : pieu ancré inexistant");
      const Point2& xa = position(p.mesh, p.mesh.point_nodes[static_cast<std::size_t>(a.point_a)]);
      const Point2& xb = s.embedded_beams[static_cast<std::size_t>(*a.embedded_b)].head;
      require_valid(std::hypot(xb.x - xa.x, xb.y - xa.y) > 0, who + " : extrémités confondues");
    } else if (a.point_b) {
      require_valid(valid_point(p.mesh, *a.point_b), who + " : point b inexistant ou hors du sol");
      const Point2& xa = position(p.mesh, p.mesh.point_nodes[static_cast<std::size_t>(a.point_a)]);
      const Point2& xb = position(p.mesh, p.mesh.point_nodes[static_cast<std::size_t>(*a.point_b)]);
      require_valid(std::hypot(xb.x - xa.x, xb.y - xa.y) > 0, who + " : extrémités confondues");
    } else {
      require_valid(std::hypot(a.direction.x, a.direction.y) > 0, who + " : direction nulle");
      require_valid(a.L_eq > 0 && std::isfinite(a.L_eq), who + " : longueur équivalente L_eq <= 0");
    }
  }
}

bool same_point_loads(const std::vector<PointLoad>& a, const std::vector<PointLoad>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                    [](const PointLoad& p, const PointLoad& q) { return p.point == q.point && p.Fx == q.Fx && p.Fy == q.Fy; });
}

bool same_prescribed(const std::vector<PrescribedDisplacement>& a, const std::vector<PrescribedDisplacement>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const PrescribedDisplacement& p, const PrescribedDisplacement& q) {
    return p.line == q.line && p.ux == q.ux && p.uy == q.uy && p.rotation == q.rotation;
  });
}

void validate_activity_sizes(const Project& p, const Phase& ph, const std::string& who) {
  const Structures& s = p.structures;
  auto sized = [](const auto& v, std::size_t n) { return v.empty() || v.size() == n; };
  require_valid(sized(ph.plate_active, s.plates.size()), who + " : plate_active n'a pas un terme par plaque");
  require_valid(sized(ph.geogrid_active, s.geogrids.size()), who + " : geogrid_active n'a pas un terme par géogrille");
  require_valid(sized(ph.interface_active, s.interfaces.size()), who + " : interface_active n'a pas un terme par interface");
  require_valid(sized(ph.interface_material, s.interfaces.size()), who + " : interface_material n'a pas un terme par interface");
  require_valid(std::all_of(ph.interface_material.begin(), ph.interface_material.end(),
                            [&](int m) { return m == -1 || valid_index(m, p.materials); }),
                who + " : interface_material désigne un matériau inexistant");
  require_valid(sized(ph.anchor_active, s.anchors.size()), who + " : anchor_active n'a pas un terme par ancrage");
  require_valid(sized(ph.anchor_prestress, s.anchors.size()), who + " : anchor_prestress n'a pas un terme par ancrage");
  require_valid(sized(ph.cable_prestress, s.embedded_beams.size()), who + " : cable_prestress n'a pas un terme par pieu ancré");
  require_valid(sized(ph.embedded_active, s.embedded_beams.size()), who + " : embedded_active n'a pas un terme par pieu ancré");
  require_valid(sized(ph.point_spring_active, s.point_springs.size()),
                who + " : point_spring_active n'a pas un terme par ressort ponctuel");
  require_valid(sized(ph.line_spring_active, s.line_springs.size()),
                who + " : line_spring_active n'a pas un terme par ressort linéique");
  for (std::size_t i = 0; i < s.anchors.size(); ++i)
    if (flag(ph.anchor_active, i) && s.anchors[i].embedded_b)
      require_valid(flag(ph.embedded_active, static_cast<std::size_t>(*s.anchors[i].embedded_b)),
                    who + " : ancrage " + std::to_string(i) + " (" + s.anchors[i].name + ") actif sur un scellement inactif");
}

void validate_loads_and_prestress(const Project& p, const StructureMesh& sm, const Phase& ph, const std::string& who) {
  const Structures& s = p.structures;
  for (const PointLoad& f : ph.point_loads) {
    require_valid(valid_point(p.mesh, f.point), who + " : charge ponctuelle sur un point inexistant ou hors du sol");
    require_valid(std::isfinite(f.Fx) && std::isfinite(f.Fy), who + " : charge ponctuelle non finie");
  }
  for (const PrescribedDisplacement& d : ph.prescribed_displacements) {
    require_valid(has_edges(sm, d.line), who + " : déplacement imposé sur une ligne sans arête dans le maillage");
    require_valid(d.ux || d.uy || d.rotation, who + " : déplacement imposé sans composante");
    require_valid((!d.ux || std::isfinite(*d.ux)) && (!d.uy || std::isfinite(*d.uy)) &&
                      (!d.rotation || std::isfinite(*d.rotation)),
                  who + " : déplacement imposé non fini");
    if (d.rotation) {
      bool plate = false;
      for (std::size_t i = 0; i < s.plates.size(); ++i) plate = plate || (s.plates[i].line == d.line && flag(ph.plate_active, i));
      require_valid(plate, who + " : rotation imposée sur une ligne sans plaque active dans la phase");
    }
  }
  for (std::size_t i = 0; i < ph.cable_prestress.size(); ++i) {
    const double P0 = ph.cable_prestress[i];
    if (P0 == 0) continue;
    const std::string c = who + " : précontrainte du câble " + std::to_string(i) + " (" + s.embedded_beams[i].name + ")";
    const EmbeddedBeamMaterial& m = s.embedded_materials[static_cast<std::size_t>(s.embedded_beams[i].material)];
    require_valid(m.behaviour == EmbeddedBeamMaterial::Behaviour::Cable, c + " : ce n'est pas un câble");
    require_valid(flag(ph.embedded_active, i), c + " inactif");
    require_valid(P0 > 0 && P0 <= m.N_max_t, c + " hors de ]0, N_max,t]");
  }
  for (std::size_t i = 0; i < ph.anchor_prestress.size(); ++i) {
    if (!ph.anchor_prestress[i]) continue;
    const AnchorMaterial& m = s.anchor_materials[static_cast<std::size_t>(s.anchors[i].material)];
    const double P0 = *ph.anchor_prestress[i];
    const std::string a = "ancrage " + std::to_string(i) + " (" + s.anchors[i].name + ")";
    require_valid(flag(ph.anchor_active, i), who + " : précontrainte de l'" + a + " inactif");
    require_valid(P0 <= m.F_max_t && P0 >= -m.F_max_c, who + " : précontrainte de l'" + a + " hors de [-F_max,c, F_max,t]");
    require_valid(m.table.empty(), who + " : précontrainte de l'" + a + " de loi tabulée F(ΔL)");
  }
}

void validate_kept_structures(const Phase& ph, const Phase& parent, const std::string& who) {
  const std::string keeps = who + keeping_subject(ph.type);
  auto kept = [](const std::vector<bool>& a, const std::vector<bool>& b) { return a.empty() || a == b; };
  require_valid(kept(ph.plate_active, parent.plate_active) && kept(ph.geogrid_active, parent.geogrid_active) &&
                    kept(ph.interface_active, parent.interface_active) && kept(ph.anchor_active, parent.anchor_active) &&
                    kept(ph.embedded_active, parent.embedded_active) &&
                    kept(ph.point_spring_active, parent.point_spring_active) &&
                    kept(ph.line_spring_active, parent.line_spring_active) &&
                    (ph.interface_material.empty() || ph.interface_material == parent.interface_material),
                keeps + "les structures de sa phase parente");
  require_valid(ph.point_loads.empty() || same_point_loads(ph.point_loads, parent.point_loads),
                keeps + "les charges ponctuelles de sa phase parente");
  require_valid(ph.prescribed_displacements.empty() || same_prescribed(ph.prescribed_displacements, parent.prescribed_displacements),
                keeps + "les déplacements imposés de sa phase parente");
  require_valid(std::none_of(ph.anchor_prestress.begin(), ph.anchor_prestress.end(), [](const auto& v) { return v.has_value(); }),
                who + " : pas de précontrainte dans une phase de sécurité, modale ou thermique");
}

}

std::string keeping_subject(Phase::Type t) {
  return t == Phase::Type::Modal     ? " : l'analyse modale garde "
         : t == Phase::Type::Thermal ? " : la phase thermique garde "
                                     : " : la phase de sécurité garde ";
}

int hinge_count(const Structures& s) {
  int n = 0;
  for (const Plate& pl : s.plates) n += static_cast<int>(pl.hinge_a.has_value()) + static_cast<int>(pl.hinge_b.has_value());
  return n;
}

std::vector<std::array<int, 2>> hinge_numbers(const Structures& s) {
  std::vector<std::array<int, 2>> out(s.plates.size(), {-1, -1});
  int next = 0;
  for (std::size_t i = 0; i < s.plates.size(); ++i) {
    if (s.plates[i].hinge_a) out[i][0] = next++;
    if (s.plates[i].hinge_b) out[i][1] = next++;
  }
  return out;
}

std::size_t dof_count(const Project& p, const StructureMesh& sm) {
  return kNodeDofs * (p.mesh.nodes.size() + static_cast<std::size_t>(embedded_node_count(sm.embedded))) +
         static_cast<std::size_t>(hinge_count(p.structures));
}

namespace {

PlateSection plate_section(const PlateMaterial& m) {
  PlateSection s;
  s.EA = m.EA, s.EI = m.EI;
  s.kGA = kPlateShearCorrection * m.EA / (2 * (1 + m.nu));
  s.elastoplastic = m.elastoplastic;
  s.Np_c = m.Np_c, s.Np_t = m.Np_t, s.Mp = m.Mp;
  s.elliptic = m.interaction == PlateInteraction::Ellipse;
  s.EA2 = m.EA2.value_or(m.EA), s.nu = m.nu;
  return s;
}

double radius_at(const std::vector<double>& node_r, const LinePoint& g) {
  double r = 0;
  for (std::size_t j = 0; j < node_r.size(); ++j) r += g.N(static_cast<Eigen::Index>(j)) * node_r[j];
  return r;
}

std::vector<double> axisymmetric_radii(const Project& p, const std::vector<int>& nodes, std::vector<LinePoint>& points) {
  if (!p.axisymmetric) return {};
  std::vector<double> r;
  for (int n : nodes) r.push_back(p.mesh.nodes[static_cast<std::size_t>(n)].x);
  for (LinePoint& g : points) g.weight *= radius_at(r, g);
  return r;
}

HingeElement hinge_element(const Mesh& mesh, int hinge, int plate, int end, int node, const PlateConnection& c) {
  HingeElement h;
  h.hinge = hinge, h.plate = plate, h.end = end, h.node = node;
  h.dofs = {hinge_dof(mesh, hinge), node_dof(node, 2)};
  h.law.k = c.k_phi;
  h.law.N_min = h.law.N_res_min = -c.M_max, h.law.N_max = h.law.N_res_max = c.M_max;
  h.spring = c.k_phi > 0;
  return h;
}

std::optional<std::array<std::vector<int>, 2>> soil_faces(const Mesh& mesh, const StructureMesh& sm, int edge,
                                                          const std::vector<bool>& active) {
  for (int element : sm.side_element[static_cast<std::size_t>(edge)])
    if (element < 0 || !active[static_cast<std::size_t>(element)]) return std::nullopt;
  const Mesh::LineEdge& le = mesh.line_edges[static_cast<std::size_t>(edge)];
  return std::array<std::vector<int>, 2>{le.left, le.right};
}

void add_plates(const Project& p, const Phase& ph, const StructureMesh& sm, const SoilView& soil, StructureSetup& out) {
  const Structures& s = p.structures;
  const int P = order_of(p.mesh);
  const std::vector<std::array<int, 2>> hinges = hinge_numbers(s);
  for (std::size_t i = 0; i < s.plates.size(); ++i) {
    if (!flag(ph.plate_active, i)) continue;
    const Plate& plate = s.plates[i];
    const PlateMaterial& m = s.plate_materials[static_cast<std::size_t>(plate.material)];
    const auto& edges = sm.edges_of_line[static_cast<std::size_t>(plate.line)];
    for (std::size_t k = 0; k < edges.size(); ++k) {
      const Mesh::LineEdge& le = p.mesh.line_edges[static_cast<std::size_t>(edges[k])];
      PlateElement el;
      el.plate = static_cast<int>(i), el.edge = static_cast<int>(k);
      el.nodes = le.nodes;
      el.dofs = node_dofs(le.nodes, kNodeDofs);
      el.x = positions(p.mesh, le.nodes);
      el.points = line_points(el.x, P);
      el.node_r = axisymmetric_radii(p, el.nodes, el.points);
      el.section = plate_section(m);
      el.w = m.w;
      el.expansion = plate_expansion(m);
      el.faces = soil_faces(p.mesh, sm, edges[k], soil.active);
      el.rayleigh = m.rayleigh;
      const std::size_t last = le.nodes.size() - 1;
      const bool hinged_a = k == 0 && plate.hinge_a, hinged_b = k + 1 == edges.size() && plate.hinge_b;
      if (hinged_a) el.dofs[2] = hinge_dof(p.mesh, hinges[i][0]);
      if (hinged_b) el.dofs[kNodeDofs * last + 2] = hinge_dof(p.mesh, hinges[i][1]);
      for (std::size_t j = 0; j < le.nodes.size(); ++j) {
        const auto n = static_cast<std::size_t>(le.nodes[j]);
        out.node_active[n] = true;
        if (!(hinged_a && j == 0) && !(hinged_b && j == last)) out.rotation_free[n] = true;
      }
      out.plates.push_back(std::move(el));
    }
    const int node_a = p.mesh.line_edges[static_cast<std::size_t>(edges.front())].nodes.front();
    const int node_b = p.mesh.line_edges[static_cast<std::size_t>(edges.back())].nodes.back();
    if (plate.hinge_a) out.hinges.push_back(hinge_element(p.mesh, hinges[i][0], static_cast<int>(i), 0, node_a, *plate.hinge_a));
    if (plate.hinge_b) out.hinges.push_back(hinge_element(p.mesh, hinges[i][1], static_cast<int>(i), 1, node_b, *plate.hinge_b));
  }
  for (const HingeElement& h : out.hinges)
    if (h.spring) out.rotation_free[static_cast<std::size_t>(h.node)] = true;
}

void add_geogrids(const Project& p, const Phase& ph, const StructureMesh& sm, StructureSetup& out) {
  const Structures& s = p.structures;
  const int P = order_of(p.mesh);
  for (std::size_t i = 0; i < s.geogrids.size(); ++i) {
    if (!flag(ph.geogrid_active, i)) continue;
    const GeogridMaterial& m = s.geogrid_materials[static_cast<std::size_t>(s.geogrids[i].material)];
    const auto& edges = sm.edges_of_line[static_cast<std::size_t>(s.geogrids[i].line)];
    for (std::size_t k = 0; k < edges.size(); ++k) {
      const Mesh::LineEdge& le = p.mesh.line_edges[static_cast<std::size_t>(edges[k])];
      GeogridElement el;
      el.geogrid = static_cast<int>(i), el.edge = static_cast<int>(k);
      el.nodes = le.nodes;
      el.dofs = node_dofs(le.nodes, 2);
      el.x = positions(p.mesh, le.nodes);
      el.points = line_points(el.x, P);
      el.EA = m.EA, el.Np = m.Np;
      el.expansion = {m.expansion, 0};
      out.geogrids.push_back(std::move(el));
    }
  }
}

int interface_material(const Project& p, const Phase& construction, std::size_t i) {
  const int in_phase = i < construction.interface_material.size() ? construction.interface_material[i] : -1;
  return in_phase >= 0 ? in_phase : p.structures.interfaces[i].material.value_or(-1);
}

InterfaceElement interface_element(const Project& p, const Phase& phase, const StructureMesh& sm, const SoilView& soil,
                                   std::size_t i, int own_material, int edge_index, int soil_element) {
  const Interface& it = p.structures.interfaces[i];
  const Mesh::LineEdge& le = p.mesh.line_edges[static_cast<std::size_t>(edge_index)];
  const SoilMaterial& side_soil = *soil.material[static_cast<std::size_t>(soil_element)];
  const SoilMaterial& m = own_material >= 0 ? p.materials[static_cast<std::size_t>(own_material)] : side_soil;
  const bool safety = phase.type == Phase::Type::Safety;
  const double R = it.R_inter, R_strength = safety && it.R_inter_res ? *it.R_inter_res : it.R_inter;
  InterfaceElement el;
  el.interface = static_cast<int>(i);
  el.soil_element = soil_element;
  el.side = it.side == Interface::Side::Left ? 1.0 : -1.0;
  const std::vector<Point2> x = positions(p.mesh, le.nodes);
  el.reduced = soil.reduced[static_cast<std::size_t>(soil_element)];
  const PointModel stiffness = point_model(m, position(p.mesh, le.nodes.front()).y, {});
  require_valid(!stiffness.cam_clay, "interface " + std::to_string(i) +
                                         " : la raideur d'une interface sur un Cam-Clay modifié n'est pas programmée "
                                         "(lui donner un matériau propre)");
  require_valid(!stiffness.casm, "interface " + std::to_string(i) +
                                     " : la raideur d'une interface sur un CASM n'est pas programmée (lui donner un matériau propre)");
  require_valid(!stiffness.barcelona, "interface " + std::to_string(i) +
                                          " : la raideur d'une interface sur un modèle de Barcelone n'est pas programmée "
                                          "(lui donner un matériau propre)");
  require_valid(!stiffness.sekiguchi_ohta, "interface " + std::to_string(i) +
                                               " : la raideur d'une interface sur un Sekiguchi-Ohta n'est pas programmée "
                                               "(lui donner un matériau propre)");
  require_valid(!starts_from_stress_in_place(m), "interface " + std::to_string(i) + " : la raideur d'une interface sur un " +
                                                     sand_law_soil(m) + " n'est pas programmée (lui donner un matériau propre)");
  require_valid(!is_user_defined(m), "interface " + std::to_string(i) +
                                         " : une interface sur une loi de l'utilisateur n'a pas de résistance connue "
                                         "(lui donner un matériau propre)");
  require_valid(!is_concrete(m), "interface " + std::to_string(i) +
                                     " : une interface sur un béton n'a pas de résistance propre (lui donner un matériau)");
  require_valid(!stiffness.hoek_brown, "interface " + std::to_string(i) +
                                           " : la résistance d'une interface sur un Hoek-Brown n'est pas programmée "
                                           "(lui donner un matériau propre)");
  require_valid(!m.shansep, "interface " + std::to_string(i) +
                                " : la résistance d'une interface sur un sol à résistance SHANSEP n'est pas programmée "
                                "(lui donner un matériau propre)");
  require_valid(!stiffness.ngi_adp, "interface " + std::to_string(i) +
                                        " : la résistance d'une interface sur un NGI-ADP n'est pas programmée "
                                        "(lui donner un matériau propre)");
  require_valid(!stiffness.anisotropic, "interface " + std::to_string(i) +
                                            " : l'interface sur un sol d'élasticité anisotrope ou une roche à joints "
                                            "n'est pas programmée (lui donner un matériau propre)");
  require_valid(!stiffness.soft_soil, "interface " + std::to_string(i) +
                                          " : la raideur d'une interface sur un Soft Soil n'est pas programmée (lui "
                                          "donner un matériau propre)");
  const double G_i = R * R * stiffness.E / (2 * (1 + stiffness.nu));
  const double E_oed_i = 2 * G_i * (1 - kInterfacePoisson) / (1 - 2 * kInterfacePoisson);
  const double t_v = it.delta_v * sm.mean_element_size;
  el.k_n = E_oed_i / t_v, el.k_s = G_i / t_v;
  const std::vector<double> weights = newton_cotes_weights(order_of(p.mesh));
  const std::vector<int>& side_nodes = it.side == Interface::Side::Left ? le.left : le.right;
  for (std::size_t j = 0; j < le.nodes.size(); ++j) {
    InterfacePair pair;
    pair.dofs = {node_dof(le.nodes[j], 0), node_dof(le.nodes[j], 1), node_dof(side_nodes[j], 0), node_dof(side_nodes[j], 1)};
    const LinePoint at = line_point(x, -1 + 2.0 * static_cast<double>(j) / order_of(p.mesh), weights[j]);
    pair.weight = at.weight, pair.s = at.s, pair.n = at.n;
    pair.x = pair.at = position(p.mesh, le.nodes[j]);
    pair.p_w = carries_pore_pressure(side_soil) ? soil.water.pressure(pair.x) : 0.0;
    const PointModel pm = point_model(m, pair.x.y, {});
    pair.strength.plastic = pm.plastic;
    pair.strength.c = R_strength * pm.strength.c;
    pair.strength.tan_phi = R_strength * std::tan(pm.strength.phi);
    pair.strength.psi = R_strength < 1 ? 0.0 : pm.strength.psi;
    pair.strength.sigma_t = R_strength * pm.strength.tensile_strength;
    if (!safety && it.R_inter_res) pair.strength.residual = *it.R_inter_res / it.R_inter;
    pair.strength.gap_closure = it.gap_closure;
    el.pairs.push_back(pair);
  }
  return el;
}

void add_interfaces(const Project& p, const Phase& phase, const Phase& ph, const StructureMesh& sm, const SoilView& soil,
                    StructureSetup& out) {
  const Structures& s = p.structures;
  std::set<std::pair<int, int>> covered;
  for (std::size_t i = 0; i < s.interfaces.size(); ++i) {
    if (!flag(ph.interface_active, i)) continue;
    const Interface& it = s.interfaces[i];
    const int side = it.side == Interface::Side::Left ? 0 : 1;
    const auto& edges = sm.edges_of_line[static_cast<std::size_t>(it.line)];
    for (std::size_t k = 0; k < edges.size(); ++k) {
      const int e = sm.side_element[static_cast<std::size_t>(edges[k])][static_cast<std::size_t>(side)];
      if (e < 0 || !soil.active[static_cast<std::size_t>(e)]) continue;
      InterfaceElement el = interface_element(p, phase, sm, soil, i, interface_material(p, ph, i), edges[k], e);
      el.edge = static_cast<int>(k);
      for (const InterfacePair& pair : el.pairs)
        for (int d : {pair.dofs[0], pair.dofs[2]}) out.node_active[static_cast<std::size_t>(d / kNodeDofs)] = true;
      covered.insert({edges[k], side});
      out.interfaces.push_back(std::move(el));
    }
  }
  for (std::size_t e = 0; e < p.mesh.line_edges.size(); ++e) {
    const Mesh::LineEdge& le = p.mesh.line_edges[e];
    for (int side = 0; side < 2; ++side) {
      if (covered.count({static_cast<int>(e), side})) continue;
      const std::vector<int>& nodes = side == 0 ? le.left : le.right;
      for (std::size_t j = 0; j < nodes.size(); ++j)
        if (nodes[j] != le.nodes[j]) out.ties.push_back({le.nodes[j], nodes[j]});
    }
  }
}

void add_anchors(const Project& p, const Phase& phase, const Phase& ph, const StructureMesh& sm, StructureSetup& out) {
  const Structures& s = p.structures;
  for (std::size_t i = 0; i < s.anchors.size(); ++i) {
    if (!flag(ph.anchor_active, i)) continue;
    const Anchor& a = s.anchors[i];
    const AnchorMaterial& m = s.anchor_materials[static_cast<std::size_t>(a.material)];
    AnchorElement el;
    el.anchor = static_cast<int>(i);
    const int na = p.mesh.point_nodes[static_cast<std::size_t>(a.point_a)];
    el.dofs = {node_dof(na, 0), node_dof(na, 1)};
    double length = a.L_eq;
    if (a.embedded_b) {
      const auto b = static_cast<std::size_t>(*a.embedded_b);
      const Point2 &xa = position(p.mesh, na), &xb = p.structures.embedded_beams[b].head;
      length = std::hypot(xb.x - xa.x, xb.y - xa.y);
      el.axis = {(xb.x - xa.x) / length, (xb.y - xa.y) / length};
      const int head = sm.embedded[b].first_node;
      el.dofs.push_back(embedded_dof(p.mesh, sm, head, 0)), el.dofs.push_back(embedded_dof(p.mesh, sm, head, 1));
    } else if (a.point_b) {
      const int nb = p.mesh.point_nodes[static_cast<std::size_t>(*a.point_b)];
      const Point2 &xa = position(p.mesh, na), &xb = position(p.mesh, nb);
      length = std::hypot(xb.x - xa.x, xb.y - xa.y);
      el.axis = {(xb.x - xa.x) / length, (xb.y - xa.y) / length};
      el.dofs.push_back(node_dof(nb, 0)), el.dofs.push_back(node_dof(nb, 1));
    } else {
      const double d = std::hypot(a.direction.x, a.direction.y);
      el.axis = {a.direction.x / d, a.direction.y / d};
    }
    el.from = position(p.mesh, na);
    el.to = {el.from.x + length * el.axis.x, el.from.y + length * el.axis.y};
    el.law.k = m.EA / (m.spacing * length);
    el.law.N_min = -m.F_max_c / m.spacing, el.law.N_max = m.F_max_t / m.spacing;
    el.law.N_res_min = m.F_res_c ? -*m.F_res_c / m.spacing : el.law.N_min;
    el.law.N_res_max = m.F_res_t ? *m.F_res_t / m.spacing : el.law.N_max;
    for (const auto& [dL, F] : m.table) el.law.table.emplace_back(dL, F / m.spacing);
    if (!el.law.table.empty()) el.law.k = std::max(anchor_table_force(el.law.table, 0.0).second, 0.0);
    if (i < phase.anchor_prestress.size() && phase.anchor_prestress[i]) el.prestress = *phase.anchor_prestress[i] / m.spacing;
    if (i < phase.anchor_heating.size()) el.free_elongation = m.expansion * phase.anchor_heating[i] * length;
    out.anchors.push_back(el);
  }
}

double shear_modulus_at(const SoilMaterial& m, double y) {
  require_valid(m.model != SoilMaterial::Model::SoftSoil,
                "pieu ancré dans un Soft Soil : la raideur de l'interface n'est pas programmée");
  require_valid(m.model != SoilMaterial::Model::ModifiedCamClay,
                "pieu ancré dans un Cam-Clay modifié : la raideur de l'interface n'est pas programmée");
  require_valid(!is_casm(m), "pieu ancré dans un CASM : la raideur de l'interface n'est pas programmée");
  require_valid(!is_barcelona(m), "pieu ancré dans un modèle de Barcelone : la raideur de l'interface n'est pas programmée");
  require_valid(m.model != SoilMaterial::Model::SekiguchiOhta,
                "pieu ancré dans un Sekiguchi-Ohta : la raideur de l'interface n'est pas programmée");
  require_valid(!starts_from_stress_in_place(m),
                "pieu ancré dans un " + sand_law_soil(m) + " : la raideur de l'interface n'est pas programmée");
  require_valid(!is_user_defined(m), "pieu ancré dans une loi de l'utilisateur : la raideur de l'interface n'est pas programmée");
  require_valid(!is_concrete(m), "pieu ancré dans un béton : la raideur de l'interface n'est pas programmée");
  require_valid(!anisotropic_elasticity(m),
                "pieu ancré dans un sol d'élasticité anisotrope ou une roche à joints : la raideur de l'interface n'est pas programmée");
  require_valid(!(m.shansep && m.model == SoilMaterial::Model::NgiAdp),
                "pieu ancré dans un NGI-ADP à résistance SHANSEP : la raideur de l'interface n'est pas programmée");
  const double nu = m.drainage == SoilMaterial::Drainage::UndrainedC ? m.nu_u : m.nu;
  return modulus_at(m, y) / (2 * (1 + nu));
}

EmbeddedSpring embedded_spring(const Mesh& mesh, const StructureMesh& sm, const EmbeddedLayout::Element& le,
                               const LinePoint& at, const Point2& x) {
  const HostPoint h = host_point(mesh, le.host, x);
  EmbeddedSpring sp;
  const auto nb = static_cast<Eigen::Index>(le.nodes.size()), ns = static_cast<Eigen::Index>(h.nodes.size());
  sp.B = Eigen::Matrix<double, 2, Eigen::Dynamic>::Zero(2, 2 * (nb + ns));
  for (Eigen::Index j = 0; j < nb; ++j) {
    sp.dofs.push_back(embedded_dof(mesh, sm, le.nodes[static_cast<std::size_t>(j)], 0));
    sp.dofs.push_back(embedded_dof(mesh, sm, le.nodes[static_cast<std::size_t>(j)], 1));
    sp.B(0, 2 * j) = at.s.x * at.N(j), sp.B(0, 2 * j + 1) = at.s.y * at.N(j);
    sp.B(1, 2 * j) = at.n.x * at.N(j), sp.B(1, 2 * j + 1) = at.n.y * at.N(j);
  }
  for (Eigen::Index i = 0; i < ns; ++i) {
    sp.dofs.push_back(node_dof(h.nodes[static_cast<std::size_t>(i)], 0));
    sp.dofs.push_back(node_dof(h.nodes[static_cast<std::size_t>(i)], 1));
    const Eigen::Index c = 2 * (nb + i);
    sp.B(0, c) = -at.s.x * h.N(i), sp.B(0, c + 1) = -at.s.y * h.N(i);
    sp.B(1, c) = -at.n.x * h.N(i), sp.B(1, c + 1) = -at.n.y * h.N(i);
  }
  return sp;
}

Point2 point_of(const std::vector<Point2>& nodes, const LinePoint& g) {
  Point2 x{0, 0};
  for (std::size_t j = 0; j < nodes.size(); ++j)
    x.x += g.N(static_cast<Eigen::Index>(j)) * nodes[j].x, x.y += g.N(static_cast<Eigen::Index>(j)) * nodes[j].y;
  return x;
}

void require_shaft_strength(const SoilMaterial& m) {
  require_valid(!m.shansep, "pieu ancré : le frottement tiré d'un sol à résistance SHANSEP n'est pas programmé (donner T_max)");
  require_valid(m.model != SoilMaterial::Model::HoekBrown && m.model != SoilMaterial::Model::NgiAdp,
                "pieu ancré : le frottement tiré d'un Hoek-Brown ou d'un NGI-ADP n'est pas programmé (donner T_max)");
}

SkinResistance skin_resistance(const EmbeddedBeam& b, const EmbeddedBeamMaterial& m, const Point2& x, const SoilMaterial& soil,
                               bool reduced) {
  using Skin = EmbeddedBeamMaterial::Skin;
  const double length = std::hypot(b.foot.x - b.head.x, b.foot.y - b.head.y);
  const double s = std::hypot(x.x - b.head.x, x.y - b.head.y);
  const double linear = m.T_max_head == m.T_max_foot ? m.T_max_head : m.T_max_head + s / length * (m.T_max_foot - m.T_max_head);
  const double perimeter = kPi * m.D;
  SkinResistance r;
  r.cap = (m.skin == Skin::Table ? skin_table_value(m.T_max_table, s) : m.skin == Skin::Bond ? kUnbounded : linear) / m.spacing;
  if (m.skin == Skin::Bond) {
    r.frictional = true;
    r.adhesion = perimeter * m.c_bond / m.spacing, r.friction = perimeter * std::tan(m.phi_bond * kPi / 180) / m.spacing;
  }
  if (m.skin == Skin::SoilStrength) {
    require_shaft_strength(soil);
    const PointModel pm = point_model(soil, x.y, {});
    r.frictional = pm.plastic;
    r.adhesion = perimeter * m.R_inter * pm.strength.c / m.spacing;
    r.friction = perimeter * m.R_inter * std::tan(pm.strength.phi) / m.spacing;
    r.reduced = reduced;
  }
  return r;
}

std::vector<Point2> stress_point_positions(const std::vector<StressPointGeometry>& points) {
  std::vector<Point2> at;
  for (const StressPointGeometry& g : points) at.push_back(g.x);
  return at;
}

void add_embedded(const Project& p, const Phase& ph, const StructureMesh& sm, const SoilView& soil, StructureSetup& out) {
  const Structures& s = p.structures;
  const int P = order_of(p.mesh);
  for (std::size_t i = 0; i < s.embedded_beams.size(); ++i) {
    if (!flag(ph.embedded_active, i)) continue;
    const EmbeddedBeam& b = s.embedded_beams[i];
    const EmbeddedBeamMaterial& m = s.embedded_materials[static_cast<std::size_t>(b.material)];
    const EmbeddedLayout& lay = sm.embedded[i];
    const bool cable = m.behaviour == EmbeddedBeamMaterial::Behaviour::Cable;
    const double Ls = m.spacing;
    PlateSection section;
    section.EA = m.E * m.A / Ls;
    if (!cable) section.EI = m.E * m.I / Ls, section.kGA = kPlateShearCorrection * section.EA / (2 * (1 + m.nu));
    const double isf_s = isf_rs(Ls, m.D), isf_f = isf_kf(Ls, m.D), R_eq = m.D / 2;
    for (std::size_t k = 0; k < lay.elements.size(); ++k) {
      const EmbeddedLayout::Element& le = lay.elements[k];
      EmbeddedElement el;
      el.beam = static_cast<int>(i), el.element = static_cast<int>(k);
      el.x = le.x;
      for (int n : le.nodes)
        for (int c = 0; c < kNodeDofs; ++c) el.dofs.push_back(embedded_dof(p.mesh, sm, n, c));
      el.points = line_points(el.x, P);
      el.section = section;
      if (cable) {
        AnchorLaw bar;
        bar.k = section.EA;
        bar.N_min = bar.N_res_min = -m.N_max_c / Ls, bar.N_max = bar.N_res_max = m.N_max_t / Ls;
        el.cable = bar;
      }
      el.w = m.gamma * m.A / Ls;
      el.rayleigh = m.rayleigh;
      el.expansion = {m.expansion, 0};
      for (const LinePoint& g : el.points) el.hosts.push_back(host_point(p.mesh, le.host, point_of(le.x, g)));
      el.skin_points = line_points(el.x, P + 1);
      const bool host_active = soil.active[static_cast<std::size_t>(le.host)];
      const SoilMaterial* host = host_active ? soil.material[static_cast<std::size_t>(le.host)] : nullptr;
      require_valid(!cable || host, "câble " + std::to_string(i) + " (" + b.name +
                                        ") : une partie n'est pas dans un sol actif de la phase (la modéliser par un ancrage nœud à nœud)");
      const std::vector<Point2> stress_points = stress_point_positions(soil.geometry[static_cast<std::size_t>(le.host)]);
      for (const LinePoint& g : el.skin_points) {
        if (!host) {
          el.springs.emplace_back();
          continue;
        }
        const Point2 x = point_of(le.x, g);
        EmbeddedSpring sp = embedded_spring(p.mesh, sm, le, g, x);
        sp.weight = g.weight;
        const double G = shear_modulus_at(*host, x.y);
        sp.axial.k = m.R_S ? *m.R_S : isf_s * G / Ls;
        sp.skin = skin_resistance(b, m, x, *host, soil.reduced[static_cast<std::size_t>(le.host)]);
        sp.host = le.host;
        sp.stress_weights = linear_fit_weights(stress_points, x), sp.pressure = shaft_pressure_vector(g.n);
        sp.lateral.k = m.R_N ? *m.R_N : isf_s * G / Ls;
        sp.lateral.N_min = sp.lateral.N_res_min = -kUnbounded, sp.lateral.N_max = sp.lateral.N_res_max = kUnbounded;
        el.springs.push_back(std::move(sp));
      }
      if (k + 1 == lay.elements.size() && host && m.behaviour == EmbeddedBeamMaterial::Behaviour::Pile) {
        EmbeddedSpring sp = embedded_spring(p.mesh, sm, le, line_point(le.x, 1, 0), b.foot);
        sp.weight = 1;
        const double G = shear_modulus_at(*host, b.foot.y);
        sp.axial.k = m.K_F ? *m.K_F : isf_f * G * R_eq / Ls;
        sp.axial.N_min = sp.axial.N_res_min = 0, sp.axial.N_max = sp.axial.N_res_max = m.F_max / Ls;
        el.foot = std::move(sp);
      }
      out.embedded.push_back(std::move(el));
    }
    for (int n = lay.first_node; n < lay.first_node + lay.node_count; ++n)
      for (int c = 0; c < (cable ? 2 : kNodeDofs); ++c) out.embedded_dofs.push_back(embedded_dof(p.mesh, sm, n, c));
    if (b.head_point) {
      const int node = p.mesh.point_nodes[static_cast<std::size_t>(*b.head_point)];
      const int components = b.connection == EmbeddedBeam::Connection::Rigid && !cable ? 3 : 2;
      for (int c = 0; c < components; ++c) out.dof_ties.push_back({embedded_dof(p.mesh, sm, lay.first_node, c), node_dof(node, c)});
      out.node_active[static_cast<std::size_t>(node)] = true;
    }
  }
}

std::vector<bool> nodes_in_system(const Mesh& mesh, const SoilView& soil, const StructureSetup& out) {
  std::vector<bool> in = out.node_active;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e)
    if (soil.active[e])
      for (int n : mesh.elements[e]) in[static_cast<std::size_t>(n)] = true;
  return in;
}

void add_springs(const Project& p, const Phase& ph, const StructureMesh& sm, const SoilView& soil, StructureSetup& out) {
  const Structures& s = p.structures;
  const int P = order_of(p.mesh);
  const std::vector<bool> in = nodes_in_system(p.mesh, soil, out);
  for (std::size_t i = 0; i < s.point_springs.size(); ++i) {
    if (!flag(ph.point_spring_active, i)) continue;
    const PointSpring& o = s.point_springs[i];
    const std::string who = "ressort ponctuel " + std::to_string(i) + " (" + o.name + ")";
    const int node = p.mesh.point_nodes[static_cast<std::size_t>(o.point)];
    if (!in[static_cast<std::size_t>(node)]) throw Error("projet géotechnique : " + who + " sur un nœud sans sol actif ni structure active");
    if (o.k_phi > 0 && !out.rotation_free[static_cast<std::size_t>(node)])
      throw Error("projet géotechnique : " + who + " : raideur k_phi sans plaque active au point");
    PointSpringElement el;
    el.spring = static_cast<int>(i);
    for (int c = 0; c < kNodeDofs; ++c) el.dofs[static_cast<std::size_t>(c)] = node_dof(node, c);
    el.k = {o.k_x, o.k_y, o.k_phi};
    out.point_springs.push_back(el);
  }
  for (std::size_t i = 0; i < s.line_springs.size(); ++i) {
    if (!flag(ph.line_spring_active, i)) continue;
    const LineSpring& o = s.line_springs[i];
    const auto& edges = sm.edges_of_line[static_cast<std::size_t>(o.line)];
    for (std::size_t k = 0; k < edges.size(); ++k) {
      const Mesh::LineEdge& le = p.mesh.line_edges[static_cast<std::size_t>(edges[k])];
      for (int n : le.nodes)
        if (!in[static_cast<std::size_t>(n)])
          throw Error("projet géotechnique : ressort linéique " + std::to_string(i) + " (" + o.name +
                      ") sur un nœud sans sol actif ni structure active");
      LineSpringElement el;
      el.spring = static_cast<int>(i), el.edge = static_cast<int>(k);
      el.nodes = le.nodes;
      el.dofs = node_dofs(le.nodes, 2);
      el.x = positions(p.mesh, le.nodes);
      el.points = line_points(el.x, P + 1);
      (void)axisymmetric_radii(p, el.nodes, el.points);
      el.k_s = o.k_s, el.k_n = o.k_n;
      out.line_springs.push_back(std::move(el));
    }
  }
}

Eigen::MatrixXd line_spring_matrix(const LineSpringElement& el, const LinePoint& g) {
  const auto n = static_cast<Eigen::Index>(el.nodes.size());
  Eigen::MatrixXd B = Eigen::MatrixXd::Zero(2, 2 * n);
  for (Eigen::Index j = 0; j < n; ++j) {
    B(0, 2 * j) = g.s.x * g.N(j), B(0, 2 * j + 1) = g.s.y * g.N(j);
    B(1, 2 * j) = g.n.x * g.N(j), B(1, 2 * j + 1) = g.n.y * g.N(j);
  }
  return B;
}

AnchorPoint spring_update(double k, const AnchorPoint& old, double d) {
  AnchorPoint pt = old;
  pt.N += k * d;
  pt.elongation += d;
  pt.tangent = k;
  return pt;
}

PlatePoint fresh_plate_point(const PlateSection& s) {
  PlatePoint pt;
  pt.D = plate_elastic_matrix(s);
  return pt;
}

InterfacePoint interface_from_soil(const InterfaceElement& el, const InterfacePair& pair, const Stress4& sigma) {
  const Point2 &s = pair.s, &n = pair.n;
  const double tn_x = sigma(0) * n.x + sigma(3) * n.y, tn_y = sigma(3) * n.x + sigma(1) * n.y;
  InterfacePoint pt;
  pt.sigma_n = n.x * tn_x + n.y * tn_y;
  pt.tau = el.side * (s.x * tn_x + s.y * tn_y);
  pt.D = Eigen::Vector2d(el.k_n, el.k_s).asDiagonal();
  return pt;
}

void push_line_values(int order, const std::vector<LinePoint>& points, const std::vector<double>& values,
                      std::vector<std::vector<double>>& out) {
  out.push_back(extrapolate_to_nodes(order, points, values));
}

std::vector<bool> nodal_flags(int order, const std::vector<LinePoint>& points, const std::vector<bool>& flags) {
  std::vector<bool> out;
  for (int j = 0; j <= order; ++j) {
    const double xi = -1 + 2.0 * j / order;
    std::size_t best = 0;
    for (std::size_t g = 1; g < points.size(); ++g)
      if (std::fabs(points[g].xi - xi) < std::fabs(points[best].xi - xi)) best = g;
    out.push_back(flags[best]);
  }
  return out;
}

}

StructureMesh structure_mesh(const Mesh& mesh) {
  StructureMesh sm;
  std::map<std::pair<int, int>, std::vector<int>> by_corners;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e)
    for (int k = 0; k < 3; ++k) {
      const int a = mesh.elements[e][static_cast<std::size_t>(k)], b = mesh.elements[e][static_cast<std::size_t>((k + 1) % 3)];
      by_corners[{std::min(a, b), std::max(a, b)}].push_back(static_cast<int>(e));
    }
  for (std::size_t i = 0; i < mesh.line_edges.size(); ++i) {
    const Mesh::LineEdge& le = mesh.line_edges[i];
    if (le.line < 0) continue;
    if (static_cast<std::size_t>(le.line) >= sm.edges_of_line.size()) sm.edges_of_line.resize(static_cast<std::size_t>(le.line) + 1);
    sm.edges_of_line[static_cast<std::size_t>(le.line)].push_back(static_cast<int>(i));
    std::array<int, 2> sides{-1, -1};
    const Point2 &a = position(mesh, le.nodes.front()), &b = position(mesh, le.nodes.back());
    for (int side = 0; side < 2; ++side) {
      const std::vector<int>& nodes = side == 0 ? le.left : le.right;
      if (nodes.size() < 2) continue;
      const auto it = by_corners.find({std::min(nodes.front(), nodes.back()), std::max(nodes.front(), nodes.back())});
      if (it == by_corners.end()) continue;
      for (int e : it->second)
        if (cross(a, b, corner_centroid(mesh, mesh.elements[static_cast<std::size_t>(e)])) * (side == 0 ? 1 : -1) > 0)
          sides[static_cast<std::size_t>(side)] = e;
    }
    sm.side_element.push_back(sides);
  }
  sm.side_element.resize(mesh.line_edges.size(), {-1, -1});
  double total = 0;
  for (const auto& element : mesh.elements)
    for (int k = 0; k < 3; ++k) {
      const Point2 &a = position(mesh, element[static_cast<std::size_t>(k)]),
                   &b = position(mesh, element[static_cast<std::size_t>((k + 1) % 3)]);
      total += std::hypot(b.x - a.x, b.y - a.y);
    }
  sm.mean_element_size = mesh.elements.empty() ? 0.0 : total / (3.0 * static_cast<double>(mesh.elements.size()));
  return sm;
}

void validate_axisymmetric_plates(const Project& p) {
  const Structures& s = p.structures;
  for (const Plate& plate : s.plates) {
    const std::string who = "axisymétrie : plaque " + plate.name;
    require_valid(!plate.hinge_a && !plate.hinge_b, who + " : rotule non programmée");
    if (valid_index(plate.material, s.plate_materials))
      require_valid(!s.plate_materials[static_cast<std::size_t>(plate.material)].elastoplastic,
                    who + " : plaque élastoplastique non programmée");
    for (const Mesh::LineEdge& le : p.mesh.line_edges) {
      if (le.line != plate.line) continue;
      const Point2 a = position(p.mesh, le.nodes.front()), b = position(p.mesh, le.nodes.back());
      const double tol = kAxisTolerance * std::hypot(b.x - a.x, b.y - a.y);
      require_valid(std::fabs(a.x) > tol || std::fabs(b.x) > tol, who + " : arête sur l'axe (r = 0)");
    }
  }
}

void validate_structures(const Project& p, const StructureMesh& sm) {
  const Mesh& mesh = p.mesh;
  for (std::size_t i = 0; i < mesh.line_edges.size(); ++i) {
    const Mesh::LineEdge& le = mesh.line_edges[i];
    const std::size_t n = static_cast<std::size_t>(order_of(mesh) + 1);
    require_valid(le.line >= 0 && le.nodes.size() == n && le.left.size() == n && le.right.size() == n,
                  "arête de ligne " + std::to_string(i) + " : ligne ou nombre de nœuds invalide");
    for (const auto* v : {&le.nodes, &le.left, &le.right})
      for (int node : *v)
        require_valid(node >= 0 && static_cast<std::size_t>(node) < mesh.nodes.size(),
                      "arête de ligne " + std::to_string(i) + " : nœud inexistant");
  }
  for (int node : mesh.point_nodes)
    require_valid(node >= -1 && node < static_cast<int>(mesh.nodes.size()), "nœud de point géométrique inexistant");
  validate_materials(p.structures);
  validate_line_objects(p, sm);
  validate_anchors(p);
  validate_embedded(p);
  validate_springs(p, sm);
}

void validate_phase_structures(const Project& p, const StructureMesh& sm, std::size_t i) {
  const Phase& ph = p.phases[i];
  const std::string who = "phase " + std::to_string(i) + " (" + ph.name + ")";
  validate_activity_sizes(p, ph, who);
  validate_loads_and_prestress(p, sm, ph, who);
  if (ph.type == Phase::Type::K0Procedure)
    require_valid(ph.point_loads.empty() && ph.prescribed_displacements.empty() &&
                      std::none_of(ph.anchor_prestress.begin(), ph.anchor_prestress.end(),
                                   [](const auto& v) { return v.has_value(); }),
                  who + " : la procédure K0 ne prend ni charge ponctuelle, ni déplacement imposé, ni précontrainte");
  if (keeps_construction(ph.type)) validate_kept_structures(ph, construction_phase(p, ph), who);
}

StructureState initial_structure_state(const Project& p, const StructureMesh& sm) {
  const Structures& s = p.structures;
  const auto P = static_cast<std::size_t>(order_of(p.mesh));
  StructureState st;
  auto edges = [&](int line) { return sm.edges_of_line[static_cast<std::size_t>(line)].size(); };
  for (const Plate& o : s.plates) {
    st.plates.emplace_back(edges(o.line), std::vector<PlatePoint>(P));
    st.plate_active.emplace_back(edges(o.line), false);
  }
  for (const Geogrid& o : s.geogrids) {
    st.geogrids.emplace_back(edges(o.line), std::vector<BarPoint>(P));
    st.geogrid_active.emplace_back(edges(o.line), false);
  }
  for (const Interface& o : s.interfaces) {
    st.interfaces.emplace_back(edges(o.line), std::vector<InterfacePoint>(P + 1));
    st.interface_active.emplace_back(edges(o.line), false);
  }
  st.anchors.resize(s.anchors.size());
  st.anchor_active.assign(s.anchors.size(), false);
  st.hinges.resize(static_cast<std::size_t>(hinge_count(s)));
  st.hinge_active.assign(st.hinges.size(), false);
  for (const EmbeddedLayout& lay : sm.embedded) {
    StructureState::Embedded e;
    e.beam.assign(lay.elements.size(), std::vector<PlatePoint>(P));
    e.axial.assign(lay.elements.size(), std::vector<AnchorPoint>(P + 1));
    e.lateral = e.axial;
    e.skin.assign(lay.elements.size(), std::vector<SkinLimit>(P + 1));
    st.embedded.push_back(std::move(e));
  }
  st.embedded_active.assign(sm.embedded.size(), false);
  st.point_springs.resize(s.point_springs.size());
  st.point_spring_active.assign(s.point_springs.size(), false);
  for (const LineSpring& o : s.line_springs)
    st.line_springs.emplace_back(edges(o.line), std::vector<std::array<AnchorPoint, 2>>(P + 1));
  st.line_spring_active.assign(s.line_springs.size(), false);
  return st;
}

void add_free_strains(const Structures& s, const Phase& phase, StructureSetup& out) {
  const auto spacing = [&s](std::size_t beam) {
    return s.embedded_materials[static_cast<std::size_t>(s.embedded_beams[beam].material)].spacing;
  };
  const auto add = [&](const StructureElementId& id, std::size_t points, const SectionStrain& e) {
    if (e.axial == 0 && e.curvature == 0) return;
    out.free_strain[id].assign(points, e);
  };
  for (const PlateElement& el : out.plates) {
    const auto i = static_cast<std::size_t>(el.plate);
    SectionStrain e;
    if (i < phase.plate_heating.size()) e = el.expansion.strain({phase.plate_heating[i].change, phase.plate_heating[i].difference});
    if (i < phase.plate_contraction.size()) e.axial -= phase.plate_contraction[i] / 2;
    add(id_of(el), el.points.size(), e);
  }
  for (const EmbeddedElement& el : out.embedded) {
    const auto i = static_cast<std::size_t>(el.beam);
    SectionStrain e;
    if (i < phase.embedded_heating.size()) e = el.expansion.strain({phase.embedded_heating[i], 0});
    if (i < phase.cable_prestress.size()) e.axial -= phase.cable_prestress[i] / (el.section.EA * spacing(i));
    add(id_of(el), el.points.size(), e);
  }
}

StructureSetup structure_setup(const Project& p, const Phase& phase, const Phase& construction, const StructureMesh& sm,
                               const SoilView& soil) {
  StructureSetup out;
  out.node_active.assign(p.mesh.nodes.size(), false);
  out.rotation_free.assign(p.mesh.nodes.size(), false);
  add_plates(p, construction, sm, soil, out);
  add_geogrids(p, construction, sm, out);
  add_interfaces(p, phase, construction, sm, soil, out);
  add_anchors(p, phase, construction, sm, out);
  add_embedded(p, construction, sm, soil, out);
  add_springs(p, construction, sm, soil, out);
  add_free_strains(p.structures, phase, out);
  return out;
}

void add_plate_weight(const StructureSetup& setup, Eigen::VectorXd& f) {
  for (const PlateElement& el : setup.plates) {
    if (el.w == 0) continue;
    const int P = static_cast<int>(el.nodes.size()) - 1;
    for (const LinePoint& g : line_points(el.x, P + 1)) {
      const double weight = el.node_r.empty() ? g.weight : g.weight * radius_at(el.node_r, g);
      for (std::size_t j = 0; j < el.nodes.size(); ++j) f(node_dof(el.nodes[j], 1)) -= el.w * g.N(static_cast<Eigen::Index>(j)) * weight;
    }
  }
}

void add_prestress(const StructureSetup& setup, Eigen::VectorXd& f) {
  for (const AnchorElement& a : setup.anchors)
    if (a.prestress) scatter_add(f, a.dofs, -*a.prestress * anchor_strain_vector(a));
}

void add_structure_loads(const StructureSetup& setup, Eigen::VectorXd& f) {
  add_plate_weight(setup, f);
  add_prestress(setup, f);
  for (const EmbeddedElement& el : setup.embedded) {
    if (el.w == 0) continue;
    const int P = static_cast<int>(el.x.size()) - 1;
    for (const LinePoint& g : line_points(el.x, P + 1))
      for (std::size_t j = 0; j < el.x.size(); ++j)
        f(el.dofs[kNodeDofs * j + 1]) -= el.w * g.N(static_cast<Eigen::Index>(j)) * g.weight;
  }
}

StructureState starting_structure_state(const StructureState& parent, const StructureSetup& setup,
                                        const SoilStressAt& soil_stress) {
  StructureState st = parent;
  auto clear = [](auto& active, auto& points) {
    for (std::size_t o = 0; o < active.size(); ++o)
      for (std::size_t k = 0; k < active[o].size(); ++k) {
        active[o][k] = false;
        for (auto& pt : points[o][k]) pt = {};
      }
  };
  clear(st.plate_active, st.plates);
  clear(st.geogrid_active, st.geogrids);
  clear(st.interface_active, st.interfaces);
  std::fill(st.anchor_active.begin(), st.anchor_active.end(), false);
  std::fill(st.anchors.begin(), st.anchors.end(), AnchorPoint{});
  std::fill(st.hinge_active.begin(), st.hinge_active.end(), false);
  std::fill(st.hinges.begin(), st.hinges.end(), AnchorPoint{});
  std::vector<bool> embedded_was = parent.embedded_active;
  std::fill(st.embedded_active.begin(), st.embedded_active.end(), false);
  for (const PlateElement& el : setup.plates) {
    const auto o = static_cast<std::size_t>(el.plate), k = static_cast<std::size_t>(el.edge);
    st.plate_active[o][k] = true;
    if (parent.plate_active[o][k]) st.plates[o][k] = parent.plates[o][k];
    else std::fill(st.plates[o][k].begin(), st.plates[o][k].end(), fresh_plate_point(el.section));
  }
  for (const GeogridElement& el : setup.geogrids) {
    const auto o = static_cast<std::size_t>(el.geogrid), k = static_cast<std::size_t>(el.edge);
    st.geogrid_active[o][k] = true;
    if (parent.geogrid_active[o][k]) st.geogrids[o][k] = parent.geogrids[o][k];
    else for (BarPoint& pt : st.geogrids[o][k]) pt.tangent = el.EA;
  }
  for (const InterfaceElement& el : setup.interfaces) {
    const auto o = static_cast<std::size_t>(el.interface), k = static_cast<std::size_t>(el.edge);
    st.interface_active[o][k] = true;
    if (parent.interface_active[o][k]) {
      st.interfaces[o][k] = parent.interfaces[o][k];
      continue;
    }
    for (std::size_t j = 0; j < el.pairs.size(); ++j)
      st.interfaces[o][k][j] = interface_from_soil(el, el.pairs[j], soil_stress(el.soil_element, el.pairs[j].x));
  }
  for (const AnchorElement& a : setup.anchors) {
    const auto o = static_cast<std::size_t>(a.anchor);
    st.anchor_active[o] = true;
    if (parent.anchor_active[o]) st.anchors[o] = parent.anchors[o];
    else st.anchors[o].tangent = a.law.table.empty() ? a.law.k : anchor_update(a.law, AnchorPoint{}, 0).tangent;
  }
  for (const HingeElement& h : setup.hinges) {
    const auto o = static_cast<std::size_t>(h.hinge);
    st.hinge_active[o] = true;
    if (parent.hinge_active[o]) st.hinges[o] = parent.hinges[o];
    else st.hinges[o].tangent = h.law.k;
  }
  for (const EmbeddedElement& el : setup.embedded) {
    const auto o = static_cast<std::size_t>(el.beam), k = static_cast<std::size_t>(el.element);
    st.embedded_active[o] = true;
    StructureState::Embedded& e = st.embedded[o];
    if (embedded_was[o]) continue;
    std::fill(e.beam[k].begin(), e.beam[k].end(), fresh_plate_point(el.section));
    for (std::size_t g = 0; g < el.springs.size(); ++g) {
      const EmbeddedSpring& sp = el.springs[g];
      e.axial[k][g] = AnchorPoint{}, e.axial[k][g].tangent = sp.axial.k;
      if (!sp.dofs.empty()) e.skin[k][g] = skin_limit(sp.skin, sp.pressure.dot(soil_stress(sp.host, point_of(el.x, el.skin_points[g]))), 1);
      e.lateral[k][g] = AnchorPoint{}, e.lateral[k][g].tangent = el.springs[g].lateral.k;
    }
    if (el.foot) e.foot = AnchorPoint{}, e.foot.tangent = el.foot->axial.k;
  }
  for (std::size_t o = 0; o < st.embedded.size(); ++o)
    if (!st.embedded_active[o]) {
      for (auto& pts : st.embedded[o].beam) std::fill(pts.begin(), pts.end(), PlatePoint{});
      for (auto& pts : st.embedded[o].axial) std::fill(pts.begin(), pts.end(), AnchorPoint{});
      for (auto& pts : st.embedded[o].lateral) std::fill(pts.begin(), pts.end(), AnchorPoint{});
      st.embedded[o].foot = AnchorPoint{};
    }
  const std::vector<bool> point_was = parent.point_spring_active, line_was = parent.line_spring_active;
  std::fill(st.point_spring_active.begin(), st.point_spring_active.end(), false);
  std::fill(st.line_spring_active.begin(), st.line_spring_active.end(), false);
  for (const PointSpringElement& el : setup.point_springs) {
    const auto o = static_cast<std::size_t>(el.spring);
    st.point_spring_active[o] = true;
    if (!point_was[o]) st.point_springs[o] = {};
  }
  for (const LineSpringElement& el : setup.line_springs) st.line_spring_active[static_cast<std::size_t>(el.spring)] = true;
  for (std::size_t o = 0; o < st.line_springs.size(); ++o)
    if (!st.line_spring_active[o] || !line_was[o])
      for (auto& pts : st.line_springs[o]) std::fill(pts.begin(), pts.end(), std::array<AnchorPoint, 2>{});
  for (std::size_t o = 0; o < st.point_springs.size(); ++o)
    if (!st.point_spring_active[o]) st.point_springs[o] = {};
  return st;
}

Eigen::MatrixXd plate_matrix(const PlateElement& el, std::size_t g) {
  if (el.node_r.empty()) return plate_strain_matrix(el.points[g]);
  return shell_strain_matrix(el.points[g], radius_at(el.node_r, el.points[g]));
}

Eigen::VectorXd plate_force_vector(const PlateElement& el, const PlatePoint& pt) {
  if (el.node_r.empty()) return Eigen::Vector3d(pt.N, pt.V, pt.M);
  ShellStrain f;
  f << pt.N, pt.V, pt.M, pt.N_theta, pt.M_theta;
  return f;
}

Eigen::MatrixXd plate_tangent(const PlateElement& el, const PlatePoint& pt, bool elastic) {
  if (!el.node_r.empty()) return shell_elastic_matrix(el.section);
  return elastic ? plate_elastic_matrix(el.section) : pt.D;
}

PlatePoint plate_point_update(const PlateElement& el, const PlatePoint& committed, const Eigen::VectorXd& d) {
  if (el.node_r.empty()) return plate_update(el.section, committed, d);
  return shell_update(el.section, committed, d);
}

StructureElementId id_of(const PlateElement& el) { return {StructureElementId::Kind::Plate, el.plate, el.edge}; }
StructureElementId id_of(const GeogridElement& el) { return {StructureElementId::Kind::Geogrid, el.geogrid, el.edge}; }
StructureElementId id_of(const EmbeddedElement& el) { return {StructureElementId::Kind::Embedded, el.beam, el.element}; }

bool has_free_strain(const StructureSetup& setup) {
  for (const auto& [id, points] : setup.free_strain)
    for (const SectionStrain& e : points)
      if (e.axial != 0 || e.curvature != 0) return true;
  return std::any_of(setup.anchors.begin(), setup.anchors.end(), [](const AnchorElement& a) { return a.free_elongation != 0; });
}

namespace {

SectionStrain free_strain(const StructureSetup& setup, const StructureStep& step, const StructureElementId& id, std::size_t g) {
  SectionStrain out;
  if (const auto of_phase = setup.free_strain.find(id); of_phase != setup.free_strain.end())
    out.axial = step.d_lambda * of_phase->second[g].axial, out.curvature = step.d_lambda * of_phase->second[g].curvature;
  if (const auto of_step = step.strain.find(id); of_step != step.strain.end())
    out.axial += of_step->second[g].axial, out.curvature += of_step->second[g].curvature;
  return out;
}

void subtract(const SectionStrain& free, Eigen::VectorXd& strain) {
  strain(0) -= free.axial, strain(2) -= free.curvature;
  if (strain.size() == ShellStrain::RowsAtCompileTime) strain(3) -= free.axial, strain(4) -= free.curvature;
}

PlatePoint cable_update(const AnchorLaw& law, const PlatePoint& committed, double d_strain) {
  AnchorPoint bar;
  bar.N = committed.N;
  bar = anchor_update(law, bar, d_strain);
  PlatePoint out;
  out.N = bar.N, out.plastic = bar.at_bound, out.D(0, 0) = bar.tangent;
  return out;
}

double shaft_pressure(const EmbeddedSpring& sp, const std::vector<std::vector<PointState>>& soil) {
  const std::vector<PointState>& points = soil[static_cast<std::size_t>(sp.host)];
  Stress4 sigma = Stress4::Zero();
  for (std::size_t g = 0; g < points.size(); ++g) sigma += sp.stress_weights(static_cast<Eigen::Index>(g)) * points[g].sigma;
  return sp.pressure.dot(sigma);
}

}

StructureState update_structures(const StructureSetup& setup, const StructureState& committed, const Eigen::VectorXd& du,
                                 const StructureStep& step) {
  StructureState out = committed;
  for (const PlateElement& el : setup.plates) {
    Eigen::VectorXd ue = gather(du, el.dofs);
    for (Eigen::Index r = 2; step.finite_rotation && r < ue.size(); r += kNodeDofs) ue(r) = 2 * std::tan(ue(r) / 2);
    auto& pts = out.plates[static_cast<std::size_t>(el.plate)][static_cast<std::size_t>(el.edge)];
    const auto& old = committed.plates[static_cast<std::size_t>(el.plate)][static_cast<std::size_t>(el.edge)];
    for (std::size_t g = 0; g < el.points.size(); ++g) {
      Eigen::VectorXd strain = plate_matrix(el, g) * ue;
      subtract(free_strain(setup, step, id_of(el), g), strain);
      pts[g] = plate_point_update(el, old[g], strain);
    }
  }
  for (const GeogridElement& el : setup.geogrids) {
    const Eigen::VectorXd ue = gather(du, el.dofs);
    auto& pts = out.geogrids[static_cast<std::size_t>(el.geogrid)][static_cast<std::size_t>(el.edge)];
    const auto& old = committed.geogrids[static_cast<std::size_t>(el.geogrid)][static_cast<std::size_t>(el.edge)];
    for (std::size_t g = 0; g < el.points.size(); ++g)
      pts[g] = geogrid_update(el.EA, el.Np, old[g],
                              (bar_strain_matrix(el.points[g]) * ue)(0) - free_strain(setup, step, id_of(el), g).axial);
  }
  for (const InterfaceElement& el : setup.interfaces) {
    auto& pts = out.interfaces[static_cast<std::size_t>(el.interface)][static_cast<std::size_t>(el.edge)];
    const auto& old = committed.interfaces[static_cast<std::size_t>(el.interface)][static_cast<std::size_t>(el.edge)];
    for (std::size_t j = 0; j < el.pairs.size(); ++j) {
      const InterfacePair& pair = el.pairs[j];
      const Eigen::Vector4d ue(du(pair.dofs[0]), du(pair.dofs[1]), du(pair.dofs[2]), du(pair.dofs[3]));
      pts[j] = interface_update(interface_law(el, pair, step.msf), old[j], interface_jump_matrix(el, pair) * ue);
    }
  }
  for (const AnchorElement& a : setup.anchors) {
    if (a.prestress) continue;
    const auto o = static_cast<std::size_t>(a.anchor);
    out.anchors[o] = anchor_update(a.law, committed.anchors[o], anchor_strain_vector(a).dot(gather(du, a.dofs)) -
                                                                  step.d_lambda * a.free_elongation);
  }
  for (const HingeElement& h : setup.hinges) {
    if (!h.spring) continue;
    const auto o = static_cast<std::size_t>(h.hinge);
    out.hinges[o] = anchor_update(h.law, committed.hinges[o], du(h.dofs[0]) - du(h.dofs[1]));
  }
  for (const EmbeddedElement& el : setup.embedded) {
    const auto o = static_cast<std::size_t>(el.beam), k = static_cast<std::size_t>(el.element);
    const StructureState::Embedded& old = committed.embedded[o];
    StructureState::Embedded& now = out.embedded[o];
    const Eigen::VectorXd ue = gather(du, el.dofs);
    for (std::size_t g = 0; g < el.points.size(); ++g) {
      Eigen::VectorXd strain = plate_strain_matrix(el.points[g]) * ue;
      subtract(free_strain(setup, step, id_of(el), g), strain);
      now.beam[k][g] = el.cable ? cable_update(*el.cable, old.beam[k][g], strain(0)) : plate_update(el.section, old.beam[k][g], strain);
    }
    for (std::size_t g = 0; g < el.springs.size(); ++g) {
      const EmbeddedSpring& sp = el.springs[g];
      if (sp.dofs.empty()) continue;
      const Eigen::Vector2d d = sp.B * gather(du, sp.dofs);
      const SkinLimit limit = step.soil ? skin_limit(sp.skin, shaft_pressure(sp, *step.soil), step.msf) : old.skin[k][g];
      AnchorLaw axial = sp.axial;
      axial.N_min = axial.N_res_min = -limit.value, axial.N_max = axial.N_res_max = limit.value;
      now.skin[k][g] = limit;
      now.axial[k][g] = anchor_update(axial, old.axial[k][g], d(0));
      now.lateral[k][g] = anchor_update(sp.lateral, old.lateral[k][g], d(1));
    }
    if (el.foot) now.foot = anchor_update(el.foot->axial, old.foot, (el.foot->B.row(0) * gather(du, el.foot->dofs))(0));
  }
  for (const PointSpringElement& el : setup.point_springs) {
    const auto o = static_cast<std::size_t>(el.spring);
    for (std::size_t c = 0; c < 3; ++c)
      out.point_springs[o][c] = spring_update(el.k[c], committed.point_springs[o][c], du(el.dofs[c]));
  }
  for (const LineSpringElement& el : setup.line_springs) {
    const auto o = static_cast<std::size_t>(el.spring), k = static_cast<std::size_t>(el.edge);
    const Eigen::VectorXd ue = gather(du, el.dofs);
    for (std::size_t g = 0; g < el.points.size(); ++g) {
      const Eigen::Vector2d d = line_spring_matrix(el, el.points[g]) * ue;
      out.line_springs[o][k][g][0] = spring_update(el.k_s, committed.line_springs[o][k][g][0], d(0));
      out.line_springs[o][k][g][1] = spring_update(el.k_n, committed.line_springs[o][k][g][1], d(1));
    }
  }
  return out;
}

namespace {

Eigen::VectorXd forces_of(const PlateElement& el, const std::vector<PlatePoint>& pts) {
  Eigen::VectorXd fe = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(el.dofs.size()));
  for (std::size_t g = 0; g < el.points.size(); ++g)
    fe += plate_matrix(el, g).transpose() * plate_force_vector(el, pts[g]) * el.points[g].weight;
  return fe;
}

Eigen::VectorXd forces_of(const GeogridElement& el, const std::vector<BarPoint>& pts) {
  Eigen::VectorXd fe = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(el.dofs.size()));
  for (std::size_t g = 0; g < el.points.size(); ++g)
    fe += bar_strain_matrix(el.points[g]).transpose() * pts[g].N * el.points[g].weight;
  return fe;
}

Eigen::VectorXd forces_of(const InterfaceElement& el, const std::vector<InterfacePoint>& pts) {
  Eigen::VectorXd fe(4 * static_cast<Eigen::Index>(el.pairs.size()));
  for (std::size_t j = 0; j < el.pairs.size(); ++j) {
    const InterfacePair& pair = el.pairs[j];
    fe.segment<4>(4 * static_cast<Eigen::Index>(j)) =
        interface_jump_matrix(el, pair).transpose() * Eigen::Vector2d(pts[j].sigma_n - pair.p_w, pts[j].tau) * pair.weight;
  }
  return fe;
}

Eigen::VectorXd forces_of(const AnchorElement& a, const AnchorPoint& pt) { return anchor_strain_vector(a) * pt.N; }

std::vector<int> dofs_of(const InterfaceElement& el) {
  std::vector<int> dofs;
  for (const InterfacePair& pair : el.pairs) dofs.insert(dofs.end(), pair.dofs.begin(), pair.dofs.end());
  return dofs;
}

const std::vector<PlatePoint>& points_of(const StructureState& s, const PlateElement& el) {
  return s.plates[static_cast<std::size_t>(el.plate)][static_cast<std::size_t>(el.edge)];
}
const std::vector<BarPoint>& points_of(const StructureState& s, const GeogridElement& el) {
  return s.geogrids[static_cast<std::size_t>(el.geogrid)][static_cast<std::size_t>(el.edge)];
}
const std::vector<InterfacePoint>& points_of(const StructureState& s, const InterfaceElement& el) {
  return s.interfaces[static_cast<std::size_t>(el.interface)][static_cast<std::size_t>(el.edge)];
}

void move(std::vector<Point2>& x, const Eigen::VectorXd& u, int per_node) {
  for (std::size_t j = 0; j < x.size(); ++j) {
    const auto d = static_cast<Eigen::Index>(j) * per_node;
    x[j].x += u(d), x[j].y += u(d + 1);
  }
}

PlateElement moved(PlateElement el, const Eigen::VectorXd& u) {
  move(el.x, u, kNodeDofs);
  el.points = line_points(el.x, static_cast<int>(el.points.size()));
  if (el.node_r.empty()) return el;
  for (std::size_t j = 0; j < el.x.size(); ++j) el.node_r[j] = el.x[j].x;
  for (LinePoint& g : el.points) g.weight *= radius_at(el.node_r, g);
  return el;
}

GeogridElement moved(GeogridElement el, const Eigen::VectorXd& u) {
  move(el.x, u, 2);
  el.points = line_points(el.x, static_cast<int>(el.points.size()));
  return el;
}

InterfaceElement moved(InterfaceElement el, const Eigen::VectorXd& u) {
  std::vector<Point2> x;
  for (const InterfacePair& pair : el.pairs) x.push_back(pair.at);
  move(x, u, 4);
  const int order = static_cast<int>(x.size()) - 1;
  const std::vector<double> weights = newton_cotes_weights(order);
  for (std::size_t j = 0; j < x.size(); ++j) {
    const LinePoint at = line_point(x, -1 + 2.0 * static_cast<double>(j) / order, weights[j]);
    InterfacePair& pair = el.pairs[j];
    pair.at = x[j], pair.weight = at.weight, pair.s = at.s, pair.n = at.n;
  }
  return el;
}

AnchorElement moved(AnchorElement a, const Eigen::VectorXd& u) {
  a.from.x += u(0), a.from.y += u(1);
  if (u.size() == 4) a.to.x += u(2), a.to.y += u(3);
  const double length = std::hypot(a.to.x - a.from.x, a.to.y - a.from.y);
  a.axis = {(a.to.x - a.from.x) / length, (a.to.y - a.from.y) / length};
  return a;
}

double length_of(const AnchorElement& a) { return std::hypot(a.to.x - a.from.x, a.to.y - a.from.y); }

constexpr double kPositionStep = 1e-5;

template <class Element, class Points>
void add_initial_stress(const Element& el, const Points& pts, const std::vector<int>& dofs, int per_node, double size,
                        const MatrixSink& sink) {
  const auto n = static_cast<Eigen::Index>(dofs.size());
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n, n);
  const double h = kPositionStep * size;
  for (Eigen::Index d = 0; d < n; ++d) {
    if (d % per_node > 1) continue;
    const Eigen::VectorXd step = h * Eigen::VectorXd::Unit(n, d);
    K.col(d) = (forces_of(moved(el, step), pts) - forces_of(moved(el, -step), pts)) / (2 * h);
  }
  sink(dofs, K);
}

double size_of(const Point2& a, const Point2& b) { return std::hypot(b.x - a.x, b.y - a.y); }

}

StructureSetup moved_structures(const StructureSetup& setup, const Eigen::VectorXd& u, StructurePosition position) {
  const double part = position == StructurePosition::Middle ? 0.5 : 1.0;
  StructureSetup out = setup;
  for (PlateElement& el : out.plates) el = moved(el, part * gather(u, el.dofs));
  for (GeogridElement& el : out.geogrids) el = moved(el, part * gather(u, el.dofs));
  for (InterfaceElement& el : out.interfaces) el = moved(el, part * gather(u, dofs_of(el)));
  for (AnchorElement& a : out.anchors) {
    const Eigen::VectorXd ua = gather(u, a.dofs);
    const double before = length_of(a), after = length_of(moved(a, ua));
    a = moved(a, part * ua);
    if (position == StructurePosition::End) continue;
    const double scale = 2 * length_of(a) / (before + after);
    a.axis = {scale * a.axis.x, scale * a.axis.y};
  }
  return out;
}

void add_structure_initial_stress(const StructureSetup& setup, const StructureState& state, const MatrixSink& sink) {
  for (const PlateElement& el : setup.plates)
    add_initial_stress(el, points_of(state, el), el.dofs, kNodeDofs, size_of(el.x.front(), el.x.back()), sink);
  for (const GeogridElement& el : setup.geogrids)
    add_initial_stress(el, points_of(state, el), el.dofs, 2, size_of(el.x.front(), el.x.back()), sink);
  for (const InterfaceElement& el : setup.interfaces)
    add_initial_stress(el, points_of(state, el), dofs_of(el), 4, size_of(el.pairs.front().at, el.pairs.back().at), sink);
  for (const AnchorElement& a : setup.anchors)
    if (!a.prestress) add_initial_stress(a, state.anchors[static_cast<std::size_t>(a.anchor)], a.dofs, 2, length_of(a), sink);
}

void add_structure_forces(const StructureSetup& setup, const StructureState& state, Eigen::VectorXd& f) {
  for (const PlateElement& el : setup.plates) scatter_add(f, el.dofs, forces_of(el, points_of(state, el)));
  for (const GeogridElement& el : setup.geogrids) scatter_add(f, el.dofs, forces_of(el, points_of(state, el)));
  for (const InterfaceElement& el : setup.interfaces) scatter_add(f, dofs_of(el), forces_of(el, points_of(state, el)));
  for (const AnchorElement& a : setup.anchors)
    if (!a.prestress) scatter_add(f, a.dofs, forces_of(a, state.anchors[static_cast<std::size_t>(a.anchor)]));
  for (const HingeElement& h : setup.hinges) {
    if (!h.spring) continue;
    const double M = state.hinges[static_cast<std::size_t>(h.hinge)].N;
    f(h.dofs[0]) += M, f(h.dofs[1]) -= M;
  }
  for (const EmbeddedElement& el : setup.embedded) {
    const auto o = static_cast<std::size_t>(el.beam), k = static_cast<std::size_t>(el.element);
    const StructureState::Embedded& e = state.embedded[o];
    Eigen::VectorXd fe = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(el.dofs.size()));
    for (std::size_t g = 0; g < el.points.size(); ++g) {
      const PlatePoint& pt = e.beam[k][g];
      fe += plate_strain_matrix(el.points[g]).transpose() * Eigen::Vector3d(pt.N, pt.V, pt.M) * el.points[g].weight;
    }
    scatter_add(f, el.dofs, fe);
    for (std::size_t g = 0; g < el.springs.size(); ++g) {
      const EmbeddedSpring& sp = el.springs[g];
      if (sp.dofs.empty()) continue;
      scatter_add(f, sp.dofs, sp.B.transpose() * Eigen::Vector2d(e.axial[k][g].N, e.lateral[k][g].N) * sp.weight);
    }
    if (el.foot) scatter_add(f, el.foot->dofs, el.foot->B.row(0).transpose() * e.foot.N);
  }
  for (const PointSpringElement& el : setup.point_springs)
    for (std::size_t c = 0; c < 3; ++c) f(el.dofs[c]) += state.point_springs[static_cast<std::size_t>(el.spring)][c].N;
  for (const LineSpringElement& el : setup.line_springs) {
    const auto& pts = state.line_springs[static_cast<std::size_t>(el.spring)][static_cast<std::size_t>(el.edge)];
    Eigen::VectorXd fe = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(el.dofs.size()));
    for (std::size_t g = 0; g < el.points.size(); ++g)
      fe += line_spring_matrix(el, el.points[g]).transpose() * Eigen::Vector2d(pts[g][0].N, pts[g][1].N) * el.points[g].weight;
    scatter_add(f, el.dofs, fe);
  }
}

void add_structure_tangent(const StructureSetup& setup, const StructureState& state, bool elastic, const MatrixSink& sink) {
  for (const PlateElement& el : setup.plates) {
    const auto& pts = state.plates[static_cast<std::size_t>(el.plate)][static_cast<std::size_t>(el.edge)];
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(el.dofs.size()), static_cast<Eigen::Index>(el.dofs.size()));
    for (std::size_t g = 0; g < el.points.size(); ++g) {
      const Eigen::MatrixXd B = plate_matrix(el, g);
      K += B.transpose() * plate_tangent(el, pts[g], elastic) * B * el.points[g].weight;
    }
    sink(el.dofs, K);
  }
  for (const GeogridElement& el : setup.geogrids) {
    const auto& pts = state.geogrids[static_cast<std::size_t>(el.geogrid)][static_cast<std::size_t>(el.edge)];
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(el.dofs.size()), static_cast<Eigen::Index>(el.dofs.size()));
    for (std::size_t g = 0; g < el.points.size(); ++g) {
      const BarStrainMatrix B = bar_strain_matrix(el.points[g]);
      K += B.transpose() * (elastic ? el.EA : pts[g].tangent) * B * el.points[g].weight;
    }
    sink(el.dofs, K);
  }
  for (const InterfaceElement& el : setup.interfaces) {
    const auto& pts = state.interfaces[static_cast<std::size_t>(el.interface)][static_cast<std::size_t>(el.edge)];
    const Eigen::Matrix2d De = Eigen::Vector2d(el.k_n, el.k_s).asDiagonal();
    for (std::size_t j = 0; j < el.pairs.size(); ++j) {
      const Eigen::Matrix<double, 2, 4> B = interface_jump_matrix(el, el.pairs[j]);
      const Eigen::MatrixXd K = B.transpose() * (elastic ? De : pts[j].D) * B * el.pairs[j].weight;
      sink(std::vector<int>(el.pairs[j].dofs.begin(), el.pairs[j].dofs.end()), K);
    }
  }
  for (const AnchorElement& a : setup.anchors) {
    if (a.prestress) continue;
    const Eigen::VectorXd B = anchor_strain_vector(a);
    sink(a.dofs, B * B.transpose() * (elastic ? a.law.k : state.anchors[static_cast<std::size_t>(a.anchor)].tangent));
  }
  for (const HingeElement& h : setup.hinges) {
    if (!h.spring) continue;
    const double k = elastic ? h.law.k : state.hinges[static_cast<std::size_t>(h.hinge)].tangent;
    Eigen::Matrix2d K;
    K << k, -k, -k, k;
    sink({h.dofs[0], h.dofs[1]}, K);
  }
  for (const EmbeddedElement& el : setup.embedded) {
    const auto o = static_cast<std::size_t>(el.beam), k = static_cast<std::size_t>(el.element);
    const StructureState::Embedded& e = state.embedded[o];
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(el.dofs.size()), static_cast<Eigen::Index>(el.dofs.size()));
    for (std::size_t g = 0; g < el.points.size(); ++g) {
      const PlateStrainMatrix B = plate_strain_matrix(el.points[g]);
      const PlateTangent D = elastic ? plate_elastic_matrix(el.section) : e.beam[k][g].D;
      K += B.transpose() * D * B * el.points[g].weight;
    }
    sink(el.dofs, K);
    for (std::size_t g = 0; g < el.springs.size(); ++g) {
      const EmbeddedSpring& sp = el.springs[g];
      if (sp.dofs.empty()) continue;
      const Eigen::Vector2d kt = elastic ? Eigen::Vector2d(sp.axial.k, sp.lateral.k)
                                         : Eigen::Vector2d(e.axial[k][g].tangent, e.lateral[k][g].tangent);
      sink(sp.dofs, sp.B.transpose() * kt.asDiagonal() * sp.B * sp.weight);
    }
    if (el.foot) {
      const Eigen::RowVectorXd B = el.foot->B.row(0);
      sink(el.foot->dofs, B.transpose() * B * (elastic ? el.foot->axial.k : e.foot.tangent));
    }
  }
  for (const PointSpringElement& el : setup.point_springs)
    for (std::size_t c = 0; c < 3; ++c)
      if (el.k[c] > 0) sink({el.dofs[c]}, Eigen::MatrixXd::Constant(1, 1, el.k[c]));
  for (const LineSpringElement& el : setup.line_springs) {
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(el.dofs.size()), static_cast<Eigen::Index>(el.dofs.size()));
    for (const LinePoint& g : el.points) {
      const Eigen::MatrixXd B = line_spring_matrix(el, g);
      K += B.transpose() * Eigen::Vector2d(el.k_s, el.k_n).asDiagonal() * B * g.weight;
    }
    sink(el.dofs, K);
  }
}

namespace {

Eigen::MatrixXd beam_mass(const std::vector<Point2>& x, const PlateSection& section, double w, double gravity,
                          const std::vector<double>& node_r) {
  const int nodes = static_cast<int>(x.size());
  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(kNodeDofs * nodes, kNodeDofs * nodes);
  const Eigen::Vector3d rho = w / gravity * Eigen::Vector3d(1, 1, section.EI / section.EA);
  for (const LinePoint& g : line_points(x, nodes)) {
    const double weight = node_r.empty() ? g.weight : g.weight * radius_at(node_r, g);
    for (int i = 0; i < nodes; ++i)
      for (int j = 0; j < nodes; ++j)
        for (int k = 0; k < kNodeDofs; ++k) M(kNodeDofs * i + k, kNodeDofs * j + k) += rho(k) * g.N(i) * g.N(j) * weight;
  }
  return M;
}

}

void add_structure_dynamics(const StructureSetup& setup, double gravity, const MatrixSink& mass, const MatrixSink& damping) {
  const auto add = [&](const std::vector<int>& dofs, const Eigen::MatrixXd& M, const Eigen::MatrixXd& K,
                       const RayleighDamping& r) {
    mass(dofs, M);
    damping(dofs, r.alpha * M + r.beta * K);
  };
  for (const PlateElement& el : setup.plates) {
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(el.dofs.size()), static_cast<Eigen::Index>(el.dofs.size()));
    for (std::size_t g = 0; g < el.points.size(); ++g) {
      const Eigen::MatrixXd B = plate_matrix(el, g);
      K += B.transpose() * plate_tangent(el, PlatePoint{}, true) * B * el.points[g].weight;
    }
    add(el.dofs, beam_mass(el.x, el.section, el.w, gravity, el.node_r), K, el.rayleigh);
  }
  for (const EmbeddedElement& el : setup.embedded) {
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(el.dofs.size()), static_cast<Eigen::Index>(el.dofs.size()));
    for (const LinePoint& g : el.points) {
      const PlateStrainMatrix B = plate_strain_matrix(g);
      K += B.transpose() * plate_elastic_matrix(el.section) * B * g.weight;
    }
    add(el.dofs, beam_mass(el.x, el.section, el.w, gravity, {}), K, el.rayleigh);
  }
}

void add_skin_friction_tangent(const StructureSetup& setup, const StructureState& state, const StressMatrixAt& soil,
                               const std::function<void(const std::vector<int>& rows, const std::vector<int>& columns, const Eigen::MatrixXd& K)>& sink) {
  for (const EmbeddedElement& el : setup.embedded) {
    const StructureState::Embedded& e = state.embedded[static_cast<std::size_t>(el.beam)];
    const auto k = static_cast<std::size_t>(el.element);
    for (std::size_t g = 0; g < el.springs.size(); ++g) {
      const EmbeddedSpring& sp = el.springs[g];
      if (sp.dofs.empty() || !e.axial[k][g].at_bound || e.skin[k][g].slope == 0) continue;
      const std::size_t beam_dofs = 2 * el.x.size();
      Eigen::RowVectorXd pressure = Eigen::RowVectorXd::Zero(static_cast<Eigen::Index>(sp.dofs.size() - beam_dofs));
      for (Eigen::Index q = 0; q < sp.stress_weights.size(); ++q)
        pressure += sp.stress_weights(q) * sp.pressure * soil(static_cast<std::size_t>(sp.host), static_cast<std::size_t>(q));
      const double sign = std::copysign(1.0, e.axial[k][g].N);
      sink(sp.dofs, {sp.dofs.begin() + static_cast<std::ptrdiff_t>(beam_dofs), sp.dofs.end()},
           sp.B.row(0).transpose() * pressure * (sign * e.skin[k][g].slope * sp.weight));
    }
  }
}

void finish_prestress(const StructureSetup& setup, double sum_m_stage, StructureState& state) {
  for (const AnchorElement& a : setup.anchors) {
    if (!a.prestress) continue;
    AnchorPoint& pt = state.anchors[static_cast<std::size_t>(a.anchor)];
    pt.N += sum_m_stage * (*a.prestress - pt.N);
    pt.at_bound = false;
    pt.tangent = a.law.k;
  }
}

StructureResults structure_results(const Project& p, const StructureMesh& sm, const StructureSetup& setup,
                                   const StructureState& state, const std::vector<Point2>& displacement,
                                   const Eigen::VectorXd& u_reported) {
  const Structures& s = p.structures;
  const int P = order_of(p.mesh);
  StructureResults r;
  r.plates.resize(s.plates.size());
  r.geogrids.resize(s.geogrids.size());
  r.interfaces.resize(s.interfaces.size());
  r.anchor_forces.assign(s.anchors.size(), 0.0);
  for (const PlateElement& el : setup.plates) {
    const auto& pts = state.plates[static_cast<std::size_t>(el.plate)][static_cast<std::size_t>(el.edge)];
    LineForces& lf = r.plates[static_cast<std::size_t>(el.plate)];
    lf.edges.push_back(sm.edges_of_line[static_cast<std::size_t>(s.plates[static_cast<std::size_t>(el.plate)].line)]
                                       [static_cast<std::size_t>(el.edge)]);
    std::vector<double> N, Q, M;
    std::vector<bool> plastic;
    for (const PlatePoint& pt : pts) N.push_back(pt.N), Q.push_back(-pt.V), M.push_back(pt.M), plastic.push_back(pt.plastic);
    push_line_values(P, el.points, N, lf.N);
    push_line_values(P, el.points, Q, lf.Q);
    push_line_values(P, el.points, M, lf.M);
    lf.plastic.push_back(nodal_flags(P, el.points, plastic));
    if (el.node_r.empty()) continue;
    std::vector<double> N_theta, M_theta;
    for (const PlatePoint& pt : pts) N_theta.push_back(pt.N_theta), M_theta.push_back(pt.M_theta);
    push_line_values(P, el.points, N_theta, lf.N_hoop);
    push_line_values(P, el.points, M_theta, lf.M_hoop);
  }
  for (const GeogridElement& el : setup.geogrids) {
    const auto& pts = state.geogrids[static_cast<std::size_t>(el.geogrid)][static_cast<std::size_t>(el.edge)];
    LineForces& lf = r.geogrids[static_cast<std::size_t>(el.geogrid)];
    lf.edges.push_back(sm.edges_of_line[static_cast<std::size_t>(s.geogrids[static_cast<std::size_t>(el.geogrid)].line)]
                                       [static_cast<std::size_t>(el.edge)]);
    std::vector<double> N;
    std::vector<bool> plastic;
    for (const BarPoint& pt : pts) N.push_back(pt.N), plastic.push_back(pt.plastic);
    push_line_values(P, el.points, N, lf.N);
    lf.plastic.push_back(nodal_flags(P, el.points, plastic));
  }
  for (const InterfaceElement& el : setup.interfaces) {
    const auto& pts = state.interfaces[static_cast<std::size_t>(el.interface)][static_cast<std::size_t>(el.edge)];
    InterfaceStresses& is = r.interfaces[static_cast<std::size_t>(el.interface)];
    is.edges.push_back(sm.edges_of_line[static_cast<std::size_t>(s.interfaces[static_cast<std::size_t>(el.interface)].line)]
                                       [static_cast<std::size_t>(el.edge)]);
    std::vector<double> sn, tau, slip, opening;
    std::vector<int> status;
    for (std::size_t j = 0; j < el.pairs.size(); ++j) {
      const Point2& ul = displacement[static_cast<std::size_t>(el.pairs[j].dofs[0] / kNodeDofs)];
      const Point2& us = displacement[static_cast<std::size_t>(el.pairs[j].dofs[2] / kNodeDofs)];
      const double dx = us.x - ul.x, dy = us.y - ul.y;
      sn.push_back(pts[j].sigma_n), tau.push_back(pts[j].tau), status.push_back(pts[j].status);
      const InterfacePair& pair = el.pairs[j];
      slip.push_back(pair.s.x * dx + pair.s.y * dy);
      opening.push_back(el.side * (pair.n.x * dx + pair.n.y * dy));
    }
    is.sigma_n.push_back(sn), is.tau.push_back(tau), is.slip.push_back(slip), is.opening.push_back(opening);
    is.status.push_back(status);
  }
  for (const AnchorElement& a : setup.anchors) r.anchor_forces[static_cast<std::size_t>(a.anchor)] = state.anchors[static_cast<std::size_t>(a.anchor)].N;
  r.rotation.assign(p.mesh.nodes.size(), 0.0);
  for (std::size_t n = 0; n < p.mesh.nodes.size(); ++n)
    if (setup.rotation_free[n]) r.rotation[n] = u_reported(node_dof(static_cast<int>(n), 2));
  for (const HingeElement& h : setup.hinges) {
    const AnchorPoint& pt = state.hinges[static_cast<std::size_t>(h.hinge)];
    r.hinges.push_back({h.plate, h.end, u_reported(h.dofs[0]), h.spring ? pt.N : 0.0, h.spring && pt.at_bound});
  }
  r.embedded_beams.resize(s.embedded_beams.size());
  for (const EmbeddedElement& el : setup.embedded) {
    const auto o = static_cast<std::size_t>(el.beam), k = static_cast<std::size_t>(el.element);
    const StructureState::Embedded& e = state.embedded[o];
    EmbeddedBeamForces& out = r.embedded_beams[o];
    out.x.push_back(el.x);
    std::vector<Point2> u;
    for (std::size_t j = 0; j < el.x.size(); ++j) u.push_back({u_reported(el.dofs[kNodeDofs * j]), u_reported(el.dofs[kNodeDofs * j + 1])});
    out.displacement.push_back(u);
    std::vector<double> N, Q, M, ts, tn;
    for (const PlatePoint& pt : e.beam[k]) N.push_back(pt.N), Q.push_back(-pt.V), M.push_back(pt.M);
    for (std::size_t g = 0; g < el.springs.size(); ++g) ts.push_back(e.axial[k][g].N), tn.push_back(e.lateral[k][g].N);
    push_line_values(P, el.points, N, out.N);
    push_line_values(P, el.points, Q, out.Q);
    push_line_values(P, el.points, M, out.M);
    push_line_values(P, el.skin_points, ts, out.skin);
    push_line_values(P, el.skin_points, tn, out.lateral);
    std::vector<double> limit;
    for (const SkinLimit& l : e.skin[k]) limit.push_back(l.value);
    if (std::all_of(limit.begin(), limit.end(), [](double v) { return std::isfinite(v); })) push_line_values(P, el.skin_points, limit, out.skin_limit);
    else out.skin_limit.emplace_back(limit.size(), kUnbounded);
    if (el.foot) out.foot_force = e.foot.N;
  }
  r.point_springs.resize(s.point_springs.size());
  for (const PointSpringElement& el : setup.point_springs) {
    const auto& pts = state.point_springs[static_cast<std::size_t>(el.spring)];
    r.point_springs[static_cast<std::size_t>(el.spring)] = {pts[0].N, pts[1].N, pts[2].N};
  }
  r.line_springs.resize(s.line_springs.size());
  for (const LineSpringElement& el : setup.line_springs) {
    const auto& pts = state.line_springs[static_cast<std::size_t>(el.spring)][static_cast<std::size_t>(el.edge)];
    LineSpringTractions& out = r.line_springs[static_cast<std::size_t>(el.spring)];
    out.edges.push_back(sm.edges_of_line[static_cast<std::size_t>(s.line_springs[static_cast<std::size_t>(el.spring)].line)]
                                        [static_cast<std::size_t>(el.edge)]);
    std::vector<double> ts, tn;
    for (const auto& pt : pts) ts.push_back(pt[0].N), tn.push_back(pt[1].N);
    push_line_values(P, el.points, ts, out.t_s);
    push_line_values(P, el.points, tn, out.t_n);
  }
  return r;
}

Stress4 linear_stress_fit(const std::vector<Point2>& at, const std::vector<Stress4>& sigma, const Point2& x) {
  const Eigen::VectorXd w = linear_fit_weights(at, x);
  Stress4 out = Stress4::Zero();
  for (std::size_t i = 0; i < sigma.size(); ++i) out += w(static_cast<Eigen::Index>(i)) * sigma[i];
  return out;
}

}
