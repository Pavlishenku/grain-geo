#include "tunnel_project.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../core.h"
#include "arc.h"

namespace grain::geo {
namespace {

constexpr double kSameVertex = 1e-7;

[[noreturn]] void refuse(const std::string& tunnel, const std::string& what) { throw Error("tunnel « " + tunnel + " » : " + what); }

double distance(const Point2& a, const Point2& b) { return std::hypot(a.x - b.x, a.y - b.y); }

SoilPolygon polygon_of(const std::vector<TunnelSide>& contour, double refinement) {
  SoilPolygon p;
  p.refinement = refinement;
  for (const TunnelSide& s : contour) p.vertices.push_back(s.a), p.arc_angles.push_back(s.arc_angle);
  return p;
}

template <class Material>
void check_material(const std::string& tunnel, const std::optional<int>& index, const std::vector<Material>& materials, const char* what) {
  if (index && (*index < 0 || *index >= static_cast<int>(materials.size()))) refuse(tunnel, std::string("matériau absent du projet, ") + what);
}

void check_supports(const std::string& tunnel, const TunnelSection& section, const TunnelSupports& s, const Structures& all) {
  check_material(tunnel, s.lining, all.plate_materials, "revêtement");
  check_material(tunnel, s.temporary, all.plate_materials, "soutènement provisoire");
  check_material(tunnel, s.bolt, all.embedded_materials, "boulons");
  check_material(tunnel, s.free_part, all.anchor_materials, "partie libre des boulons");
  if (s.interface_factor && !(*s.interface_factor > 0 && *s.interface_factor <= 1)) refuse(tunnel, "R_inter dans ]0 ; 1] attendu");
  if (section.bolts.empty()) return;
  if (!s.bolt) refuse(tunnel, "les boulons n'ont pas de matériau");
  if (!(s.free_length >= 0)) refuse(tunnel, "partie libre des boulons de longueur positive ou nulle attendue");
  if (s.free_length == 0) return;
  if (!s.free_part) refuse(tunnel, "la partie libre des boulons n'a pas de matériau d'ancrage");
  if (all.embedded_materials[static_cast<std::size_t>(*s.bolt)].behaviour == EmbeddedBeamMaterial::Behaviour::Pile)
    refuse(tunnel, "la partie scellée d'un boulon à partie libre demande un matériau de scellement ou de câble");
  for (const RadialBolts& row : section.bolts)
    if (!(s.free_length < row.length)) refuse(tunnel, "la partie libre doit être plus courte que les boulons");
}

int add_line(Geometry& g, const Point2& a, const Point2& b, double arc_angle, double refinement, bool interface) {
  GeometryLine line;
  line.a = a, line.b = b, line.arc_angle = arc_angle, line.refinement = refinement;
  line.interface_right = interface;
  g.lines.push_back(line);
  return static_cast<int>(g.lines.size()) - 1;
}

int add_plate(Structures& s, const std::string& name, int line, int material) {
  Plate p;
  p.name = name, p.line = line, p.material = material;
  s.plates.push_back(p);
  return static_cast<int>(s.plates.size()) - 1;
}

void add_contour(Geometry& g, Structures& s, Tunnel& t, const TunnelSupports& supports) {
  int number = 0;
  for (const TunnelSide& side : t.layout.contour) {
    t.lining_plates.push_back(-1), t.lining_interfaces.push_back(-1);
    if (side.on_axis) {
      t.contour_lines.push_back(-1);
      continue;
    }
    const std::string rank = " " + std::to_string(++number);
    const int line = add_line(g, side.a, side.b, side.arc_angle, t.section.refinement, supports.interface_factor.has_value());
    t.contour_lines.push_back(line);
    if (supports.lining) t.lining_plates.back() = add_plate(s, t.name + ", revêtement" + rank, line, *supports.lining);
    if (!supports.interface_factor) continue;
    Interface i;
    i.name = t.name + ", interface" + rank;
    i.line = line, i.side = Interface::Side::Right, i.R_inter = *supports.interface_factor;
    s.interfaces.push_back(i);
    t.lining_interfaces.back() = static_cast<int>(s.interfaces.size()) - 1;
  }
}

void add_dividers(Geometry& g, Structures& s, Tunnel& t, const TunnelSupports& supports) {
  int number = 0;
  for (const TunnelDividerPart& part : t.layout.dividers) {
    t.divider_lines.push_back(add_line(g, part.a, part.b, 0, t.section.refinement, false));
    t.divider_plates.push_back(supports.temporary ? add_plate(s, t.name + ", soutènement provisoire " + std::to_string(++number),
                                                              t.divider_lines.back(), *supports.temporary)
                                                  : -1);
  }
}

int point_at(Geometry& g, const Point2& at) {
  g.points.push_back({at, 1.0});
  return static_cast<int>(g.points.size()) - 1;
}

void add_bolts(Geometry& g, Structures& s, Tunnel& t, const TunnelSupports& supports) {
  int number = 0;
  for (const TunnelBolt& bolt : t.layout.bolts) {
    const std::string name = t.name + ", boulon " + std::to_string(++number);
    const int head = point_at(g, bolt.head);
    EmbeddedBeam beam;
    beam.name = name, beam.head = bolt.head, beam.foot = bolt.foot, beam.material = *supports.bolt;
    t.free_parts.push_back(-1);
    if (supports.free_length > 0) {
      const double share = supports.free_length / distance(bolt.head, bolt.foot);
      beam.head = {bolt.head.x + share * (bolt.foot.x - bolt.head.x), bolt.head.y + share * (bolt.foot.y - bolt.head.y)};
      Anchor free;
      free.name = name + ", partie libre";
      free.point_a = head, free.material = *supports.free_part;
      free.embedded_b = static_cast<int>(s.embedded_beams.size());
      s.anchors.push_back(free);
      t.free_parts.back() = static_cast<int>(s.anchors.size()) - 1;
    } else {
      beam.head_point = head, beam.connection = supports.bolt_connection;
    }
    s.embedded_beams.push_back(beam);
    t.bolts.push_back(static_cast<int>(s.embedded_beams.size()) - 1);
  }
}

void add_axis_springs(Geometry& g, Structures& s, Tunnel& t) {
  const double tolerance = kSameVertex * std::sqrt(t.layout.area);
  const auto hold = [&](const Point2& p, int plate) {
    if (plate < 0 || std::fabs(p.x - t.section.origin.x) > tolerance) return;
    if (std::any_of(t.axis_points.begin(), t.axis_points.end(), [&](const Point2& q) { return distance(p, q) <= tolerance; })) return;
    PointSpring spring;
    spring.name = t.name + ", axe " + std::to_string(t.axis_points.size() + 1);
    spring.point = point_at(g, p);
    spring.k_phi = kAxisStiffness * s.plate_materials[static_cast<std::size_t>(s.plates[static_cast<std::size_t>(plate)].material)].EI;
    s.point_springs.push_back(spring);
    t.axis_springs.push_back(static_cast<int>(s.point_springs.size()) - 1);
    t.axis_points.push_back(p);
  };
  for (std::size_t k = 0; k < t.layout.contour.size(); ++k)
    for (const Point2& p : {t.layout.contour[k].a, t.layout.contour[k].b}) hold(p, t.lining_plates[k]);
  for (std::size_t k = 0; k < t.layout.dividers.size(); ++k)
    for (const Point2& p : {t.layout.dividers[k].a, t.layout.dividers[k].b}) hold(p, t.divider_plates[k]);
}

using Loop = std::vector<Point2>;

bool inside_loops(const std::vector<Loop>& loops, const Point2& p) {
  bool in = false;
  for (const Loop& loop : loops)
    for (std::size_t k = 0; k < loop.size(); ++k) {
      const Point2 &a = loop[k], &b = loop[(k + 1) % loop.size()];
      if ((a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x)) in = !in;
    }
  return in;
}

bool along(const std::vector<Loop>& loops, const Point2& a, const Point2& b, double tolerance) {
  for (const Loop& loop : loops)
    for (std::size_t k = 0; k < loop.size(); ++k) {
      const Point2 &p = loop[k], &q = loop[(k + 1) % loop.size()];
      if ((distance(p, a) <= tolerance && distance(q, b) <= tolerance) || (distance(p, b) <= tolerance && distance(q, a) <= tolerance)) return true;
    }
  return false;
}

Point2 first_vertex_after(const TunnelSide& s) {
  if (s.arc_angle == 0) return s.b;
  const Arc arc = arc_from_chord(s.a, s.b, s.arc_angle, "tunnel");
  return arc_point(arc, 1.0 / arc_chord_count(arc));
}

Partition partition_of(const std::vector<TunnelSide>& contour, const std::vector<TunnelDividerPart>& dividers) {
  Geometry g;
  g.polygons = {polygon_of(contour, 1.0)};
  for (const TunnelDividerPart& d : dividers) g.lines.push_back({d.a, d.b});
  return partition(g);
}

class Construction {
 public:
  Construction(const Project& project, const Partition& partition, const Tunnel& tunnel, const TunnelSequence& sequence, int parent)
      : project_(project), tunnel_(tunnel), sequence_(sequence), regions_(tunnel_regions(tunnel, partition)), parent_(parent) {
    if (parent < 0 || parent >= static_cast<int>(project.phases.size())) refuse(tunnel.name, "phase parente inexistante");
    state_ = project.phases[static_cast<std::size_t>(parent)];
    if (keeps_construction(state_.type) || state_.sum_m_stage < 1)
      refuse(tunnel.name, "la phase parente « " + state_.name + " » ne peut être suivie d'un creusement");
    if (state_.cluster_active.size() != partition.clusters.size() || state_.cluster_material.size() != partition.clusters.size())
      refuse(tunnel.name, "la phase parente ne correspond pas aux clusters de la géométrie");
    const Structures& s = project.structures;
    state_.plate_active.resize(s.plates.size()), state_.interface_active.resize(s.interfaces.size());
    state_.anchor_active.resize(s.anchors.size()), state_.embedded_active.resize(s.embedded_beams.size());
    state_.point_spring_active.resize(s.point_springs.size());
    state_.type = Phase::Type::Plastic;
    state_.anchor_prestress.clear(), state_.cluster_volumetric_strain.clear(), state_.plate_contraction.clear();
    state_.plate_heating.clear(), state_.anchor_heating.clear(), state_.embedded_heating.clear();
    state_.thermal = {};
    state_.reset_displacements = state_.reset_small_strain = false;
    state_.time_interval = 0;
    state_.control = {};
    if (!tunnel.layout.intrados.empty()) {
      if (!sequence.lining_soil) refuse(tunnel.name, "le revêtement épais n'a pas de matériau");
      if (*sequence.lining_soil < 0 || *sequence.lining_soil >= static_cast<int>(project.materials.size()))
        refuse(tunnel.name, "matériau du revêtement épais absent du projet");
    }
    read_stages();
  }

  std::vector<Phase> phases() {
    std::visit([&](const auto& method) { build(method); }, sequence_.method);
    return std::move(phases_);
  }

 private:
  void read_stages() {
    stages_ = sequence_.stages;
    if (stages_.empty())
      for (std::size_t r = 0; r < regions_.size(); ++r) stages_.push_back({static_cast<int>(r)});
    std::vector<int> all;
    for (const auto& stage : stages_) all.insert(all.end(), stage.begin(), stage.end());
    std::sort(all.begin(), all.end());
    std::vector<int> expected(regions_.size());
    std::iota(expected.begin(), expected.end(), 0);
    if (all != expected)
      refuse(tunnel_.name, "les étapes doivent prendre une fois chacune des " + std::to_string(regions_.size()) + " parties de l'excavation");
  }

  void build(const Deconfinement& method) {
    if (!(method.ratio > 0 && method.ratio <= 1)) refuse(tunnel_.name, "taux de déconfinement dans ]0 ; 1] attendu");
    for (std::size_t k = 0; k < stages_.size(); ++k) {
      excavate(stages_[k]);
      add("excavation" + rank(k)).sum_m_stage = method.ratio;
      install(stages_[k]);
      add("soutènement" + rank(k));
    }
  }

  void build(const LiningContraction& method) {
    for (std::size_t k = 0; k < stages_.size(); ++k) {
      excavate(stages_[k]);
      install(stages_[k]);
      add("excavation et soutènement" + rank(k));
    }
    contract(add("contraction"), method.loss);
  }

  void build(const ShieldTunnelling& method) {
    if (!sequence_.stages.empty() && stages_.size() > 1) refuse(tunnel_.name, "le tunnelier excave toute la section en une étape");
    if (!(method.pressure >= 0) || !std::isfinite(method.pressure) || !std::isfinite(method.pressure_inc))
      refuse(tunnel_.name, "pression d'injection positive ou nulle attendue");
    std::vector<int> all(regions_.size());
    std::iota(all.begin(), all.end(), 0);
    excavate(all);
    support(true);
    contract(add("bouclier"), method.loss);
    support(false);
    Phase& grouting = add("injection");
    for (const TunnelSide& side : tunnel_.layout.contour)
      if (!side.on_axis) grouting.loads.push_back(grout_on(side, method));
    install(all);
    const bool thick = !tunnel_.layout.intrados.empty();
    if (thick) support(false);
    add("revêtement");
  }

  void excavate(const std::vector<int>& stage) {
    for (const int r : stage) {
      dug_.push_back(r);
      for (const auto* clusters : {&regions_[static_cast<std::size_t>(r)].core, &regions_[static_cast<std::size_t>(r)].lining})
        for (const int c : *clusters) state_.cluster_active[static_cast<std::size_t>(c)] = false;
    }
    for (std::size_t d = 0; d < tunnel_.divider_plates.size(); ++d)
      if (tunnel_.divider_plates[d] >= 0 && dug_sides_of_divider(static_cast<int>(d)) != 1)
        state_.plate_active[static_cast<std::size_t>(tunnel_.divider_plates[d])] = false;
  }

  void install(const std::vector<int>& stage) {
    support(true);
    for (const int r : stage)
      for (const int c : regions_[static_cast<std::size_t>(r)].lining) {
        state_.cluster_active[static_cast<std::size_t>(c)] = true;
        state_.cluster_material[static_cast<std::size_t>(c)] = *sequence_.lining_soil;
      }
    for (std::size_t d = 0; d < tunnel_.divider_plates.size(); ++d)
      if (tunnel_.divider_plates[d] >= 0 && dug_sides_of_divider(static_cast<int>(d)) == 1)
        state_.plate_active[static_cast<std::size_t>(tunnel_.divider_plates[d])] = true;
    for (std::size_t b = 0; b < tunnel_.bolts.size(); ++b) {
      if (!head_uncovered(tunnel_.layout.bolts[b].head)) continue;
      state_.embedded_active[static_cast<std::size_t>(tunnel_.bolts[b])] = true;
      if (tunnel_.free_parts[b] >= 0) state_.anchor_active[static_cast<std::size_t>(tunnel_.free_parts[b])] = true;
    }
  }

  void support(bool on) {
    for (const int r : dug_)
      for (const int side : regions_[static_cast<std::size_t>(r)].sides) {
        const std::size_t k = static_cast<std::size_t>(side);
        if (tunnel_.lining_plates[k] >= 0) state_.plate_active[static_cast<std::size_t>(tunnel_.lining_plates[k])] = on;
        if (tunnel_.lining_interfaces[k] >= 0) state_.interface_active[static_cast<std::size_t>(tunnel_.lining_interfaces[k])] = on;
      }
  }

  void contract(Phase& phase, double loss) {
    if (!(std::fabs(loss) < 1)) refuse(tunnel_.name, "contraction entre −100 % et 100 % attendue");
    if (std::all_of(tunnel_.lining_plates.begin(), tunnel_.lining_plates.end(), [](int p) { return p < 0; }))
      refuse(tunnel_.name, "la contraction s'applique à des plaques : donnez un matériau de plaque au revêtement");
    phase.plate_contraction.assign(project_.structures.plates.size(), 0.0);
    for (const int p : tunnel_.lining_plates)
      if (p >= 0) phase.plate_contraction[static_cast<std::size_t>(p)] = loss;
  }

  LineLoad grout_on(const TunnelSide& side, const ShieldTunnelling& method) const {
    LineLoad l;
    l.a = side.a, l.b = side.b, l.arc_angle = side.arc_angle;
    l.frame = LineLoad::Frame::Local;
    l.qy = -method.pressure, l.qy_inc = -method.pressure_inc;
    l.y_ref = tunnel_.layout.y_max;
    return l;
  }

  bool dug(int region) const { return std::find(dug_.begin(), dug_.end(), region) != dug_.end(); }
  int dug_sides_of_divider(int part) const {
    int n = 0;
    for (std::size_t r = 0; r < regions_.size(); ++r) {
      const auto& d = regions_[r].dividers;
      n += dug(static_cast<int>(r)) && std::find(d.begin(), d.end(), part) != d.end();
    }
    return n;
  }
  bool head_uncovered(const Point2& head) const {
    const double tolerance = kSameVertex * std::sqrt(tunnel_.layout.area);
    for (const int r : dug_)
      for (const int k : regions_[static_cast<std::size_t>(r)].sides) {
        const TunnelSide& s = tunnel_.layout.contour[static_cast<std::size_t>(k)];
        if (!s.on_axis && (distance(s.a, head) <= tolerance || distance(s.b, head) <= tolerance)) return true;
      }
    return false;
  }

  void hold_axis_ends(Phase& phase) const {
    for (std::size_t k = 0; k < tunnel_.axis_springs.size(); ++k)
      phase.point_spring_active[static_cast<std::size_t>(tunnel_.axis_springs[k])] = axis_end_built(phase, tunnel_.axis_points[k]);
  }
  bool axis_end_built(const Phase& phase, const Point2& at) const {
    const double tolerance = kSameVertex * std::sqrt(tunnel_.layout.area);
    const auto ends_there = [&](int plate, const Point2& a, const Point2& b) {
      return plate >= 0 && phase.plate_active[static_cast<std::size_t>(plate)] && (distance(a, at) <= tolerance || distance(b, at) <= tolerance);
    };
    for (std::size_t k = 0; k < tunnel_.layout.contour.size(); ++k)
      if (ends_there(tunnel_.lining_plates[k], tunnel_.layout.contour[k].a, tunnel_.layout.contour[k].b)) return true;
    for (std::size_t k = 0; k < tunnel_.layout.dividers.size(); ++k)
      if (ends_there(tunnel_.divider_plates[k], tunnel_.layout.dividers[k].a, tunnel_.layout.dividers[k].b)) return true;
    return false;
  }

  std::string rank(std::size_t stage) const { return stages_.size() > 1 ? " " + std::to_string(stage + 1) : ""; }
  Phase& add(const std::string& what) {
    Phase p = state_;
    p.name = tunnel_.name + ", " + what;
    p.parent = phases_.empty() ? parent_ : static_cast<int>(project_.phases.size() + phases_.size()) - 1;
    hold_axis_ends(p);
    phases_.push_back(p);
    return phases_.back();
  }

  const Project& project_;
  const Tunnel& tunnel_;
  const TunnelSequence& sequence_;
  std::vector<TunnelRegion> regions_;
  int parent_;
  std::vector<std::vector<int>> stages_;
  Phase state_;
  std::vector<int> dug_;
  std::vector<Phase> phases_;
};

}

Tunnel add_tunnel(Geometry& geometry, Structures& structures, const std::string& name, const TunnelSection& section,
                  const TunnelSupports& supports) {
  check_supports(name, section, supports, structures);
  if (!(section.refinement > 0)) refuse(name, "facteur de raffinement strictement positif attendu");
  Tunnel t;
  t.name = name, t.section = section, t.layout = tunnel_layout(section);
  geometry.polygons.push_back(polygon_of(t.layout.contour, section.refinement));
  t.contour_polygon = static_cast<int>(geometry.polygons.size()) - 1;
  if (!t.layout.intrados.empty()) {
    geometry.polygons.push_back(polygon_of(t.layout.intrados, section.refinement));
    t.intrados_polygon = t.contour_polygon + 1;
  }
  add_contour(geometry, structures, t, supports);
  add_dividers(geometry, structures, t, supports);
  add_bolts(geometry, structures, t, supports);
  if (section.symmetry == TunnelSection::Symmetry::HalfModel) add_axis_springs(geometry, structures, t);
  return t;
}

std::vector<TunnelRegion> tunnel_regions(const Tunnel& tunnel, const Partition& whole) {
  const TunnelLayout& layout = tunnel.layout;
  const double tolerance = kSameVertex * std::sqrt(layout.area);
  std::vector<Cluster> faces = partition_of(layout.contour, layout.dividers).clusters;
  const auto centre = [](const Cluster& c) {
    Point2 sum;
    for (const Point2& p : c.boundary[0]) sum.x += p.x, sum.y += p.y;
    const double n = static_cast<double>(c.boundary[0].size());
    return Point2{sum.x / n, sum.y / n};
  };
  const auto top = [](const Cluster& c) {
    return std::max_element(c.boundary[0].begin(), c.boundary[0].end(), [](const Point2& p, const Point2& q) { return p.y < q.y; })->y;
  };
  std::sort(faces.begin(), faces.end(), [&](const Cluster& p, const Cluster& q) {
    const double a = top(p), b = top(q);
    return std::fabs(a - b) > tolerance ? a > b : centre(p).x < centre(q).x;
  });
  std::vector<Loop> hollow;
  if (!layout.intrados.empty()) hollow = partition_of(layout.intrados, {}).clusters.at(0).boundary;

  std::vector<TunnelRegion> regions;
  for (const Cluster& face : faces) {
    TunnelRegion r;
    r.centre = centre(face);
    for (std::size_t c = 0; c < whole.clusters.size(); ++c) {
      const Point2& p = whole.clusters[c].interior;
      if (!inside_loops(face.boundary, p)) continue;
      (hollow.empty() || inside_loops(hollow, p) ? r.core : r.lining).push_back(static_cast<int>(c));
    }
    if (r.core.empty()) refuse(tunnel.name, "une partie de l'excavation n'a pas de cluster : la géométrie a changé");
    for (std::size_t k = 0; k < layout.contour.size(); ++k)
      if (along(face.boundary, layout.contour[k].a, first_vertex_after(layout.contour[k]), tolerance)) r.sides.push_back(static_cast<int>(k));
    for (std::size_t k = 0; k < layout.dividers.size(); ++k)
      if (along(face.boundary, layout.dividers[k].a, layout.dividers[k].b, tolerance)) r.dividers.push_back(static_cast<int>(k));
    regions.push_back(r);
  }
  return regions;
}

std::vector<Phase> tunnel_phases(const Project& project, const Partition& partition, const Tunnel& tunnel, const TunnelSequence& sequence,
                                 int parent) {
  return Construction(project, partition, tunnel, sequence, parent).phases();
}

double panet_deconfinement(double distance, double radius) {
  if (!(distance >= 0) || !(radius > 0)) throw Error("taux de déconfinement : distance au front positive ou nulle et rayon strictement positif attendus");
  constexpr double at_face = 0.25, reach = 0.75;
  const double left = reach * radius / (reach * radius + distance);
  return at_face + (1 - at_face) * (1 - left * left);
}

}
