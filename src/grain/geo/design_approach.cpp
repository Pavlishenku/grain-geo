#include "grain/geo/design_approach.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "grain/core.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

namespace {

using Model = SoilMaterial::Model;
using Drainage = SoilMaterial::Drainage;

constexpr double kDegree = kPi / 180;

[[noreturn]] void refuse(const std::string& who, const std::string& why) { throw Error("approche de calcul " + who + " : " + why); }

std::string quoted(const std::string& name) { return "« " + name + " »"; }

double reduced_angle(double phi, double gamma) { return std::atan(std::tan(phi * kDegree) / gamma) / kDegree; }

bool undrained_cohesion(const SoilMaterial& m) {
  return m.drainage == Drainage::UndrainedB || m.drainage == Drainage::UndrainedC;
}

void reduce_strength(SoilMaterial& m, const DesignApproach::Materials& f) {
  const double gamma_c = undrained_cohesion(m) ? f.undrained_strength : f.cohesion;
  m.c /= gamma_c, m.c_inc /= gamma_c, m.tensile_strength /= gamma_c;
  m.phi = reduced_angle(m.phi, f.tan_phi);
  m.psi = std::min(m.psi, m.phi);
}

void keep_K0_nc(std::optional<double>& K0_nc, const SoilMaterial& characteristic) {
  if (!K0_nc && !undrained_cohesion(characteristic)) K0_nc = 1 - std::sin(characteristic.phi * kDegree);
}

void reduce_jointed_rock(SoilMaterial& m, const DesignApproach::Materials& f) {
  const auto reduce = [&](auto& j) {
    j.c /= f.cohesion;
    j.phi = reduced_angle(j.phi, f.tan_phi);
    j.psi = std::min(j.psi, j.phi);
    if (j.tensile_strength) *j.tensile_strength /= f.cohesion;
  };
  for (auto& j : m.jointed_rock.joints) reduce(j);
  if (m.jointed_rock.matrix) reduce(*m.jointed_rock.matrix);
}

template <class T>
bool active(const std::vector<bool>& flags, const std::vector<T>& objects, std::size_t i) {
  return i < objects.size() && i < flags.size() && flags[i];
}

double larger(double a, double b) { return std::fabs(b) > std::fabs(a) ? b : a; }

std::optional<double> plate_utilisation(const PlateMaterial& m, double N, double M) {
  const double Np = N >= 0 ? m.Np_t : m.Np_c;
  if (!std::isfinite(Np) && !std::isfinite(m.Mp)) return std::nullopt;
  const double n = std::fabs(N) / Np, b = std::fabs(M) / m.Mp;
  return m.interaction == PlateInteraction::Diamond ? n + b : std::hypot(n, b);
}

void keep_largest(StructureCheck& c, const std::optional<double>& utilisation, const Point2& at) {
  if (!utilisation || (c.utilisation && *utilisation <= *c.utilisation)) return;
  c.utilisation = utilisation, c.at = at;
}

template <class Utilisation>
StructureCheck check_line(const Mesh& mesh, const LineForces& f, double gamma_E, const Utilisation& utilisation) {
  StructureCheck c;
  double largest = -1;
  for (std::size_t e = 0; e < f.edges.size(); ++e) {
    const auto& nodes = mesh.line_edges[static_cast<std::size_t>(f.edges[e])].nodes;
    for (std::size_t j = 0; j < f.N[e].size(); ++j) {
      const double N = gamma_E * f.N[e][j], Q = f.Q.empty() ? 0 : gamma_E * f.Q[e][j], M = f.M.empty() ? 0 : gamma_E * f.M[e][j];
      const Point2& at = mesh.nodes[static_cast<std::size_t>(nodes[j])];
      c.N = larger(c.N, N), c.Q = larger(c.Q, Q), c.M = larger(c.M, M);
      const auto u = utilisation(N, M);
      if (u) keep_largest(c, u, at);
      const double size = f.M.empty() ? std::fabs(N) : std::fabs(M);
      if (!u && size > largest) largest = size, c.at = at;
    }
  }
  return c;
}

StructureCheck check_anchor(const AnchorMaterial& m, double force_per_metre, double gamma_E, double gamma_R) {
  StructureCheck c;
  c.N = gamma_E * force_per_metre * m.spacing;
  const double limit = c.N >= 0 ? m.F_max_t : m.F_max_c;
  if (m.table.empty() && std::isfinite(limit)) c.utilisation = std::fabs(c.N) * gamma_R / limit;
  return c;
}

double shaft_force(const EmbeddedBeamMaterial& m, const EmbeddedBeamForces& f, const std::vector<std::vector<double>>& t) {
  double sum = 0;
  for (std::size_t e = 0; e < t.size(); ++e) {
    const auto& x = f.x[e];
    const std::size_t last = x.size() - 1;
    const double h = std::hypot(x[last].x - x[0].x, x[last].y - x[0].y);
    const std::vector<double> w = newton_cotes_weights(static_cast<int>(last));
    for (std::size_t j = 0; j <= last; ++j) sum += w[j] / 2 * h * std::fabs(t[e][j]);
  }
  return sum * m.spacing;
}

StructureCheck check_embedded(const EmbeddedBeam& beam, const EmbeddedBeamMaterial& m, const EmbeddedBeamForces& f,
                              const DesignApproach& a) {
  StructureCheck c;
  double largest = -1;
  const double per_pile = a.effects * m.spacing;
  for (std::size_t e = 0; e < f.N.size(); ++e)
    for (std::size_t j = 0; j < f.N[e].size(); ++j) {
      c.N = larger(c.N, per_pile * f.N[e][j]), c.Q = larger(c.Q, per_pile * f.Q[e][j]), c.M = larger(c.M, per_pile * f.M[e][j]);
      if (std::fabs(f.N[e][j]) > largest) largest = std::fabs(f.N[e][j]), c.at = f.x[e][j];
    }
  const double length = std::hypot(beam.foot.x - beam.head.x, beam.foot.y - beam.head.y);
  const double skin = a.effects * shaft_force(m, f, f.skin), base = per_pile * std::max(0.0, f.foot_force);
  const bool linear = m.skin == EmbeddedBeamMaterial::Skin::HeadToFoot;
  const double skin_resistance = linear ? (m.T_max_head + m.T_max_foot) / 2 * length : shaft_force(m, f, f.skin_limit);
  const double skin_limit = skin_resistance / a.resistances.pile_skin;
  const bool pile = m.behaviour == EmbeddedBeamMaterial::Behaviour::Pile;
  const double base_limit = pile ? m.F_max / a.resistances.pile_base : 0;
  if (std::isfinite(skin_limit) && skin_limit > 0) c.skin = skin / skin_limit;
  if (std::isfinite(base_limit) && base_limit > 0) c.base = base / base_limit;
  const double limit = skin_limit + base_limit;
  if (std::isfinite(limit) && limit > 0) c.utilisation = (skin + base) / limit;
  if (m.behaviour == EmbeddedBeamMaterial::Behaviour::Cable) {
    const double strength = c.N >= 0 ? m.N_max_t : m.N_max_c;
    if (std::isfinite(strength)) c.utilisation = std::max(c.utilisation.value_or(0), std::fabs(c.N) * a.resistances.anchor / strength);
  }
  return c;
}

}

DesignApproach eurocode_7(Eurocode7 approach) {
  constexpr DesignApproach::Actions A1{1.35, 1.0, 1.5, 0.0, 1.0}, A2{1.0, 1.0, 1.3, 0.0, 1.0};
  constexpr DesignApproach::Materials M2{1.25, 1.25, 1.4, 1.0, 1.4};
  DesignApproach a;
  switch (approach) {
    case Eurocode7::DA1_1: a.name = "EC7 AC1-1", a.actions = A1; break;
    case Eurocode7::DA1_2: a.name = "EC7 AC1-2", a.actions = A2, a.materials = M2; break;
    case Eurocode7::DA2:
      a.name = "EC7 AC2*", a.effects = A1.permanent_unfavourable;
      a.actions.variable_unfavourable = A1.variable_unfavourable / A1.permanent_unfavourable;
      a.actions.variable_favourable = A1.variable_favourable;
      break;
    case Eurocode7::DA3: a.name = "EC7 AC3", a.actions = A1, a.materials = M2; break;
  }
  return a;
}

void validate(const DesignApproach& a) {
  const auto positive = [&](double v, const char* what) {
    if (!(std::isfinite(v) && v > 0)) refuse(quoted(a.name), std::string("le facteur ") + what + " doit être strictement positif");
  };
  const auto not_negative = [&](double v, const char* what) {
    if (!(std::isfinite(v) && v >= 0)) refuse(quoted(a.name), std::string("le facteur ") + what + " doit être positif ou nul");
  };
  positive(a.actions.permanent_unfavourable, "des charges permanentes défavorables");
  not_negative(a.actions.permanent_favourable, "des charges permanentes favorables");
  positive(a.actions.variable_unfavourable, "des charges variables défavorables");
  not_negative(a.actions.variable_favourable, "des charges variables favorables");
  not_negative(a.actions.accidental, "des charges accidentelles");
  positive(a.materials.tan_phi, "sur tan φ'");
  positive(a.materials.cohesion, "sur c'");
  positive(a.materials.undrained_strength, "sur c_u");
  positive(a.materials.unit_weight, "sur le poids volumique");
  positive(a.materials.intact_rock_strength, "sur σ_ci");
  positive(a.resistances.plate, "sur la résistance des plaques");
  positive(a.resistances.geogrid, "sur la résistance des géogrilles");
  positive(a.resistances.anchor, "sur la résistance des ancrages");
  positive(a.resistances.pile_skin, "sur le frottement latéral des pieux");
  positive(a.resistances.pile_base, "sur la résistance de pointe des pieux");
  positive(a.effects, "sur les effets des actions");
}

double load_factor(const DesignApproach::Actions& a, LoadCategory category) {
  switch (category) {
    case LoadCategory::PermanentUnfavourable: return a.permanent_unfavourable;
    case LoadCategory::PermanentFavourable: return a.permanent_favourable;
    case LoadCategory::VariableUnfavourable: return a.variable_unfavourable;
    case LoadCategory::VariableFavourable: return a.variable_favourable;
    case LoadCategory::Accidental: return a.accidental;
  }
  throw Error("catégorie de charge inconnue");
}

LineLoad design_load(LineLoad load, const DesignApproach::Actions& a) {
  const double gamma = load_factor(a, load.category);
  load.qx *= gamma, load.qy *= gamma, load.qx_inc *= gamma, load.qy_inc *= gamma;
  if (load.qx_b) *load.qx_b *= gamma;
  if (load.qy_b) *load.qy_b *= gamma;
  return load;
}

PointLoad design_load(PointLoad load, const DesignApproach::Actions& a) {
  const double gamma = load_factor(a, load.category);
  load.Fx *= gamma, load.Fy *= gamma;
  return load;
}

SoilMaterial design_material(const SoilMaterial& m, const DesignApproach& a) {
  validate(a);
  const DesignApproach::Materials& f = a.materials;
  SoilMaterial d = m;
  d.name = m.name + " (" + a.name + ")";
  d.gamma_unsat *= f.unit_weight, d.gamma_sat *= f.unit_weight;
  switch (m.model) {
    case Model::LinearElastic:
    case Model::Concrete: break;
    case Model::MohrCoulomb: reduce_strength(d, f); break;
    case Model::HardeningSoil:
      reduce_strength(d, f);
      keep_K0_nc(d.hardening.K0_nc, m);
      break;
    case Model::SoftSoil:
      reduce_strength(d, f);
      keep_K0_nc(d.soft_soil.K0_nc, m);
      break;
    case Model::JointedRock: reduce_jointed_rock(d, f); break;
    case Model::HoekBrown: d.hoek_brown.sigma_ci /= f.intact_rock_strength; break;
    case Model::NgiAdp: d.c /= f.undrained_strength, d.c_inc /= f.undrained_strength; break;
    case Model::ModifiedCamClay:
    case Model::SekiguchiOhta:
    case Model::Pm4Sand:
    case Model::Pm4Silt:
    case Model::NorSand:
    case Model::Hypoplastic:
    case Model::SanisandMs:
    case Model::Barcelona:
    case Model::Casm:
    case Model::Ubc3dPlm:
      if (f.tan_phi != 1 || f.cohesion != 1 || f.undrained_strength != 1)
        refuse(quoted(a.name), "la résistance du matériau " + quoted(m.name) +
                                   " fait partie de sa surface de charge et ne reçoit pas de facteur partiel");
      break;
    case Model::UserDefined:
      if (f.tan_phi != 1 || f.cohesion != 1 || f.undrained_strength != 1)
        refuse(quoted(a.name), "la résistance du matériau " + quoted(m.name) +
                                   " est dans les paramètres de sa bibliothèque et ne reçoit pas de facteur partiel");
      break;
  }
  if (d.shansep) d.shansep->S /= f.undrained_strength, d.shansep->s_u_min /= f.undrained_strength;
  return d;
}

std::vector<int> add_design_materials(Project& project, const DesignApproach& a) {
  validate(a);
  std::set<int> used;
  for (const Phase& p : project.phases) {
    used.insert(p.cluster_material.begin(), p.cluster_material.end());
    used.insert(p.interface_material.begin(), p.interface_material.end());
  }
  for (const Interface& i : project.structures.interfaces)
    if (i.material) used.insert(*i.material);
  std::vector<int> out(project.materials.size());
  for (std::size_t m = 0; m < out.size(); ++m) {
    out[m] = static_cast<int>(m);
    if (!used.count(static_cast<int>(m))) continue;
    out[m] = static_cast<int>(project.materials.size());
    project.materials.push_back(design_material(project.materials[m], a));
  }
  return out;
}

void set_design_values(Phase& phase, const Structures& structures, const DesignApproach& a, const std::vector<int>& design_material) {
  const auto design = [&](int m) {
    if (m < 0) return m;
    if (static_cast<std::size_t>(m) >= design_material.size()) refuse(quoted(a.name), "les matériaux de calcul ne sont pas ceux du projet");
    return design_material[static_cast<std::size_t>(m)];
  };
  for (int& m : phase.cluster_material) m = design(m);
  for (LineLoad& l : phase.loads) l = design_load(l, a.actions);
  for (PointLoad& l : phase.point_loads) l = design_load(l, a.actions);
  phase.interface_material.resize(structures.interfaces.size(), -1);
  for (std::size_t i = 0; i < structures.interfaces.size(); ++i) {
    int& own = phase.interface_material[i];
    own = design(own >= 0 ? own : structures.interfaces[i].material.value_or(-1));
  }
}

Phase design_phase(const Project& project, int source, const DesignApproach& a, const std::vector<int>& design_material, int parent) {
  validate(a);
  const int phases = static_cast<int>(project.phases.size());
  if (source < 0 || source >= phases) refuse(quoted(a.name), "la phase de service n'existe pas");
  const Phase& service = project.phases[static_cast<std::size_t>(source)];
  if (parent < 0 || parent >= phases) refuse(quoted(a.name), "la phase parente n'existe pas");
  using Type = Phase::Type;
  if (service.type != Type::K0Procedure && service.type != Type::GravityLoading && service.type != Type::Plastic &&
      service.type != Type::Consolidation)
    refuse(quoted(a.name), "la phase " + quoted(service.name) +
                               " n'est pas une phase initiale, plastique ou de consolidation : ses valeurs de calcul ne sont pas définies");
  Phase d;
  d.name = service.name + " (" + a.name + ")";
  d.type = Type::Plastic, d.parent = parent;
  d.cluster_active = service.cluster_active;
  d.cluster_material = service.cluster_material, d.interface_material = service.interface_material;
  d.phreatic = service.phreatic, d.steady_pore_pressure = service.steady_pore_pressure;
  d.loads = service.loads, d.point_loads = service.point_loads;
  d.prescribed_displacements = service.prescribed_displacements;
  d.ignore_undrained = service.ignore_undrained, d.control = service.control;
  d.updated_mesh = service.updated_mesh, d.updated_water = service.updated_water;
  d.plate_active = service.plate_active, d.geogrid_active = service.geogrid_active;
  d.interface_active = service.interface_active, d.anchor_active = service.anchor_active;
  d.embedded_active = service.embedded_active;
  d.point_spring_active = service.point_spring_active, d.line_spring_active = service.line_spring_active;
  set_design_values(d, project.structures, a, design_material);
  if (parent != source) {
    d.anchor_prestress = service.anchor_prestress;
    d.cluster_volumetric_strain = service.cluster_volumetric_strain;
    d.plate_contraction = service.plate_contraction;
    d.plate_heating = service.plate_heating;
    d.anchor_heating = service.anchor_heating, d.embedded_heating = service.embedded_heating;
    d.thermal = service.thermal;
  }
  return d;
}

std::vector<StructureCheck> check_structures(const Project& project, int phase, const StructureResults& r, const DesignApproach& a) {
  validate(a);
  if (phase < 0 || static_cast<std::size_t>(phase) >= project.phases.size()) refuse(quoted(a.name), "la phase n'existe pas");
  const Phase* p = &construction_phase(project, project.phases[static_cast<std::size_t>(phase)]);
  const Structures& s = project.structures;
  std::vector<StructureCheck> out;
  const auto add = [&](StructureCheck c, StructureCheck::Kind kind, std::size_t index) {
    c.kind = kind, c.index = static_cast<int>(index);
    out.push_back(c);
  };
  using Kind = StructureCheck::Kind;
  for (std::size_t i = 0; i < s.plates.size() && i < r.plates.size(); ++i) {
    if (!active(p->plate_active, s.plates, i)) continue;
    const PlateMaterial& m = s.plate_materials[static_cast<std::size_t>(s.plates[i].material)];
    add(check_line(project.mesh, r.plates[i], a.effects,
                   [&](double N, double M) -> std::optional<double> {
                     const auto u = plate_utilisation(m, N, M);
                     return u ? std::optional<double>(*u * a.resistances.plate) : std::nullopt;
                   }),
        Kind::Plate, i);
  }
  for (std::size_t i = 0; i < s.geogrids.size() && i < r.geogrids.size(); ++i) {
    if (!active(p->geogrid_active, s.geogrids, i)) continue;
    const double Np = s.geogrid_materials[static_cast<std::size_t>(s.geogrids[i].material)].Np;
    add(check_line(project.mesh, r.geogrids[i], a.effects,
                   [&](double N, double) -> std::optional<double> {
                     return std::isfinite(Np) ? std::optional<double>(std::max(0.0, N) * a.resistances.geogrid / Np) : std::nullopt;
                   }),
        Kind::Geogrid, i);
  }
  for (std::size_t i = 0; i < s.anchors.size() && i < r.anchor_forces.size(); ++i) {
    if (!active(p->anchor_active, s.anchors, i)) continue;
    add(check_anchor(s.anchor_materials[static_cast<std::size_t>(s.anchors[i].material)], r.anchor_forces[i], a.effects,
                     a.resistances.anchor),
        Kind::Anchor, i);
  }
  for (std::size_t i = 0; i < s.embedded_beams.size() && i < r.embedded_beams.size(); ++i) {
    if (!active(p->embedded_active, s.embedded_beams, i)) continue;
    const EmbeddedBeam& beam = s.embedded_beams[i];
    add(check_embedded(beam, s.embedded_materials[static_cast<std::size_t>(beam.material)], r.embedded_beams[i], a),
        Kind::EmbeddedBeam, i);
  }
  return out;
}

}
