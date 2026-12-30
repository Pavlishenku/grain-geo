#include "grain/geo/study_run.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "grain/errors.h"
#include "grain/geo/soil_parameter.h"
#include "grain/parallel.h"

namespace grain::geo {

namespace {

using Target = StudyParameter::Target;
using Quantity = StudyCriterion::Quantity;
using Kind = StructureCheck::Kind;

constexpr double kNoValue = std::numeric_limits<double>::quiet_NaN();
constexpr int kBatchPerThread = 2;

std::string quoted(const std::string& s) { return "« " + s + " »"; }
void check(bool ok, const StudyParameter& p, const std::string& msg) {
  require(ok, "étude : paramètre " + quoted(p.name) + " : " + msg);
}
void check(bool ok, const StudyCriterion& c, const std::string& msg) {
  require(ok, "étude : critère " + quoted(c.name) + " : " + msg);
}

template <class List>
auto& item(List& list, const StudyParameter& p) {
  check(p.index >= 0 && static_cast<std::size_t>(p.index) < list.size(), p, "objet absent du projet");
  return list[static_cast<std::size_t>(p.index)];
}

std::vector<double*> structure_fields(Structures& s, const StudyParameter& p) {
  const auto pick = [&](std::initializer_list<std::pair<const char*, std::vector<double*>>> known) {
    for (const auto& [name, fields] : known)
      if (p.quantity == name) return fields;
    check(false, p, "grandeur inconnue " + quoted(p.quantity));
    return std::vector<double*>{};
  };
  switch (p.target) {
    case Target::Plate: {
      PlateMaterial& m = item(s.plate_materials, p);
      return pick({{"EA", {&m.EA}}, {"EI", {&m.EI}}, {"w", {&m.w}}, {"Np", {&m.Np_c, &m.Np_t}}, {"Mp", {&m.Mp}}});
    }
    case Target::Geogrid: {
      GeogridMaterial& m = item(s.geogrid_materials, p);
      return pick({{"EA", {&m.EA}}, {"Np", {&m.Np}}});
    }
    case Target::Anchor: {
      AnchorMaterial& m = item(s.anchor_materials, p);
      return pick({{"EA", {&m.EA}}, {"F_max_t", {&m.F_max_t}}, {"F_max_c", {&m.F_max_c}}});
    }
    case Target::EmbeddedBeam: {
      EmbeddedBeamMaterial& m = item(s.embedded_materials, p);
      check(p.quantity != "T_max" || m.skin == EmbeddedBeamMaterial::Skin::HeadToFoot, p,
            "T_max ne vaut que pour la résistance linéaire de la tête au pied");
      return pick({{"E", {&m.E}}, {"gamma", {&m.gamma}}, {"T_max", {&m.T_max_head, &m.T_max_foot}}, {"F_max", {&m.F_max}}});
    }
    case Target::Interface: return pick({{"R_inter", {&item(s.interfaces, p).R_inter}}});
    case Target::Soil:
    case Target::Loads:
    case Target::WaterLevel: break;
  }
  return {};
}

bool is_unit_weight(const StudyParameter& p) { return p.quantity == "gamma"; }

void scale(LineLoad& l, double f) {
  l.qx *= f, l.qy *= f, l.qx_inc *= f, l.qy_inc *= f;
  if (l.qx_b) *l.qx_b *= f;
  if (l.qy_b) *l.qy_b *= f;
}

void set_soil(SoilMaterial& m, const StudyParameter& p, double value) {
  if (is_unit_weight(p)) {
    m.gamma_sat += value - m.gamma_unsat;
    m.gamma_unsat = value;
  } else {
    set_soil_parameter(m, p.quantity, value);
  }
  for (const auto& [name, ratio] : p.tied) set_soil_parameter(m, name, ratio * value);
}

double length(const Point2& u) { return std::hypot(u.x, u.y); }

double largest(const std::vector<std::vector<double>>& values) {
  double out = 0;
  for (const auto& edge : values)
    for (const double v : edge) out = std::max(out, std::fabs(v));
  return out;
}
template <class Forces>
double largest_force(const Forces& f, Quantity q) {
  return largest(q == Quantity::AxialForce ? f.N : q == Quantity::ShearForce ? f.Q : f.M);
}

double structure_force(const StructureResults& s, const StudyCriterion& c) {
  const auto i = static_cast<std::size_t>(c.index);
  switch (c.structure) {
    case Kind::Plate: return largest_force(s.plates[i], c.quantity);
    case Kind::Geogrid: return largest_force(s.geogrids[i], c.quantity);
    case Kind::Anchor: return std::fabs(s.anchor_forces[i]);
    case Kind::EmbeddedBeam: return largest_force(s.embedded_beams[i], c.quantity);
  }
  return kNoValue;
}

const std::vector<bool>& active_flags(const Phase& ph, Kind k) {
  switch (k) {
    case Kind::Plate: return ph.plate_active;
    case Kind::Geogrid: return ph.geogrid_active;
    case Kind::Anchor: return ph.anchor_active;
    case Kind::EmbeddedBeam: break;
  }
  return ph.embedded_active;
}

bool at_a_point(Quantity q) {
  return q == Quantity::HorizontalDisplacement || q == Quantity::VerticalDisplacement || q == Quantity::Displacement;
}
bool is_force(Quantity q) { return q == Quantity::AxialForce || q == Quantity::ShearForce || q == Quantity::BendingMoment; }

const Phase& construction(const Project& project, int p) {
  return construction_phase(project, project.phases[static_cast<std::size_t>(p)]);
}

int nearest_active_node(const Project& project, const Phase& ph, const Point2& at) {
  int best = -1;
  double distance = std::numeric_limits<double>::infinity();
  for (std::size_t e = 0; e < project.mesh.elements.size(); ++e) {
    const auto cluster = static_cast<std::size_t>(project.mesh.element_cluster[e]);
    if (cluster >= ph.cluster_active.size() || !ph.cluster_active[cluster]) continue;
    for (const int n : project.mesh.elements[e]) {
      const Point2& x = project.mesh.nodes[static_cast<std::size_t>(n)];
      const double d = std::hypot(x.x - at.x, x.y - at.y);
      if (d < distance) distance = d, best = n;
    }
  }
  return best;
}

void check_criterion(const Project& project, const StudyCriterion& c) {
  check(c.phase >= 0 && static_cast<std::size_t>(c.phase) < project.phases.size(), c, "phase inconnue");
  using Type = Phase::Type;
  const Type type = project.phases[static_cast<std::size_t>(c.phase)].type;
  check(type != Type::Modal, c, "une analyse modale n'a pas de déformation ni d'effort");
  if (c.quantity == Quantity::SafetyFactor) check(type == Type::Safety, c, "une phase de sécurité est attendue");
  if (c.quantity == Quantity::StageMultiplier) check(type == Type::Plastic, c, "une phase plastique est attendue");
  if (!is_force(c.quantity)) return;
  check(c.quantity == Quantity::AxialForce || c.structure == Kind::Plate || c.structure == Kind::EmbeddedBeam, c,
        "cette structure n'a qu'un effort normal");
  const std::vector<bool>& active = active_flags(construction(project, c.phase), c.structure);
  check(c.index >= 0 && static_cast<std::size_t>(c.index) < active.size() && active[static_cast<std::size_t>(c.index)], c,
        "structure absente ou inactive dans la phase");
}

}

double reference_value(const Project& project, const StudyParameter& p) {
  switch (p.target) {
    case Target::Loads: return 1;
    case Target::WaterLevel: return 0;
    case Target::Soil: {
      const SoilMaterial& m = item(project.materials, p);
      if (is_unit_weight(p)) return m.gamma_unsat;
      const std::optional<double> v = soil_parameter(m, p.quantity);
      check(v.has_value(), p, "le matériau " + quoted(m.name) + " ne donne pas " + quoted(p.quantity));
      return *v;
    }
    default: {
      Structures copy = project.structures;
      return *structure_fields(copy, p).front();
    }
  }
}

void set_parameter(Project& project, const StudyParameter& p, double value) {
  switch (p.target) {
    case Target::Soil: set_soil(item(project.materials, p), p, value); break;
    case Target::Loads:
      for (Phase& ph : project.phases) {
        for (LineLoad& l : ph.loads)
          if (l.category == p.category) scale(l, value);
        for (PointLoad& l : ph.point_loads)
          if (l.category == p.category) l.Fx *= value, l.Fy *= value;
      }
      break;
    case Target::WaterLevel:
      for (Phase& ph : project.phases)
        for (Point2& q : ph.phreatic.points) q.y += value;
      break;
    default:
      for (double* field : structure_fields(project.structures, p)) *field = value;
  }
}

StudyModel::StudyModel(const Project& project, std::vector<StudyParameter> parameters, std::vector<StudyCriterion> criteria)
    : project_(project), index_(project.phases.size(), -1), parameters_(std::move(parameters)), criteria_(std::move(criteria)) {
  require(!parameters_.empty(), "étude : au moins un paramètre attendu");
  require(!criteria_.empty(), "étude : au moins un critère attendu");
  for (const StudyParameter& p : parameters_) reference_value(project, p);
  std::vector<bool> needed(project.phases.size(), false);
  for (const StudyCriterion& c : criteria_) {
    check_criterion(project, c);
    node_.push_back(at_a_point(c.quantity) ? nearest_active_node(project, construction(project, c.phase), c.point) : -1);
    check(!at_a_point(c.quantity) || node_.back() >= 0, c, "aucun sol actif dans la phase");
    for (int p = c.phase; p >= 0; p = project.phases[static_cast<std::size_t>(p)].parent) needed[static_cast<std::size_t>(p)] = true;
  }
  project_.phases.clear();
  project_.tracked = {};
  for (std::size_t p = 0; p < project.phases.size(); ++p) {
    if (!needed[p]) continue;
    index_[p] = static_cast<int>(project_.phases.size());
    Phase& ph = project_.phases.emplace_back(project.phases[p]);
    if (ph.parent >= 0) ph.parent = index_[static_cast<std::size_t>(ph.parent)];
  }
}

std::vector<double> StudyModel::reference() const {
  std::vector<double> x;
  for (const StudyParameter& p : parameters_) x.push_back(reference_value(project_, p));
  return x;
}

double StudyModel::value(const StudyCriterion& c, std::size_t criterion, const PhaseResult& r) const {
  const auto u = [&] { return r.displacement[static_cast<std::size_t>(node_[criterion])]; };
  switch (c.quantity) {
    case Quantity::HorizontalDisplacement: return u().x;
    case Quantity::VerticalDisplacement: return u().y;
    case Quantity::Displacement: return length(u());
    case Quantity::LargestDisplacement: {
      double out = 0;
      for (std::size_t e = 0; e < r.element_active.size(); ++e)
        if (r.element_active[e])
          for (const int n : project_.mesh.elements[e]) out = std::max(out, length(r.displacement[static_cast<std::size_t>(n)]));
      return out;
    }
    case Quantity::SafetyFactor: return r.sum_msf;
    case Quantity::StageMultiplier: return r.sum_m_stage;
    case Quantity::AxialForce:
    case Quantity::ShearForce:
    case Quantity::BendingMoment: return structure_force(r.structures, c);
  }
  return kNoValue;
}

void StudyModel::read(const Results& results, StudyRun& out) const {
  for (std::size_t c = 0; c < criteria_.size(); ++c) {
    const StudyCriterion& criterion = criteria_[c];
    const int own = phase_index(criterion.phase);
    int stopped = -1;
    for (int p = own; p >= 0; p = project_.phases[static_cast<std::size_t>(p)].parent)
      if (!results.phases[static_cast<std::size_t>(p)].completed) stopped = p;
    if (stopped < 0 || (stopped == own && criterion.quantity == Quantity::StageMultiplier)) {
      out.values[c] = value(criterion, c, results.phases[static_cast<std::size_t>(own)]);
      continue;
    }
    const Phase& ph = project_.phases[static_cast<std::size_t>(stopped)];
    out.collapsed[c] = ph.type != Phase::Type::Safety;
    out.message = "phase " + quoted(ph.name) + " : " + results.phases[static_cast<std::size_t>(stopped)].message;
  }
}

StudyRun StudyModel::evaluate(const std::vector<double>& x, const RunOptions& options, Results& results) const {
  StudyRun out;
  out.parameters = x;
  out.values.assign(criteria_.size(), kNoValue);
  out.collapsed.assign(criteria_.size(), false);
  try {
    Project project = project_;
    for (std::size_t i = 0; i < x.size(); ++i) set_parameter(project, parameters_[i], x[i]);
    results = geo::run(project, options);
    read(results, out);
  } catch (const Error& e) {
    out.message = e.what(), out.refused = true;
  }
  return out;
}

std::vector<StudyRun> StudyModel::run(const std::vector<std::vector<double>>& values, const StudyOptions& options,
                                      const Observer& each) const {
  for (const auto& x : values) require(x.size() == parameters_.size(), "étude : une valeur par paramètre attendue");
  RunOptions run = options.run;
  run.kept_steps = 0;
  const std::atomic<bool>* cancel = options.cancel;
  run.on_step = [cancel](const RunOptions::Progress&) { return !cancel || !cancel->load(); };
  const auto batch = static_cast<std::size_t>(kBatchPerThread * resolve_threads(options.threads));
  std::vector<StudyRun> out;
  for (std::size_t from = 0; from < values.size(); from += batch) {
    const std::size_t n = std::min(batch, values.size() - from);
    std::vector<StudyRun> runs(n);
    std::vector<Results> results(n);
    run.threads = n > 1 ? 1 : options.threads;
    parallel_for(n, options.threads, [&](std::size_t k) { runs[k] = evaluate(values[from + k], run, results[k]); });
    if (cancel && cancel->load()) break;
    for (std::size_t k = 0; k < n; ++k) {
      if (each) each(from + k, results[k]);
      out.push_back(std::move(runs[k]));
    }
    if (options.on_progress && !options.on_progress(static_cast<int>(from + n), static_cast<int>(values.size()))) break;
  }
  return out;
}

}
