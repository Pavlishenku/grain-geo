#include "grain/geo/thermal_phase.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

#include "grain/errors.h"
#include "grain/geo/consolidation.h"
#include "grain/geo/heat_system.h"
#include "grain/geo/initial_stress.h"
#include "grain/geo/step_record.h"

namespace grain::geo {

namespace {

using Temperature = ThermalControl::Temperature;
using Type = Phase::Type;

double porosity_of(const SoilMaterial& m) { return m.drainage == SoilMaterial::Drainage::NonPorous ? 0.0 : m.porosity; }

FlowMaterial flow_material(const SoilMaterial& m) {
  FlowMaterial f;
  f.hydraulic = m.hydraulic;
  f.porosity = porosity_of(m);
  const bool flows = carries_pore_pressure(m);
  f.k_x = flows ? m.k_x : 0.0, f.k_y = flows ? m.k_y : 0.0;
  return f;
}

void set_water(const Project& p, const Phase& construction, const State& state, HeatProblem& heat) {
  if (!state.coupled_water.empty()) {
    heat.p_w = state.coupled_water;
  } else if (!construction.steady_pore_pressure.empty()) {
    heat.p_w = construction.steady_pore_pressure;
  } else if (!construction.phreatic.points.empty()) {
    for (const Point2& x : p.mesh.nodes) heat.p_w.push_back(p.gamma_w * (*phreatic_level_at(construction.phreatic, x.x) - x.y));
  } else {
    heat.dry = true;
  }
}

HeatProblem heat_problem(const Project& p, const Phase& phase, const Phase& construction, const State& state) {
  HeatProblem h;
  h.flow.mesh = p.mesh;
  h.flow.axisymmetric = p.axisymmetric;
  h.flow.gamma_w = p.gamma_w;
  h.flow.cluster_material.assign(construction.cluster_active.size(), -1);
  for (std::size_t c = 0; c < construction.cluster_active.size(); ++c) {
    if (!construction.cluster_active[c]) continue;
    const SoilMaterial& m = p.materials[static_cast<std::size_t>(construction.cluster_material[c])];
    h.flow.cluster_material[c] = static_cast<int>(h.materials.size());
    h.flow.materials.push_back(flow_material(m));
    h.materials.push_back(*m.thermal);
  }
  if (phase.type != Type::FullyCoupled) set_water(p, construction, state, h);
  h.water = p.water, h.ice = p.ice;
  const HeatConditions& c = phase.thermal.conditions;
  h.boundaries = c.boundaries, h.sources = c.sources, h.interfaces = c.interfaces, h.exchangers = c.exchangers;
  return h;
}

double interpolated(const Mesh& mesh, const StressPointGeometry& g, const std::vector<double>& nodal, std::size_t element) {
  const std::vector<int>& nodes = mesh.elements[element];
  double v = 0;
  for (std::size_t i = 0; i < nodes.size(); ++i) v += g.N(static_cast<Eigen::Index>(i)) * nodal[static_cast<std::size_t>(nodes[i])];
  return v;
}

PointValues saturations(const Mesh& mesh, const std::vector<ElementGeometry>& geometry, const PhaseSetup& s, const HeatProblem& heat) {
  PointValues out(geometry.size());
  for (std::size_t e = 0; e < geometry.size(); ++e)
    if (s.active[e])
      for (const StressPointGeometry& g : geometry[e])
        out[e].push_back(heat.dry ? 0.0
                                  : hydraulic_state(s.material[e]->hydraulic, interpolated(mesh, g, heat.p_w, e), heat.flow.gamma_w).S);
  return out;
}

struct FreeChange {
  Strain4 strain = Strain4::Zero();
  double water = 0;
};

FreeChange free_change(const HeatProblem& heat, const SoilMaterial& m, double S, double T0, double T1) {
  using D = SoilMaterial::Drainage;
  const bool undrained = m.drainage == D::UndrainedA || m.drainage == D::UndrainedB || m.drainage == D::UndrainedC;
  const ThermalDilation d = thermal_dilation(*m.thermal, heat.water, heat.ice, porosity_of(m), undrained ? 1.0 : S, T0, T1);
  FreeChange out{d.skeleton, 0.0};
  if (!undrained) return out;
  const double excess = d.pores - d.skeleton.head<3>().sum();
  if (m.drainage == D::UndrainedC)
    out.strain.head<3>().array() += excess / 3;
  else
    out.water = excess;
  return out;
}

void set_free_strains(const Mesh& mesh, const std::vector<ElementGeometry>& geometry, const State& state, PhaseSetup& s) {
  s.water_dilation.resize(geometry.size());
  for (std::size_t e = 0; e < geometry.size(); ++e) {
    if (!s.active[e]) continue;
    if (s.free_strain[e].empty()) s.free_strain[e].assign(geometry[e].size(), Strain4::Zero());
    for (std::size_t q = 0; q < geometry[e].size(); ++q) {
      const double T1 = interpolated(mesh, geometry[e][q], s.heat->target, e);
      const FreeChange c = free_change(s.heat->problem, *s.material[e], s.heat->saturation[e][q], state.point_temperature[e][q], T1);
      s.free_strain[e][q] += c.strain;
      s.water_dilation[e].push_back(c.water);
    }
  }
  const StructureTemperatures target = structure_temperatures(s.structures, s.heat->target);
  for (const auto& [id, points] : thermal_strains(s.structures, state.structure_temperature, target)) {
    std::vector<SectionStrain>& free = s.structures.free_strain[id];
    free.resize(points.size());
    for (std::size_t g = 0; g < points.size(); ++g) free[g].axial += points[g].axial, free[g].curvature += points[g].curvature;
  }
}

PointValues strained_temperatures(const PhaseContext& ctx, const std::vector<double>& T, double lambda) {
  const PointValues& pending = ctx.setup.heat->pending;
  PointValues out(pending.size());
  for (std::size_t e = 0; e < pending.size(); ++e)
    for (std::size_t q = 0; q < pending[e].size(); ++q)
      out[e].push_back(interpolated(ctx.mesh, ctx.geometry[e][q], T, e) - (1 - lambda) * pending[e][q]);
  return out;
}

StructureTemperatures strained_structures(const PhaseContext& ctx, const std::vector<double>& T, double lambda) {
  return combined(structure_temperatures(ctx.setup.structures, T), lambda - 1,
                  ctx.setup.heat->structure_pending);
}

std::vector<double> between(const std::vector<double>& a, const std::vector<double>& b, double lambda) {
  std::vector<double> out(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + lambda * (b[i] - a[i]);
  return out;
}

void record_heat(const HeatSolution& sol, double time, ThermalResult& out) {
  out.outflow = sol.outflow, out.exchangers = sol.exchangers;
  ThermalResult::Step step;
  step.time = time, step.stored = sol.stored;
  for (const HeatExchangerState& x : sol.exchangers) step.outlet.push_back(x.outlet), step.extracted.push_back(x.extracted);
  out.history.push_back(std::move(step));
}

void require_valid(bool ok, const std::string& msg) {
  if (!ok) throw Error("projet géotechnique : " + msg);
}

bool any(const HeatConditions& c) {
  return !(c.boundaries.empty() && c.sources.empty() && c.interfaces.empty() && c.exchangers.empty());
}

bool allowed(Type type, Temperature t) {
  switch (type) {
    case Type::K0Procedure:
    case Type::GravityLoading:
    case Type::Plastic: return t != Temperature::Transient;
    case Type::FullyCoupled: return t != Temperature::Steady;
    case Type::Thermal: return t != Temperature::Parent;
    default: return t == Temperature::Parent;
  }
}

const char* allowed_message(Type type) {
  switch (type) {
    case Type::K0Procedure:
    case Type::GravityLoading:
    case Type::Plastic: return " : un régime transitoire demande une phase thermique ou un couplage écoulement-déformation";
    case Type::FullyCoupled:
      return " : le couplage écoulement-déformation ne prend pas de régime thermique permanent (phase thermique ou plastique)";
    case Type::Thermal: return " : une phase thermique donne ses températures (gradient, régime permanent ou transitoire)";
    default: return " : cette phase garde les températures de sa phase parente";
  }
}

void validate_control(const Phase& ph, const std::string& who) {
  const ThermalControl& c = ph.thermal;
  const bool solves = c.temperature == Temperature::Steady || c.temperature == Temperature::Transient;
  require_valid(allowed(ph.type, c.temperature), who + allowed_message(ph.type));
  require_valid(solves || !any(c.conditions), who + " : conditions thermiques sans régime permanent ni transitoire");
  require_valid(std::isfinite(c.surface_temperature) && std::isfinite(c.surface_level) && std::isfinite(c.gradient),
                who + " : température de surface ou gradient non fini");
  if (c.temperature == Temperature::Transient && ph.type == Type::Thermal) {
    require_valid(std::isfinite(c.time_interval) && c.time_interval > 0, who + " : la durée de la phase thermique doit être > 0 [s]");
    require_valid(c.time_steps > 0, who + " : au moins un pas de temps thermique");
  }
  if (c.temperature == Temperature::Transient && ph.type == Type::FullyCoupled)
    require_valid(ph.flow_deformation.time_interval > 0, who + " : un régime thermique transitoire demande une durée > 0 [s]");
  require_valid(std::isfinite(c.coupling_tolerance) && c.coupling_tolerance > 0,
                who + " : la tolérance du couplage thermique doit être > 0 [K]");
  try {
    if (solves) validate(c.options);
  } catch (const Error& e) {
    require_valid(false, who + " : " + e.what());
  }
}

}

bool has_temperatures(const Project& project, std::size_t i) {
  for (int p = static_cast<int>(i); p >= 0; p = project.phases[static_cast<std::size_t>(p)].parent)
    if (project.phases[static_cast<std::size_t>(p)].thermal.temperature != Temperature::Parent) return true;
  return false;
}

void validate_thermal_phase(const Project& project, std::size_t i) {
  const Phase& ph = project.phases[i];
  const std::string who = "phase " + std::to_string(i) + " (" + ph.name + ")";
  validate_control(ph, who);
  if (!has_temperatures(project, i)) return;
  if (ph.parent >= 0) {
    const auto parent = static_cast<std::size_t>(ph.parent);
    require_valid(has_temperatures(project, parent), who + " : pas de température initiale ; la donner dans la phase initiale");
    const bool after_thermal = project.phases[parent].type == Type::Thermal;
    const bool deforms = ph.type == Type::Plastic || ph.type == Type::FullyCoupled || ph.type == Type::Thermal;
    require_valid(!after_thermal || deforms,
                  who + " : le sol n'a pas pris les déformations de la phase thermique : intercaler une phase plastique");
    require_valid(ph.sum_m_stage == 1 || !(after_thermal || ph.thermal.temperature != Temperature::Parent),
                  who + " : un changement de température demande ΣMstage = 1");
  }
  validate(project.water);
  validate(project.ice);
  const Phase& construction = construction_phase(project, ph);
  for (std::size_t c = 0; c < construction.cluster_active.size(); ++c) {
    if (!construction.cluster_active[c]) continue;
    const SoilMaterial& m = project.materials[static_cast<std::size_t>(construction.cluster_material[c])];
    require_valid(m.thermal.has_value(), who + " : le matériau " + m.name + " n'a pas de propriétés thermiques");
    require_valid(!m.c_k, who + " : la perméabilité fonction de l'indice des vides (c_k) du matériau " + m.name +
                              " n'est pas programmée avec des températures");
    validate(*m.thermal, "projet géotechnique : matériau " + m.name);
  }
}

void set_temperatures(const Project& project, const Phase& phase, const Phase& construction,
                      const std::vector<ElementGeometry>& geometry, PhaseSetup& s, State& state) {
  const ThermalControl& c = phase.thermal;
  const bool initial = state.temperature.empty();
  auto heat = std::make_shared<PhaseHeat>();
  heat->problem = heat_problem(project, phase, construction, state);
  if (phase.type != Type::FullyCoupled) heat->saturation = saturations(project.mesh, geometry, s, heat->problem);
  if (initial) state.temperature = geothermal_temperatures(project.mesh, c.surface_temperature, c.surface_level, c.gradient);
  heat->start = state.temperature;
  if (c.temperature == Temperature::Parent) heat->target = heat->start;
  if (c.temperature == Temperature::Gradient)
    heat->target = geothermal_temperatures(project.mesh, c.surface_temperature, c.surface_level, c.gradient);
  if (c.temperature == Temperature::Steady) {
    try {
      heat->steady = steady_heat(heat->problem, c.options, heat->start);
    } catch (const Error& e) {
      require_valid(false, "phase (" + phase.name + ") : " + e.what());
    }
    heat->target = heat->steady->T;
  }
  if (initial) state.temperature = heat->start = heat->target;
  state.point_temperature.resize(geometry.size());
  heat->pending.resize(geometry.size());
  for (std::size_t e = 0; e < geometry.size(); ++e) {
    std::vector<double>& reference = state.point_temperature[e];
    if (!s.active[e]) {
      reference.clear();
      continue;
    }
    const bool placed = reference.empty();
    for (std::size_t q = 0; q < geometry[e].size(); ++q) {
      const double T = interpolated(project.mesh, geometry[e][q], heat->start, e);
      if (placed) reference.push_back(T);
      heat->pending[e].push_back(T - reference[q]);
    }
  }
  const StructureTemperatures found = structure_temperatures(s.structures, heat->start);
  StructureTemperatures reference = found;
  for (auto& [id, points] : reference)
    if (const auto known = state.structure_temperature.find(id); known != state.structure_temperature.end()) points = known->second;
  heat->structure_pending = combined(found, -1, reference);
  state.structure_temperature = std::move(reference);
  s.heat = heat;
  if (phase.type == Type::Plastic) set_free_strains(project.mesh, geometry, state, s);
}

PointValues stage_temperatures(const PhaseContext& ctx, double sum_m_stage) {
  return strained_temperatures(ctx, between(ctx.setup.heat->start, ctx.setup.heat->target, sum_m_stage), sum_m_stage);
}

void follow_stage(const PhaseContext& ctx, double sum_m_stage, State& state) {
  state.temperature = between(ctx.setup.heat->start, ctx.setup.heat->target, sum_m_stage);
  state.point_temperature = strained_temperatures(ctx, state.temperature, sum_m_stage);
  state.structure_temperature = strained_structures(ctx, state.temperature, sum_m_stage);
}

void record_temperatures(const PhaseContext& ctx, const State& state, PhaseResult& res) {
  if (!ctx.setup.heat) return;
  res.thermal.temperature = state.temperature;
  if (!ctx.setup.heat->steady) return;
  res.thermal.outflow = ctx.setup.heat->steady->outflow;
  res.thermal.exchangers = ctx.setup.heat->steady->exchangers;
}

double temperature_at(const PhaseContext& ctx, const std::vector<double>& nodal, std::size_t element, std::size_t point) {
  return interpolated(ctx.mesh, ctx.geometry[element][point], nodal, element);
}

double ice_saturation(const PhaseContext& ctx, const State& state, std::size_t element, std::size_t point) {
  const SoilMaterial& m = *ctx.setup.material[element];
  if (!m.thermal->freezing || m.drainage == SoilMaterial::Drainage::NonPorous) return 0;
  const PointState& ps = state.points[element][point];
  const double S = ps.p_water || ctx.setup.heat->saturation.empty() ? ps.saturation : ctx.setup.heat->saturation[element][point];
  return S * (1 - unfrozen_fraction(*m.thermal->freezing, temperature_at(ctx, state.temperature, element, point)).value);
}

PhaseOutcome thermal_phase(const PhaseContext& ctx, State& state) {
  PhaseOutcome out;
  PhaseResult& res = out.result;
  const ThermalControl& c = ctx.phase.thermal;
  const bool transient = c.temperature == Temperature::Transient;
  const int steps = transient ? c.time_steps : 1;
  const double start = state.time;
  std::unique_ptr<HeatSystem> system;
  Eigen::VectorXd X;
  try {
    if (transient) {
      system = std::make_unique<HeatSystem>(ctx.setup.heat->problem, c.options.stabilized);
      X = system->unknowns(state.temperature);
    }
    for (int k = 0; k < steps && !out.cancelled; ++k) {
      int iterations = 1;
      ctx.journal->begin({static_cast<double>(k) / steps, 1.0 / steps, transient ? c.time_interval / steps : 0.0});
      if (transient) {
        const double t0 = c.time_interval * k / steps, t1 = c.time_interval * (k + 1) / steps;
        const HeatSolution sol = advance_heat(*system, X, t0, t1, k == 0, c.options);
        state.temperature = sol.T;
        state.time = start + t1;
        iterations = sol.iterations;
        record_heat(sol, t1, res.thermal);
      } else {
        state.temperature = ctx.setup.heat->target;
      }
      ctx.journal->end(true, 1.0 / steps);
      ctx.journal->iterations(iterations);
      ctx.journal->outcome(StepTrial::Outcome::Accepted);
      ++res.steps, res.iterations += iterations;
      res.time = state.time;
      res.sum_m_stage = static_cast<double>(k + 1) / steps;
      record_step(ctx, state, res, iterations);
      out.cancelled = !report_progress(ctx, res, iterations);
    }
  } catch (const Error& e) {
    res.message = e.what();
  }
  res.time = state.time;
  res.completed = res.steps == steps && res.message.empty() && !out.cancelled;
  res.reaction = support_reactions(ctx, state, ctx.setup.f_target);
  return out;
}

CoupledTemperatures::CoupledTemperatures(const PhaseContext& ctx, const State& state) : ctx_(ctx) {
  if (ctx.phase.thermal.temperature != Temperature::Transient) return;
  system_ = std::make_unique<HeatSystem>(ctx.setup.heat->problem, ctx.phase.thermal.options.stabilized);
  unknowns_ = system_->unknowns(state.temperature);
}

CoupledTemperatures::~CoupledTemperatures() = default;

double CoupledTemperatures::critical_time_step(const State& state) const {
  if (!system_) return 0;
  struct Cluster {
    double height = 0, diffusivity = 0;
    int elements = 0;
  };
  std::map<int, Cluster> clusters;
  const HeatProblem& heat = ctx_.setup.heat->problem;
  for (std::size_t e = 0; e < ctx_.geometry.size(); ++e) {
    if (!ctx_.setup.active[e]) continue;
    const SoilMaterial& m = *ctx_.setup.material[e];
    const ThermalState at = thermal_state(*m.thermal, heat.water, heat.ice, porosity_of(m), state.points[e][0].saturation,
                                          temperature_at(ctx_, state.temperature, e, 0));
    Cluster& c = clusters[ctx_.mesh.element_cluster[e]];
    c.height += element_height(ctx_.mesh, e);
    c.diffusivity += at.conductivity.maxCoeff() / at.capacity;
    ++c.elements;
  }
  double longest = 0;
  for (const auto& [number, c] : clusters)
    longest = std::max(longest, diffusion_time_step(ctx_.mesh.element_type, c.height / c.elements, c.diffusivity / c.elements));
  return longest;
}

CoupledTemperatures::Step CoupledTemperatures::step(const State& state, const Interval& at, const std::vector<double>& p_w,
                                                    const std::vector<double>& flow_T) {
  Step out;
  if (system_) {
    system_->set_flow(p_w, flow_T);
    out.unknowns = unknowns_;
    out.heat = advance_heat(*system_, out.unknowns, at.t0, at.t0 + at.dt, at.t0 == 0, ctx_.phase.thermal.options);
    out.T = out.heat.T;
  } else {
    out.T = between(ctx_.setup.heat->start, ctx_.setup.heat->target, at.lambda0 + at.dlambda);
  }
  out.point_T = strained_temperatures(ctx_, out.T, at.lambda0 + at.dlambda);
  out.structure_T = strained_structures(ctx_, out.T, at.lambda0 + at.dlambda);
  out.structures = thermal_strains(ctx_.setup.structures, state.structure_temperature, out.structure_T);
  const HeatProblem& heat = ctx_.setup.heat->problem;
  const std::size_t ne = out.point_T.size();
  out.skeleton.resize(ne), out.pores.resize(ne), out.mobility.resize(ne);
  for (std::size_t e = 0; e < ne; ++e)
    for (std::size_t q = 0; q < out.point_T[e].size(); ++q) {
      const SoilMaterial& m = *ctx_.setup.material[e];
      const double S = state.points[e][q].saturation, T0 = state.point_temperature[e][q], T1 = out.point_T[e][q];
      if (carries_pore_pressure(m)) {
        const ThermalDilation d = thermal_dilation(*m.thermal, heat.water, heat.ice, m.porosity, S, T0, T1);
        out.skeleton[e].push_back(d.skeleton), out.pores[e].push_back(d.pores);
        out.mobility[e].push_back(mobility(*m.thermal, heat.water, m.porosity, S, temperature_at(ctx_, out.T, e, q)));
      } else {
        out.skeleton[e].push_back(free_change(heat, m, S, T0, T1).strain);
        out.pores[e].push_back(0), out.mobility[e].push_back(1);
      }
    }
  return out;
}

void CoupledTemperatures::accept(Step step, double t, State& state, PhaseResult& res) {
  state.temperature = std::move(step.T);
  state.point_temperature = std::move(step.point_T);
  state.structure_temperature = std::move(step.structure_T);
  if (!system_) return;
  unknowns_ = std::move(step.unknowns);
  record_heat(step.heat, t, res.thermal);
}

}
