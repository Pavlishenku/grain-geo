#include "grain/geo/step_record.h"

#include <cmath>
#include <limits>

#include "grain/geo/permeability.h"
#include "grain/geo/soil_point.h"
#include "grain/geo/stress_measures.h"
#include "grain/geo/structure_model.h"
#include "grain/geo/thermal_phase.h"
#include "grain/geo/updated_mesh.h"

namespace grain::geo {
namespace {

Strain4 moved_strains(const StrainMatrix& B, const Eigen::VectorXd& u) {
  Eigen::Matrix2d H = Eigen::Matrix2d::Zero();
  double hoop = 0;
  for (Eigen::Index i = 0; i < u.size(); i += 2) {
    const Eigen::RowVector2d grad(B(0, i), B(1, i + 1));
    H.row(0) += u(i) * grad, H.row(1) += u(i + 1) * grad;
    hoop += B(2, i) * u(i);
  }
  return logarithmic_strain((Eigen::Matrix2d::Identity() - H).inverse(), 1 / (1 - hoop));
}

Strain4 strains(const PhaseContext& ctx, const State& state, std::size_t element, std::size_t point) {
  const auto& nodes = ctx.mesh.elements[element];
  const auto& B = ctx.geometry[element][point].B;
  Eigen::VectorXd u(B.cols());
  for (std::size_t i = 0; i < nodes.size(); ++i)
    for (int c = 0; c < 2; ++c) {
      const int d = node_dof(nodes[i], c);
      u(2 * static_cast<Eigen::Index>(i) + c) = state.u(d) - state.u_origin(d);
    }
  return state.motion.empty() ? Strain4(B * u) : moved_strains(B, u);
}

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double distance(const Point2& a, const Point2& b) { return std::hypot(a.x - b.x, a.y - b.y); }

PhaseResult::TrackedNode nearest_node(const Mesh& mesh, const Point2& x) {
  PhaseResult::TrackedNode out;
  double least = std::numeric_limits<double>::infinity();
  for (std::size_t n = 0; n < mesh.nodes.size(); ++n)
    if (const double d = distance(mesh.nodes[n], x); d < least) least = d, out.node = static_cast<int>(n);
  out.position = mesh.nodes[static_cast<std::size_t>(out.node)];
  return out;
}

PhaseResult::TrackedStressPoint nearest_stress_point(const std::vector<ElementGeometry>& geometry, const Point2& x) {
  PhaseResult::TrackedStressPoint out;
  double least = std::numeric_limits<double>::infinity();
  for (std::size_t e = 0; e < geometry.size(); ++e)
    for (std::size_t i = 0; i < geometry[e].size(); ++i)
      if (const double d = distance(geometry[e][i].x, x); d < least)
        least = d, out.element = static_cast<int>(e), out.point = static_cast<int>(i), out.position = geometry[e][i].x;
  return out;
}

PhaseResult::StressPoint not_available(const Point2& position) {
  PhaseResult::StressPoint sp;
  sp.position = position;
  for (double* v : {&sp.sxx, &sp.syy, &sp.szz, &sp.sxy, &sp.p_w, &sp.p_excess, &sp.p_water, &sp.saturation, &sp.stiffness_ratio,
                    &sp.undrained_strength, &sp.exx, &sp.eyy, &sp.ezz, &sp.gxy, &sp.relative_shear, &sp.gamma_p, &sp.preconsolidation})
    *v = kNaN;
  return sp;
}

PhaseResult::StressPoint::ConcreteValues concrete_values(const PointModel& pm, const PointState& ps) {
  const ConcreteModel& c = *pm.concrete;
  const ConcreteState at = started(c.p, ps.concrete);
  const ConcreteStrength strength = concrete_strength(c.p, at, c.L_eq);
  const ConcreteUtilisation use = concrete_utilisation(c.p, ps.sigma, at, c.L_eq);
  PhaseResult::StressPoint::ConcreteValues out;
  out.age = at.age, out.modulus = concrete_modulus(c.p, at.age);
  out.compressive_strength = strength.compression, out.tensile_strength = strength.tension;
  out.hardening = at.H_c, out.softening = at.H_t;
  out.compressive_utilisation = use.compression, out.tensile_utilisation = use.tension;
  return out;
}

void thin_out(std::vector<PhaseResult>& kept, int most) {
  if (kept.size() <= static_cast<std::size_t>(most)) return;
  const int spacing = 2 * kept.front().steps;
  std::erase_if(kept, [&](const PhaseResult& r) { return r.steps % spacing != 0; });
}

Point2 displacement_of(const State& state, int node) {
  const auto component = [&](int k) { return state.u(node_dof(node, k)) - state.u_origin(node_dof(node, k)); };
  return {component(0), component(1)};
}

}

bool keeps_step(const PhaseContext& ctx, const PhaseResult& res) {
  if (ctx.options.kept_steps == 0 || res.steps == 0) return false;
  return res.kept_steps.empty() || res.steps % res.kept_steps.front().steps == 0;
}

void prepare_tracked_points(const PhaseContext& ctx, PhaseResult& res) {
  if (!ctx.tracked || !res.tracked_nodes.empty() || !res.tracked_stress_points.empty()) return;
  for (const Point2& x : ctx.tracked->nodes) res.tracked_nodes.push_back(nearest_node(ctx.mesh, x));
  for (const Point2& x : ctx.tracked->stress_points) res.tracked_stress_points.push_back(nearest_stress_point(ctx.geometry, x));
}

PhaseResult::StressPoint stress_point_result(const PhaseContext& ctx, const State& state, std::size_t element, std::size_t point,
                                             double msf) {
  const SoilMaterial& m = *ctx.setup.material[element];
  const PointState& ps = state.points[element][point];
  PhaseResult::StressPoint sp;
  sp.position = ctx.geometry[element][point].x;
  sp.sxx = ps.sigma(0), sp.syy = ps.sigma(1), sp.szz = ps.sigma(2), sp.sxy = ps.sigma(3);
  sp.p_excess = ps.p_excess;
  sp.p_w = ctx.setup.p_steady[element][point] + ps.p_excess;
  sp.p_water = ps.p_water.value_or(sp.p_w);
  sp.saturation = ps.saturation;
  sp.stiffness_ratio = ps.stiffness_ratio;
  if (m.c_k && carries_pore_pressure(m)) sp.permeability_ratio = permeability_ratio(m, ps.volumetric_strain);
  if (m.shansep) sp.undrained_strength = shansep_strength(*m.shansep, ps.consolidation);
  sp.status = static_cast<int>(ps.status);
  const Strain4 eps = strains(ctx, state, element, point);
  sp.exx = eps(0), sp.eyy = eps(1), sp.ezz = eps(2), sp.gxy = eps(3);
  sp.gamma_p = has_shear_hardening(m) ? ps.hardening.gamma_p : kNaN;
  sp.preconsolidation = has_preconsolidation(m) ? ps.hardening.p_p : kNaN;
  if (ctx.setup.heat) {
    sp.temperature = temperature_at(ctx, state.temperature, element, point);
    sp.ice = ice_saturation(ctx, state, element, point);
  }
  if (m.rock_creep) sp.creep_strain = ps.creep_strain;
  if (m.viscoelasticity) sp.creep_strain = equivalent_delayed_strain(ps.viscoelastic);
  if (m.swelling) sp.swelling_strain = ps.swelling.strain(0) + ps.swelling.strain(1) + ps.swelling.strain(2);
  if (is_user_defined(m)) sp.user_state = user_state_variables(model_at(ctx, element, point, 1), ps);
  if (is_barcelona(m)) {
    const UnsaturatedState& u = ps.barcelona;
    sp.suction = u.suction.s;
    sp.void_ratio = u.started ? u.e : m.barcelona.e_0;
    if (m.barcelona.law.suction_increase) sp.largest_suction = u.s_0;
  }
  if (is_concrete(m)) sp.concrete = concrete_values(model_at(ctx, element, point, 1), ps);
  PhaseContext with_strengths = ctx;
  if (ctx.phase.type == Phase::Type::K0Procedure) with_strengths.start = &state.points;
  sp.relative_shear = relative_shear(model_at(with_strengths, element, point, msf), ps);
  return sp;
}

void record_step(const PhaseContext& ctx, const State& state, PhaseResult& res, int iterations) {
  res.history.push_back({res.sum_m_stage, res.sum_msf, max_displacement(ctx, state), iterations, res.time});
  prepare_tracked_points(ctx, res);
  for (auto& t : res.tracked_nodes) {
    const bool active = ctx.setup.node_active[static_cast<std::size_t>(t.node)];
    t.displacement.push_back(active ? displacement_of(state, t.node) : Point2{kNaN, kNaN});
    if (ctx.setup.heat) t.temperature.push_back(active ? state.temperature[static_cast<std::size_t>(t.node)] : kNaN);
  }
  for (auto& t : res.tracked_stress_points) {
    const auto e = static_cast<std::size_t>(t.element);
    t.states.push_back(ctx.setup.active[e] ? stress_point_result(ctx, state, e, static_cast<std::size_t>(t.point), res.sum_msf)
                                           : not_available(t.position));
  }
  if (!keeps_step(ctx, res)) return;
  res.kept_steps.push_back(ctx.result_at(state, res));
  thin_out(res.kept_steps, ctx.options.kept_steps + 1);
}

void finish_kept_steps(const PhaseContext& ctx, PhaseResult& res) {
  auto& kept = res.kept_steps;
  if (!kept.empty() && kept.back().steps == res.steps) kept.pop_back();
  thin_out(kept, ctx.options.kept_steps);
}

}
