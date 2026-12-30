#include "grain/geo/phase_solver.h"

#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <set>
#include <string>

#include "grain/core.h"
#include "grain/geo/arc_length.h"
#include "grain/geo/fully_coupled.h"
#include "grain/geo/permeability.h"
#include "grain/geo/phase_equations.h"
#include "grain/geo/step_record.h"
#include "grain/geo/subspace_accelerator.h"
#include "grain/geo/thermal_phase.h"

namespace grain::geo {

double graded_tolerance(double tolerance, double lambda, double target) {
  constexpr double kStart = 10;
  return tolerance * (kStart + (1 - kStart) * std::clamp(lambda / target, 0.0, 1.0));
}

namespace {

using StiffnessChoice = PhaseControl::Stiffness;

double tolerance_at(const PhaseContext& ctx, double lambda) {
  const double tolerance = ctx.options.tolerance;
  return ctx.phase.control.graded_tolerance ? graded_tolerance(tolerance, lambda, ctx.phase.sum_m_stage) : tolerance;
}

PhaseEquations::Stiffness stiffness_of(bool elastic) {
  return elastic ? PhaseEquations::Stiffness::Elastic : PhaseEquations::Stiffness::Consistent;
}

constexpr int kDesiredIterationsMin = 6;
constexpr int kDesiredIterationsMax = 15;
constexpr double kDesiredFractionMin = 0.25, kDesiredFractionMax = 0.75;
constexpr double kElasticReturn = 0.1;
constexpr double kArcRoundOff = 1e-9;
constexpr double kMaxStepFraction = 0.5;
constexpr double kMinStepRatio = 1e-4;
constexpr double kMinCreepStepRatio = 1e-10;
constexpr int kDivergenceCount = 3;
constexpr int kFailureWindow = 5;
constexpr double kFailureTolerance = 1e-3;
constexpr double kMaxStepDeformation = 0.05;
constexpr double kRetriedStep = 0.9;
constexpr int kSettlingSteps = 20;
constexpr double kArcMinimumIncrement = 1e-12;
constexpr double kLoadChangeRoundOff = 1e-9;
constexpr double kFreeStrainProbe = 1e-3;
constexpr double kLineSearchRatio = 0.8;
constexpr int kLineSearchTrials = 5;
constexpr double kLineSearchMin = 0.1;
constexpr double kLineSearchMax = 2.0;

int dof(int node, int k) { return node_dof(node, k); }

struct StepOutcome {
  bool converged = false;
  int iterations = 0;
  Eigen::VectorXd du;
  double dlambda = 0;
  Response points;
  bool no_load_vector = false;
};

struct ArcLengthControl {
  double length = 0;
  const Eigen::VectorXd* previous;
};

void set_prescribed(const PhaseSetup& s, double dlambda, Eigen::VectorXd& du) {
  for (const PhaseSetup::PrescribedGroup& g : s.prescribed_groups)
    for (int d : g.dofs) du(d) = dlambda * s.prescribed(d);
}

struct LineSearchPoint {
  double s = 1;
  Eigen::VectorXd du;
  double dlambda = 0;
  Response points;
  Eigen::VectorXd f_int;
  double g = 0;
};

LineSearchPoint line_search_trial(const PhaseEquations& eq, const PhaseSetup& s, const StepOutcome& base,
                                  const Eigen::VectorXd& delta, double load_change, double lambda0, double step) {
  LineSearchPoint p;
  p.s = step;
  p.dlambda = base.dlambda + step * load_change;
  p.du = base.du + full_vector(s, step * delta);
  set_prescribed(s, p.dlambda, p.du);
  p.points = eq.stresses(p.du, lambda0 + p.dlambda);
  p.f_int = eq.internal_forces(p.points);
  p.g = delta.dot(free_forces(s, eq.external_forces(lambda0 + p.dlambda) - p.f_int));
  return p;
}

LineSearchPoint line_search(const PhaseEquations& eq, const PhaseSetup& s, const StepOutcome& base,
                            const Eigen::SparseMatrix<double>& K, const Eigen::VectorXd& delta, double load_change,
                            double lambda0) {
  const double g0 = delta.dot(K * delta);
  LineSearchPoint best = line_search_trial(eq, s, base, delta, load_change, lambda0, 1.0);
  if (!(g0 > 0) || std::abs(best.g) <= kLineSearchRatio * std::abs(g0)) return best;
  LineSearchPoint last = best;
  for (int trial = 2; trial <= kLineSearchTrials; ++trial) {
    const double step = std::clamp(last.s * g0 / (g0 - last.g), kLineSearchMin, kLineSearchMax);
    if (!std::isfinite(step) || step == last.s) break;
    try {
      last = line_search_trial(eq, s, base, delta, load_change, lambda0, step);
    } catch (const Error&) {
      break;
    }
    if (std::abs(last.g) < std::abs(best.g)) best = last;
    if (std::abs(best.g) <= kLineSearchRatio * std::abs(g0)) break;
  }
  return best;
}

StepOutcome iterate_newton(const PhaseContext& ctx, const PhaseEquations& eq, double lambda0, double dlambda_target,
                           const std::optional<ArcLengthControl>& arc, bool retry) {
  const PhaseSetup& s = ctx.setup;
  StepOutcome out;
  out.du = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(s.equation.size()));
  out.dlambda = arc ? 0.0 : dlambda_target;
  out.points = eq.committed();
  double points_dlambda = 0;
  if (!arc && !s.prescribed_groups.empty()) {
    set_prescribed(s, out.dlambda, out.du);
    out.points = eq.stresses(out.du, lambda0 + out.dlambda);
    points_dlambda = out.dlambda;
  }
  Eigen::VectorXd f_int = eq.internal_forces(out.points);
  Eigen::VectorXd step_free = Eigen::VectorXd::Zero(s.free_count);
  const double probe = arc ? kFreeStrainProbe : dlambda_target;
  const double free_strain_load = probe != 0 ? eq.free_strain_load(probe) / std::abs(probe) : 0.0;
  const PhaseControl& control = ctx.phase.control;
  const bool renewed = control.stiffness == StiffnessChoice::Newton;
  const bool modified = control.stiffness == StiffnessChoice::ModifiedNewton;
  const bool searched = retry && !modified;
  bool elastic = control.stiffness == StiffnessChoice::Elastic || (modified && retry) || (renewed && !arc);
  SubspaceAccelerator accelerator(arc || renewed || searched ? 0 : control.subspace);
  Tangent t;
  std::optional<Response> assembled;
  double previous_error = std::numeric_limits<double>::infinity();
  int growing = 0;
  for (int it = 1; it <= ctx.options.max_iterations; ++it) {
    const double lambda = lambda0 + out.dlambda;
    Eigen::VectorXd r = free_forces(s, eq.external_forces(lambda) - f_int);
    if (renewed && it > 1) elastic = false;
    if (elastic && it == 1 && !arc)
      if (const Eigen::VectorXd drying = eq.shrinkage_forces(out.dlambda); drying.size() > 0) r -= free_forces(s, drying);
    TangentSolver& lu = ctx.solver;
    bool regular = true;
    if (it == 1 || renewed) {
      t = eq.tangent(out.points, lambda, stiffness_of(elastic));
      regular = lu.factorize(t.K);
      if (!renewed) assembled = out.points;
    }
    if (!regular && it == 1 && !elastic) {
      elastic = true;
      t = eq.tangent(out.points, lambda, PhaseEquations::Stiffness::Elastic);
      regular = lu.factorize(t.K);
    }
    if (!regular) return out;
    Eigen::VectorXd delta = lu.solve(r);
    double load_change = 0;
    if (!arc) {
      delta = accelerator.correction(delta);
      if (it > 1 && !searched) delta *= control.over_relaxation;
    } else {
      const Eigen::VectorXd du_f = lu.solve(free_forces(s, eq.load_vector(out.du, lambda, out.points)) - t.coupling);
      if (du_f.squaredNorm() == 0) {
        out.no_load_vector = true;
        return out;
      }
      const ArcLengthRoot root = arc_length_root(step_free, delta / s.model_size, du_f / s.model_size, arc->length,
                                                 *arc->previous);
      if (!root.accepted) return out;
      if (it == 1 && (retry || delta.norm() > arc->length * s.model_size)) delta.setZero();
      delta += root.dlambda * du_f;
      load_change = root.dlambda;
    }
    if (!delta.allFinite() || !eq.admissible(lambda0 + out.dlambda + load_change)) return out;
    LineSearchPoint ls = searched ? line_search(eq, s, out, t.K, delta, load_change, lambda0)
                                  : line_search_trial(eq, s, out, delta, load_change, lambda0, 1.0);
    step_free += ls.s * delta / s.model_size;
    const Eigen::VectorXd correction = ls.du - out.du;
    const double lambda_change = ls.dlambda - points_dlambda;
    points_dlambda = ls.dlambda;
    const Response before = std::move(out.points);
    out.du = std::move(ls.du);
    out.dlambda = ls.dlambda;
    out.points = std::move(ls.points);
    f_int = std::move(ls.f_int);
    const double error = global_error(s, eq.external_forces(lambda0 + out.dlambda), f_int,
                                      free_strain_load * std::abs(out.dlambda));
    if (!std::isfinite(error)) return out;
    ctx.journal->iteration(error);
    const double tolerance = tolerance_at(ctx, lambda0 + out.dlambda);
    const bool accurate = !ctx.options.local_error || error > tolerance ||
                          eq.local_error(before, out.points, correction, lambda_change, lambda0 + out.dlambda, elastic,
                                         tolerance, assembled ? &*assembled : nullptr)
                              .accepted(tolerance);
    if (error <= tolerance && accurate) {
      out.converged = true;
      out.iterations = it;
      return out;
    }
    growing = error > previous_error ? growing + 1 : 0;
    if (growing >= kDivergenceCount) return out;
    previous_error = error;
  }
  return out;
}

StepOutcome try_newton(const PhaseContext& ctx, const PhaseEquations& eq, double lambda0, double dlambda_target,
                       const std::optional<ArcLengthControl>& arc, bool retry) {
  const double duration = ctx.phase.type == Phase::Type::Plastic ? ctx.phase.time_interval * dlambda_target : 0.0;
  ctx.journal->begin({lambda0, dlambda_target, duration, arc.has_value(), retry});
  StepOutcome o;
  try {
    o = iterate_newton(ctx, eq, lambda0, dlambda_target, arc, retry);
  } catch (const Error&) {
    o = StepOutcome{};
  }
  if (o.no_load_vector) ctx.journal->discard();
  else ctx.journal->end(o.converged, arc ? o.dlambda : dlambda_target);
  return o;
}

bool turns_back(const PhaseContext& ctx, const PhaseEquations& eq, double lambda0, const StepOutcome& o,
                const Eigen::VectorXd& previous) {
  const PhaseSetup& s = ctx.setup;
  const Eigen::VectorXd du = free_values(s, o.du);
  if (previous.size() != du.size() || previous.dot(du) >= 0) return false;
  const Tangent elastic = eq.tangent(o.points, lambda0 + o.dlambda, PhaseEquations::Stiffness::Elastic);
  const Eigen::VectorXd change = free_forces(s, eq.internal_forces(o.points) - eq.internal_forces(eq.committed()));
  return (change - elastic.K * du - o.dlambda * elastic.coupling).norm() <= kElasticReturn * change.norm();
}

StepOutcome iterate_step(const PhaseContext& ctx, const PhaseEquations& eq, double lambda0, double dlambda_target,
                         const std::optional<ArcLengthControl>& arc) {
  StepOutcome o;
  for (const bool retry : {false, true}) {
    o = try_newton(ctx, eq, lambda0, dlambda_target, arc, retry);
    if (o.converged && arc && turns_back(ctx, eq, lambda0, o, *arc->previous)) {
      o.converged = false;
      ctx.journal->outcome(StepTrial::Outcome::TurnsBack);
    }
    if (o.converged || o.no_load_vector) return o;
  }
  return o;
}

double scaled_norm(const PhaseSetup& s, const Eigen::VectorXd& du) { return free_values(s, du).norm() / s.model_size; }

double adapt(const PhaseContext& ctx, double quantity, int iterations) {
  const bool renewed = ctx.phase.control.stiffness == StiffnessChoice::Newton;
  const double least = renewed ? kDesiredIterationsMin : kDesiredFractionMin * ctx.options.max_iterations;
  const double most = renewed ? kDesiredIterationsMax : kDesiredFractionMax * ctx.options.max_iterations;
  if (iterations < least) return 2 * quantity;
  if (iterations > most) return quantity / 2;
  return quantity;
}

bool accept_step(const PhaseContext& ctx, State& state, PhaseResult& res, StepOutcome& o) {
  ctx.journal->outcome(StepTrial::Outcome::Accepted);
  state.u += o.du;
  state.points = std::move(o.points.soil);
  state.structures = std::move(o.points.structures);
  if (ctx.setup.heat && ctx.phase.type != Phase::Type::FullyCoupled) follow_stage(ctx, res.sum_m_stage, state);
  if (ctx.follow) ctx.follow(state);
  ++res.steps;
  res.iterations += o.iterations;
  record_step(ctx, state, res, o.iterations);
  return report_progress(ctx, res, o.iterations);
}

bool stationary(const std::vector<PhaseResult::Step>& h, bool msf, int window, double tolerance) {
  if (static_cast<int>(h.size()) <= window) return false;
  const PhaseResult::Step& now = h.back();
  const PhaseResult::Step& before = h[h.size() - 1 - static_cast<std::size_t>(window)];
  const double a = msf ? now.sum_msf : now.sum_m_stage, b = msf ? before.sum_msf : before.sum_m_stage;
  return std::fabs(a - b) < tolerance * std::fabs(a) && now.max_displacement > before.max_displacement;
}

Eigen::VectorXd scaled_free(const PhaseSetup& s, const Eigen::VectorXd& du) { return free_values(s, du) / s.model_size; }

}

double max_displacement(const PhaseContext& ctx, const State& state) {
  double m = 0;
  for (std::size_t n = 0; n < ctx.mesh.nodes.size(); ++n) {
    if (!ctx.setup.node_active[n]) continue;
    const int i = static_cast<int>(n);
    m = std::max(m, std::hypot(state.u(dof(i, 0)) - state.u_origin(dof(i, 0)), state.u(dof(i, 1)) - state.u_origin(dof(i, 1))));
  }
  return m;
}

std::vector<Point2> support_reactions(const PhaseContext& ctx, const State& state, const Eigen::VectorXd& f_ext) {
  const Eigen::VectorXd r = internal_forces(ctx, state.points, state.structures) - f_ext;
  std::vector<Point2> out(ctx.mesh.nodes.size(), Point2{0, 0});
  for (std::size_t n = 0; n < out.size(); ++n) {
    if (!ctx.setup.node_active[n]) continue;
    const int i = static_cast<int>(n);
    const auto component = [&](int k) {
      return ctx.setup.equation[static_cast<std::size_t>(dof(i, k))] < 0 ? r(dof(i, k)) : 0.0;
    };
    out[n] = {component(0), component(1)};
  }
  return out;
}

bool report_progress(const PhaseContext& ctx, const PhaseResult& res, int iterations) {
  if (!ctx.options.on_step) return true;
  RunOptions::Progress p;
  p.phase = ctx.index;
  p.step = res.steps;
  p.iterations = iterations;
  p.sum_m_stage = res.sum_m_stage;
  p.sum_msf = res.sum_msf;
  p.time = res.time;
  return ctx.options.on_step(p);
}

bool loads_drive(const PhaseContext& ctx, const State& state, const Eigen::VectorXd& f_int0) {
  const PhaseSetup& s = ctx.setup;
  if (std::any_of(s.prescribed.begin(), s.prescribed.end(), [](double v) { return v != 0; }) || has_free_strain(s))
    return true;
  if (state.unbalanced.size() != f_int0.size()) return true;
  const Eigen::VectorXd change = free_forces(s, s.f_target - f_int0 + state.unbalanced);
  return change.norm() > kLoadChangeRoundOff * f_int0.norm();
}

namespace {

double longest_step(const PhaseContext& ctx, const PhaseEquations& eq, const Eigen::VectorXd& du) {
  if (!ctx.follow) return std::numeric_limits<double>::infinity();
  const double ratio = kMaxStepDeformation / eq.step_deformation(du);
  return ratio < 1 ? kRetriedStep * ratio : ratio;
}

bool settle(const PhaseContext& ctx, const Eigen::VectorXd& f_int0, double lambda, State& state, PhaseResult& res, bool& cancelled) {
  for (int k = 0; k <= kSettlingSteps; ++k) {
    const PhaseEquations eq(ctx, state, false, f_int0, lambda);
    if (global_error(ctx.setup, eq.external_forces(lambda), eq.internal_forces(eq.committed())) <= ctx.options.tolerance) return true;
    StepOutcome o = iterate_step(ctx, eq, lambda, 0, std::nullopt);
    if (!o.converged || k == kSettlingSteps) return false;
    if (!accept_step(ctx, state, res, o)) {
      cancelled = true;
      return false;
    }
  }
  return false;
}

}

double accurate_step(const PhaseContext& ctx, const PhaseEquations& eq, const StepOutcome& o, double lambda) {
  return std::min(longest_step(ctx, eq, o.du), creep_step_length(eq.creep_error_ratio(o.points, lambda)));
}

double smallest_step(const PhaseContext& ctx, double first) {
  for (std::size_t e = 0; e < ctx.setup.active.size(); ++e)
    if (const SoilMaterial& m = *ctx.setup.material[e]; ctx.setup.active[e] && (m.rock_creep || m.swelling || m.viscoelasticity))
      return kMinCreepStepRatio * first;
  return kMinStepRatio * first;
}

PhaseOutcome plastic_phase(const PhaseContext& ctx, State& state) {
  PhaseOutcome out;
  PhaseResult& res = out.result;
  const RunOptions& opt = ctx.options;
  res.time = state.time;
  const double target = ctx.phase.sum_m_stage;
  double lambda = 0;
  double step = std::min(opt.first_step, kMaxStepFraction);
  const double min_step = smallest_step(ctx, opt.first_step);
  double dl = 0, min_dl = 0;
  Eigen::VectorXd previous;
  const Eigen::VectorXd f_int0 = internal_forces(ctx, state.points, state.structures);
  const bool use_arc = ctx.phase.arc_length && ctx.phase.type == Phase::Type::Plastic && !creeps(ctx) &&
                       loads_drive(ctx, state, f_int0);
  while (lambda < target) {
    if (res.steps >= opt.max_steps) {
      res.message = "nombre maximal d'étapes atteint";
      break;
    }
    PhaseEquations eq(ctx, state, false, f_int0, lambda);
    StepOutcome o;
    bool arc_step = use_arc && dl > 0;
    if (arc_step) {
      o = iterate_step(ctx, eq, lambda, 0, ArcLengthControl{dl, &previous});
      arc_step = !o.no_load_vector;
    }
    if (arc_step) {
      const bool too_large = o.converged && o.dlambda > kMaxStepFraction + kArcRoundOff;
      if (o.converged && !too_large && lambda + o.dlambda > target - kArcRoundOff)
        o = iterate_step(ctx, eq, lambda, target - lambda, std::nullopt);
      const double longest = o.converged ? longest_step(ctx, eq, o.du) : 1.0;
      if (!o.converged || too_large || longest < 1) {
        dl *= !o.converged || too_large ? 0.5 : longest;
        if (dl < min_dl) {
          res.message = "longueur d'arc minimale atteinte sans équilibre (rupture du sol ou mécanisme)";
          break;
        }
        continue;
      }
      dl = std::min(adapt(ctx, dl, o.iterations), longest * dl);
    } else {
      step = std::min({step, kMaxStepFraction, target - lambda});
      const double dlambda = lambda + step >= target ? target - lambda : step;
      if (ctx.setup.heat) eq.set_step_temperature(stage_temperatures(ctx, lambda + dlambda));
      o = iterate_step(ctx, eq, lambda, dlambda, std::nullopt);
      const double longest = o.converged ? accurate_step(ctx, eq, o, lambda + dlambda) : 1.0;
      if (!o.converged || longest < 1) {
        step *= o.converged ? longest : 0.5;
        if (step < min_step) {
          res.message = "pas minimal atteint sans équilibre (rupture du sol ou mécanisme)";
          break;
        }
        continue;
      }
      step = std::min(adapt(ctx, step, o.iterations), longest * step);
      if (use_arc && scaled_norm(ctx.setup, o.du) > kArcMinimumIncrement) {
        dl = scaled_norm(ctx.setup, o.du);
        min_dl = kMinStepRatio * dl;
      }
    }
    lambda = lambda + o.dlambda >= target ? target : lambda + o.dlambda;
    res.sum_m_stage = lambda;
    res.time = state.time + ctx.phase.time_interval * lambda;
    previous = scaled_free(ctx.setup, o.du);
    if (!accept_step(ctx, state, res, o)) {
      out.cancelled = true;
      break;
    }
    if (use_arc && lambda < target && stationary(res.history, false, kFailureWindow, kFailureTolerance)) {
      res.message = "rupture du sol : ΣMstage stationnaire, déplacements croissants (mécanisme)";
      break;
    }
  }
  bool settled = true;
  if (ctx.follow && lambda >= target && !out.cancelled) {
    settled = settle(ctx, f_int0, lambda, state, res, out.cancelled);
    if (!settled && !out.cancelled) res.message = "maillage actualisé : les charges qui suivent le sol ne s'équilibrent pas";
  }
  res.sum_m_stage = lambda;
  state.time = res.time;
  res.completed = lambda >= target && settled && !out.cancelled;
  res.reaction = support_reactions(ctx, state, f_int0 + lambda * (ctx.setup.f_target - f_int0));
  return out;
}

PhaseOutcome safety_phase(const PhaseContext& ctx, State& state) {
  PhaseOutcome out;
  PhaseResult& res = out.result;
  const RunOptions& opt = ctx.options;
  res.sum_m_stage = 1;
  res.time = state.time;
  double msf = 1, dmsf = ctx.phase.msf_increment;
  const double min_dmsf = kMinStepRatio * ctx.phase.msf_increment;
  double dl = 0, min_dl = 0;
  Eigen::VectorXd previous;
  bool mechanism = false;
  while (res.steps < opt.max_steps) {
    const PhaseEquations eq(ctx, state, true, ctx.setup.f_target, msf);
    StepOutcome o;
    bool arc_step = ctx.phase.arc_length && dl > 0;
    if (arc_step) {
      o = iterate_step(ctx, eq, msf, 0, ArcLengthControl{dl, &previous});
      arc_step = !o.no_load_vector;
    }
    if (arc_step) {
      if (!o.converged || o.dlambda > kMaxStepFraction) {
        dl /= 2;
        if (dl < min_dl) {
          mechanism = true;
          break;
        }
        continue;
      }
      dl = adapt(ctx, dl, o.iterations);
    } else {
      o = iterate_step(ctx, eq, msf, dmsf, std::nullopt);
      if (!o.converged) {
        dmsf /= 2;
        if (dmsf < min_dmsf) {
          mechanism = true;
          break;
        }
        continue;
      }
      dmsf = std::min(adapt(ctx, dmsf, o.iterations), kMaxStepFraction);
      if (ctx.phase.arc_length && scaled_norm(ctx.setup, o.du) > kArcMinimumIncrement) {
        dl = scaled_norm(ctx.setup, o.du);
        min_dl = kMinStepRatio * dl;
      }
    }
    msf += o.dlambda;
    res.sum_msf = msf;
    previous = scaled_free(ctx.setup, o.du);
    if (!accept_step(ctx, state, res, o)) {
      out.cancelled = true;
      break;
    }
    if (stationary(res.history, true, opt.safety_window, opt.safety_tolerance)) {
      mechanism = true;
      break;
    }
  }
  res.sum_msf = msf;
  res.completed = mechanism && !out.cancelled;
  if (!mechanism && !out.cancelled) res.message = "mécanisme non atteint : augmenter le nombre d'étapes";
  res.reaction = support_reactions(ctx, state, ctx.setup.f_target);
  return out;
}

namespace {

struct CoupledStep {
  StepOutcome step;
  Eigen::VectorXd dp;
};

Response effective_only(Response r) {
  for (ElementState& points : r.soil)
    for (PointState& point : points) point.p_excess = 0;
  return r;
}

constexpr double kRemainderFraction = 1e-9;

constexpr double kFlowRoundOff = 1e-13;

double next_fraction(double step, double lambda) {
  const double rest = 1 - lambda;
  return rest - step < kRemainderFraction * step ? rest : step;
}

struct CoupledSystem {
  const PressureFieldInput& in;
  const CoupledMatrices& matrices;
  double theta = 1;
  bool varies = false;
};

PointFlows consolidation_flows(const PressureField& f, const PressureFieldInput& in, const PointWeights& ratio,
                               const Eigen::VectorXd& p) {
  PointFlows v(f.element_nodes.size());
  for (std::size_t e = 0; e < v.size(); ++e) {
    const std::vector<int>& nodes = f.element_nodes[e];
    if (nodes.empty()) continue;
    Eigen::VectorXd pe(static_cast<Eigen::Index>(nodes.size()));
    for (std::size_t j = 0; j < nodes.size(); ++j) {
      const int free = f.equation[static_cast<std::size_t>(nodes[j])];
      pe(static_cast<Eigen::Index>(j)) = free < 0 ? 0.0 : p(free);
    }
    const Eigen::Vector2d k(in.material[e]->k_x, in.material[e]->k_y);
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi)
      v[e].push_back(ratio[e][qi] / f.gamma_w * k.cwiseProduct(f.grad[e][qi] * pe));
  }
  return v;
}

CoupledStep iterate_coupled(const PhaseContext& ctx, const PhaseEquations& eq, const CoupledSystem& sys,
                            const Eigen::VectorXd& p_n, double lambda0, double dlambda, double dt) {
  const PhaseSetup& s = ctx.setup;
  const PressureField& f = s.pressure;
  const CoupledMatrices& m = sys.matrices;
  const double lambda = lambda0 + dlambda;
  CoupledStep out;
  StepOutcome& o = out.step;
  o.du = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(s.equation.size()));
  o.dlambda = dlambda;
  set_prescribed(s, dlambda, o.du);
  out.dp = Eigen::VectorXd::Zero(f.free_count);
  const auto trial = [&](const Eigen::VectorXd& du, const Eigen::VectorXd& dp) {
    Response r = eq.stresses(du, lambda);
    set_point_pressures(f, p_n + dp, r.soil);
    return r;
  };
  Eigen::SparseMatrix<double> H = m.H, Q_p = m.Q;
  const auto follow_void_ratio = [&]() {
    if (!sys.varies) return;
    const PointWeights ratio = permeability_ratios(f, sys.in, o.points.soil);
    H = permeability_matrix(f, sys.in, ratio);
    const PointFlows v = consolidation_flows(f, sys.in, ratio, p_n + out.dp);
    Q_p = m.Q + sys.theta * dt * permeability_coupling(f, sys.in, s.equation, s.free_count, f.equation, f.free_count, v);
  };
  const Eigen::VectorXd flow_n = (1 - sys.theta) * dt * (m.H * p_n);
  const double round_off = kFlowRoundOff * dt * (m.H.cwiseAbs() * p_n.cwiseAbs()).norm();
  o.points = trial(o.du, out.dp);
  follow_void_ratio();
  const Eigen::VectorXd f_ext = eq.external_forces(lambda);
  Eigen::VectorXd f_int = eq.internal_forces(o.points);
  const double free_strain_load = eq.free_strain_load(o.dlambda);
  double previous_error = std::numeric_limits<double>::infinity();
  int growing = 0;
  const auto continuity = [&](double& scale) {
    const Eigen::VectorXd volume = volumetric_change(f, sys.in, o.du), storage = m.S * out.dp;
    const Eigen::VectorXd flow = flow_n + sys.theta * dt * (H * (p_n + out.dp));
    scale = volume.norm() + storage.norm() + flow.norm();
    return Eigen::VectorXd(volume + storage + flow);
  };
  for (int it = 1; it <= ctx.options.max_iterations; ++it) {
    const Eigen::VectorXd r_u = free_forces(s, f_ext - f_int);
    double scale = 0;
    const Eigen::VectorXd r_p = continuity(scale);
    const bool elastic = it == 1;
    const Tangent t = eq.tangent(o.points, lambda, stiffness_of(elastic));
    const Eigen::SparseMatrix<double> A = m.S + sys.theta * dt * H;
    const double a = pressure_scaling(t.K, A);
    if (!ctx.solver.factorize(coupled_matrix(t.K, m.Q, Q_p, A, a))) return out;
    Eigen::VectorXd rhs(s.free_count + f.free_count);
    rhs << r_u, a * r_p;
    const Eigen::VectorXd x = ctx.solver.solve(rhs);
    if (!x.allFinite()) return out;
    const Eigen::VectorXd correction = full_vector(s, x.head(s.free_count));
    const Response before = std::move(o.points);
    o.du += correction;
    out.dp += a * x.tail(f.free_count);
    o.points = trial(o.du, out.dp);
    follow_void_ratio();
    f_int = eq.internal_forces(o.points);
    const double balance = std::max(0.0, continuity(scale).norm() - round_off);
    const double error = std::max(global_error(s, f_ext, f_int, free_strain_load), scale > 0 ? balance / scale : 0.0);
    if (!std::isfinite(error)) return out;
    ctx.journal->iteration(error);
    const bool accurate = !ctx.options.local_error || error > ctx.options.tolerance ||
                          eq.local_error(effective_only(before), effective_only(o.points), correction, 0.0, lambda,
                                         elastic, ctx.options.tolerance)
                              .accepted(ctx.options.tolerance);
    if (error <= ctx.options.tolerance && accurate) {
      o.converged = true;
      o.iterations = it;
      return out;
    }
    growing = error > previous_error ? growing + 1 : 0;
    if (growing >= kDivergenceCount) return out;
    previous_error = error;
  }
  return out;
}

CoupledStep try_coupled(const PhaseContext& ctx, const PhaseEquations& eq, const CoupledSystem& sys,
                        const Eigen::VectorXd& p_n, double lambda0, double dlambda, double dt) {
  ctx.journal->begin({lambda0, dlambda, dt});
  CoupledStep out;
  try {
    out = iterate_coupled(ctx, eq, sys, p_n, lambda0, dlambda, dt);
  } catch (const Error&) {
    out = CoupledStep{};
  }
  ctx.journal->end(out.step.converged, dlambda);
  return out;
}

double max_point_pressure(const PressureField& f, const std::vector<ElementState>& points) {
  double m = 0;
  for (std::size_t e = 0; e < f.element_nodes.size(); ++e)
    if (!f.element_nodes[e].empty())
      for (const PointState& point : points[e]) m = std::max(m, std::fabs(point.p_excess));
  return m;
}

bool consolidated(const ConsolidationControl& c, double now, double reference) {
  using Until = ConsolidationControl::Until;
  if (c.until == Until::MinimumExcessPressure) return now < c.minimum_excess_pressure;
  return reference == 0 || 1 - now / reference >= c.degree;
}

std::string seconds(double t) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.4g", t);
  return buf;
}

}

PhaseOutcome consolidation_phase(const PhaseContext& ctx, State& state) {
  PhaseOutcome out;
  PhaseResult& res = out.result;
  const RunOptions& opt = ctx.options;
  const PhaseSetup& s = ctx.setup;
  const ConsolidationControl& c = ctx.phase.consolidation;
  const PressureField& f = s.pressure;
  static const std::set<std::pair<int, int>> kNoFaces;
  static const std::vector<std::array<int, 2>> kNoTies;
  const PressureFieldInput in{ctx.mesh, ctx.geometry, s.active, s.material, kNoFaces, kNoTies, c, f.gamma_w, 0.0};
  CoupledMatrices matrices =
      coupled_matrices(f, in, s.equation, s.free_count, water_compressibility(f, in, state.points));
  const CoupledSystem sys{in, matrices, c.theta, permeability_varies(f, in)};
  res.time = state.time;
  const Eigen::VectorXd f_int0 = internal_forces(ctx, state.points, state.structures);
  Eigen::VectorXd p = project_pressures(f, in, state.points);
  const bool timed = c.until == ConsolidationControl::Until::TimeInterval;
  const double T = c.time_interval;
  const double dt_crit = critical_time_step(f, in, state.points);
  const double dt0 = c.first_time_step.value_or(dt_crit);
  if (c.first_time_step && dt_crit > 0 && *c.first_time_step < dt_crit)
    res.message = "pas de temps initial inférieur au pas critique Δt_crit = " + seconds(dt_crit) +
                  " s (oscillations des surpressions possibles, 4.4)";
  if (!(dt0 > 0) && !(timed && T == 0)) {
    res.message = "consolidation : aucun cluster poreux perméable, pas de temps initial à donner (first_time_step)";
    return out;
  }
  const double dt_max = c.max_time_step.value_or(std::numeric_limits<double>::infinity());
  double step = !timed ? dt0 : T == 0 ? opt.first_step : dt0 / T;
  if (timed) step = std::min({step, kMaxStepFraction, T > 0 ? dt_max / T : 1.0});
  const double min_step = smallest_step(ctx, step);
  double lambda = 0, reference = max_point_pressure(f, state.points);
  bool done = false;
  while (!done) {
    if (res.steps >= opt.max_steps) {
      res.message = "nombre maximal d'étapes atteint";
      break;
    }
    const double dlambda = timed ? next_fraction(step, lambda) : 1 - lambda;
    const double dt = timed ? T * dlambda : std::min(step, dt_max);
    const PhaseEquations eq(ctx, state, false, f_int0, lambda, dt);
    if (sys.varies) matrices.H = permeability_matrix(f, in, permeability_ratios(f, in, state.points));
    CoupledStep cs = try_coupled(ctx, eq, sys, p, lambda, dlambda, dt);
    const double longest = cs.step.converged ? creep_step_length(eq.creep_error_ratio(cs.step.points, lambda + dlambda)) : 0.5;
    if (longest < 1) {
      step *= longest;
      if (step < min_step) {
        res.message = "pas de temps minimal atteint sans équilibre (rupture du sol ou mécanisme)";
        break;
      }
      continue;
    }
    step = std::min(adapt(ctx, step, cs.step.iterations), longest * step);
    if (timed) step = std::min({step, kMaxStepFraction, T > 0 ? dt_max / T : 1.0});
    lambda = lambda + dlambda >= 1 ? 1.0 : lambda + dlambda;
    p += cs.dp;
    res.sum_m_stage = lambda;
    res.time += dt;
    if (res.steps == 0 && reference == 0) reference = max_point_pressure(f, cs.step.points.soil);
    if (!accept_step(ctx, state, res, cs.step)) {
      out.cancelled = true;
      break;
    }
    done = timed ? lambda >= 1 : consolidated(c, max_point_pressure(f, state.points), reference);
  }
  state.time = res.time;
  res.sum_m_stage = lambda;
  res.completed = done && !out.cancelled;
  res.reaction = support_reactions(ctx, state, f_int0 + lambda * (s.f_target - f_int0));
  return out;
}

namespace {

constexpr double kFullyCoupledMinBacktrack = 1.0 / 16;
constexpr int kCouplingIterations = 20;

struct FullyCoupledStep {
  StepOutcome step;
  std::vector<double> p;
};

struct FullyCoupledSystem {
  const PressureFieldInput& in;
  double theta = 1;
  Eigen::VectorXd dilation;
  bool varies = false;
};

PointFlows coupled_flows(const PressureField& f, const PressureFieldInput& in, const PointWeights& ratio,
                         const std::vector<double>& p) {
  PointFlows v(f.element_nodes.size());
  for (std::size_t e = 0; e < v.size(); ++e) {
    const std::vector<int>& nodes = f.element_nodes[e];
    if (nodes.empty()) continue;
    Eigen::VectorXd pe(static_cast<Eigen::Index>(nodes.size()));
    for (std::size_t j = 0; j < nodes.size(); ++j) pe(static_cast<Eigen::Index>(j)) = p[static_cast<std::size_t>(nodes[j])];
    const SoilMaterial& m = *in.material[e];
    for (std::size_t qi = 0; qi < f.N[e].size(); ++qi) {
      const double k_rel = hydraulic_state(m.hydraulic, f.N[e][qi].dot(pe), f.gamma_w).k_rel;
      const Eigen::Vector2d drive = f.grad[e][qi] * pe + Eigen::Vector2d(0, f.gamma_w);
      v[e].push_back(ratio[e][qi] * k_rel / f.gamma_w * Eigen::Vector2d(m.k_x, m.k_y).cwiseProduct(drive));
    }
  }
  return v;
}

struct Continuity {
  Eigen::VectorXd r;
  double scale = 0;
};

std::vector<int> free_pressures(const FlowSystem& sys, int& count) {
  std::vector<int> index(sys.size(), -1);
  count = 0;
  for (std::size_t i = 0; i < sys.size(); ++i)
    if (!sys.fixed(i)) index[i] = count++;
  return index;
}

std::vector<int> pressure_columns(const FlowSystem& sys, const std::vector<int>& index) {
  std::vector<int> column(sys.size());
  for (std::size_t i = 0; i < sys.size(); ++i) column[i] = index[sys.master(i)];
  return column;
}

Continuity continuity_of(const FlowSystem& sys, const FlowSystem::Assembly& a, const Eigen::VectorXd& volume,
                         const Eigen::VectorXd& dilation, double dt, double dt_assembly, const std::vector<int>& index) {
  Continuity c;
  const auto n = static_cast<Eigen::Index>(sys.size());
  Eigen::VectorXd folded = Eigen::VectorXd::Zero(n), dilated = folded;
  for (Eigen::Index i = 0; i < n; ++i) {
    const auto m = static_cast<Eigen::Index>(sys.master(static_cast<std::size_t>(i)));
    folded(m) += volume(i);
    if (dilation.size() > 0) dilated(m) += dilation(i);
  }
  const Eigen::VectorXd conduction = a.r - a.stored / dt_assembly;
  c.r = folded - dilated + a.stored + dt * conduction;
  double v = 0, st = 0, flow = 0, gravity = 0, d = 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (index[static_cast<std::size_t>(i)] < 0) continue;
    v += folded(i) * folded(i), st += a.stored(i) * a.stored(i), d += dilated(i) * dilated(i);
    flow += conduction(i) * conduction(i), gravity += a.gravity(i) * a.gravity(i);
  }
  c.scale = std::sqrt(v) + std::sqrt(d) + std::sqrt(st) + dt * (std::sqrt(flow) + std::sqrt(gravity));
  return c;
}

Eigen::VectorXd free_rows(const Eigen::VectorXd& full, const std::vector<int>& index, int count) {
  Eigen::VectorXd out(count);
  for (std::size_t i = 0; i < index.size(); ++i)
    if (index[i] >= 0) out(index[i]) = full(static_cast<Eigen::Index>(i));
  return out;
}

Eigen::SparseMatrix<double> flow_tangent(const FlowSystem::Assembly& a, double dt, double dt_assembly,
                                         const std::vector<int>& index, int count) {
  std::vector<Eigen::Triplet<double>> t;
  const auto add = [&](const std::vector<Eigen::Triplet<double>>& from, double factor) {
    if (factor == 0) return;
    for (const auto& e : from) {
      const int r = index[static_cast<std::size_t>(e.row())], c = index[static_cast<std::size_t>(e.col())];
      if (r >= 0 && c >= 0) t.emplace_back(r, c, factor * e.value());
    }
  };
  add(a.K, dt);
  add(a.C, 1 - dt / dt_assembly);
  Eigen::SparseMatrix<double> A(count, count);
  A.setFromTriplets(t.begin(), t.end());
  return A;
}

FullyCoupledStep iterate_fully_coupled(const PhaseContext& ctx, const PhaseEquations& eq, const FullyCoupledSystem& sys,
                                       FlowSystem& flow, const std::vector<double>& p_n, double lambda0, double dlambda,
                                       double t0, double dt) {
  const PhaseSetup& s = ctx.setup;
  const PressureField& f = s.pressure;
  const double lambda = lambda0 + dlambda;
  const double dt_assembly = dt > 0 ? dt : 1.0;
  FullyCoupledStep out;
  StepOutcome& o = out.step;
  flow.set_values(t0 + dt, t0, sys.theta);
  std::vector<double> explicit_part;
  if (sys.theta < 1) explicit_part = flow.conduction(p_n);
  const std::vector<double>* explicit_ptr = sys.theta < 1 ? &explicit_part : nullptr;
  out.p = p_n;
  flow.impose(out.p);
  o.du = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(s.equation.size()));
  o.dlambda = dlambda;
  set_prescribed(s, dlambda, o.du);
  const auto trial = [&](const Eigen::VectorXd& du) {
    const PointSuctions suctions = coupled_suctions(f, s.material, out.p);
    Response r = eq.stresses(du, lambda, &suctions);
    set_coupled_pressures(f, s.material, s.p_steady, out.p, r.soil);
    if (sys.varies) flow.set_mobility(permeability_ratios(f, sys.in, r.soil));
    return r;
  };
  const auto balance = [&](const std::vector<int>& index, FlowSystem::Assembly& a) {
    a = flow.assemble(out.p, &p_n, dt_assembly, sys.theta, explicit_ptr);
    const CouplingWeights w = coupling_weights(f, s.material, o.points.soil);
    return continuity_of(flow, a, volumetric_change(f, sys.in, o.du, w.saturation), sys.dilation, dt, dt_assembly, index);
  };
  o.points = trial(o.du);
  const Eigen::VectorXd f_ext = eq.external_forces(lambda);
  Eigen::VectorXd f_int = eq.internal_forces(o.points);
  const double free_strain_load = eq.free_strain_load(dlambda);
  const auto error_of = [&](const Continuity& c, const std::vector<int>& index, int np) {
    return std::max(global_error(s, f_ext, f_int, free_strain_load), c.scale > 0 ? free_rows(c.r, index, np).norm() / c.scale : 0.0);
  };
  double previous_error = std::numeric_limits<double>::infinity();
  int growing = 0;
  for (int it = 1; it <= ctx.options.max_iterations; ++it) {
    int np = 0;
    const std::vector<int> index = free_pressures(flow, np);
    FlowSystem::Assembly a;
    const Continuity c = balance(index, a);
    const double error_before = error_of(c, index, np);
    const Eigen::VectorXd r_u = free_forces(s, f_ext - f_int);
    const bool elastic = it == 1;
    const Tangent t = eq.tangent(o.points, lambda, stiffness_of(elastic));
    const CouplingWeights w = coupling_weights(f, s.material, o.points.soil);
    const std::vector<int> column = pressure_columns(flow, index);
    Eigen::SparseMatrix<double> Q_chi = coupling_matrix(f, sys.in, s.equation, s.free_count, column, np, w.active);
    if (std::any_of(s.material.begin(), s.material.end(), [](const SoilMaterial* m) { return m && is_barcelona(*m); }))
      Q_chi += suction_coupling(f, sys.in, s.equation, s.free_count, column, np, o.points.soil);
    Eigen::SparseMatrix<double> Q_S = coupling_matrix(f, sys.in, s.equation, s.free_count, column, np, w.saturation);
    if (sys.varies) {
      const PointFlows v = coupled_flows(f, sys.in, permeability_ratios(f, sys.in, o.points.soil), out.p);
      Q_S += sys.theta * dt * permeability_coupling(f, sys.in, s.equation, s.free_count, column, np, v);
    }
    const Eigen::SparseMatrix<double> A = flow_tangent(a, dt, dt_assembly, index, np);
    const double scaling = pressure_scaling(t.K, A);
    if (!ctx.solver.factorize(coupled_matrix(t.K, Q_chi, Q_S, A, scaling))) return out;
    Eigen::VectorXd rhs(s.free_count + np);
    rhs << r_u, scaling * free_rows(c.r, index, np);
    const Eigen::VectorXd x = ctx.solver.solve(rhs);
    if (!x.allFinite()) return out;
    const Eigen::VectorXd correction = full_vector(s, x.head(s.free_count));
    const Response before = std::move(o.points);
    const Eigen::VectorXd du_base = o.du;
    const std::vector<double> p_base = out.p;
    Continuity ca;
    const auto move = [&](double step) {
      o.du = du_base + step * correction;
      out.p = p_base;
      for (std::size_t i = 0; i < index.size(); ++i)
        if (index[i] >= 0) out.p[i] += step * scaling * x(s.free_count + index[i]);
      flow.impose(out.p);
      o.points = trial(o.du);
      f_int = eq.internal_forces(o.points);
      FlowSystem::Assembly after;
      ca = balance(index, after);
      return error_of(ca, index, np);
    };
    double step = 1, error = move(1);
    if (!(error < error_before)) {
      double best = error, best_step = 1, last_step = 1;
      for (double trial_step = 0.5; trial_step >= kFullyCoupledMinBacktrack; trial_step /= 2) {
        const double e = move(trial_step);
        last_step = trial_step;
        if (e < best) best = e, best_step = trial_step;
        if (e < error_before) break;
      }
      error = best_step == last_step ? best : move(best_step);
      step = best_step;
    }
    if (!std::isfinite(error)) return out;
    ctx.journal->iteration(error);
    bool switched = false;
    if (dt > 0) {
      switched = flow.update_switching(out.p, flow.outflow(ca.r / dt, out.p));
      if (switched) {
        flow.impose(out.p);
        o.points = trial(o.du);
        f_int = eq.internal_forces(o.points);
      }
    }
    const bool accurate = !ctx.options.local_error || error > ctx.options.tolerance ||
                          eq.local_error(effective_only(before), effective_only(o.points), step * correction, 0.0,
                                         lambda, elastic, ctx.options.tolerance)
                              .accepted(ctx.options.tolerance);
    if (error <= ctx.options.tolerance && accurate && !switched) {
      o.converged = true;
      o.iterations = it;
      return out;
    }
    growing = error > previous_error && !switched ? growing + 1 : 0;
    if (growing >= kDivergenceCount) return out;
    previous_error = error;
  }
  return out;
}

double wetting_step_length(const std::vector<ElementState>& before, const std::vector<ElementState>& after) {
  double largest = 0;
  for (std::size_t e = 0; e < after.size(); ++e)
    for (std::size_t q = 0; q < after[e].size(); ++q)
      largest = std::max(largest, wetting_overshoot(before[e][q], after[e][q].p_water.value_or(0.0)));
  if (largest > 1) return 0.5;
  return largest > 0 ? 1 / largest : std::numeric_limits<double>::infinity();
}

FullyCoupledStep try_fully_coupled(const PhaseContext& ctx, const PhaseEquations& eq, const FullyCoupledSystem& sys,
                                   FlowSystem& flow, const std::vector<double>& p_n, double lambda0, double dlambda,
                                   double t0, double dt) {
  ctx.journal->begin({lambda0, dlambda, dt});
  FullyCoupledStep out;
  try {
    out = iterate_fully_coupled(ctx, eq, sys, flow, p_n, lambda0, dlambda, t0, dt);
  } catch (const Error&) {
    out = FullyCoupledStep{};
  }
  ctx.journal->end(out.step.converged, dlambda);
  return out;
}

FullyCoupledStep step_with_temperatures(const PhaseContext& ctx, PhaseEquations& eq, FullyCoupledSystem sys, FlowSystem& flow,
                                        CoupledTemperatures& temperatures, const State& state, const std::vector<double>& p_n,
                                        double lambda0, double dlambda, double t0, double dt, CoupledTemperatures::Step& heat) {
  const PressureField& f = ctx.setup.pressure;
  const auto of_mesh = [&](const std::vector<double>& p) { return pressure_to_mesh_nodes(f, ctx.mesh, p); };
  const CoupledTemperatures::Interval interval{t0, dt, lambda0, dlambda};
  const FlowSystem start = flow;
  try {
    heat = temperatures.step(state, interval, of_mesh(p_n), state.temperature);
    for (int k = 0; k < kCouplingIterations; ++k) {
      flow = start;
      flow.set_mobility(heat.mobility);
      eq.set_step_strain(heat.skeleton, heat.structures);
      eq.set_step_temperature(heat.point_T);
      sys.dilation = nodal_volume(f, sys.in, heat.pores);
      FullyCoupledStep out = try_fully_coupled(ctx, eq, sys, flow, p_n, lambda0, dlambda, t0, dt);
      if (!out.step.converged) return out;
      CoupledTemperatures::Step next = temperatures.step(state, interval, of_mesh(out.p), heat.T);
      double change = 0;
      for (std::size_t i = 0; i < next.T.size(); ++i) change = std::max(change, std::fabs(next.T[i] - heat.T[i]));
      if (change <= ctx.phase.thermal.coupling_tolerance) return out;
      ctx.journal->outcome(StepTrial::Outcome::Recalculated);
      heat = std::move(next);
    }
  } catch (const Error&) {
  }
  return FullyCoupledStep{};
}

std::vector<double> initial_pore_pressure(const PressureField& f, const PressureFieldInput& in, const State& state,
                                          const PointWeights& suction) {
  std::vector<ElementState> points = state.points;
  for (std::size_t e = 0; e < points.size(); ++e)
    for (std::size_t qi = 0; qi < points[e].size(); ++qi) {
      PointState& point = points[e][qi];
      const double steady = state.p_steady.empty() ? 0.0 : state.p_steady[e][qi];
      const double s = point.barcelona.started ? point.barcelona.suction.s : suction.empty() ? 0.0 : suction[e][qi];
      point.p_excess = point.p_water.value_or(s > 0 ? -s : steady + point.p_excess);
    }
  const Eigen::VectorXd p = project_pressures(f, in, points);
  return std::vector<double>(p.data(), p.data() + p.size());
}

}

void count_suctions(const PressureField& f, const std::vector<const SoilMaterial*>& material, const std::vector<double>& p,
                    std::vector<ElementState>& points) {
  const PointSuctions s = coupled_suctions(f, material, p);
  for (std::size_t e = 0; e < s.size(); ++e)
    for (std::size_t q = 0; q < s[e].size(); ++q) count_suction(*material[e], s[e][q].active, points[e][q]);
}

PhaseOutcome fully_coupled_phase(const PhaseContext& ctx, State& state) {
  PhaseOutcome out;
  PhaseResult& res = out.result;
  const RunOptions& opt = ctx.options;
  const PhaseSetup& s = ctx.setup;
  const FlowDeformationControl& c = ctx.phase.flow_deformation;
  const PressureField& f = s.pressure;
  static const std::set<std::pair<int, int>> kNoFaces;
  static const std::vector<std::array<int, 2>> kNoTies;
  static const ConsolidationControl kNoDrainage;
  const PressureFieldInput in{ctx.mesh, ctx.geometry, s.active, s.material, kNoFaces, kNoTies, kNoDrainage, f.gamma_w, 0.0};
  const FullyCoupledSystem sys{in, c.theta, {}, permeability_varies(f, in)};
  std::optional<CoupledTemperatures> temperatures;
  if (s.heat) temperatures.emplace(ctx, state);
  FlowSystem flow = *s.flow;
  flow.set_compressibility(water_compressibility(f, in, state.points));
  if (sys.varies) flow.set_mobility(permeability_ratios(f, in, state.points));
  flow.hold_switching();
  res.time = state.time;
  std::vector<double> p = initial_pore_pressure(f, in, state, s.suction_before);
  count_suctions(f, s.material, p, state.points);
  set_coupled_pressures(f, s.material, s.p_steady, p, state.points);
  const Eigen::VectorXd f_int0 = internal_forces(ctx, state.points, state.structures);
  const double T = c.time_interval;
  const double dt_crit = critical_time_step(f, in, state.points);
  const double dt0 = c.first_time_step.value_or(std::max(dt_crit, temperatures ? temperatures->critical_time_step(state) : 0.0));
  if (c.first_time_step && dt_crit > 0 && *c.first_time_step < dt_crit)
    res.message = "pas de temps initial inférieur au pas critique Δt_crit = " + seconds(dt_crit) +
                  " s (oscillations des pressions possibles, 4.4)";
  if (!(dt0 > 0) && T > 0) {
    res.message = "couplage écoulement-déformation : aucun cluster poreux perméable, pas de temps initial à donner "
                  "(first_time_step)";
    return out;
  }
  const double dt_max = c.max_time_step.value_or(std::numeric_limits<double>::infinity());
  const auto bounded = [&](double q) { return std::min({q, kMaxStepFraction, T > 0 ? dt_max / T : 1.0}); };
  double step = bounded(T == 0 ? opt.first_step : dt0 / T);
  const double least_wetting = T > 0 ? std::min(dt_crit / T, kMaxStepFraction) : step;
  const double min_step = smallest_step(ctx, step);
  double lambda = 0;
  bool done = false;
  while (!done) {
    if (res.steps >= opt.max_steps) {
      res.message = "nombre maximal d'étapes atteint";
      break;
    }
    const double dlambda = next_fraction(step, lambda);
    PhaseEquations eq(ctx, state, false, f_int0, lambda, T * dlambda);
    FlowSystem trial_flow = flow;
    CoupledTemperatures::Step heat;
    FullyCoupledStep cs = temperatures ? step_with_temperatures(ctx, eq, sys, trial_flow, *temperatures, state, p, lambda, dlambda,
                                                                T * lambda, T * dlambda, heat)
                                       : try_fully_coupled(ctx, eq, sys, trial_flow, p, lambda, dlambda, T * lambda, T * dlambda);
    double longest = cs.step.converged ? creep_step_length(eq.creep_error_ratio(cs.step.points, lambda + dlambda)) : 0.5;
    if (cs.step.converged && step > least_wetting) longest = std::min(longest, wetting_step_length(state.points, cs.step.points.soil));
    if (longest < 1) {
      step *= longest;
      if (step < min_step) {
        res.message = "pas de temps minimal atteint sans équilibre (rupture du sol ou mécanisme)";
        break;
      }
      continue;
    }
    step = bounded(std::min(adapt(ctx, step, cs.step.iterations), longest * step));
    if (temperatures) temperatures->accept(std::move(heat), T * (lambda + dlambda), state, res);
    flow = std::move(trial_flow);
    p = std::move(cs.p);
    res.time += T * dlambda;
    lambda = lambda + dlambda >= 1 ? 1.0 : lambda + dlambda;
    res.sum_m_stage = lambda;
    if (opt.kept_steps > 0) res.pore_pressure = pressure_to_mesh_nodes(f, ctx.mesh, p);
    if (!accept_step(ctx, state, res, cs.step)) {
      out.cancelled = true;
      break;
    }
    done = lambda >= 1;
  }
  state.time = res.time;
  res.sum_m_stage = lambda;
  res.completed = done && !out.cancelled;
  res.reaction = support_reactions(ctx, state, f_int0 + lambda * (s.f_target - f_int0));
  res.pore_pressure = pressure_to_mesh_nodes(f, ctx.mesh, p);
  state.coupled_water = res.pore_pressure;
  return out;
}

}
