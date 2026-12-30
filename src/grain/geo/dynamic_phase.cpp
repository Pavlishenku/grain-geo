#include "grain/geo/dynamic_phase.h"

#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include "grain/core.h"
#include "grain/geo/excess_pressure.h"
#include "grain/geo/free_field.h"
#include "grain/geo/phase_equations.h"
#include "grain/geo/step_record.h"

namespace grain::geo {

namespace {

constexpr double kElasticRate = 0.25;
constexpr int kDivergenceCount = 3;
constexpr int kMaxHalvings = 10;
constexpr double kDefaultRecords = 100;
constexpr double kStepsPerPeriod = 10;
constexpr double kElementsPerWavelength = 8;

using Sparse = Eigen::SparseMatrix<double>;

double element_size(const Mesh& mesh, std::size_t e) {
  const auto& n = mesh.elements[e];
  const Point2 &a = mesh.nodes[static_cast<std::size_t>(n[0])], &b = mesh.nodes[static_cast<std::size_t>(n[1])],
               &c = mesh.nodes[static_cast<std::size_t>(n[2])];
  return std::sqrt(std::fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)));
}

double default_time_step(const DynamicControl& c) {
  double dt = c.duration / kDefaultRecords;
  const auto add = [&dt](const DynamicSignal& s) {
    if (s.kind == DynamicSignal::Kind::Harmonic) dt = std::min(dt, 1 / (kStepsPerPeriod * s.frequency));
    else
      for (std::size_t i = 1; i < s.times.size(); ++i) dt = std::min(dt, s.times[i] - s.times[i - 1]);
  };
  for (const auto& l : c.line_loads) add(l.signal);
  for (const auto& l : c.point_loads) add(l.signal);
  for (const LineMotion& m : c.line_motions) add(m.motion.signal);
  if (c.boundaries.base_x) add(c.boundaries.base_x->signal);
  if (c.boundaries.base_y) add(c.boundaries.base_y->signal);
  return dt;
}

struct Kinematics {
  Eigen::VectorXd u, v, a;
};

class DynamicSolver {
 public:
  DynamicSolver(const PhaseContext& ctx, State& state);

  bool step(double dt, int halvings, int& iterations);
  double critical_time_step() const;
  double max_frequency() const;
  double initial_imbalance() const;
  double drained_imbalance() const { return drained_imbalance_; }
  const Kinematics& motion() const { return now_; }
  const Response& response() const { return eq_.committed(); }
  Eigen::VectorXd residual() const { return balance_ - m_.M * now_.a; }
  void store(State& state) const;

 private:
  BaseMotion base_motion(double t) const;
  void move(double t, Kinematics& k) const;
  Eigen::VectorXd external_forces(double t, bool trial) const;
  bool newton(double dt, int& iterations);
  struct Correction {
    Eigen::VectorXd du, dp;
  };
  struct Residual {
    Eigen::VectorXd u, p;
  };
  bool elastic_correction(const StepKinematics& k, const Residual& r, Correction& c);
  bool consistent_correction(const StepKinematics& k, const Residual& r, const Response& points, Correction& c) const;
  ExcessPressure::System system(const StepKinematics& k, const Sparse& K) const;
  Eigen::VectorXd right_side(const StepKinematics& k, const Residual& r, double a) const;
  Correction split(const Eigen::VectorXd& x, double a) const;
  void set_initial_acceleration();

  const PhaseContext& ctx_;
  const PhaseSetup& s_;
  const DynamicSetup& d_;
  const DynamicBoundaries& b_;
  DynamicMatrices m_;
  Sparse M_free_, C_free_, K_elastic_;
  struct ElasticFactor {
    Eigen::SimplicialLDLT<Sparse> ldlt;
    double a = 1;
  };
  std::map<double, std::unique_ptr<ElasticFactor>> elastic_;
  std::optional<MotionHistory> base_x_, base_y_;
  std::vector<FreeFieldColumn> columns_;
  std::array<bool, 2> has_column_{false, false};
  double drained_imbalance_ = 0;
  std::optional<ExcessPressure> pore_;
  PhaseEquations eq_;
  Eigen::VectorXd f_static_, f_int0_, balance_;
  Kinematics now_;
  double t_ = 0;
  double scale_ = 0;
  double pore_scale_ = 0;
};

DynamicSolver::DynamicSolver(const PhaseContext& ctx, State& state)
    : ctx_(ctx), s_(ctx.setup), d_(*ctx.setup.dynamics), b_(ctx.phase.dynamics.boundaries), m_(dynamic_matrices(ctx, state)),
      eq_(ctx, state, false, ctx.setup.f_target, 0.0, 0.0) {
  M_free_ = free_matrix(s_, m_.M);
  C_free_ = free_matrix(s_, m_.C);
  f_static_ = s_.f_target;
  if (state.unbalanced.size() == f_static_.size()) f_static_ += state.unbalanced;
  if (ctx.phase.dynamics.consolidation) {
    const Eigen::VectorXd before = eq_.internal_forces(eq_.committed());
    pore_.emplace(ctx, state.points);
    Response r = eq_.committed();
    pore_->set_points(Eigen::VectorXd::Zero(pore_->unknowns()), r.soil);
    eq_.commit(std::move(r));
    const double forces = free_forces(s_, f_static_).norm();
    if (forces > 0) drained_imbalance_ = free_forces(s_, eq_.internal_forces(eq_.committed()) - before).norm() / forces;
  }
  K_elastic_ = eq_.tangent(eq_.committed(), 0.0, PhaseEquations::Stiffness::Vibration).K;
  if (b_.base_x) base_x_.emplace(*b_.base_x);
  if (b_.base_y) base_y_.emplace(*b_.base_y);
  const auto n = static_cast<Eigen::Index>(s_.equation.size());
  now_.u = Eigen::VectorXd::Zero(n);
  now_.v = state.velocity.size() == n ? state.velocity : Eigen::VectorXd(Eigen::VectorXd::Zero(n));
  now_.a = Eigen::VectorXd::Zero(n);
  if (state.velocity.size() == 0) {
    const Point2& v0 = ctx.phase.dynamics.initial_velocity;
    now_.v = v0.x * rigid_translation(s_, 0) + v0.y * rigid_translation(s_, 1);
  }
  for (Eigen::Index i = 0; i < n; ++i)
    if (s_.equation[static_cast<std::size_t>(i)] < 0) now_.v(i) = 0;
  move(0, now_);
  using Side = DynamicBoundaries::Side;
  const std::array<std::pair<Side, const std::vector<BoundaryEdge>*>, 2> sides{{{b_.x_min, &d_.x_min}, {b_.x_max, &d_.x_max}}};
  for (std::size_t i = 0; i < 2; ++i) {
    if (sides[i].first != Side::FreeField || sides[i].second->empty()) continue;
    const ColumnState* previous = state.columns[i] ? state.columns[i].get() : nullptr;
    columns_.emplace_back(ctx, state, *sides[i].second, i == 0 ? -1.0 : 1.0, m_.waves, base_motion(0), previous);
    has_column_[i] = true;
  }
  f_int0_ = eq_.internal_forces(eq_.committed());
  scale_ = kRestForces * free_forces(s_, f_static_).norm();
  balance_ = external_forces(0, false) - f_int0_ - m_.C * now_.v;
  set_initial_acceleration();
}

BaseMotion DynamicSolver::base_motion(double t) const {
  BaseMotion out;
  if (base_x_) out.x = base_x_->at(t);
  if (base_y_) out.y = base_y_->at(t);
  return out;
}

void DynamicSolver::move(double t, Kinematics& k) const {
  for (const DynamicSetup::Moved& g : d_.moved) {
    const Motion m = d_.motions[g.motion].at(t);
    for (int i : g.dofs) k.u(i) = g.factor * m.u, k.v(i) = g.factor * m.v, k.a(i) = g.factor * m.a;
  }
}

Eigen::VectorXd DynamicSolver::external_forces(double t, bool trial) const {
  Eigen::VectorXd f = f_static_;
  for (const auto& [signal, load] : d_.loads) f += signal_value(signal, t) * load;
  if (b_.base == DynamicBoundaries::Base::Compliant) {
    const BaseMotion in = base_motion(t);
    Eigen::VectorXd v = Eigen::VectorXd::Zero(f.size());
    for (const BoundaryEdge& e : d_.base)
      for (int n : e.nodes) v(node_dof(n, 0)) = 2 * in.x.v, v(node_dof(n, 1)) = 2 * in.y.v;
    f += m_.C_base * v;
  }
  for (const FreeFieldColumn& c : columns_) c.add_side_forces(trial, f);
  return f;
}

void DynamicSolver::set_initial_acceleration() {
  Eigen::VectorXd r = free_forces(s_, balance_ - m_.M * now_.a);
  Sparse M = M_free_;
  std::vector<Eigen::Triplet<double>> t;
  for (Eigen::Index i = 0; i < M.rows(); ++i)
    if (M.coeff(i, i) == 0) t.emplace_back(i, i, 1.0), r(i) = 0;
  Sparse I(M.rows(), M.cols());
  I.setFromTriplets(t.begin(), t.end());
  M += I;
  Eigen::SimplicialLDLT<Sparse> ldlt(M);
  if (ldlt.info() != Eigen::Success) throw Error("phase dynamique : matrice de masse singulière");
  now_.a += full_vector(s_, ldlt.solve(r));
}

bool DynamicSolver::step(double dt, int halvings, int& iterations) {
  ctx_.journal->begin({1, 0, dt});
  const bool converged = newton(dt, iterations);
  ctx_.journal->end(converged, 0);
  if (converged) {
    ctx_.journal->outcome(StepTrial::Outcome::Accepted);
    return true;
  }
  return halvings > 0 && step(dt / 2, halvings - 1, iterations) && step(dt / 2, halvings - 1, iterations);
}

ExcessPressure::System DynamicSolver::system(const StepKinematics& k, const Sparse& K) const {
  const double w = 1 - k.alpha;
  Sparse effective = w * (K + k.damping_factor() * C_free_) + k.mass_factor() * M_free_;
  if (!pore_) return {std::move(effective), 1.0};
  return pore_->system(effective, w, k.dt);
}

Eigen::VectorXd DynamicSolver::right_side(const StepKinematics& k, const Residual& r, double a) const {
  Eigen::VectorXd out(r.u.size() + r.p.size());
  out << r.u, (1 - k.alpha) * a * r.p;
  return out;
}

DynamicSolver::Correction DynamicSolver::split(const Eigen::VectorXd& x, double a) const {
  return {full_vector(s_, x.head(s_.free_count)), a * x.tail(x.size() - s_.free_count)};
}

bool DynamicSolver::elastic_correction(const StepKinematics& k, const Residual& r, Correction& c) {
  auto& factor = elastic_[k.dt];
  if (!factor) {
    factor = std::make_unique<ElasticFactor>();
    const ExcessPressure::System sys = system(k, K_elastic_);
    factor->a = sys.a;
    factor->ldlt.compute(sys.matrix);
  }
  if (factor->ldlt.info() != Eigen::Success) return false;
  const Eigen::VectorXd x = factor->ldlt.solve(right_side(k, r, factor->a));
  c = split(x, factor->a);
  return x.allFinite();
}

bool DynamicSolver::consistent_correction(const StepKinematics& k, const Residual& r, const Response& points,
                                          Correction& c) const {
  const ExcessPressure::System sys = system(k, eq_.tangent(points, 0.0, PhaseEquations::Stiffness::Consistent).K);
  if (!ctx_.solver.factorize(sys.matrix)) return false;
  const Eigen::VectorXd x = ctx_.solver.solve(right_side(k, r, sys.a));
  c = split(x, sys.a);
  return x.allFinite();
}

bool DynamicSolver::newton(double dt, int& iterations) {
  const StepKinematics k(ctx_.phase.dynamics.integration, dt);
  const double t = t_ + dt, w = 1 - k.alpha;
  for (FreeFieldColumn& c : columns_)
    if (!c.advance(k, base_motion(t))) return false;
  const Eigen::VectorXd f_ext = external_forces(t, true);
  const double load = free_forces(s_, f_ext - f_static_).norm();
  eq_.set_time_step(dt);
  Kinematics moved = now_, next;
  move(t, moved);
  Eigen::VectorXd du = Eigen::VectorXd::Zero(now_.u.size());
  for (const DynamicSetup::Moved& g : d_.moved)
    for (int i : g.dofs) du(i) = moved.u(i) - now_.u(i);
  Response points = eq_.committed();
  Eigen::VectorXd balance;
  Eigen::VectorXd dp = Eigen::VectorXd::Zero(pore_ ? pore_->unknowns() : 0);
  double scale = scale_, pore_scale = pore_scale_;
  const auto evaluate = [&]() -> Residual {
    points = eq_.stresses(du, 0.0);
    if (pore_) pore_->set_points(dp, points.soil);
    next.a = k.acceleration(du, now_.v, now_.a);
    next.v = k.velocity(now_.v, now_.a, next.a);
    for (std::size_t i = 0; i < s_.equation.size(); ++i) {
      if (s_.equation[i] >= 0) continue;
      next.a(static_cast<Eigen::Index>(i)) = next.v(static_cast<Eigen::Index>(i)) = 0;
    }
    for (const DynamicSetup::Moved& g : d_.moved)
      for (int i : g.dofs) next.v(i) = moved.v(i), next.a(i) = moved.a(i);
    const Eigen::VectorXd f_int = eq_.internal_forces(points), inertia = m_.M * next.a, damping = m_.C * next.v;
    balance = f_ext - f_int - damping;
    scale = std::max(scale, free_forces(s_, inertia).norm() + free_forces(s_, damping).norm() +
                                free_forces(s_, f_int - f_int0_).norm() + load);
    Residual out{free_forces(s_, w * balance + k.alpha * balance_ - inertia), {}};
    if (!pore_) return out;
    ExcessPressure::Continuity c = pore_->continuity(du, dp, dt);
    pore_scale = std::max(pore_scale, c.scale);
    out.p = std::move(c.r);
    return out;
  };
  const auto error_of = [&](const Residual& r) {
    return std::max(scale > 0 ? r.u.norm() / scale : 0.0, pore_scale > 0 ? r.p.norm() / pore_scale : 0.0);
  };
  Residual r;
  try {
    r = evaluate();
    double previous = std::numeric_limits<double>::infinity();
    bool elastic = true;
    int growing = 0;
    for (int it = 1; it <= ctx_.options.max_iterations; ++it) {
      Correction c;
      if (!(elastic ? elastic_correction(k, r, c) : consistent_correction(k, r, points, c))) return false;
      du += c.du, dp += c.dp;
      r = evaluate();
      const double error = error_of(r);
      if (!std::isfinite(error)) return false;
      ctx_.journal->iteration(error);
      if (error <= ctx_.options.tolerance) {
        iterations += it;
        break;
      }
      if (it == ctx_.options.max_iterations) return false;
      if (elastic && error > kElasticRate * previous) elastic = false;
      growing = error > previous ? growing + 1 : 0;
      if (growing >= kDivergenceCount) return false;
      previous = error;
    }
  } catch (const Error&) {
    return false;
  }
  next.u = now_.u + du;
  now_ = std::move(next);
  balance_ = balance;
  scale_ = scale, pore_scale_ = pore_scale;
  t_ = t;
  if (pore_) pore_->commit(dp, points.soil);
  eq_.commit(std::move(points));
  for (FreeFieldColumn& c : columns_) c.commit();
  return true;
}

double DynamicSolver::critical_time_step() const {
  double dt = std::numeric_limits<double>::infinity();
  for (std::size_t e = 0; e < m_.waves.size(); ++e)
    if (m_.waves[e].rho > 0) dt = std::min(dt, element_size(ctx_.mesh, e) / m_.waves[e].V_p());
  return dt;
}

double DynamicSolver::max_frequency() const {
  double f = std::numeric_limits<double>::infinity();
  for (std::size_t e = 0; e < m_.waves.size(); ++e)
    if (m_.waves[e].rho > 0) f = std::min(f, m_.waves[e].V_s() / (kElementsPerWavelength * element_size(ctx_.mesh, e)));
  return f;
}

double DynamicSolver::initial_imbalance() const { return global_error(s_, f_static_, f_int0_); }

void DynamicSolver::store(State& state) const {
  state.velocity = now_.v;
  state.columns = {};
  std::size_t c = 0;
  for (std::size_t i = 0; i < 2; ++i)
    if (has_column_[i]) state.columns[i] = std::make_shared<const ColumnState>(columns_[c++].state());
}

std::string percent(double ratio) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2g %%", 100 * ratio);
  return buf;
}

int nearest_node(const PhaseContext& ctx, const Point2& x) {
  int best = -1;
  double d = std::numeric_limits<double>::infinity();
  for (std::size_t n = 0; n < ctx.mesh.nodes.size(); ++n) {
    const double dn = std::hypot(ctx.mesh.nodes[n].x - x.x, ctx.mesh.nodes[n].y - x.y);
    if (ctx.setup.node_active[n] && dn < d) d = dn, best = static_cast<int>(n);
  }
  return best;
}

Point2 at_node(const Eigen::VectorXd& full, int n) { return {full(node_dof(n, 0)), full(node_dof(n, 1))}; }

class Recorder {
 public:
  Recorder(const PhaseContext& ctx, const State& state, DynamicResult& out) : ctx_(ctx), origin_(state.u - state.u_origin), out_(out) {
    const DynamicOutput& o = ctx.phase.dynamics.output;
    for (const Point2& x : o.points) {
      DynamicResult::NodeHistory h;
      h.node = nearest_node(ctx, x);
      h.position = ctx.mesh.nodes[static_cast<std::size_t>(h.node)];
      out.nodes.push_back(std::move(h));
    }
    for (const Point2& x : o.stress_points) out.stresses.push_back(nearest_stress_point(x));
    const Point2 zero{0, 0};
    for (auto* peak : {&out.peak_displacement, &out.peak_velocity, &out.peak_acceleration}) peak->assign(ctx.mesh.nodes.size(), zero);
  }

  void record(double t, const Kinematics& k, const Response& r) {
    out_.times.push_back(t);
    const Eigen::VectorXd u = origin_ + k.u;
    for (DynamicResult::NodeHistory& h : out_.nodes) {
      h.displacement.push_back(at_node(u, h.node));
      h.velocity.push_back(at_node(k.v, h.node));
      h.acceleration.push_back(at_node(k.a, h.node));
    }
    for (DynamicResult::StressHistory& h : out_.stresses) record_stress(k, r, h);
    raise(u, out_.peak_displacement), raise(k.v, out_.peak_velocity), raise(k.a, out_.peak_acceleration);
    const double interval = ctx_.phase.dynamics.output.snapshot_interval;
    if (interval > 0 && t >= next_snapshot_ * (1 - 1e-9)) {
      out_.snapshots.push_back({t, all_nodes(u)});
      while (next_snapshot_ * (1 - 1e-9) <= t) next_snapshot_ += interval;
    }
  }

  void finish(const Kinematics& k) { out_.velocity = all_nodes(k.v), out_.acceleration = all_nodes(k.a); }

 private:
  DynamicResult::StressHistory nearest_stress_point(const Point2& x) const {
    DynamicResult::StressHistory h;
    double d = std::numeric_limits<double>::infinity();
    for (std::size_t e = 0; e < ctx_.geometry.size(); ++e) {
      if (!ctx_.setup.active[e]) continue;
      for (std::size_t q = 0; q < ctx_.geometry[e].size(); ++q) {
        const Point2& y = ctx_.geometry[e][q].x;
        const double dq = std::hypot(y.x - x.x, y.y - x.y);
        if (dq < d) d = dq, h.element = static_cast<int>(e), h.point = static_cast<int>(q), h.position = y;
      }
    }
    return h;
  }

  void record_stress(const Kinematics& k, const Response& r, DynamicResult::StressHistory& h) const {
    const auto e = static_cast<std::size_t>(h.element), q = static_cast<std::size_t>(h.point);
    const PointState& p = r.soil[e][q];
    h.sxx.push_back(p.sigma(0)), h.syy.push_back(p.sigma(1)), h.szz.push_back(p.sigma(2)), h.sxy.push_back(p.sigma(3));
    h.p_excess.push_back(p.p_excess);
    const auto& nodes = ctx_.mesh.elements[e];
    Strain4 eps = Strain4::Zero();
    for (std::size_t i = 0; i < nodes.size(); ++i)
      for (int c = 0; c < 2; ++c) eps += ctx_.geometry[e][q].B.col(2 * static_cast<Eigen::Index>(i) + c) * k.u(node_dof(nodes[i], c));
    h.exx.push_back(eps(0)), h.eyy.push_back(eps(1)), h.gxy.push_back(eps(3));
  }

  std::vector<Point2> all_nodes(const Eigen::VectorXd& full) const {
    std::vector<Point2> out;
    for (std::size_t n = 0; n < ctx_.mesh.nodes.size(); ++n) out.push_back(at_node(full, static_cast<int>(n)));
    return out;
  }

  static void raise(const Eigen::VectorXd& full, std::vector<Point2>& peak) {
    for (std::size_t n = 0; n < peak.size(); ++n) {
      const Point2 v = at_node(full, static_cast<int>(n));
      peak[n].x = std::max(peak[n].x, std::fabs(v.x)), peak[n].y = std::max(peak[n].y, std::fabs(v.y));
    }
  }

  const PhaseContext& ctx_;
  Eigen::VectorXd origin_;
  DynamicResult& out_;
  double next_snapshot_ = 0;
};

}

PhaseOutcome dynamic_phase(const PhaseContext& ctx, State& state) {
  PhaseOutcome out;
  PhaseResult& res = out.result;
  const DynamicControl& c = ctx.phase.dynamics;
  DynamicSolver solver(ctx, state);
  Recorder recorder(ctx, state, res.dynamics);
  const double time0 = state.time;
  const Eigen::VectorXd u0 = state.u;
  const double wanted = c.time_step.value_or(default_time_step(c));
  const int records = std::max(1, static_cast<int>(std::ceil(c.duration / wanted * (1 - 1e-9))));
  const double Dt = c.duration / records;
  res.dynamics.time_step = Dt;
  res.dynamics.critical_time_step = solver.critical_time_step();
  res.dynamics.max_frequency = solver.max_frequency();
  const int substeps = c.substeps.value_or(
      std::max(1, static_cast<int>(std::ceil(Dt / res.dynamics.critical_time_step * (1 - 1e-9)))));
  res.dynamics.substeps = substeps;
  res.sum_m_stage = 1;
  res.time = time0;
  const auto copy_state = [&] {
    state.u = u0 + solver.motion().u;
    state.points = solver.response().soil;
    state.structures = solver.response().structures;
    state.time = res.time;
  };
  if (state.after_k0 && solver.initial_imbalance() > ctx.options.tolerance)
    res.message = "la procédure K0 laisse un déséquilibre de " + percent(solver.initial_imbalance()) +
                  " des forces, libéré à t = 0 : intercalez une phase plastique sans changement";
  if (solver.drained_imbalance() > ctx.options.tolerance)
    res.message += std::string(res.message.empty() ? "" : " ; ") +
                   "les surpressions de la phase parente ne sont pas nulles sur les bords drainants : " +
                   percent(solver.drained_imbalance()) +
                   " des forces, libérées à t = 0 : intercalez une phase de consolidation courte";
  recorder.record(0, solver.motion(), solver.response());
  bool converged = true;
  for (int i = 1; i <= records && converged && !out.cancelled; ++i) {
    int iterations = 0;
    for (int k = 0; k < substeps && converged; ++k) converged = solver.step(Dt / substeps, kMaxHalvings, iterations);
    if (!converged) break;
    res.time = time0 + i * Dt;
    recorder.record(i * Dt, solver.motion(), solver.response());
    ++res.steps;
    res.iterations += iterations;
    state.u = u0 + solver.motion().u;
    if ((ctx.tracked && !ctx.tracked->stress_points.empty()) || keeps_step(ctx, res)) copy_state();
    record_step(ctx, state, res, iterations);
    out.cancelled = !report_progress(ctx, res, iterations);
  }
  copy_state();
  solver.store(state);
  recorder.finish(solver.motion());
  if (!converged) res.message = "pas de temps minimal atteint sans équilibre dynamique";
  res.completed = converged && !out.cancelled;
  Eigen::VectorXd r = -solver.residual();
  if (state.unbalanced.size() == r.size()) r += state.unbalanced;
  res.reaction.assign(ctx.mesh.nodes.size(), Point2{0, 0});
  for (std::size_t n = 0; n < res.reaction.size(); ++n) {
    if (!ctx.setup.node_active[n]) continue;
    const auto component = [&](int k) {
      const int d = node_dof(static_cast<int>(n), k);
      return ctx.setup.equation[static_cast<std::size_t>(d)] < 0 ? r(d) : 0.0;
    };
    res.reaction[n] = {component(0), component(1)};
  }
  return out;
}

}
