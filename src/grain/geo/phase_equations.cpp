#include "grain/geo/phase_equations.h"

#include <algorithm>
#include <cmath>

#include "grain/geo/updated_mesh.h"
#include "grain/parallel.h"

namespace grain::geo {

namespace {

constexpr double kMsfDifferenceStep = 1e-6;
constexpr double kStageDifferenceStep = 1e-6;
constexpr double kNothingElseActs = 1e-6;
constexpr double kNegligibleForce = 1e-6;
constexpr int kInaccuratePointsBase = 3;
constexpr double kInaccuratePointsFraction = 0.1;
constexpr double kLocalErrorStressFloor = 1e3;

int dof(int node, int k) { return node_dof(node, k); }

ElementVector gather(const Eigen::VectorXd& u, const std::vector<int>& nodes) {
  ElementVector ue(2 * static_cast<Eigen::Index>(nodes.size()));
  for (std::size_t i = 0; i < nodes.size(); ++i)
    for (int k = 0; k < 2; ++k) ue(2 * static_cast<Eigen::Index>(i) + k) = u(dof(nodes[i], k));
  return ue;
}

void scatter_add(Eigen::VectorXd& f, const std::vector<int>& nodes, const ElementVector& fe) {
  for (std::size_t i = 0; i < nodes.size(); ++i)
    for (int k = 0; k < 2; ++k) f(dof(nodes[i], k)) += fe(2 * static_cast<Eigen::Index>(i) + k);
}

Stress4 tangent_stress(const PointState& p) {
  Stress4 s = p.sigma;
  s(0) -= p.p_excess, s(1) -= p.p_excess, s(2) -= p.p_excess;
  return s;
}

Stress4 total_stress(const PhaseSetup& s, const std::vector<ElementState>& points, std::size_t e, std::size_t qi) {
  Stress4 total = points[e][qi].sigma;
  const double pw = s.p_steady[e][qi] + points[e][qi].p_excess;
  total(0) -= pw, total(1) -= pw, total(2) -= pw;
  return total;
}

double tensor_norm(const Stress4& s) { return std::sqrt(s(0) * s(0) + s(1) * s(1) + s(2) * s(2) + 2 * s(3) * s(3)); }

}

std::vector<int> element_dofs(const std::vector<int>& nodes) {
  std::vector<int> dofs;
  for (int n : nodes) dofs.push_back(dof(n, 0)), dofs.push_back(dof(n, 1));
  return dofs;
}

Eigen::VectorXd free_forces(const PhaseSetup& s, const Eigen::VectorXd& full) {
  Eigen::VectorXd out = Eigen::VectorXd::Zero(s.free_count);
  for (std::size_t d = 0; d < s.equation.size(); ++d)
    if (s.equation[d] >= 0) out(s.equation[d]) += full(static_cast<Eigen::Index>(d));
  return out;
}

Eigen::VectorXd free_values(const PhaseSetup& s, const Eigen::VectorXd& full) {
  Eigen::VectorXd out(s.free_count);
  for (std::size_t d = 0; d < s.equation.size(); ++d)
    if (s.equation[d] >= 0) out(s.equation[d]) = full(static_cast<Eigen::Index>(d));
  return out;
}

Eigen::SparseMatrix<double> free_matrix(const PhaseSetup& s, const Eigen::SparseMatrix<double>& full) {
  using Sparse = Eigen::SparseMatrix<double>;
  std::vector<Eigen::Triplet<double>> t;
  t.reserve(static_cast<std::size_t>(full.nonZeros()));
  for (Eigen::Index k = 0; k < full.outerSize(); ++k)
    for (Sparse::InnerIterator it(full, k); it; ++it) {
      const int i = s.equation[static_cast<std::size_t>(it.row())], j = s.equation[static_cast<std::size_t>(it.col())];
      if (i >= 0 && j >= 0) t.emplace_back(i, j, it.value());
    }
  Sparse out(s.free_count, s.free_count);
  out.setFromTriplets(t.begin(), t.end());
  return out;
}

Eigen::VectorXd full_vector(const PhaseSetup& s, const Eigen::VectorXd& free) {
  Eigen::VectorXd out = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(s.equation.size()));
  for (std::size_t d = 0; d < s.equation.size(); ++d)
    if (s.equation[d] >= 0) out(static_cast<Eigen::Index>(d)) = free(s.equation[d]);
  return out;
}

double global_error(const PhaseSetup& s, const Eigen::VectorXd& f_ext, const Eigen::VectorXd& f_int, double free_strain_load) {
  double R2 = 0;
  for (std::size_t d = 0; d < s.equation.size(); ++d) {
    const auto i = static_cast<Eigen::Index>(d);
    if (s.equation[d] < 0) R2 += (f_ext(i) - f_int(i)) * (f_ext(i) - f_int(i));
  }
  const double r2 = free_forces(s, f_ext - f_int).squaredNorm(), f2 = free_forces(s, f_ext).squaredNorm();
  double denominator = std::max(std::sqrt(f2) + std::sqrt(R2), kNegligibleForce);
  if (denominator < kNothingElseActs * free_strain_load) denominator = free_strain_load;
  return std::sqrt(r2) / denominator;
}

Eigen::VectorXd internal_forces(const PhaseContext& ctx, const std::vector<ElementState>& points,
                                const StructureState& structures) {
  return internal_forces(ctx, ctx.geometry, ctx.setup.structures, points, structures);
}

Eigen::VectorXd internal_forces(const PhaseContext& ctx, const std::vector<ElementGeometry>& geometry,
                                const StructureSetup& setup, const std::vector<ElementState>& points,
                                const StructureState& structures) {
  const Mesh& mesh = ctx.mesh;
  const PhaseSetup& s = ctx.setup;
  Eigen::VectorXd f = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(s.equation.size()));
  add_structure_forces(setup, structures, f);
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!s.active[e]) continue;
    ElementVector fe = ElementVector::Zero(2 * static_cast<Eigen::Index>(mesh.elements[e].size()));
    for (std::size_t qi = 0; qi < geometry[e].size(); ++qi)
      fe += geometry[e][qi].B.transpose() * total_stress(s, points, e, qi) * geometry[e][qi].dV;
    scatter_add(f, mesh.elements[e], fe);
  }
  return f;
}

void TangentAssembler::add(const std::vector<int>& dofs, const Eigen::Ref<const Eigen::MatrixXd>& Ke) { add(dofs, dofs, Ke); }

void TangentAssembler::add(const std::vector<int>& rows, const std::vector<int>& columns, const Eigen::Ref<const Eigen::MatrixXd>& Ke) {
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const int ri = s_.equation[static_cast<std::size_t>(rows[i])];
    if (ri < 0) continue;
    for (std::size_t j = 0; j < columns.size(); ++j) {
      const double k = Ke(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
      const int cj = s_.equation[static_cast<std::size_t>(columns[j])];
      if (cj >= 0) trip_.emplace_back(ri, cj, k);
      else coupling_(ri) += k * s_.prescribed(columns[j]);
    }
  }
}

Tangent TangentAssembler::done() {
  Tangent t;
  t.K.resize(s_.free_count, s_.free_count);
  t.K.setFromTriplets(trip_.begin(), trip_.end());
  t.coupling = std::move(coupling_);
  return t;
}

bool LocalError::accepted(double tolerance) const {
  return mean <= tolerance && inaccurate <= kInaccuratePointsBase + kInaccuratePointsFraction * plastic;
}

bool has_free_strain(const PhaseSetup& s) {
  for (const std::vector<Strain4>& points : s.free_strain)
    for (const Strain4& e : points)
      if (!e.isZero(0)) return true;
  for (const std::vector<double>& points : s.water_dilation)
    for (double d : points)
      if (d != 0) return true;
  return has_free_strain(s.structures);
}

bool creeps(const PhaseContext& ctx) {
  if (ctx.phase.type != Phase::Type::Plastic || !(ctx.phase.time_interval > 0)) return false;
  for (std::size_t e = 0; e < ctx.setup.active.size(); ++e)
    if (ctx.setup.active[e] && follows_time(*ctx.setup.material[e])) return true;
  return false;
}

double element_area(const Mesh& mesh, std::size_t element) {
  const auto corner = [&](std::size_t i) { return mesh.nodes[static_cast<std::size_t>(mesh.elements[element][i])]; };
  const Point2 a = corner(0), b = corner(1), c = corner(2);
  return ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 2;
}

PointModel model_at(const PhaseContext& ctx, std::size_t element, std::size_t point, double msf) {
  PointModelOptions o;
  o.ignore_undrained = ctx.phase.ignore_undrained || has_pressure_field(ctx.phase);
  o.msf = ctx.setup.reduced[element] ? msf : 1.0;
  o.safety = ctx.phase.type == Phase::Type::Safety;
  if (ctx.start) o.start = &(*ctx.start)[element][point];
  o.element = static_cast<int>(element) + 1, o.point = static_cast<int>(point) + 1, o.phase = ctx.index + 1;
  o.x = ctx.geometry[element][point].x.x;
  const SoilMaterial& m = *ctx.setup.material[element];
  if (is_concrete(m) || is_user_defined(m) || (m.model == SoilMaterial::Model::HoekBrown && m.hoek_brown.softening))
    o.element_length = concrete_equivalent_length(element_area(ctx.mesh, element), static_cast<int>(ctx.geometry[element].size()));
  PointModel model = point_model(m, ctx.geometry[element][point].x.y, o);
  const auto& elastic = ctx.setup.elastic_point;
  if (element < elastic.size() && !elastic[element].empty() && elastic[element][point]) model.plastic = false;
  return model;
}

std::vector<std::vector<PointModel>> model_field(const PhaseContext& ctx, double msf) {
  ModelField out(ctx.mesh.elements.size());
  for (std::size_t e = 0; e < out.size(); ++e)
    for (std::size_t i = 0; ctx.setup.active[e] && i < ctx.geometry[e].size(); ++i) out[e].push_back(model_at(ctx, e, i, msf));
  return out;
}

namespace {

bool changes_suction(const PhaseSetup& s, const std::vector<ElementState>& points) {
  for (std::size_t e = 0; e < s.suction.size(); ++e)
    for (std::size_t q = 0; q < s.suction[e].size(); ++q)
      if (const PointSuction& now = points[e][q].barcelona.suction; now.s != s.suction[e][q]) return true;
  return false;
}

}

PhaseEquations::PhaseEquations(const PhaseContext& ctx, const State& committed, bool safety, const Eigen::VectorXd& f0,
                               double lambda0, std::optional<double> dt)
    : ctx_(ctx), committed_{committed.points, committed.structures}, safety_(safety), models_(model_field(ctx, 1.0)),
      f0_(f0), f_hat_(ctx.setup.f_target - f0), lambda0_(lambda0),
      imposed_(has_free_strain(ctx.setup) || changes_suction(ctx.setup, committed.points)),
      time_(safety || !creeps(ctx) ? 0.0 : ctx.phase.time_interval),
      dt_(dt) {
  set_step_temperature(committed.point_temperature);
  for (std::vector<PointModel>& element : models_)
    for (PointModel& pm : element) pm.celsius.start = pm.celsius.end;
}

void PhaseEquations::set_step_temperature(const PointWeights& celsius) {
  for (std::size_t e = 0; e < std::min(models_.size(), celsius.size()); ++e)
    for (std::size_t q = 0; q < std::min(models_[e].size(), celsius[e].size()); ++q) models_[e][q].celsius.end = celsius[e][q];
}

double PhaseEquations::creep_error_ratio(const Response& after, double lambda) const {
  const double dt = dt_.value_or(time_ * (lambda - lambda0_));
  double error = 0, largest = 0, swelling = 0;
  for (std::size_t e = 0; e < models_.size(); ++e)
    for (std::size_t q = 0; q < models_[e].size(); ++q) {
      const PointModel& pm = models_[e][q];
      if (!creeps_as_rock(pm) && !pm.swelling) continue;
      const PointState &a = committed_.soil[e][q], &b = after.soil[e][q];
      swelling = std::max(swelling, swelling_error_ratio(pm, a, b, dt));
      if (!creeps_as_rock(pm)) continue;
      error = std::max(error, creep_error(pm, a, b, dt));
      largest = std::max({largest, deviatoric_stress(a), deviatoric_stress(b)});
    }
  return std::max(swelling, error > 0 ? error / (kCreepStepTolerance * std::max(largest, kLocalErrorStressFloor)) : 0);
}

Eigen::VectorXd PhaseEquations::internal_forces(const Response& r) const {
  return geo::internal_forces(ctx_, geometry_of(r), structures_of(r), r.soil, r.structures);
}

std::vector<ElementGeometry> PhaseEquations::geometry_at(const Eigen::VectorXd& du, double part) const {
  std::vector<Point2> x = ctx_.setup.position;
  for (std::size_t n = 0; n < x.size(); ++n)
    x[n].x += part * du(dof(static_cast<int>(n), 0)), x[n].y += part * du(dof(static_cast<int>(n), 1));
  std::vector<ElementGeometry> out(ctx_.geometry.size());
  for (std::size_t e = 0; e < out.size(); ++e)
    if (ctx_.setup.active[e]) out[e] = moved_element(ctx_.mesh, e, x, ctx_.geometry[e], ctx_.setup.axisymmetric);
  return out;
}

double PhaseEquations::step_deformation(const Eigen::VectorXd& du) const {
  const std::vector<ElementGeometry> middle = geometry_at(du, 0.5);
  double out = 0;
  for (std::size_t e = 0; e < middle.size(); ++e) {
    if (middle[e].empty()) continue;
    const ElementVector ue = gather(du, ctx_.mesh.elements[e]);
    for (const StressPointGeometry& g : middle[e])
      out = std::max({out, std::fabs(step_rotation(g.B, ue)), Strain4(g.B * ue).lpNorm<Eigen::Infinity>()});
  }
  for (const PlateElement& el : ctx_.setup.structures.plates)
    for (std::size_t j = 2; j < el.dofs.size(); j += kNodeDofs) out = std::max(out, std::fabs(du(el.dofs[j])));
  return out;
}

Response PhaseEquations::stresses(const Eigen::VectorXd& du, double lambda, const PointSuctions* suction) const {
  if (ctx_.phase.updated_mesh) {
    const StructureSetup& start = ctx_.setup.structures;
    return {stresses_with(models_, du, lambda - lambda0_),
            update_structures(moved_structures(start, du, StructurePosition::Middle), committed_.structures, du,
                              {1.0, lambda - lambda0_, step_structures_, true}),
            std::make_shared<const MovedGeometry>(MovedGeometry{geometry_at(du, 1), moved_structures(start, du, StructurePosition::End)})};
  }
  Response r;
  r.soil = stresses_with(models_at(lambda), du, safety_ ? 0.0 : lambda - lambda0_, suction);
  r.structures = update_structures(ctx_.setup.structures, committed_.structures, du,
                                   {safety_ ? lambda : 1.0, safety_ ? 0.0 : lambda - lambda0_, step_structures_, false, &r.soil});
  return r;
}

double PhaseEquations::free_strain_load(double d_lambda) const {
  const bool lasts = dt_.value_or(time_) > 0;
  if (safety_ || (!imposed_ && !lasts && step_strain_.empty() && step_structures_.empty())) return 0;
  const Eigen::VectorXd held = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(ctx_.setup.equation.size()));
  return free_forces(ctx_.setup, internal_forces(stresses(held, lambda0_ + d_lambda)) - internal_forces(committed_)).norm();
}

Eigen::VectorXd PhaseEquations::shrinkage_forces(double d_lambda) const {
  const double dt = safety_ ? 0.0 : dt_.value_or(time_ * d_lambda);
  if (!(dt > 0)) return {};
  Eigen::VectorXd f;
  for (std::size_t e = 0; e < ctx_.mesh.elements.size(); ++e) {
    if (!ctx_.setup.active[e] || !is_concrete(*ctx_.setup.material[e])) continue;
    const ConcreteParameters& p = ctx_.setup.material[e]->concrete;
    if (!(p.eps_shr > 0)) continue;
    ElementVector fe = ElementVector::Zero(2 * static_cast<Eigen::Index>(ctx_.mesh.elements[e].size()));
    for (std::size_t qi = 0; qi < ctx_.geometry[e].size(); ++qi) {
      const PointState& at = committed_.soil[e][qi];
      const double age = started(p, at.concrete).age;
      const double shortening = concrete_shrinkage(p, age + dt) - concrete_shrinkage(p, age);
      const Stress4 held = elastic_tangent(models_[e][qi], at) * Strain4(shortening, shortening, shortening, 0);
      fe += ctx_.geometry[e][qi].B.transpose() * held * ctx_.geometry[e][qi].dV;
    }
    if (f.size() == 0) f = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(ctx_.setup.equation.size()));
    scatter_add(f, ctx_.mesh.elements[e], fe);
  }
  return f;
}

Eigen::VectorXd PhaseEquations::load_vector(const Eigen::VectorXd& du, double lambda, const Response& points) const {
  if (!safety_ && !imposed_) return f_hat_;
  const double h = safety_ ? kMsfDifferenceStep * lambda : kStageDifferenceStep;
  const Eigen::VectorXd f_plus = internal_forces(stresses(du, lambda + h));
  const Eigen::VectorXd derivative = (internal_forces(points) - f_plus) / h;
  return safety_ ? derivative : Eigen::VectorXd(f_hat_ + derivative);
}

LocalError PhaseEquations::local_error(const Response& before, const Response& after, const Eigen::VectorXd& d_du,
                                       double d_lambda, double lambda, bool elastic, double tolerance,
                                       const Response* assembled) const {
  const Mesh& mesh = ctx_.mesh;
  const ModelField models = models_at(lambda);
  LocalError out;
  int points = 0;
  double sum = 0;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (!ctx_.setup.active[e]) continue;
    const ElementVector ue = gather(d_du, mesh.elements[e]);
    for (std::size_t qi = 0; qi < ctx_.geometry[e].size(); ++qi) {
      const PointModel& pm = models[e][qi];
      const PointState& b = before.soil[e][qi];
      const PointState& a = after.soil[e][qi];
      const Tangent4 D = elastic ? elastic_tangent(pm, b) : (assembled ? *assembled : before).soil[e][qi].D;
      const StrainMatrix& B = geometry_of(before)[e][qi].B;
      Stress4 equ = tangent_stress(ctx_.phase.updated_mesh ? turned(b, step_rotation(B, ue)) : b) +
                    D * (B * ue - free_strain(e, qi, d_lambda));
      equ.head<3>().array() -= pm.water_stiffness * water_dilation(e, qi) * d_lambda;
      if (pm.barcelona) equ += b.barcelona.D_s * (a.barcelona.suction.s - b.barcelona.suction.s);
      const double strength = point_shear_strength(pm, a.sigma, a.hardening.gamma_p);
      const double error = tensor_norm(equ - tangent_stress(a)) / std::max(strength, kLocalErrorStressFloor);
      sum += error;
      ++points;
      if (a.status == PlasticStatus::Elastic) continue;
      ++out.plastic;
      if (error > tolerance) ++out.inaccurate;
    }
  }
  out.mean = points > 0 ? sum / points : 0.0;
  return out;
}

Tangent PhaseEquations::tangent(const Response& r, double lambda, Stiffness stiffness) const {
  const Mesh& mesh = ctx_.mesh;
  const PhaseSetup& s = ctx_.setup;
  const ModelField& models = models_at_cached(lambda);
  const std::vector<ElementGeometry>& geometry = geometry_of(r);
  const auto of_point = [stiffness](const PointModel& pm, const PointState& point) {
    return stiffness == Stiffness::Consistent ? point.D
           : stiffness == Stiffness::Elastic  ? elastic_tangent(pm, point)
                                              : vibration_tangent(pm, point);
  };
  std::vector<ElementMatrix> soil(mesh.elements.size());
  parallel_for(mesh.elements.size(), ctx_.options.threads, [&](std::size_t e) {
    if (!s.active[e]) return;
    const auto dofs = 2 * static_cast<int>(mesh.elements[e].size());
    ElementMatrix& Ke = soil[e];
    Ke = ElementMatrix::Zero(dofs, dofs);
    for (std::size_t qi = 0; qi < geometry[e].size(); ++qi) {
      const StressPointGeometry& g = geometry[e][qi];
      const Tangent4 D = of_point(models[e][qi], r.soil[e][qi]);
      Ke += g.B.transpose() * D * g.B * g.dV;
      if (ctx_.phase.updated_mesh) Ke += initial_stress_stiffness(g, total_stress(s, r.soil, e, qi), s.axisymmetric);
    }
  });
  TangentAssembler assembler(s);
  for (std::size_t e = 0; e < mesh.elements.size(); ++e)
    if (s.active[e]) assembler.add(element_dofs(mesh.elements[e]), soil[e]);
  const MatrixSink add = [&assembler](const std::vector<int>& dofs, const Eigen::MatrixXd& Ke) { assembler.add(dofs, Ke); };
  add_structure_tangent(structures_of(r), r.structures, stiffness != Stiffness::Consistent, add);
  if (ctx_.phase.updated_mesh) add_structure_initial_stress(structures_of(r), r.structures, add);
  if (stiffness == Stiffness::Consistent) {
    const auto effective = [&](std::size_t e, std::size_t qi) {
      Tangent4 D = r.soil[e][qi].D;
      D.topLeftCorner<3, 3>().array() -= models[e][qi].water_stiffness;
      return Eigen::Matrix<double, 4, Eigen::Dynamic>(D * geometry[e][qi].B);
    };
    add_skin_friction_tangent(structures_of(r), r.structures, effective,
                              [&assembler](const std::vector<int>& rows, const std::vector<int>& columns, const Eigen::MatrixXd& K) {
                                assembler.add(rows, columns, K);
                              });
  }
  return assembler.done();
}

const ModelField& PhaseEquations::models_at_cached(double lambda) const {
  if (!safety_) return models_;
  cache_ = model_field(ctx_, lambda);
  return cache_;
}

Strain4 PhaseEquations::free_strain(std::size_t element, std::size_t point, double d_lambda) const {
  const PointStrains& free = ctx_.setup.free_strain;
  if (safety_ || element >= free.size() || free[element].empty()) return Strain4::Zero();
  return d_lambda * free[element][point];
}

double PhaseEquations::water_dilation(std::size_t element, std::size_t point) const {
  const PointWeights& d = ctx_.setup.water_dilation;
  return safety_ || element >= d.size() || d[element].empty() ? 0.0 : d[element][point];
}

std::optional<PointSuction> PhaseEquations::suction_at(std::size_t element, std::size_t point, double d_lambda) const {
  const PointWeights& target = ctx_.setup.suction;
  if (safety_ || element >= target.size() || target[element].empty()) return std::nullopt;
  const PointSuction& start = committed_.soil[element][point].barcelona.suction;
  const double end = target[element][point];
  const double left = 1 - lambda0_;
  const double part = left > 0 ? d_lambda / left : 1.0;
  return PointSuction{std::max(start.s + part * (end - start.s), 0.0), 0, 0};
}

std::vector<ElementState> PhaseEquations::stresses_with(const ModelField& models, const Eigen::VectorXd& du,
                                                        double d_lambda, const PointSuctions* suction) const {
  const Mesh& mesh = ctx_.mesh;
  const double dt = dt_.value_or(time_ * d_lambda);
  std::vector<ElementState> out = committed_.soil;
  const bool moves = ctx_.phase.updated_mesh;
  const std::vector<ElementGeometry> middle = moves ? geometry_at(du, 0.5) : std::vector<ElementGeometry>{};
  const std::vector<ElementGeometry>& geometry = moves ? middle : ctx_.geometry;
  ++iteration_;
  parallel_for(mesh.elements.size(), ctx_.options.threads, [&](std::size_t e) {
    if (!ctx_.setup.active[e]) return;
    const ElementVector ue = gather(du, mesh.elements[e]);
    for (std::size_t qi = 0; qi < geometry[e].size(); ++qi) {
      const StrainMatrix& B = geometry[e][qi].B;
      Strain4 d_eps = B * ue - free_strain(e, qi, d_lambda);
      if (!step_strain_.empty()) d_eps -= step_strain_[e][qi];
      const PointState& start = committed_.soil[e][qi];
      const double angle = moves ? step_rotation(B, ue) : 0.0;
      const std::optional<PointSuction> s =
          !models[e][qi].barcelona ? std::nullopt : suction ? std::optional((*suction)[e][qi]) : suction_at(e, qi, d_lambda);
      out[e][qi] = moves ? update_point(models[e][qi], turned(start, angle), turned_strain(d_eps, angle / 2), dt, iteration_)
                         : update_point(models[e][qi], start, d_eps, dt, iteration_, s ? &*s : nullptr);
      out[e][qi].p_excess += models[e][qi].water_stiffness * water_dilation(e, qi) * d_lambda;
    }
  });
  return out;
}

}
