#include "grain/geo/principal_return.h"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>

namespace grain::geo {

namespace {

using Vec3 = Eigen::Vector3d;
constexpr int kMaxUnknowns = 3 + kMaxActiveSurfaces;
using VecX = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxUnknowns, 1>;
using MatX = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxUnknowns, kMaxUnknowns>;

constexpr double kNewtonTolerance = 1e-12;
constexpr int kNewtonIterations = 60;
constexpr double kArmijo = 1e-4;
constexpr int kLineSearchCuts = 30;
constexpr double kJacobianStep = 1e-6;
constexpr double kRankThreshold = 1e-8;
constexpr double kFullRankThreshold = 1e-5;

struct Solution {
  Vec3 s;
  MultiplierVector lambda;
  HardeningVector kappa;
  MatX J;
};

VecX return_residual(const PrincipalReturnStep& st, const std::vector<int>& active, const VecX& y) {
  const Eigen::Index n = static_cast<Eigen::Index>(active.size());
  const Vec3 s = y.head<3>() * st.scale;
  const MultiplierVector lambda = y.tail(n) * (st.scale / st.modulus);
  const HardeningVector kappa = st.end_hardening(active, lambda, s);
  Vec3 plastic = Vec3::Zero();
  for (Eigen::Index a = 0; a < n; ++a) plastic += lambda(a) * st.hardened_flow(active[static_cast<std::size_t>(a)], s, kappa);
  VecX r(3 + n);
  r.head<3>() = (s - st.s_trial + st.Ep * plastic) / st.scale;
  for (Eigen::Index a = 0; a < n; ++a) r(3 + a) = st.value(active[static_cast<std::size_t>(a)], s, kappa) / st.scale;
  return r;
}

MatX return_jacobian(const PrincipalReturnStep& st, const std::vector<int>& active, const VecX& y) {
  const Eigen::Index n = y.size();
  MatX J(n, n);
  for (Eigen::Index c = 0; c < n; ++c) {
    VecX yp = y, ym = y;
    yp(c) += kJacobianStep;
    ym(c) -= kJacobianStep;
    J.col(c) = (return_residual(st, active, yp) - return_residual(st, active, ym)) / (2 * kJacobianStep);
  }
  return J;
}

template <class Rhs>
Rhs minimum_norm(const MatX& J, const Rhs& b) {
  const Eigen::ColPivHouseholderQR<MatX> qr(J);
  if (qr.matrixR().diagonal().cwiseAbs().minCoeff() > kFullRankThreshold * qr.maxPivot()) return qr.solve(b);
  Eigen::JacobiSVD<MatX, Eigen::NoQRPreconditioner> svd(J, Eigen::ComputeFullU | Eigen::ComputeFullV);
  svd.setThreshold(kRankThreshold);
  return svd.solve(b);
}

std::optional<Solution> solve(const PrincipalReturnStep& st, const std::vector<int>& active, const Vec3& start,
                              const MultiplierVector* multipliers = nullptr) {
  const Eigen::Index n = static_cast<Eigen::Index>(active.size());
  VecX y = VecX::Zero(3 + n);
  y.head<3>() = start / st.scale;
  if (multipliers) y.tail(n) = *multipliers * (st.modulus / st.scale);
  VecX r = return_residual(st, active, y);
  for (int it = 0; it < kNewtonIterations; ++it) {
    if (!r.allFinite()) return std::nullopt;
    const MatX J = return_jacobian(st, active, y);
    if (!J.allFinite()) return std::nullopt;
    const VecX dy = minimum_norm<VecX>(J, -r);
    double t = 1;
    VecX y_new = y + dy, r_new = return_residual(st, active, y_new);
    for (int cut = 0; cut < kLineSearchCuts && !(r_new.allFinite() && r_new.norm() <= (1 - kArmijo * t) * r.norm());
         ++cut) {
      t /= 2;
      y_new = y + t * dy;
      r_new = return_residual(st, active, y_new);
    }
    y = y_new;
    r = r_new;
    if (t * dy.cwiseAbs().maxCoeff() < kNewtonTolerance && r.cwiseAbs().maxCoeff() < 1e3 * kNewtonTolerance) {
      Solution out;
      out.s = y.head<3>() * st.scale;
      out.lambda = y.tail(n) * (st.scale / st.modulus);
      out.kappa = st.end_hardening(active, out.lambda, out.s);
      out.J = return_jacobian(st, active, y);
      if (!out.J.allFinite()) return std::nullopt;
      return out;
    }
  }
  return std::nullopt;
}

bool admissible(const PrincipalReturnStep& st, const std::vector<int>& in_use, const std::vector<int>& active,
                const Solution& r) {
  const double lambda_tol = kReturnTolerance * st.scale / st.modulus;
  if ((r.lambda.array() < -lambda_tol).any()) return false;
  const double tol = kReturnTolerance * st.scale;
  if (r.s(0) < r.s(1) - tol || r.s(1) < r.s(2) - tol) return false;
  for (int k : in_use) {
    if (std::find(active.begin(), active.end(), k) != active.end()) continue;
    if (!st.checked_at_end(k)) continue;
    if (st.value(k, r.s, r.kappa) > tol) return false;
  }
  return true;
}

PrincipalReturn finish(const PrincipalReturnStep& st, const std::vector<int>& active, const Solution& r) {
  PrincipalReturn out;
  out.elastic = false;
  out.active = active;
  out.s = r.s;
  out.lambda = r.lambda;
  out.kappa = r.kappa;
  const MatX Jinv = minimum_norm<MatX>(r.J, MatX::Identity(r.J.rows(), r.J.cols()));
  out.Dp = Jinv.topLeftCorner<3, 3>() * st.Ep;
  return out;
}

std::optional<PrincipalReturn> search(const PrincipalReturnStep& st, const std::vector<int>& pool,
                                      const std::vector<int>& in_use, const std::vector<int>& violated,
                                      const Vec3& start, int max_active) {
  for (const std::vector<int>& active : active_set_candidates(pool, max_active)) {
    if (std::none_of(active.begin(), active.end(),
                     [&](int k) { return std::find(violated.begin(), violated.end(), k) != violated.end(); }))
      continue;
    const std::optional<Solution> r = solve(st, active, start);
    if (r && admissible(st, in_use, active, *r)) return finish(st, active, *r);
  }
  return std::nullopt;
}

std::optional<PrincipalReturn> follow(const PrincipalReturnStep& st, const std::vector<int>& in_use,
                                      const std::vector<int>& violated, int max_active) {
  std::vector<int> active = {violated.front()};
  std::vector<std::vector<int>> seen;
  Vec3 start = st.s_trial;
  while (static_cast<int>(active.size()) <= max_active && std::find(seen.begin(), seen.end(), active) == seen.end()) {
    seen.push_back(active);
    const std::optional<Solution> r = solve(st, active, start);
    if (!r) return std::nullopt;
    if (admissible(st, in_use, active, *r)) return finish(st, active, *r);
    start = r->s;
    Eigen::Index least = 0;
    if (r->lambda.minCoeff(&least) < -kReturnTolerance * st.scale / st.modulus) {
      active.erase(active.begin() + least);
      if (active.empty()) return std::nullopt;
      continue;
    }
    int worst = -1;
    double most = kReturnTolerance * st.scale;
    for (int k : in_use) {
      if (std::find(active.begin(), active.end(), k) != active.end()) continue;
      const double f = st.value(k, r->s, r->kappa);
      if (f > most) most = f, worst = k;
    }
    if (worst < 0) return std::nullopt;
    active.insert(std::upper_bound(active.begin(), active.end(), worst), worst);
  }
  return std::nullopt;
}

}

std::optional<PrincipalReturn> return_on(const PrincipalReturnStep& st, const std::vector<int>& active) {
  const std::optional<Solution> r = solve(st, active, st.s_trial);
  if (!r) return std::nullopt;
  return finish(st, active, *r);
}

std::optional<PrincipalReturn> principal_return(const PrincipalReturnStep& st, int max_active) {
  const std::vector<int> in_use = st.surfaces_in_use();
  std::vector<int> violated;
  const double tol = kReturnTolerance * st.scale;
  for (int k : in_use)
    if (st.value(k, st.s_trial, st.kappa_n) > tol) violated.push_back(k);
  if (violated.empty()) {
    PrincipalReturn out;
    out.s = st.s_trial;
    out.kappa = st.kappa_n;
    out.Dp = st.Ep;
    return out;
  }
  if (st.nearby && !st.nearby->elastic)
    if (const std::optional<Solution> r = solve(st, st.nearby->active, st.nearby->s, &st.nearby->lambda);
        r && admissible(st, in_use, st.nearby->active, *r))
      return finish(st, st.nearby->active, *r);
  if (st.follow_set)
    if (std::optional<PrincipalReturn> r = follow(st, in_use, violated, max_active)) return r;
  for (const std::vector<int>* pool : {static_cast<const std::vector<int>*>(&violated), &in_use}) {
    if (std::optional<PrincipalReturn> r = search(st, *pool, in_use, violated, st.s_trial, max_active)) return r;
    if (!st.s_start) continue;
    if (std::optional<PrincipalReturn> r = search(st, *pool, in_use, violated, *st.s_start, max_active)) return r;
  }
  return std::nullopt;
}

}
