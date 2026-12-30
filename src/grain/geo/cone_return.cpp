#include "grain/geo/cone_return.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace grain::geo {

namespace {

constexpr double kLargestRoundOff = 1;
constexpr double kYieldTolerance = 1e-9;
constexpr double kConverged = 1e-12;
constexpr double kSingularPivot = 1e-10;
constexpr double kNoRadius = 1e-9;
constexpr int kMaxIterations = 40, kMaxHalvings = 12;
constexpr int kStresses = 4, kMaxActive = 4;
constexpr int kMaxUnknowns = kStresses + kMaxActive;

using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxUnknowns, 1>;
using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxUnknowns, kMaxUnknowns>;
using Plane = Eigen::Matrix<double, 2, 4>;

Plane deviator_of_plane() {
  Plane B;
  B << 0.5, -0.5, 0, 0, 0, 0, 0, 1;
  return B;
}

struct Problem {
  const std::vector<ConeSurface>& surfaces;
  const Stress4& trial;
  const Tangent4& De;
  double scale;
  double compliance;
  Plane B = deviator_of_plane();
};

const ConeSurface& surface(const Problem& q, const std::vector<int>& set, Eigen::Index m) {
  return q.surfaces[static_cast<std::size_t>(set[static_cast<std::size_t>(m)])];
}

bool admissible(const Problem& q, const Stress4& sigma) {
  return std::all_of(q.surfaces.begin(), q.surfaces.end(),
                     [&](const ConeSurface& s) { return cone_value(s, sigma) <= kYieldTolerance * q.scale; });
}

struct System {
  Vector r;
  Matrix J;
};
System system_at(const Problem& q, const std::vector<int>& set, const Stress4& sigma, const Vector& lambda) {
  const auto n = static_cast<Eigen::Index>(set.size());
  const Eigen::Vector2d d = q.B * sigma;
  const double R = d.norm();
  const Eigen::Vector2d along = R > 0 ? Eigen::Vector2d(d / R) : Eigen::Vector2d::Zero();
  const Stress4 dR = q.B.transpose() * along, turn = q.B.transpose() * Eigen::Vector2d(-along(1), along(0));
  Stress4 flow = Stress4::Zero();
  double curvature = 0;
  System out{Vector(kStresses + n), Matrix::Zero(kStresses + n, kStresses + n)};
  for (Eigen::Index m = 0; m < n; ++m) {
    const ConeSurface& s = surface(q, set, m);
    const Stress4 g = s.g + s.k_g * dR;
    flow += lambda(m) * g;
    if (R > 0) curvature += lambda(m) * s.k_g / R;
    out.J.block(0, kStresses + m, kStresses, 1) = q.De * g * q.compliance / q.scale;
    out.J.block(kStresses + m, 0, 1, kStresses) = (s.a + s.k * dR).transpose();
    out.r(kStresses + m) = cone_value(s, sigma) / q.scale;
  }
  out.r.head(kStresses) = (sigma - q.trial + q.De * flow) / q.scale;
  out.J.topLeftCorner(kStresses, kStresses) = Tangent4::Identity() + curvature * q.De * turn * turn.transpose();
  return out;
}

bool all_positive(const Vector& lambda) { return (lambda.array() >= -kYieldTolerance * lambda.cwiseAbs().maxCoeff()).all(); }

struct Reached {
  std::vector<int> set;
  Stress4 sigma;
  Vector lambda;
};

std::optional<ConeReturn> accepted(const Problem& q, const Reached& at) {
  if (!all_positive(at.lambda) || !admissible(q, at.sigma)) return std::nullopt;
  const System system = system_at(q, at.set, at.sigma, at.lambda);
  Eigen::Matrix<double, Eigen::Dynamic, kStresses, 0, kMaxUnknowns, kStresses> by_trial(system.r.size(), kStresses);
  by_trial.setZero();
  by_trial.topRows(kStresses) = q.De;
  return ConeReturn{at.sigma, Eigen::FullPivLU<Matrix>(system.J).solve(by_trial).topRows(kStresses), at.set};
}

Stress4 start_of(const Problem& q, const std::vector<int>& set) {
  constexpr double kMove = 1e-3;
  if (plane_radius(q.trial) > kNoRadius * q.scale) return q.trial;
  Stress4 flow = Stress4::Zero();
  for (std::size_t m = 0; m < set.size(); ++m) flow += surface(q, set, static_cast<Eigen::Index>(m)).g;
  return q.trial - kMove * q.compliance * (q.De * flow);
}

std::optional<Reached> newton(const Problem& q, const std::vector<int>& set, Stress4 sigma, Vector lambda) {
  const auto n = static_cast<Eigen::Index>(set.size());
  const bool with_cone = std::any_of(set.begin(), set.end(), [&](int k) {
    const ConeSurface& s = q.surfaces[static_cast<std::size_t>(k)];
    return s.k > 0 || s.k_g > 0;
  });
  const auto lost = [&](const Stress4& s) { return with_cone && plane_radius(s) <= kNoRadius * q.scale; };
  if (lost(sigma)) return std::nullopt;
  System at = system_at(q, set, sigma, lambda);
  for (int i = 0; i < kMaxIterations; ++i) {
    Eigen::FullPivLU<Matrix> lu(at.J);
    lu.setThreshold(kSingularPivot);
    if (lu.rank() < kStresses + n) return std::nullopt;
    if (at.r.cwiseAbs().maxCoeff() <= kConverged) return Reached{set, sigma, lambda};
    const Vector step = lu.solve(at.r);
    const double before = at.r.norm();
    double length = 1;
    bool advanced = false;
    for (int h = 0; h < kMaxHalvings && !advanced; ++h, length /= 2) {
      const Stress4 next = sigma - length * q.scale * step.head(kStresses);
      const Vector multipliers = lambda - length * q.compliance * step.tail(n);
      if (lost(next)) continue;
      const System then = system_at(q, set, next, multipliers);
      if (!(then.r.norm() < before || then.r.cwiseAbs().maxCoeff() <= kConverged)) continue;
      sigma = next, lambda = multipliers, at = then, advanced = true;
    }
    if (!advanced) return std::nullopt;
  }
  return std::nullopt;
}

std::optional<ConeReturn> smooth(const Problem& q, const std::vector<int>& set, const Stress4& sigma, const Vector& lambda,
                                 std::vector<Reached>& reached) {
  const auto at = newton(q, set, sigma, lambda);
  if (!at) return std::nullopt;
  reached.push_back(*at);
  return accepted(q, *at);
}

using Position = Eigen::Matrix<double, kStresses, 2>;
Position position_of_vertex() {
  Position P;
  P << 1, 0, 1, 0, 0, 1, 0, 0;
  return P;
}

struct Vertex {
  Stress4 sigma;
  Eigen::Vector2d w;
  Vector lambda;
  double reach;
  Tangent4 tangent;
};
std::optional<Vertex> vertex_state(const Problem& q, const std::vector<int>& set) {
  const auto n = static_cast<Eigen::Index>(set.size());
  const Position position = position_of_vertex();
  Matrix M = Matrix::Zero(kStresses + n, kStresses + n);
  Vector rhs(kStresses + n);
  M.block(0, 0, kStresses, 2) = position;
  M.block(0, 2, kStresses, 2) = q.De * q.B.transpose() * q.compliance;
  rhs.head(kStresses) = q.trial;
  for (Eigen::Index m = 0; m < n; ++m) {
    const ConeSurface& s = surface(q, set, m);
    M.block(0, kStresses + m, kStresses, 1) = q.De * s.g * q.compliance;
    M.block(kStresses + m, 0, 1, 2) = s.a.transpose() * position;
    rhs(kStresses + m) = s.b;
  }
  Eigen::FullPivLU<Matrix> lu(M);
  lu.setThreshold(kSingularPivot);
  if (lu.rank() < kStresses + n) return std::nullopt;
  const Vector x = lu.solve(rhs);
  Vertex v{position * x.head(2), x.segment(2, 2), x.tail(n), 0, Tangent4::Zero()};
  for (Eigen::Index m = 0; m < n; ++m) v.reach += v.lambda(m) * surface(q, set, m).k_g;
  Eigen::Matrix<double, Eigen::Dynamic, kStresses, 0, kMaxUnknowns, kStresses> by_trial(kStresses + n, kStresses);
  by_trial.setZero();
  by_trial.topRows(kStresses) = q.De;
  v.tangent = position * lu.solve(by_trial).topRows(2);
  return v;
}
std::optional<ConeReturn> vertex(const Problem& q, const std::vector<int>& set) {
  const auto v = vertex_state(q, set);
  if (!v || !all_positive(v->lambda) || v->w.norm() > v->reach * (1 + kYieldTolerance) || !admissible(q, v->sigma)) return std::nullopt;
  return ConeReturn{v->sigma, v->tangent, set};
}

std::optional<Reached> beside_vertex(const Problem& q, const std::vector<int>& set) {
  constexpr double kSmallCircle = 1e-3;
  const auto v = vertex_state(q, set);
  if (!v || !(v->w.norm() > 0)) return std::nullopt;
  const double excess = 1 - v->reach / v->w.norm();
  Eigen::Vector2d d = q.compliance * (q.B * q.De * q.B.transpose() * v->w);
  d *= excess > 0 ? excess : kSmallCircle * q.scale / d.norm();
  return Reached{set, v->sigma + Stress4(d(0), -d(0), 0, d(1)), v->lambda};
}

std::optional<Reached> reach(const Problem& q, const std::vector<int>& set, const Stress4& sigma, const Vector& lambda) {
  if (auto at = newton(q, set, sigma, lambda)) return at;
  const auto v = vertex_state(q, set);
  if (!v) return std::nullopt;
  if (v->w.norm() <= v->reach * (1 + kYieldTolerance)) return Reached{set, v->sigma, v->lambda};
  const auto beside = beside_vertex(q, set);
  return beside ? newton(q, set, beside->sigma, beside->lambda) : std::nullopt;
}

Reached without(const Reached& at, std::size_t place) {
  Reached out = at;
  out.set.erase(out.set.begin() + static_cast<std::ptrdiff_t>(place));
  const auto p = static_cast<Eigen::Index>(place), n = at.lambda.size() - 1;
  out.lambda.resize(n);
  out.lambda << at.lambda.head(p), at.lambda.tail(n - p);
  return out;
}

std::optional<ConeReturn> follow(const Problem& q) {
  constexpr int kMaxChanges = 12;
  const auto most_violated = [&](const Stress4& sigma) {
    int worst = -1;
    double f = kYieldTolerance * q.scale;
    for (std::size_t k = 0; k < q.surfaces.size(); ++k)
      if (const double v = cone_value(q.surfaces[k], sigma); v > f) f = v, worst = static_cast<int>(k);
    return worst;
  };
  const std::vector<int> first = {most_violated(q.trial)};
  auto at = reach(q, first, start_of(q, first), Vector::Zero(1));
  for (int change = 0; at && change < kMaxChanges; ++change) {
    if (!all_positive(at->lambda)) {
      Eigen::Index out = 0;
      at->lambda.minCoeff(&out);
      if (at->set.size() == 1) return std::nullopt;
      const Reached left = without(*at, static_cast<std::size_t>(out));
      at = reach(q, left.set, left.sigma, left.lambda);
      continue;
    }
    const int in = most_violated(at->sigma);
    if (in < 0) {
      if (auto r = vertex(q, at->set)) return r;
      return plane_radius(at->sigma) > 0 ? accepted(q, *at) : std::nullopt;
    }
    if (std::find(at->set.begin(), at->set.end(), in) != at->set.end()) return std::nullopt;
    Reached more = *at;
    more.set.push_back(in);
    more.lambda.resize(at->lambda.size() + 1);
    more.lambda << at->lambda, 0;
    at.reset();
    if (more.set.size() <= static_cast<std::size_t>(kMaxActive)) at = reach(q, more.set, more.sigma, more.lambda);
    for (std::size_t place = 0; !at && place + 1 < more.set.size(); ++place) {
      const Reached exchanged = without(more, place);
      at = reach(q, exchanged.set, exchanged.sigma, exchanged.lambda);
      if (at && !all_positive(at->lambda)) at.reset();
    }
  }
  return std::nullopt;
}

std::optional<ConeReturn> from_other_starts(const Problem& q, const std::vector<int>& set, std::vector<Reached>& reached) {
  if (const auto beside = beside_vertex(q, set))
    if (auto r = smooth(q, set, beside->sigma, beside->lambda, reached)) return r;
  if (set.size() == 1) return std::nullopt;
  for (std::size_t left_out = 0; left_out < set.size(); ++left_out) {
    std::vector<int> subset = set;
    subset.erase(subset.begin() + static_cast<std::ptrdiff_t>(left_out));
    const auto from = [&](const Reached& start) {
      Vector lambda = Vector::Zero(static_cast<Eigen::Index>(set.size()));
      for (std::size_t m = 0, to = 0; to < set.size(); ++to)
        if (to != left_out) lambda(static_cast<Eigen::Index>(to)) = start.lambda(static_cast<Eigen::Index>(m++));
      return smooth(q, set, start.sigma, lambda, reached);
    };
    for (std::size_t i = 0; i < reached.size(); ++i)
      if (reached[i].set == subset)
        if (auto r = from(Reached(reached[i]))) return r;
    if (const auto beside = beside_vertex(q, subset))
      if (auto r = from(*beside)) return r;
  }
  return std::nullopt;
}

std::optional<ConeReturn> vertex_of_three(const Problem& q, const std::vector<int>& set) {
  constexpr Eigen::Index kThree = 3;
  const Position position = position_of_vertex();
  Eigen::Matrix<double, kThree, 2> A;
  Eigen::Vector3d b, k;
  Eigen::Matrix<double, 2, kThree> on_axis, across;
  for (Eigen::Index m = 0; m < kThree; ++m) {
    const ConeSurface& s = surface(q, set, m);
    A.row(m) = s.a.transpose() * position;
    b(m) = s.b, k(m) = s.k_g;
    on_axis.col(m) = position.transpose() * s.g;
    across.col(m) << s.g(0) - s.g(1), s.g(3);
  }
  const Eigen::ColPivHouseholderQR<Eigen::Matrix<double, kThree, 2>> planes(A);
  if (planes.rank() < 2 || k.maxCoeff() <= 0) return std::nullopt;
  const Stress4 sigma = position * planes.solve(b);
  for (Eigen::Index m = 0; m < kThree; ++m)
    if (std::fabs(cone_value(surface(q, set, m), sigma)) > kYieldTolerance * q.scale) return std::nullopt;
  if (!admissible(q, sigma)) return std::nullopt;
  const Strain4 flow = q.De.ldlt().solve(q.trial - sigma) / q.compliance;
  const Eigen::FullPivLU<Eigen::Matrix<double, 2, kThree>> balance(on_axis);
  if (balance.rank() < 2) return std::nullopt;
  const Eigen::Vector3d l0 = balance.solve(position.transpose() * flow), l1 = balance.kernel().col(0);
  const Eigen::Vector2d w0 = Eigen::Vector2d(flow(0) - flow(1), flow(3)) - across * l0, w1 = -across * l1;
  const double r0 = k.dot(l0), r1 = k.dot(l1);
  std::vector<double> bounds;
  for (Eigen::Index m = 0; m < kThree; ++m)
    if (l1(m) != 0) bounds.push_back(-l0(m) / l1(m));
  const double qa = w1.squaredNorm() - r1 * r1, qb = w0.dot(w1) - r0 * r1, qc = w0.squaredNorm() - r0 * r0;
  if (const double d = qb * qb - qa * qc; d >= 0 && qa != 0)
    for (const double side : {-1.0, 1.0}) bounds.push_back((-qb + side * std::sqrt(d)) / qa);
  for (const double t : bounds) {
    const Vector lambda = l0 + t * l1;
    const double size = flow.norm();
    if (lambda.minCoeff() >= -kYieldTolerance * size && (w0 + t * w1).norm() <= k.dot(lambda) + kYieldTolerance * size)
      return ConeReturn{sigma, Tangent4::Zero(), set};
  }
  return std::nullopt;
}

}

double plane_radius(const Stress4& sigma) { return std::hypot((sigma(0) - sigma(1)) / 2, sigma(3)); }

double cone_value(const ConeSurface& s, const Stress4& sigma) {
  return s.a.dot(sigma) + (s.k > 0 ? s.k * plane_radius(sigma) : 0) - s.b;
}

std::optional<ConeReturn> cone_return(const std::vector<ConeSurface>& surfaces, const Stress4& trial, const Tangent4& De,
                                      double scale) {
  if (!(scale * std::numeric_limits<double>::epsilon() <= kLargestRoundOff)) return std::nullopt;
  std::vector<int> all(surfaces.size());
  std::iota(all.begin(), all.end(), 0);
  std::vector<int> violated;
  for (const int k : all)
    if (cone_value(surfaces[static_cast<std::size_t>(k)], trial) > kYieldTolerance * scale) violated.push_back(k);
  if (violated.empty()) return ConeReturn{trial, De, {}};
  const Problem q{surfaces, trial, De, scale, scale / De.diagonal().maxCoeff()};
  if (auto r = follow(q)) return r;
  const auto none = [](const std::vector<int>& set) { return Vector(Vector::Zero(static_cast<Eigen::Index>(set.size()))); };
  std::vector<Reached> reached;
  for (const std::vector<int>& set : active_set_candidates(violated, kMaxActive)) {
    if (auto r = smooth(q, set, start_of(q, set), none(set), reached)) return r;
    if (auto r = vertex(q, set)) return r;
  }
  reached.clear();
  const std::vector<std::vector<int>> sets = active_set_candidates(all, kMaxActive);
  for (const std::vector<int>& set : sets) {
    if (auto r = smooth(q, set, start_of(q, set), none(set), reached)) return r;
    if (auto r = vertex(q, set)) return r;
  }
  for (const std::vector<int>& set : sets) {
    if (auto r = from_other_starts(q, set, reached)) return r;
    if (set.size() == 3)
      if (auto r = vertex_of_three(q, set)) return r;
  }
  return std::nullopt;
}

}
