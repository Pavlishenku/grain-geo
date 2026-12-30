#include "grain/supernodal_lu.h"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>

#include "grain/parallel.h"

namespace grain {

namespace {

constexpr double kSingularPivot = 1e-15;
constexpr double kBackwardError = 1e-15;
constexpr int kRefinements = 4;
constexpr double kAcceptedError = 1e-12;
constexpr Eigen::Index kParallelUnknowns = 2000;

double backward_error(const SpMat& A, const VecX& x, const VecX& b, VecX& r) {
  r = b;
  VecX size = b.cwiseAbs();
  for (int c = 0; c < A.outerSize(); ++c)
    for (SpMat::InnerIterator it(A, c); it; ++it) {
      const double term = it.value() * x(c);
      r(it.row()) -= term;
      size(it.row()) += std::fabs(term);
    }
  double out = 0;
  for (Eigen::Index i = 0; i < r.size(); ++i)
    if (size(i) > 0) out = std::max(out, std::fabs(r(i)) / size(i));
  return out;
}

}

void SupernodalLU::analyze(const SpMat& Ain) {
  SpMat A = Ain;
  A.makeCompressed();
  outer_.assign(A.outerIndexPtr(), A.outerIndexPtr() + A.outerSize() + 1);
  inner_.assign(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros());
  std::fill(A.valuePtr(), A.valuePtr() + A.nonZeros(), 1.0);
  t_ = supernodal_tree(SpMat(A + SpMat(A.transpose())));
  std::vector<int> front_of(static_cast<std::size_t>(t_.n));
  for (int s = 0; s < t_.size(); ++s)
    for (int c = t_.start[static_cast<std::size_t>(s)]; c < t_.start[static_cast<std::size_t>(s) + 1]; ++c)
      front_of[static_cast<std::size_t>(c)] = s;
  entries_.assign(static_cast<std::size_t>(t_.size()), {});
  for (int c = 0; c < A.outerSize(); ++c)
    for (int p = outer_[static_cast<std::size_t>(c)]; p < outer_[static_cast<std::size_t>(c) + 1]; ++p) {
      const int row = t_.iperm(inner_[static_cast<std::size_t>(p)]), column = t_.iperm(c);
      const int s = front_of[static_cast<std::size_t>(std::min(row, column))];
      const std::vector<int>& R = t_.rows[static_cast<std::size_t>(s)];
      const auto local = [&R](int k) { return std::lower_bound(R.begin(), R.end(), k) - R.begin(); };
      entries_[static_cast<std::size_t>(s)].push_back({p, local(row) + local(column) * static_cast<Eigen::Index>(R.size())});
    }
  fronts_.assign(static_cast<std::size_t>(t_.size()), {});
}

bool SupernodalLU::same_pattern(const SpMat& A) const {
  return A.isCompressed() && A.rows() == t_.n && A.cols() == t_.n && outer_.size() == static_cast<std::size_t>(t_.n) + 1 &&
         static_cast<std::size_t>(A.nonZeros()) == inner_.size() &&
         std::equal(outer_.begin(), outer_.end(), A.outerIndexPtr()) &&
         std::equal(inner_.begin(), inner_.end(), A.innerIndexPtr());
}

bool SupernodalLU::eliminate(int s, const double* values, std::vector<int>& pos, std::vector<MatX>& updates) {
  const std::vector<int>& R = t_.rows[static_cast<std::size_t>(s)];
  const Eigen::Index m = static_cast<Eigen::Index>(R.size()), w = t_.width(s), below = m - w;
  for (std::size_t i = 0; i < R.size(); ++i) pos[static_cast<std::size_t>(R[i])] = static_cast<int>(i);
  MatX F = MatX::Zero(m, m);
  for (const Entry& e : entries_[static_cast<std::size_t>(s)]) F.data()[e.at] += values[e.value];
  for (int k : t_.children[static_cast<std::size_t>(s)]) {
    const std::vector<int>& Rk = t_.rows[static_cast<std::size_t>(k)];
    MatX& U = updates[static_cast<std::size_t>(k)];
    const auto first = Rk.begin() + t_.width(k);
    std::vector<int> to(static_cast<std::size_t>(Rk.end() - first));
    std::transform(first, Rk.end(), to.begin(), [&pos](int r) { return pos[static_cast<std::size_t>(r)]; });
    for (Eigen::Index j = 0; j < U.cols(); ++j) {
      double* column = F.col(to[static_cast<std::size_t>(j)]).data();
      for (Eigen::Index i = 0; i < U.rows(); ++i) column[to[static_cast<std::size_t>(i)]] += U(i, j);
    }
    U = MatX();
  }
  const double largest = F.leftCols(w).lpNorm<Eigen::Infinity>();
  if (!std::isfinite(largest)) return false;
  Front& out = fronts_[static_cast<std::size_t>(s)];
  Eigen::Ref<MatX> pivots = F.topLeftCorner(w, w);
  const Eigen::PartialPivLU<Eigen::Ref<MatX>> lu(pivots);
  if (!(pivots.diagonal().cwiseAbs().minCoeff() > kSingularPivot * largest)) return false;
  out.exchange = lu.permutationP();
  if (below > 0) {
    auto F12 = F.topRightCorner(w, below);
    auto F21 = F.bottomLeftCorner(below, w);
    F12 = (out.exchange * F12).eval();
    pivots.triangularView<Eigen::UnitLower>().solveInPlace(F12);
    pivots.triangularView<Eigen::Upper>().solveInPlace<Eigen::OnTheRight>(F21);
    if (t_.parent[static_cast<std::size_t>(s)] >= 0) {
      MatX& U = updates[static_cast<std::size_t>(s)];
      U = F.bottomRightCorner(below, below);
      U.noalias() -= F21 * F12;
    }
    out.upper = F12;
  }
  out.lower = F.leftCols(w);
  return true;
}

bool SupernodalLU::factorize(const SpMat& A, int threads) {
  require(same_pattern(A), "supernodal: the pattern changed since analyze");
  std::vector<MatX> updates(static_cast<std::size_t>(t_.size()));
  return process_tree(t_, threads, [&](int s, std::vector<int>& pos) { return eliminate(s, A.valuePtr(), pos, updates); });
}

VecX SupernodalLU::solve(const VecX& b) const {
  require(b.size() == t_.n, "supernodal: right-hand side size");
  VecX y(t_.n), gathered;
  for (Eigen::Index k = 0; k < t_.n; ++k) y(k) = b(t_.perm(k));
  for (int s = 0; s < t_.size(); ++s) {
    const Front& f = fronts_[static_cast<std::size_t>(s)];
    const std::vector<int>& R = t_.rows[static_cast<std::size_t>(s)];
    const Eigen::Index w = f.lower.cols(), below = f.lower.rows() - w;
    auto x = y.segment(t_.start[static_cast<std::size_t>(s)], w);
    x = (f.exchange * x).eval();
    f.lower.topRows(w).triangularView<Eigen::UnitLower>().solveInPlace(x);
    if (below == 0) continue;
    gathered.noalias() = f.lower.bottomRows(below) * x;
    for (Eigen::Index i = 0; i < below; ++i) y(R[static_cast<std::size_t>(w + i)]) -= gathered(i);
  }
  for (int s = t_.size() - 1; s >= 0; --s) {
    const Front& f = fronts_[static_cast<std::size_t>(s)];
    const std::vector<int>& R = t_.rows[static_cast<std::size_t>(s)];
    const Eigen::Index w = f.lower.cols(), below = f.lower.rows() - w;
    auto x = y.segment(t_.start[static_cast<std::size_t>(s)], w);
    if (below > 0) {
      gathered.resize(below);
      for (Eigen::Index i = 0; i < below; ++i) gathered(i) = y(R[static_cast<std::size_t>(w + i)]);
      x.noalias() -= f.upper * gathered;
    }
    f.lower.topRows(w).triangularView<Eigen::Upper>().solveInPlace(x);
  }
  VecX out(t_.n);
  for (Eigen::Index k = 0; k < t_.n; ++k) out(t_.perm(k)) = y(k);
  return out;
}

TangentSolver::TangentSolver(int threads) : threads_(resolve_threads(threads)) {}

bool TangentSolver::factorize(const SpMat& A) {
  A_ = A;
  A_.makeCompressed();
  pivoted_.reset();
  ++stats_.factorizations;
  if (!lu_.same_pattern(A_)) {
    lu_.analyze(A_);
    ++stats_.analyses;
  }
  return lu_.factorize(A_, A_.rows() < kParallelUnknowns ? 1 : threads_) || pivot_fully();
}

bool TangentSolver::pivot_fully() {
  ++stats_.pivoted;
  pivoted_ = std::make_unique<Eigen::SparseLU<SpMat>>();
  pivoted_->compute(A_);
  return pivoted_->info() == Eigen::Success;
}

VecX TangentSolver::solve(const VecX& b) {
  if (!pivoted_) {
    VecX x = lu_.solve(b), r;
    double reached = std::numeric_limits<double>::infinity();
    for (int k = 0; x.allFinite(); ++k) {
      const double error = backward_error(A_, x, b, r);
      if (error <= kBackwardError) return x;
      if (k == kRefinements || error > reached / 2) {
        if (std::min(error, reached) <= kAcceptedError) return x;
        break;
      }
      reached = error;
      x += lu_.solve(r);
      ++stats_.refinements;
    }
    if (!pivot_fully()) return VecX::Constant(b.size(), std::numeric_limits<double>::quiet_NaN());
  }
  if (pivoted_->info() != Eigen::Success) return VecX::Constant(b.size(), std::numeric_limits<double>::quiet_NaN());
  return pivoted_->solve(b);
}

}
