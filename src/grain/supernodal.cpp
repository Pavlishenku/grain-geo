#include "grain/supernodal.h"

#include <algorithm>
#include <cmath>

#include <atomic>
#include <thread>

namespace grain {

namespace {
std::atomic<int> g_threads{1};
template <class Fn>
void parallel_blocks(int nb, int T, const Fn& fn) {
  const int nt = std::min(T, nb);
  if (nt <= 1) {
    for (int b = 0; b < nb; ++b) fn(b);
    return;
  }
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t)
    th.emplace_back([&, t] {
      for (int b = t; b < nb; b += nt) fn(b);
    });
  for (std::thread& x : th) x.join();
}
}

void set_solver_threads(int n) {
  require(n >= 0, "solver threads: n >= 0 (0 = all hardware threads)");
  g_threads = n == 0 ? std::max(1, static_cast<int>(std::thread::hardware_concurrency())) : n;
}
int solver_threads() { return g_threads; }

void SupernodalLDLT::analyze(const SpMat& Ain) {
  require(Ain.cols() == Ain.rows(), "supernodal: a square matrix");
  SpMat L = Ain.triangularView<Eigen::Lower>();
  SpMat A = L.selfadjointView<Eigen::Lower>();
  A.makeCompressed();
  t_ = supernodal_tree(A);
  origpos_.clear();
  colmap_.assign(static_cast<std::size_t>(t_.n), {});
  for (int c = 0; c < L.outerSize(); ++c)
    for (SpMat::InnerIterator it(L, c); it; ++it) {
      const int r = static_cast<int>(it.row());
      int pr = t_.iperm(r), pc = t_.iperm(c);
      if (pr < pc) std::swap(pr, pc);
      colmap_[static_cast<std::size_t>(pc)].push_back({pr, static_cast<int>(origpos_.size())});
      origpos_.push_back({r, c});
    }
  L_.assign(static_cast<std::size_t>(t_.size()), MatX());
  Dp_.resize(t_.n);
}

bool SupernodalLDLT::factorize(const SpMat& Ain) {
  require(Ain.rows() == t_.n, "supernodal: factorize after analyze, same size");
  SpMat L = Ain.triangularView<Eigen::Lower>();
  std::vector<double> val(origpos_.size(), 0.0);
  {
    std::size_t q = 0;
    for (int c = 0; c < L.outerSize(); ++c)
      for (SpMat::InnerIterator it(L, c); it; ++it) {
        require(q < origpos_.size() && origpos_[q].first == it.row() && origpos_[q].second == c,
                "supernodal: the pattern changed since analyze");
        val[q++] = it.value();
      }
  }
  std::vector<MatX> upd(static_cast<std::size_t>(t_.size()));
  const int T = solver_threads();
  auto process = [&](int s, std::vector<int>& pos) {
    const int f = t_.start[static_cast<std::size_t>(s)], w = t_.start[static_cast<std::size_t>(s) + 1] - f;
    const std::vector<int>& R = t_.rows[static_cast<std::size_t>(s)];
    const int m = static_cast<int>(R.size());
    for (int i = 0; i < m; ++i) pos[static_cast<std::size_t>(R[static_cast<std::size_t>(i)])] = i;
    MatX F = MatX::Zero(m, m);
    for (int c = f; c < f + w; ++c)
      for (const auto& [r, p] : colmap_[static_cast<std::size_t>(c)])
        F(pos[static_cast<std::size_t>(r)], c - f) += val[static_cast<std::size_t>(p)];
    for (int k : t_.children[static_cast<std::size_t>(s)]) {
      const std::vector<int>& Rk = t_.rows[static_cast<std::size_t>(k)];
      const int wk = t_.start[static_cast<std::size_t>(k) + 1] - t_.start[static_cast<std::size_t>(k)];
      const MatX& U = upd[static_cast<std::size_t>(k)];
      const int mk = static_cast<int>(Rk.size()) - wk;
      std::vector<int> map(static_cast<std::size_t>(mk));
      for (int i = 0; i < mk; ++i) map[static_cast<std::size_t>(i)] = pos[static_cast<std::size_t>(Rk[static_cast<std::size_t>(wk + i)])];
      for (int jj = 0; jj < mk; ++jj) {
        const int cj = map[static_cast<std::size_t>(jj)];
        for (int i = jj; i < mk; ++i) F(map[static_cast<std::size_t>(i)], cj) += U(i, jj);
      }
      upd[static_cast<std::size_t>(k)] = MatX();
    }
    constexpr int kPanel = 48;
    for (int k0 = 0; k0 < w; k0 += kPanel) {
      const int kb = std::min(kPanel, w - k0), k1 = k0 + kb;
      for (int k = k0; k < k1; ++k) {
        const double d = F(k, k);
        if (d == 0.0 || !std::isfinite(d)) return false;
        Dp_(f + k) = d;
        if (k + 1 < w) {
          const VecX l = F.col(k).segment(k + 1, w - k - 1) / d;
          for (int jj = k + 1; jj < k1; ++jj) F.col(jj).segment(jj, w - jj).noalias() -= (d * l(jj - k - 1)) * l.segment(jj - k - 1, w - jj);
          F.col(k).segment(k + 1, w - k - 1) = l;
        }
        F(k, k) = 1.0;
      }
      const int nt = w - k1;
      if (nt > 0) {
        MatX LD = F.block(k1, k0, nt, kb);
        for (int c = 0; c < kb; ++c) LD.col(c) *= Dp_(f + k0 + c);
        const MatX Lp = F.block(k1, k0, nt, kb);
        F.block(k1, k1, nt, nt).triangularView<Eigen::Lower>() -= Lp * LD.transpose();
      }
    }
    const int mb = m - w;
    if (mb > 0) {
      constexpr int kBlock = 256;
      const MatX L11 = F.topLeftCorner(w, w);
      MatX W = F.bottomLeftCorner(mb, w);
      const int nb = (mb + kBlock - 1) / kBlock;
      parallel_blocks(nb, T, [&](int b) {
        const int r0 = b * kBlock, nr = std::min(kBlock, mb - r0);
        MatX Wb = W.middleRows(r0, nr);
        L11.triangularView<Eigen::UnitLower>().transpose().solveInPlace<Eigen::OnTheRight>(Wb);
        W.middleRows(r0, nr) = Wb;
      });
      MatX L21 = W;
      for (int k = 0; k < w; ++k) L21.col(k) /= Dp_(f + k);
      MatX U = F.bottomRightCorner(mb, mb);
      parallel_blocks(nb, T, [&](int b) {
        const int c0 = b * kBlock, nc = std::min(kBlock, mb - c0);
        U.block(c0, c0, mb - c0, nc).noalias() -= W.middleRows(c0, mb - c0) * L21.middleRows(c0, nc).transpose();
      });
      F.bottomLeftCorner(mb, w) = L21;
      if (t_.parent[static_cast<std::size_t>(s)] >= 0) upd[static_cast<std::size_t>(s)] = std::move(U);
    }
    if (!F.allFinite()) return false;
    L_[static_cast<std::size_t>(s)] = F.leftCols(w);
    return true;
  };
  return process_tree(t_, T, process);
}

VecX SupernodalLDLT::solve(const VecX& b) const {
  MatX B = b;
  return solve(B).col(0);
}

MatX SupernodalLDLT::solve(const MatX& B) const {
  require(B.rows() == t_.n, "supernodal: right-hand side size");
  MatX Y(t_.n, B.cols());
  for (Eigen::Index k = 0; k < t_.n; ++k) Y.row(k) = B.row(t_.perm(k));
  const int ns = t_.size();
  for (int s = 0; s < ns; ++s) {
    const int f = t_.start[static_cast<std::size_t>(s)], w = t_.start[static_cast<std::size_t>(s) + 1] - f;
    const MatX& Ls = L_[static_cast<std::size_t>(s)];
    const std::vector<int>& R = t_.rows[static_cast<std::size_t>(s)];
    MatX X = Y.middleRows(f, w);
    Ls.topRows(w).triangularView<Eigen::UnitLower>().solveInPlace(X);
    Y.middleRows(f, w) = X;
    const int mb = static_cast<int>(R.size()) - w;
    if (mb > 0) {
      const MatX T = Ls.bottomRows(mb) * X;
      for (int i = 0; i < mb; ++i) Y.row(R[static_cast<std::size_t>(w + i)]) -= T.row(i);
    }
  }
  for (Eigen::Index k = 0; k < t_.n; ++k) Y.row(k) /= Dp_(k);
  for (int s = ns - 1; s >= 0; --s) {
    const int f = t_.start[static_cast<std::size_t>(s)], w = t_.start[static_cast<std::size_t>(s) + 1] - f;
    const MatX& Ls = L_[static_cast<std::size_t>(s)];
    const std::vector<int>& R = t_.rows[static_cast<std::size_t>(s)];
    const int mb = static_cast<int>(R.size()) - w;
    MatX X = Y.middleRows(f, w);
    if (mb > 0) {
      MatX G(mb, Y.cols());
      for (int i = 0; i < mb; ++i) G.row(i) = Y.row(R[static_cast<std::size_t>(w + i)]);
      X.noalias() -= Ls.bottomRows(mb).transpose() * G;
    }
    Ls.topRows(w).triangularView<Eigen::UnitLower>().transpose().solveInPlace(X);
    Y.middleRows(f, w) = X;
  }
  MatX Xo(t_.n, B.cols());
  for (Eigen::Index k = 0; k < t_.n; ++k) Xo.row(t_.perm(k)) = Y.row(k);
  return Xo;
}

}
