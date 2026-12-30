#include "grain/supernodal_tree.h"

#include <algorithm>

#include "grain/ordering.h"

namespace grain {

SupernodalTree supernodal_tree(const SpMat& A) {
  require(A.cols() == A.rows(), "supernodal: a square matrix");
  SupernodalTree t;
  t.n = A.rows();
  GrainOrdering::PermutationType P;
  GrainOrdering()(A, P);
  t.perm = P.indices();
  t.iperm.resize(t.n);
  for (Eigen::Index k = 0; k < t.n; ++k) t.iperm(t.perm(k)) = static_cast<int>(k);
  std::vector<int> parent(static_cast<std::size_t>(t.n), -1), tag(static_cast<std::size_t>(t.n)), cnt(static_cast<std::size_t>(t.n), 0);
  for (Eigen::Index k = 0; k < t.n; ++k) {
    tag[static_cast<std::size_t>(k)] = static_cast<int>(k);
    for (SpMat::InnerIterator it(A, t.perm(k)); it; ++it) {
      int i = t.iperm(static_cast<Eigen::Index>(it.row()));
      if (i >= k) continue;
      while (tag[static_cast<std::size_t>(i)] != k) {
        if (parent[static_cast<std::size_t>(i)] == -1) parent[static_cast<std::size_t>(i)] = static_cast<int>(k);
        ++cnt[static_cast<std::size_t>(i)];
        tag[static_cast<std::size_t>(i)] = static_cast<int>(k);
        i = parent[static_cast<std::size_t>(i)];
      }
    }
  }
  std::vector<int> nchild(static_cast<std::size_t>(t.n), 0);
  for (Eigen::Index j = 0; j < t.n; ++j)
    if (parent[static_cast<std::size_t>(j)] >= 0) ++nchild[static_cast<std::size_t>(parent[static_cast<std::size_t>(j)])];
  t.start.clear();
  std::vector<int> sn_of(static_cast<std::size_t>(t.n));
  for (Eigen::Index j = 0; j < t.n; ++j) {
    const bool merge = j > 0 && parent[static_cast<std::size_t>(j - 1)] == j && nchild[static_cast<std::size_t>(j)] == 1 &&
                       cnt[static_cast<std::size_t>(j - 1)] == cnt[static_cast<std::size_t>(j)] + 1 &&
                       static_cast<int>(j) - t.start.back() < 512;
    if (!merge) t.start.push_back(static_cast<int>(j));
    sn_of[static_cast<std::size_t>(j)] = static_cast<int>(t.start.size()) - 1;
  }
  {
    t.start.push_back(static_cast<int>(t.n));
    std::vector<int> merged{t.start[0]};
    for (std::size_t q = 1; q + 1 < t.start.size(); ++q) {
      const int f0 = merged.back(), b = t.start[q], e = t.start[q + 1];
      const bool parent_in = parent[static_cast<std::size_t>(b - 1)] == b;
      bool join = false;
      if (parent_in && e - f0 <= 256) {
        double nz = 0, zeros = 0;
        const double below_e = cnt[static_cast<std::size_t>(e - 1)];
        for (int c = f0; c < e; ++c) {
          const double full = (e - 1 - c) + below_e;
          nz += full;
          zeros += full - cnt[static_cast<std::size_t>(c)];
        }
        join = (e - f0 <= 16) || zeros <= 0.05 * nz;
      }
      if (!join) merged.push_back(b);
    }
    t.start = merged;
    for (std::size_t q = 0; q < t.start.size(); ++q) {
      const int e = q + 1 < t.start.size() ? t.start[q + 1] : static_cast<int>(t.n);
      for (int c = t.start[q]; c < e; ++c) sn_of[static_cast<std::size_t>(c)] = static_cast<int>(q);
    }
  }
  const int ns = static_cast<int>(t.start.size());
  t.start.push_back(static_cast<int>(t.n));
  t.parent.assign(static_cast<std::size_t>(ns), -1);
  for (int s = 0; s < ns; ++s) {
    const int last = t.start[static_cast<std::size_t>(s) + 1] - 1;
    const int p = parent[static_cast<std::size_t>(last)];
    if (p >= 0) t.parent[static_cast<std::size_t>(s)] = sn_of[static_cast<std::size_t>(p)];
  }
  t.rows.assign(static_cast<std::size_t>(ns), {});
  t.children.assign(static_cast<std::size_t>(ns), {});
  for (int s = 0; s < ns; ++s)
    if (t.parent[static_cast<std::size_t>(s)] >= 0) t.children[static_cast<std::size_t>(t.parent[static_cast<std::size_t>(s)])].push_back(s);
  std::vector<int> mark(static_cast<std::size_t>(t.n), -1);
  for (int s = 0; s < ns; ++s) {
    const int f = t.start[static_cast<std::size_t>(s)], e = t.start[static_cast<std::size_t>(s) + 1];
    std::vector<int>& R = t.rows[static_cast<std::size_t>(s)];
    for (int c = f; c < e; ++c) {
      R.push_back(c);
      mark[static_cast<std::size_t>(c)] = s;
    }
    std::vector<int> below;
    auto add = [&](int r) {
      if (r >= e && mark[static_cast<std::size_t>(r)] != s) {
        mark[static_cast<std::size_t>(r)] = s;
        below.push_back(r);
      }
    };
    for (int c = f; c < e; ++c)
      for (SpMat::InnerIterator it(A, t.perm(c)); it; ++it) add(t.iperm(static_cast<Eigen::Index>(it.row())));
    for (int k : t.children[static_cast<std::size_t>(s)]) {
      const std::vector<int>& Rk = t.rows[static_cast<std::size_t>(k)];
      const int wk = t.start[static_cast<std::size_t>(k) + 1] - t.start[static_cast<std::size_t>(k)];
      for (std::size_t q = static_cast<std::size_t>(wk); q < Rk.size(); ++q) add(Rk[q]);
    }
    std::sort(below.begin(), below.end());
    R.insert(R.end(), below.begin(), below.end());
    require(static_cast<int>(below.size()) == cnt[static_cast<std::size_t>(e - 1)],
            "supernodal: inconsistent symbolic structure");
  }
  return t;
}

}
