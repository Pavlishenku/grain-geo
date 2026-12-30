#pragma once
#include <memory>
#include <vector>

#include <Eigen/SparseLU>

#include "grain/core.h"
#include "grain/supernodal_tree.h"

namespace grain {

class SupernodalLU {
 public:
  void analyze(const SpMat& A);
  bool same_pattern(const SpMat& A) const;
  bool factorize(const SpMat& A, int threads = 1);
  VecX solve(const VecX& b) const;
  Eigen::Index rows() const { return t_.n; }

 private:
  struct Entry {
    int value;
    Eigen::Index at;
  };
  struct Front {
    MatX lower;
    MatX upper;
    Eigen::PermutationMatrix<Eigen::Dynamic> exchange;
  };
  bool eliminate(int s, const double* values, std::vector<int>& pos, std::vector<MatX>& updates);

  SupernodalTree t_;
  std::vector<int> outer_, inner_;
  std::vector<std::vector<Entry>> entries_;
  std::vector<Front> fronts_;
};

class TangentSolver {
 public:
  explicit TangentSolver(int threads = 1);
  bool factorize(const SpMat& A);
  VecX solve(const VecX& b);

  struct Stats {
    int analyses = 0, factorizations = 0;
    int refinements = 0;
    int pivoted = 0;
  };
  const Stats& stats() const { return stats_; }

 private:
  bool pivot_fully();

  int threads_;
  SpMat A_;
  SupernodalLU lu_;
  std::unique_ptr<Eigen::SparseLU<SpMat>> pivoted_;
  Stats stats_;
};

}
