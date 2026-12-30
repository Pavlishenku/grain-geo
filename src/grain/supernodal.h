#pragma once
#include <vector>

#include "grain/core.h"
#include "grain/supernodal_tree.h"

namespace grain {

constexpr int kSupernodalMin = 10000;

void set_solver_threads(int n);
int solver_threads();

class SupernodalLDLT {
 public:
  void analyze(const SpMat& A);
  bool factorize(const SpMat& A);
  VecX solve(const VecX& b) const;
  MatX solve(const MatX& B) const;
  const VecX& vectorD() const { return Dp_; }
  const Eigen::VectorXi& permutation() const { return t_.perm; }
  Eigen::Index rows() const { return t_.n; }

 private:
  SupernodalTree t_;
  std::vector<MatX> L_;
  VecX Dp_;
  std::vector<std::vector<std::pair<int, int>>> colmap_;
  std::vector<std::pair<int, int>> origpos_;
};

}
