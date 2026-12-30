#include "grain/geo/principal_space.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>

namespace grain::geo {

namespace {

Eigen::Matrix3d tensor_of(const Stress4& s) {
  Eigen::Matrix3d T;
  T << s(0), s(3), 0, s(3), s(1), 0, 0, 0, s(2);
  return T;
}

Stress4 dyad(const Eigen::Vector3d& qi, const Eigen::Vector3d& qj) {
  Stress4 v;
  v << qi(0) * qj(0), qi(1) * qj(1), qi(2) * qj(2), 0.5 * (qi(0) * qj(1) + qi(1) * qj(0));
  return v;
}

}

PrincipalStress principal_decomposition(const Stress4& sigma) {
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(tensor_of(sigma));
  PrincipalStress p;
  for (int i = 0; i < 3; ++i) {
    p.s(i) = es.eigenvalues()(2 - i);
    p.Q.col(i) = es.eigenvectors().col(2 - i);
  }
  return p;
}

Eigen::Vector3d principal_values(const Stress4& sigma) {
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(tensor_of(sigma), Eigen::EigenvaluesOnly);
  return {es.eigenvalues()(2), es.eigenvalues()(1), es.eigenvalues()(0)};
}

Stress4 stress_from_principal(const Eigen::Vector3d& s, const Eigen::Matrix3d& Q) {
  Stress4 sigma = Stress4::Zero();
  for (int i = 0; i < 3; ++i) sigma += s(i) * dyad(Q.col(i), Q.col(i));
  return sigma;
}

Tangent4 tangent_from_principal(const Eigen::Matrix3d& Dp, const Eigen::Vector3d& s, const Eigen::Vector3d& s_trial,
                                const Eigen::Matrix3d& Q, double G, double coincident) {
  std::array<Stress4, 3> v;
  for (int i = 0; i < 3; ++i) v[static_cast<std::size_t>(i)] = dyad(Q.col(i), Q.col(i));
  Tangent4 D = Tangent4::Zero();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      D += Dp(i, j) * v[static_cast<std::size_t>(i)] * v[static_cast<std::size_t>(j)].transpose();
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j) {
      const double ds = s_trial(i) - s_trial(j);
      const double cij = std::fabs(ds) > coincident ? 2 * G * (s(i) - s(j)) / ds : Dp(i, i) - Dp(i, j);
      const Stress4 w = dyad(Q.col(i), Q.col(j));
      D += 2 * cij * w * w.transpose();
    }
  return D;
}

Eigen::Matrix3d principal_elasticity(double K, double G) {
  Eigen::Matrix3d E3 = Eigen::Matrix3d::Constant(K - 2 * G / 3);
  E3.diagonal().array() += 2 * G;
  return E3;
}

namespace {

void append_subsets(const std::vector<int>& pool, std::size_t from, std::size_t size, std::vector<int>& prefix,
                    std::vector<std::vector<int>>& sets) {
  if (prefix.size() == size) {
    sets.push_back(prefix);
    return;
  }
  for (std::size_t i = from; i < pool.size(); ++i) {
    prefix.push_back(pool[i]);
    append_subsets(pool, i + 1, size, prefix, sets);
    prefix.pop_back();
  }
}

}

std::vector<std::vector<int>> active_set_candidates(const std::vector<int>& pool, int max_size) {
  std::vector<std::vector<int>> sets;
  std::vector<int> prefix;
  const std::size_t largest = std::min(pool.size(), static_cast<std::size_t>(std::max(max_size, 0)));
  for (std::size_t size = 1; size <= largest; ++size) append_subsets(pool, 0, size, prefix, sets);
  return sets;
}

}
