#pragma once
#include <vector>

#include <Eigen/Dense>

namespace grain::geo {

using Stress4 = Eigen::Matrix<double, 4, 1>;
using Strain4 = Eigen::Matrix<double, 4, 1>;
using Tangent4 = Eigen::Matrix<double, 4, 4>;

struct PrincipalStress {
  Eigen::Vector3d s;
  Eigen::Matrix3d Q;
};

PrincipalStress principal_decomposition(const Stress4& sigma);
Eigen::Vector3d principal_values(const Stress4& sigma);

Stress4 stress_from_principal(const Eigen::Vector3d& s, const Eigen::Matrix3d& Q);

Eigen::Matrix3d principal_elasticity(double K, double G);

std::vector<std::vector<int>> active_set_candidates(const std::vector<int>& pool, int max_size);

Tangent4 tangent_from_principal(const Eigen::Matrix3d& Dp, const Eigen::Vector3d& s, const Eigen::Vector3d& s_trial,
                                const Eigen::Matrix3d& Q, double G, double coincident);

}
