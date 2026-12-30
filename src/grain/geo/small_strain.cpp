#include "grain/geo/small_strain.h"

#include <algorithm>
#include <cmath>

namespace grain::geo {

namespace {

using Mat3 = Eigen::Matrix3d;

constexpr double kNoDeviator = 1e-10;

double cut_off_strain(double r_0, double gamma_r) { return gamma_r / kReductionCurveA * (std::sqrt(r_0) - 1); }

Mat3 tensor(const Stress4& t) {
  Mat3 m = Mat3::Zero();
  m(0, 0) = t(0), m(1, 1) = t(1), m(2, 2) = t(2);
  m(0, 1) = m(1, 0) = t(3);
  return m;
}

double mean_modulus(double r_0, double gamma_r, double from, double to) {
  const double cut = cut_off_strain(r_0, gamma_r);
  if (from >= cut) return 1;
  const auto x = [&](double g) { return 1 + kReductionCurveA * g / gamma_r; };
  if (to <= cut) return r_0 / (x(from) * x(to));
  return ((cut - from) * r_0 / (x(from) * x(cut)) + (to - cut)) / (to - from);
}

}

double reduction_curve(double r_0, double gamma_r, double gamma) {
  const double g = std::min(gamma, cut_off_strain(r_0, gamma_r));
  return r_0 * g / (1 + kReductionCurveA * g / gamma_r) + (gamma - g);
}

double reduction_tangent(double r_0, double gamma_r, double gamma) {
  const double x = 1 + kReductionCurveA * gamma / gamma_r;
  return std::max(r_0 / (x * x), 1.0);
}

SmallStrainStep small_strain_step(const SmallStrainParameters& p, const SmallStrainHistory& h, const Strain4& d_eps) {
  SmallStrainStep out;
  out.end = h;
  const double mean = (d_eps(0) + d_eps(1) + d_eps(2)) / 3;
  Stress4 de;
  de << d_eps(0) - mean, d_eps(1) - mean, d_eps(2) - mean, d_eps(3) / 2;
  const double size = tensor(de).norm();
  if (!(size > kNoDeviator * d_eps.norm())) {
    out.stiffness = p.r_0;
    out.G_m = std::min(h.G_m, p.r_0);
    return out;
  }
  Mat3 Q = Mat3::Identity();
  Eigen::Vector3d l(de(0), de(1), de(2));
  if (de(3) != 0) {
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eig(tensor(de).topLeftCorner<2, 2>());
    Q.topLeftCorner<2, 2>() = eig.eigenvectors();
    l.head<2>() = eig.eigenvalues();
  }
  Mat3 H = Q.transpose() * tensor(h.H) * Q;
  Eigen::Vector3d T;
  for (int k = 0; k < 3; ++k) T(k) = l(k) * H(k, k) >= 0 ? 1 : 1 / std::sqrt(1 + H(k, k));
  H = T.asDiagonal() * (H + Mat3::Identity()) * T.asDiagonal() - Mat3::Identity();
  const double from = std::sqrt(3.0) * (H * l.asDiagonal()).norm() / size;
  H.diagonal() += l;
  const double to = std::sqrt(3.0) * (H * l.asDiagonal()).norm() / size;
  out.gamma_hist = to;
  out.stiffness = mean_modulus(p.r_0, 2 * p.gamma_07, from, to);
  out.G_m = std::min(h.G_m, mean_modulus(p.r_0, p.gamma_07, from, to));
  const Mat3 end = Q * H * Q.transpose();
  out.end.H << end(0, 0), end(1, 1), end(2, 2), end(0, 1);
  out.end.G_m = std::min(h.G_m, reduction_tangent(p.r_0, p.gamma_07, to));
  return out;
}

}
