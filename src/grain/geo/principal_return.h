#pragma once
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "grain/core.h"
#include "grain/geo/principal_space.h"

namespace grain::geo {

constexpr double kReturnTolerance = 1e-9;

constexpr int kMaxHardening = 2;
constexpr int kMaxActiveSurfaces = 4;
using HardeningVector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxHardening, 1>;
using MultiplierVector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxActiveSurfaces, 1>;

struct PrincipalReturn {
  bool elastic = true;
  std::vector<int> active;
  Eigen::Vector3d s = Eigen::Vector3d::Zero();
  MultiplierVector lambda;
  HardeningVector kappa;
  Eigen::Matrix3d Dp = Eigen::Matrix3d::Zero();
};

class PrincipalReturnStep {
 public:
  Eigen::Matrix3d Ep = Eigen::Matrix3d::Zero();
  Eigen::Vector3d s_trial = Eigen::Vector3d::Zero();
  std::optional<Eigen::Vector3d> s_start;
  bool follow_set = false;
  const PrincipalReturn* nearby = nullptr;
  HardeningVector kappa_n;
  double modulus = 0;
  double scale = 0;

  virtual ~PrincipalReturnStep() = default;
  virtual std::vector<int> surfaces_in_use() const = 0;
  virtual bool checked_at_end(int ) const { return true; }
  virtual double value(int k, const Eigen::Vector3d& s, const HardeningVector& kappa) const = 0;
  virtual Eigen::Vector3d flow(int k, const Eigen::Vector3d& s) const = 0;
  virtual Eigen::Vector3d hardened_flow(int k, const Eigen::Vector3d& s, const HardeningVector& ) const { return flow(k, s); }
  virtual HardeningVector end_hardening(const std::vector<int>& active, const MultiplierVector& lambda,
                                        const Eigen::Vector3d& s) const = 0;
};

std::optional<PrincipalReturn> return_on(const PrincipalReturnStep& st, const std::vector<int>& active);

std::optional<PrincipalReturn> principal_return(const PrincipalReturnStep& st, int max_active);

constexpr std::array<std::array<int, 2>, 3> kPrincipalPairs = {{{0, 2}, {0, 1}, {1, 2}}};

inline double mean_pressure(const Eigen::Vector3d& s) { return -s.sum() / 3; }

inline double mohr_coulomb_face(const Eigen::Vector3d& s, int pair, double c, double phi) {
  const auto [i, j] = kPrincipalPairs[static_cast<std::size_t>(pair)];
  const double sf = std::sin(phi);
  return (1 + sf) * s(i) - (1 - sf) * s(j) - 2 * c * std::cos(phi);
}
inline Eigen::Vector3d pair_flow(int pair, double sin_psi) {
  const auto [i, j] = kPrincipalPairs[static_cast<std::size_t>(pair)];
  Eigen::Vector3d n = Eigen::Vector3d::Zero();
  n(i) = (1 + sin_psi) / 2;
  n(j) = -(1 - sin_psi) / 2;
  return n;
}

inline Eigen::Vector3d cap_deviator_gradient(double phi, int variant) {
  const double sf = std::sin(phi), delta = (3 + sf) / (3 - sf);
  if (variant == 1) return Eigen::Vector3d(-(delta - 1), delta, -1.0);
  if (variant == 2) return Eigen::Vector3d(delta, -1.0, -(delta - 1));
  return Eigen::Vector3d(delta, -(delta - 1), -1.0);
}

constexpr double kStiffnessTheta = 0.5;
constexpr double kModulusTolerance = 1e-13;
constexpr int kModulusIterations = 60;
constexpr double kModulusStep = 1e-6;
constexpr double kFlatSecant = 1e-3;
constexpr double kModulusJump = kReturnTolerance;

template <class Update, class UpdateAt, class ModulusOf>
Update midpoint_modulus_update(const UpdateAt& update_at, const ModulusOf& modulus_of, const Stress4& sigma_n,
                               double stress_floor, const char* model) {
  auto residual = [&](double x, Update& u) {
    u = update_at(std::exp(x));
    return std::log(modulus_of(u.sigma)) - x;
  };
  Update u;
  double x0 = std::log(modulus_of(sigma_n));
  double r0 = residual(x0, u);
  double x1 = x0 + r0;
  bool converged = std::fabs(r0) < kModulusTolerance;
  double x = x0;
  for (int it = 0; it < kModulusIterations && !converged; ++it) {
    const double r1 = residual(x1, u);
    x = x1;
    if (std::fabs(r1) < kModulusTolerance || (std::fabs(r1) < kModulusJump && std::fabs(r1) > std::fabs(r0) / 2)) {
      converged = true;
      break;
    }
    const double slope = (r1 - r0) / (x1 - x0);
    const double next = slope < -kFlatSecant ? x1 - r1 / slope : x1 + r1;
    x0 = x1, r0 = r1, x1 = next;
  }
  if (!converged) throw Error(std::string(model) + " : le module élastique du pas ne converge pas");
  const double E = std::exp(x);
  const Stress4 g = (update_at(E * (1 + kModulusStep)).sigma - update_at(E * (1 - kModulusStep)).sigma) /
                    (2 * kModulusStep * E);
  const double step = kModulusStep * std::max(u.sigma.cwiseAbs().maxCoeff(), stress_floor);
  Eigen::Matrix<double, 1, 4> h;
  for (int c = 0; c < 4; ++c) {
    Stress4 a = u.sigma, b = u.sigma;
    a(c) += step;
    b(c) -= step;
    h(c) = (modulus_of(a) - modulus_of(b)) / (2 * step);
  }
  const double hg = h * g;
  u.D += g * (h * u.D) / (1 - hg);
  return u;
}

}
