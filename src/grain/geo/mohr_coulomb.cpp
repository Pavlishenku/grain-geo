#include "grain/geo/mohr_coulomb.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "grain/core.h"
#include "grain/geo/principal_space.h"

namespace grain::geo {

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

constexpr double kYieldTolerance = 1e-9;
constexpr double kSingularPivot = 1e-12;
constexpr int kMaxActivePlanes = 3;
constexpr int kShearPlanes = 3, kTensionPlanes = 3;

template <int Rows>
using SetColumns = Eigen::Matrix<double, Rows, Eigen::Dynamic, 0, 3, kMaxActivePlanes>;
using SetMatrix = SetColumns<Eigen::Dynamic>;
using SetVector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxActivePlanes, 1>;

double apex_stress(const MohrCoulombParameters& m) {
  return std::sin(m.phi) > 0 ? m.c * std::cos(m.phi) / std::sin(m.phi) : std::numeric_limits<double>::infinity();
}

struct Plane {
  Vec3 a, n;
  double b = 0;
  bool tension = false;
};

class Planes {
 public:
  void push_back(const Plane& p) { planes_[count_++] = p; }
  const Plane* begin() const { return planes_.data(); }
  const Plane* end() const { return planes_.data() + count_; }
  const Plane& operator[](int i) const { return planes_[static_cast<std::size_t>(i)]; }
  int size() const { return static_cast<int>(count_); }

 private:
  std::array<Plane, kShearPlanes + kTensionPlanes> planes_;
  std::size_t count_ = 0;
};

Planes yield_planes(const MohrCoulombParameters& m) {
  const double sf = std::sin(m.phi), sp = std::sin(m.psi), cc = 2 * m.c * std::cos(m.phi);
  Planes planes;
  const int pairs[3][2] = {{0, 2}, {0, 1}, {1, 2}};
  for (const auto& pr : pairs) {
    Plane p;
    p.a.setZero();
    p.n.setZero();
    p.a(pr[0]) = 1 + sf;
    p.a(pr[1]) = -(1 - sf);
    p.n(pr[0]) = 1 + sp;
    p.n(pr[1]) = -(1 - sp);
    p.b = cc;
    planes.push_back(p);
  }
  const double st = mohr_coulomb_tension_limit(m);
  if (std::isfinite(st))
    for (int i = 0; i < 3; ++i) {
      Plane p;
      p.a = Vec3::Unit(i);
      p.n = Vec3::Unit(i);
      p.b = st;
      p.tension = true;
      planes.push_back(p);
    }
  return planes;
}

struct ActiveSetReturn {
  bool valid = false;
  Vec3 s = Vec3::Zero();
  Mat3 Dp = Mat3::Zero();
  bool tension = false, mohr_coulomb = false;
  Vec3 shear_strain = Vec3::Zero(), tension_strain = Vec3::Zero();
  Mat3 d_shear = Mat3::Zero(), d_tension = Mat3::Zero();
};

ActiveSetReturn try_active_set(const Planes& planes, const std::vector<int>& set, const Vec3& s_trial,
                               const Mat3& E3, double scale) {
  ActiveSetReturn r;
  const int n = static_cast<int>(set.size());
  SetColumns<3> M(3, n), N(3, n);
  SetVector f(n);
  for (int j = 0; j < n; ++j) {
    const Plane& p = planes[set[static_cast<std::size_t>(j)]];
    M.col(j) = p.a;
    N.col(j) = p.n;
    f(j) = p.a.dot(s_trial) - p.b;
  }
  const SetMatrix A = M.transpose() * E3 * N;
  const Eigen::FullPivLU<SetMatrix> lu(A);
  if (lu.rank() < n || std::fabs(lu.determinant()) <= kSingularPivot * std::pow(A.cwiseAbs().maxCoeff(), n)) return r;
  const SetVector dgamma = lu.solve(f);
  const double gscale = dgamma.cwiseAbs().maxCoeff();
  if ((dgamma.array() < -kYieldTolerance * gscale).any()) return r;
  const Vec3 s = s_trial - E3 * N * dgamma;
  const double tol = kYieldTolerance * scale;
  if (s(0) < s(1) - tol || s(1) < s(2) - tol) return r;
  for (const Plane& p : planes)
    if (p.a.dot(s) - p.b > tol) return r;
  r.valid = true;
  r.s = s;
  const Eigen::Matrix<double, Eigen::Dynamic, 3, 0, kMaxActivePlanes, 3> d_gamma = lu.solve(M.transpose() * E3);
  r.Dp = E3 - E3 * N * d_gamma;
  for (int j = 0; j < n; ++j) {
    const bool tension = planes[set[static_cast<std::size_t>(j)]].tension;
    (tension ? r.tension : r.mohr_coulomb) = true;
    (tension ? r.tension_strain : r.shear_strain) += N.col(j) * dgamma(j);
    (tension ? r.d_tension : r.d_shear) += N.col(j) * d_gamma.row(j);
  }
  return r;
}

const std::vector<std::vector<int>>& active_sets(bool with_tension) {
  const auto sets = [](int planes) {
    std::vector<int> all(static_cast<std::size_t>(planes));
    std::iota(all.begin(), all.end(), 0);
    return active_set_candidates(all, kMaxActivePlanes);
  };
  static const std::vector<std::vector<int>> shear = sets(kShearPlanes), both = sets(kShearPlanes + kTensionPlanes);
  return with_tension ? both : shear;
}

}

double mohr_coulomb_tension_limit(const MohrCoulombParameters& m) {
  const double apex = apex_stress(m);
  return m.tensile_strength > 0 ? std::min(m.tensile_strength, apex) : apex;
}

PlasticStatus tension_status(const MohrCoulombParameters& m) {
  return m.tensile_strength > 0 && m.tensile_strength < apex_stress(m) ? PlasticStatus::TensionCutOff : PlasticStatus::Apex;
}

Tangent4 elastic_matrix(double E, double nu) {
  const double c = E / ((1 + nu) * (1 - 2 * nu));
  Tangent4 D = Tangent4::Zero();
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) D(i, j) = c * (i == j ? 1 - nu : nu);
  D(3, 3) = E / (2 * (1 + nu));
  return D;
}

double mohr_coulomb_yield(const MohrCoulombParameters& m, const Stress4& sigma) {
  const Vec3 s = principal_values(sigma);
  double f = -std::numeric_limits<double>::infinity();
  for (const Plane& p : yield_planes(m)) f = std::max(f, p.a.dot(s) - p.b);
  return f;
}

double mohr_coulomb_shear_strength(const MohrCoulombParameters& m, const Stress4& sigma) {
  const Vec3 s = principal_values(sigma);
  const double centre = (s(0) + s(2)) / 2;
  return std::max(m.c * std::cos(m.phi) - centre * std::sin(m.phi), 0.0);
}

StressUpdate mohr_coulomb_update(const MohrCoulombParameters& m, const Stress4& sigma_n, const Strain4& d_eps) {
  return mohr_coulomb_return(m, sigma_n, d_eps).update;
}

MohrCoulombReturn mohr_coulomb_return(const MohrCoulombParameters& m, const Stress4& sigma_n, const Strain4& d_eps) {
  MohrCoulombReturn result;
  StressUpdate& out = result.update;
  const Tangent4 De = elastic_matrix(m.E, m.nu);
  const Stress4 trial = sigma_n + De * d_eps;
  out.sigma = trial;
  out.D = De;
  const double G = m.E / (2 * (1 + m.nu)), K = m.E / (3 * (1 - 2 * m.nu));
  const PrincipalStress trial_principal = principal_decomposition(trial);
  const Vec3& s_trial = trial_principal.s;
  const Mat3& Q = result.Q = trial_principal.Q;
  const Planes planes = yield_planes(m);
  double scale = std::max(s_trial.cwiseAbs().maxCoeff(), m.c);
  if (m.tensile_strength > 0) scale = std::max(scale, m.tensile_strength);
  scale = std::max(scale, std::numeric_limits<double>::min());
  bool elastic = true;
  for (const Plane& p : planes)
    if (p.a.dot(s_trial) - p.b > kYieldTolerance * scale) elastic = false;
  if (elastic) return result;

  const Mat3 E3 = principal_elasticity(K, G);
  ActiveSetReturn ret;
  for (const std::vector<int>& set : active_sets(planes.size() > kShearPlanes)) {
    ret = try_active_set(planes, set, s_trial, E3, scale);
    if (ret.valid) break;
  }
  if (!ret.valid) throw Error("Mohr-Coulomb : aucun ensemble de surfaces actives ne satisfait le retour plastique");

  if (ret.tension)
    out.status = tension_status(m);
  else
    out.status = PlasticStatus::MohrCoulomb;
  out.sigma = stress_from_principal(ret.s, Q);
  out.D = tangent_from_principal(ret.Dp, ret.s, s_trial, Q, G, kYieldTolerance * scale);
  result.shear_strain = ret.shear_strain, result.tension_strain = ret.tension_strain;
  result.d_shear = ret.d_shear, result.d_tension = ret.d_tension;
  return result;
}

}
