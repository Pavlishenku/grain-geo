#include "grain/geo/jointed_rock.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#include "grain/core.h"

namespace grain::geo {

namespace {

constexpr double kYieldTolerance = 1e-9;
constexpr double kSingularPivot = 1e-10;
constexpr int kMaxActive = 3;

void require_valid(bool ok, const std::string& message) {
  if (!ok) throw Error(message);
}

struct Surface {
  Stress4 a, g;
  double b = 0;
  const JointSet* tension = nullptr;
};

Stress4 normal_gradient(double dip) {
  const double s = std::sin(dip), c = std::cos(dip);
  return {s * s, c * c, 0, -2 * s * c};
}
Stress4 shear_gradient(double dip) {
  const double s = std::sin(dip), c = std::cos(dip);
  return {-s * c, s * c, 0, c * c - s * s};
}

std::vector<Surface> surfaces_of(const JointedRockParameters& p) {
  std::vector<Surface> out;
  for (const JointSet& j : p.joints) {
    const Stress4 n = normal_gradient(j.dip), t = shear_gradient(j.dip);
    for (const double sign : {1.0, -1.0})
      out.push_back({sign * t + std::tan(j.phi) * n, sign * t + std::tan(j.psi) * n, j.c, nullptr});
    const double limit = joint_tension_limit(j);
    if (std::isfinite(limit)) out.push_back({n, n, limit, &j});
  }
  return out;
}

template <class Strength>
PlasticStatus opening_status(const Strength& j) {
  return j.tensile_strength ? PlasticStatus::TensionCutOff : PlasticStatus::Apex;
}
template <class Strength>
double tension_limit(const Strength& j) {
  if (j.tensile_strength) return *j.tensile_strength;
  return j.phi > 0 ? j.c / std::tan(j.phi) : std::numeric_limits<double>::infinity();
}
template <class Strength>
void validate_strength(const Strength& j, const std::string& who) {
  require_valid(j.c >= 0 && std::isfinite(j.c), who + "cohésion négative ou non finie");
  require_valid(j.phi >= 0 && j.phi < kPi / 2, who + "angle de frottement hors de [0, 90[ degrés");
  require_valid(j.psi >= 0 && j.psi <= j.phi, who + "angle de dilatance hors de [0, phi]");
  require_valid(j.c > 0 || j.phi > 0, who + "ni cohésion ni frottement");
  if (!j.tensile_strength) return;
  require_valid(*j.tensile_strength >= 0, who + "résistance en traction négative");
  require_valid(j.phi == 0 || *j.tensile_strength * std::tan(j.phi) <= j.c * (1 + kYieldTolerance),
                who + "résistance en traction supérieure à c cot phi");
}

constexpr std::size_t kMatrixShear = 3;
std::vector<ConeSurface> matrix_surfaces(const RockMatrix& m) {
  const Stress4 centre(0.5, 0.5, 0, 0), z = Stress4::Unit(2);
  const auto shear = [&](double s) {
    const double small = (1 - s) / 2, large = (1 + s) / 2;
    return std::array<std::pair<Stress4, double>, kMatrixShear>{{
        {s * centre, 1}, {large * centre - small * z, large}, {large * z - small * centre, small}}};
  };
  const auto strength = shear(std::sin(m.phi)), flow = shear(std::sin(m.psi));
  std::vector<ConeSurface> out;
  for (std::size_t i = 0; i < kMatrixShear; ++i)
    out.push_back({strength[i].first, strength[i].second, m.c * std::cos(m.phi), flow[i].first, flow[i].second});
  if (const double limit = tension_limit(m); std::isfinite(limit)) {
    out.push_back({centre, 1, limit, centre, 1});
    out.push_back({z, 0, limit, z, 0});
  }
  return out;
}

StressUpdate update_with_matrix(const std::vector<Surface>& joints, const RockMatrix& m, const Stress4& trial, const Tangent4& De, double scale) {
  std::vector<ConeSurface> all;
  for (const Surface& s : joints) all.push_back({s.a, 0, s.b, s.g, 0});
  for (const ConeSurface& s : matrix_surfaces(m)) all.push_back(s);
  const auto r = cone_return(all, trial, De, scale);
  if (!r) throw Error("roche à joints : aucun ensemble de surfaces actives ne satisfait le retour plastique");
  StressUpdate out{r->sigma, r->D, r->active.empty() ? PlasticStatus::Elastic : PlasticStatus::MohrCoulomb};
  for (const int k : r->active) {
    const auto i = static_cast<std::size_t>(k);
    if (i >= joints.size() + kMatrixShear) out.status = opening_status(m);
    else if (i < joints.size() && joints[i].tension) out.status = opening_status(*joints[i].tension);
  }
  return out;
}

bool try_active_set(const std::vector<Surface>& surfaces, const std::vector<int>& set, const Stress4& trial,
                    const Tangent4& De, double tolerance, StressUpdate& out) {
  const auto n = static_cast<Eigen::Index>(set.size());
  Eigen::Matrix<double, 4, Eigen::Dynamic, 0, 4, kMaxActive> F(4, n), G(4, n);
  Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxActive, 1> f(n);
  for (Eigen::Index k = 0; k < n; ++k) {
    const Surface& s = surfaces[static_cast<std::size_t>(set[static_cast<std::size_t>(k)])];
    F.col(k) = s.a, G.col(k) = s.g;
    f(k) = s.a.dot(trial) - s.b;
  }
  using Small = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxActive, kMaxActive>;
  const Small A = F.transpose() * De * G;
  Eigen::FullPivLU<Small> lu(A);
  lu.setThreshold(kSingularPivot);
  if (lu.rank() < n) return false;
  const Eigen::Matrix<double, Eigen::Dynamic, 1, 0, kMaxActive, 1> lambda = lu.solve(f);
  if ((lambda.array() < -kYieldTolerance * lambda.cwiseAbs().maxCoeff()).any()) return false;
  const Stress4 sigma = trial - De * (G * lambda);
  for (const Surface& s : surfaces)
    if (s.a.dot(sigma) - s.b > tolerance) return false;
  out.sigma = sigma;
  out.D = De - De * G * lu.solve(F.transpose() * De);
  out.status = PlasticStatus::MohrCoulomb;
  for (const int k : set)
    if (const JointSet* j = surfaces[static_cast<std::size_t>(k)].tension) out.status = opening_status(*j);
  return true;
}

}

JointTraction joint_traction(double dip, const Stress4& sigma) {
  return {normal_gradient(dip).dot(sigma), shear_gradient(dip).dot(sigma)};
}

AnisotropicElasticity jointed_rock_elasticity(const JointedRockParameters& p) {
  return {p.rock, p.joints.empty() ? 0 : p.joints.front().dip};
}

double joint_tension_limit(const JointSet& j) { return tension_limit(j); }
double matrix_tension_limit(const RockMatrix& m) { return tension_limit(m); }

void validate_jointed_rock(const JointedRockParameters& p) {
  require_valid(!p.joints.empty() && p.joints.size() <= kMaxJointSets,
                "roche à joints : une à trois familles de joints sont requises");
  for (std::size_t i = 0; i < p.joints.size(); ++i) {
    const JointSet& j = p.joints[i];
    const std::string who = "roche à joints, famille " + std::to_string(i + 1) + " : ";
    require_valid(std::isfinite(j.dip), who + "pendage non fini");
    validate_strength(j, who);
  }
  if (p.matrix) validate_strength(*p.matrix, "roche à joints, matrice : ");
  validate_anisotropic_elasticity(jointed_rock_elasticity(p));
}

double jointed_rock_yield(const JointedRockParameters& p, const Stress4& sigma) {
  double f = -std::numeric_limits<double>::infinity();
  for (const Surface& s : surfaces_of(p)) f = std::max(f, s.a.dot(sigma) - s.b);
  if (p.matrix)
    for (const ConeSurface& s : matrix_surfaces(*p.matrix)) f = std::max(f, cone_value(s, sigma));
  return f;
}

double jointed_rock_shear_strength(const JointedRockParameters& p, const Stress4& sigma) {
  double strength = 0;
  for (const JointSet& j : p.joints)
    strength = std::max(strength, j.c - joint_traction(j.dip, sigma).normal * std::tan(j.phi));
  if (p.matrix) {
    const Eigen::Vector3d s = principal_values(sigma);
    strength = std::max(strength, p.matrix->c * std::cos(p.matrix->phi) - (s(0) + s(2)) / 2 * std::sin(p.matrix->phi));
  }
  return strength;
}

JointLateralRange jointed_rock_lateral_range(const JointedRockParameters& p, double sigma_v) {
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  JointLateralRange out{-kInfinity, kInfinity, PlasticStatus::MohrCoulomb};
  for (const Surface& s : surfaces_of(p)) {
    const double margin = s.b - s.a(1) * sigma_v;
    if (s.a(0) < -kSingularPivot) out.low = std::max(out.low, margin / s.a(0));
    if (s.a(0) > kSingularPivot && margin / s.a(0) < out.high) {
      out.high = margin / s.a(0);
      out.opening = s.tension ? opening_status(*s.tension) : PlasticStatus::MohrCoulomb;
    }
  }
  return out;
}

StressUpdate jointed_rock_update(const JointedRockParameters& p, const Stress4& sigma_n, const Strain4& d_eps) {
  StressUpdate out;
  const Tangent4 De = anisotropic_stiffness(jointed_rock_elasticity(p));
  const Stress4 trial = sigma_n + De * d_eps;
  const std::vector<Surface> surfaces = surfaces_of(p);
  double scale = std::max(trial.cwiseAbs().maxCoeff(), std::numeric_limits<double>::min());
  for (const JointSet& j : p.joints) scale = std::max(scale, j.c);
  if (p.matrix) return update_with_matrix(surfaces, *p.matrix, trial, De, std::max(scale, p.matrix->c));
  const double tolerance = kYieldTolerance * scale;
  std::vector<int> violated;
  for (std::size_t k = 0; k < surfaces.size(); ++k)
    if (surfaces[k].a.dot(trial) - surfaces[k].b > tolerance) violated.push_back(static_cast<int>(k));
  if (violated.empty()) {
    out.sigma = trial;
    out.D = De;
    return out;
  }
  std::vector<int> all(surfaces.size());
  std::iota(all.begin(), all.end(), 0);
  for (const std::vector<int>& pool : {violated, all})
    for (const std::vector<int>& set : active_set_candidates(pool, kMaxActive))
      if (try_active_set(surfaces, set, trial, De, tolerance, out)) return out;
  throw Error("roche à joints : aucun ensemble de surfaces actives ne satisfait le retour plastique");
}

}
