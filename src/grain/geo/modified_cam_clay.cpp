#include "grain/geo/modified_cam_clay.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include "grain/core.h"
#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/principal_return.h"
#include "grain/geo/soft_soil.h"

namespace grain::geo {

namespace {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

constexpr int kMaxActive = 2;

enum Surface { kEllipse, kTension, kSurfaceCount };

double bounded_pressure(const Vec3& s) { return std::max(mean_pressure(s), kMinimumPressure); }

double deviator_squared(const Vec3& s) {
  return ((s(0) - s(1)) * (s(0) - s(1)) + (s(1) - s(2)) * (s(1) - s(2)) + (s(2) - s(0)) * (s(2) - s(0))) / 2;
}

double equivalent_pressure(const ModifiedCamClayParameters& p, const Vec3& s) {
  return deviator_squared(s) / (p.M * p.M * bounded_pressure(s)) + mean_pressure(s);
}

double hardening(const ModifiedCamClayParameters& p, double p_c, double v, double d_eps_v) {
  return p_c * std::exp(-v * d_eps_v / (p.lambda - p.kappa));
}

struct Step : PrincipalReturnStep {
  const ModifiedCamClayParameters* param = nullptr;
  double v = 0;

  std::vector<int> surfaces_in_use() const override { return {kEllipse, kTension}; }
  double value(int k, const Vec3& s, const HardeningVector& kappa) const override {
    if (k == kTension) return -mean_pressure(s);
    return equivalent_pressure(*param, s) - kappa(0);
  }
  Vec3 flow(int k, const Vec3& s) const override {
    const Vec3 dp = Vec3::Constant(-1.0 / 3);
    if (k == kTension) return -dp;
    const double pb = bounded_pressure(s), M2 = param->M * param->M;
    const Vec3 dev = s - Vec3::Constant(s.mean());
    return 3 * dev / (M2 * pb) + (1 - deviator_squared(s) / (M2 * pb * pb)) * dp;
  }
  HardeningVector end_hardening(const std::vector<int>& active, const MultiplierVector& lambda, const Vec3& s) const override {
    HardeningVector kappa = kappa_n;
    for (std::size_t a = 0; a < active.size(); ++a)
      if (active[a] == kEllipse)
        kappa(0) = hardening(*param, kappa_n(0), v, lambda(static_cast<Eigen::Index>(a)) * flow(kEllipse, s).sum());
    return kappa;
  }
};

ModifiedCamClayStatus status_of(const std::vector<int>& active) {
  if (std::find(active.begin(), active.end(), kTension) != active.end()) return ModifiedCamClayStatus::TensionCutOff;
  return ModifiedCamClayStatus::Yield;
}

ModifiedCamClayUpdate update_at_modulus(const ModifiedCamClayParameters& p, const Stress4& sigma_n, double p_c_n,
                                        double v, const Strain4& d_eps, double E,
                                        std::optional<PrincipalReturn>& last) {
  const Tangent4 De = elastic_matrix(E, p.nu);
  const Stress4 trial = sigma_n + De * d_eps;
  const PrincipalStress tp = principal_decomposition(trial);
  const double G = E / (2 * (1 + p.nu));
  Step st;
  st.param = &p;
  st.v = v;
  st.modulus = E;
  st.Ep = principal_elasticity(E / (3 * (1 - 2 * p.nu)), G);
  st.s_trial = tp.s;
  st.kappa_n = HardeningVector::Constant(1, p_c_n);
  st.scale = std::max({tp.s.cwiseAbs().maxCoeff(), kMinimumPressure, p_c_n});
  if (last) st.nearby = &*last;
  const std::optional<PrincipalReturn> r = principal_return(st, kMaxActive);
  if (!r) throw Error("Cam-Clay modifié : aucun ensemble de surfaces actives ne satisfait le retour plastique");
  last = r;
  ModifiedCamClayUpdate out;
  out.p_c = r->kappa(0);
  if (r->elastic) {
    out.sigma = trial;
    out.D = De;
    return out;
  }
  out.sigma = stress_from_principal(r->s, tp.Q);
  out.D = tangent_from_principal(r->Dp, r->s, st.s_trial, tp.Q, G, kReturnTolerance * st.scale);
  out.status = status_of(r->active);
  return out;
}

}

void validate_modified_cam_clay(const ModifiedCamClayParameters& p) {
  if (!(p.kappa > 0)) throw Error("Cam-Clay modifié : l'indice de gonflement kappa doit être positif");
  if (!(p.lambda > p.kappa)) throw Error("Cam-Clay modifié : l'indice de compression lambda doit dépasser kappa");
  if (!(p.nu >= 0 && p.nu < 0.5)) throw Error("Cam-Clay modifié : nu doit être compris dans [0 ; 0,5[");
  if (!(p.M > 0)) throw Error("Cam-Clay modifié : la pente M de la ligne d'état critique doit être positive");
}

double modified_cam_clay_modulus(const ModifiedCamClayParameters& p, const Stress4& sigma, double e) {
  return 3 * (1 - 2 * p.nu) * (1 + e) * bounded_pressure(principal_values(sigma)) / p.kappa;
}

double modified_cam_clay_equivalent_pressure(const ModifiedCamClayParameters& p, const Stress4& sigma) {
  return equivalent_pressure(p, principal_values(sigma));
}

ModifiedCamClayUpdate modified_cam_clay_update(const ModifiedCamClayParameters& p, const Stress4& sigma_n, double p_c_n,
                                               double e_n, const Strain4& d_eps) {
  if (!(e_n > 0)) throw Error("Cam-Clay modifié : l'indice des vides doit être positif");
  const double d_eps_v = d_eps(0) + d_eps(1) + d_eps(2);
  const double v_n = 1 + e_n, v_theta = v_n * std::exp(kStiffnessTheta * d_eps_v);
  const double p_c = std::max(p_c_n, kMinimumPressure);
  std::optional<PrincipalReturn> last;
  auto update_with = [&](double v) {
    return midpoint_modulus_update<ModifiedCamClayUpdate>(
        [&](double E) { return update_at_modulus(p, sigma_n, p_c, v, d_eps, E, last); },
        [&](const Stress4& sigma) {
          return modified_cam_clay_modulus(p, (1 - kStiffnessTheta) * sigma_n + kStiffnessTheta * sigma, v - 1);
        },
        sigma_n, kMinimumPressure, "Cam-Clay modifié");
  };
  ModifiedCamClayUpdate u = update_with(v_theta);
  const double h = kModulusStep * v_theta;
  const Stress4 g = (update_with(v_theta + h).sigma - update_with(v_theta - h).sigma) / (2 * h);
  const Eigen::Matrix<double, 1, 4> m(1, 1, 1, 0);
  u.D += g * (kStiffnessTheta * v_theta) * m;
  u.e = v_n * std::exp(d_eps_v) - 1;
  return u;
}

}
