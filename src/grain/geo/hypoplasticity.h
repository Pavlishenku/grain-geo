#pragma once
#include <optional>

#include "grain/geo/principal_space.h"

namespace grain::geo {

inline constexpr double kHypoplasticPressureFloor = 100;
inline constexpr double kHypoplasticReferencePressure = 1e3;
inline constexpr double kLeastPrincipalRatio = 1e-2;
inline constexpr double kHypoplasticTolerance = 1e-4;

struct IntergranularStrain {
  double R = 1e-4;
  double m_R = 5;
  double m_T = 2;
  double beta_R = 0.5;
  double chi = 6;
};

struct HypoplasticClay {
  double lambda = 0;
  double kappa = 0;
  double N = 0;
  double r = 0;
  std::optional<double> ocr;
};

struct HypoplasticParameters {
  enum class VoidRatio { AtZeroPressure, InPlace };
  enum class Mobilisation { None, Isotropic, Vertical };
  double phi_c = 0;
  double h_s = 0;
  double n = 0;
  double e_d0 = 0, e_c0 = 0, e_i0 = 0;
  double alpha = 0, beta = 0;
  double e_0 = 0;
  VoidRatio e_0_given = VoidRatio::AtZeroPressure;
  double p_t = 0;
  std::optional<IntergranularStrain> intergranular;
  Mobilisation mobilised = Mobilisation::None;
  std::optional<HypoplasticClay> clay;
};

struct HypoplasticState {
  bool initialised = false;
  double e = 0;
  Strain4 h = Strain4::Zero();
};

enum class HypoplasticStatus { SmallStrain = 0, Flow = 1, PressureFloor = 2 };

struct HypoplasticUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  HypoplasticState state;
  HypoplasticStatus status = HypoplasticStatus::SmallStrain;
  int substeps = 0;
};

void validate_hypoplastic(const HypoplasticParameters& p);

struct CharacteristicVoidRatios {
  double e_i = 0, e_c = 0, e_d = 0;
};
CharacteristicVoidRatios hypoplastic_void_ratios(const HypoplasticParameters& p, double pressure);
double hypoplastic_a(const HypoplasticParameters& p);
double hypoplastic_normal_consolidation_ratio(const HypoplasticParameters& p, const Stress4& sigma);

HypoplasticState hypoplastic_initial_state(const HypoplasticParameters& p, const Stress4& sigma);
double hypoplastic_mobilisation(const HypoplasticParameters& p, const HypoplasticState& state);
Tangent4 hypoplastic_elastic_tangent(const HypoplasticParameters& p, const Stress4& sigma, const HypoplasticState& state);
double hypoplastic_modulus(const HypoplasticParameters& p, const Stress4& sigma, const HypoplasticState& state);
double hypoplastic_poisson(const HypoplasticParameters& p);
double hypoplastic_stress_level(const HypoplasticParameters& p, const Stress4& sigma);

HypoplasticUpdate hypoplastic_update(const HypoplasticParameters& p, const Stress4& sigma_n, const HypoplasticState& state,
                                     const Strain4& d_eps);

}
