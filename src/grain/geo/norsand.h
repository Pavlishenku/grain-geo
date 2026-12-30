#pragma once
#include "grain/geo/critical_state_point.h"
#include "grain/geo/principal_space.h"

namespace grain::geo {

inline constexpr double kNorSandVertex = 1e-2;
inline constexpr double kNorSandPressureFloor = critical_state::kPressureFloor;
inline constexpr double kNorSandTolerance = critical_state::kSubstepTolerance;
inline constexpr double kLeastImageRatio = 0.1;
inline constexpr double kLeastHardening = 10;

struct NorSandParameters {
  double Gamma = 0;
  double lambda = 0;
  double M_tc = 1.25;
  double N = 0.3;
  double chi_tc = 4;
  double H_0 = 0, H_psi = 0;
  double G_ref = 0, p_ref = 100e3;
  double n_G = 0.5;
  double nu = 0.2;
  double psi_0 = 0;
  double R = 1;
  bool cap_softening = false;
};

struct NorSandState {
  bool initialised = false;
  double p_i = 0;
  double e = 0;
};

enum class NorSandStatus { Elastic = 0, Yield = 1, PressureFloor = 2 };

struct NorSandUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  NorSandState state;
  NorSandStatus status = NorSandStatus::Elastic;
  int substeps = 0;
};

void validate_norsand(const NorSandParameters& p);

double norsand_critical_void_ratio(const NorSandParameters& p, double pressure);
double norsand_image_dilatancy(const NorSandParameters& p);
double norsand_lode_function(const NorSandParameters& p, double x);
double norsand_image_ratio(const NorSandParameters& p, double psi_i);

NorSandState norsand_initial_state(const NorSandParameters& p, const Stress4& sigma);
double norsand_state_parameter(const NorSandParameters& p, const Stress4& sigma, const NorSandState& state);
double norsand_shear_modulus(const NorSandParameters& p, const Stress4& sigma);
Tangent4 norsand_elastic_tangent(const NorSandParameters& p, const Stress4& sigma);
double norsand_stress_level(const NorSandParameters& p, const Stress4& sigma);

NorSandUpdate norsand_update(const NorSandParameters& p, const Stress4& sigma_n, const NorSandState& state,
                             const Strain4& d_eps);

}
