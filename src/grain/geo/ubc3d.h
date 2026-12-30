#pragma once
#include "grain/core.h"
#include "grain/geo/principal_space.h"

namespace grain::geo {

inline constexpr double kUbcPressureFloor = 100;
inline constexpr double kUbcTolerance = 1e-4;
inline constexpr double kUbcReversalDrop = 1e-3;
inline constexpr int kDensifyingReversals = 2;
inline constexpr double kUbcDegradationRate = 110;

struct Ubc3dParameters {
  double K_G = 0;
  double K_B = 0;
  double K_Gp = 0;
  double m_e = 0.5, n_e = 0.5;
  double n_p = 0.4;
  double phi_cv = 33 * kPi / 180;
  double phi_p = 0;
  double c = 0;
  double R_f = 0.9;
  double p_A = 100e3;
  double N1_60 = 10;
  double f_dens = 1;
  double f_Epost = 1;
};

struct Ubc3dState {
  bool initialised = false;
  double sin_turn = 0;
  bool rising = true;
  int reversals = 0;
  double dilation = 0;
  bool peak_met = false;
};

enum class Ubc3dStatus { Elastic = 0, Primary = 1, Secondary = 2, Peak = 3, PressureFloor = 4 };

struct Ubc3dUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  Ubc3dState state;
  Ubc3dStatus status = Ubc3dStatus::Elastic;
  int substeps = 0;
};

Ubc3dParameters ubc3d_from_blow_count(double N1_60, double phi_cv = 33 * kPi / 180);

void validate_ubc3d(const Ubc3dParameters& p);

double ubc3d_poisson(const Ubc3dParameters& p);
double ubc3d_mobilised_sine(const Ubc3dParameters& p, const Stress4& sigma);
double ubc3d_plastic_factor(const Ubc3dParameters& p, const Ubc3dState& state);
double ubc3d_stress_level(const Ubc3dParameters& p, const Stress4& sigma);
double ubc3d_shear_modulus(const Ubc3dParameters& p, const Stress4& sigma);
Tangent4 ubc3d_elastic_tangent(const Ubc3dParameters& p, const Stress4& sigma);

Ubc3dState ubc3d_initial_state(const Ubc3dParameters& p, const Stress4& sigma);

Ubc3dUpdate ubc3d_update(const Ubc3dParameters& p, const Stress4& sigma_n, const Ubc3dState& state,
                         const Strain4& d_eps);

}
