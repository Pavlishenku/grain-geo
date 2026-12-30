#pragma once
#include "grain/geo/strength_return.h"

namespace grain::geo {

struct Swelling {
  double k_q = 0;
  double sigma_q0 = 1e6;
  double A_0 = 0;
  double A_el = 0;
  double A_pl = 0;
  double sigma_min = 1e4;
};

void validate_swelling(const Swelling& s);

double final_swelling(const Swelling& s, double p);

struct SwellingState {
  Strain4 strain = Strain4::Zero();
  double elastic_volume = 0, plastic_volume = 0;
};

double swelling_rate(const Swelling& s, const SwellingState& at);

struct SwellingUpdate {
  StressUpdate update;
  SwellingState state;
};
SwellingUpdate swelling_update(const Swelling& s, double E, double nu, const StrengthReturn& strength, const Stress4& sigma_n,
                               const SwellingState& start, const Strain4& d_eps, double dt);

struct SwellingPoint {
  const Stress4& sigma;
  const SwellingState& state;
};
double swelling_step_error(const Swelling& s, const SwellingPoint& before, const SwellingPoint& after, const Tangent4& D, double dt);

constexpr double kSwellingStepTolerance = 5e-3;

}
