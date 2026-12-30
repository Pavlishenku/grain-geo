#pragma once
#include <optional>

#include "grain/geo/strength_return.h"

namespace grain::geo {

struct CreepMechanism {
  double A = 0;
  double n = 1;
  double sigma_ref = 1e6;
  double Q = 0;
  double threshold = 0;
};

struct RockCreep {
  CreepMechanism first;
  std::optional<CreepMechanism> second;
  double temperature = 20;
};

void validate_rock_creep(const RockCreep& c);

struct CreepRate {
  double value = 0, slope = 0;
};
CreepRate creep_rate(const RockCreep& c, double q, double celsius);

struct StepTemperature {
  double start = 0, end = 0;
};

struct CreepUpdate {
  StressUpdate update;
  double strain = 0;
};
CreepUpdate rock_creep_update(const RockCreep& c, double E, double nu, const StrengthReturn& strength, const Stress4& sigma_n,
                              const Strain4& d_eps, double dt, const StepTemperature& celsius);

struct CreepStep {
  double q0 = 0, q1 = 0;
  StepTemperature celsius;
};
double creep_step_error(const RockCreep& c, double G, const CreepStep& step, double dt);

constexpr double kCreepStepTolerance = 5e-3;
double creep_step_length(double error_ratio);

}
