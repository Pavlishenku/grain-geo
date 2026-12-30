#pragma once
#include <string>
#include <utility>
#include <vector>

#include "grain/core.h"
#include "grain/hooks.h"

namespace grain::geo {

struct Compressibility {
  double A = 0;
  double B = 0;
  double Z = 0;
  std::vector<std::pair<double, double>> table;

  double void_ratio(double sigma) const;
  double stress(double e) const;
  double stress_derivative(double e) const;
};

struct ConsolidationPermeability {
  double C = 0;
  double D = 0;
  std::vector<std::pair<double, double>> table;

  double at(double e) const;
  double derivative(double e) const;
};

struct SlurryMaterial {
  std::string name;
  double G_s = 0;
  Compressibility compressibility;
  ConsolidationPermeability permeability;
};

struct SlurryLift {
  int material = 0;
  double e_0 = 0;
  double height = 0;
  double start = 0;
  double duration = 0;
  double solids() const { return height / (1 + e_0); }
};

struct SurchargeStep {
  double time = 0;
  double q = 0;
};

struct SlurryDeposit {
  std::vector<SlurryMaterial> materials;
  std::vector<SlurryLift> lifts;
  std::vector<SurchargeStep> surcharge;
  bool drained_base = false;
  double gamma_w = 9.81e3;
  double duration = 0;
  std::vector<double> output_times;
};

struct SlurryControl {
  int cells = 100;
  double tolerance = 1e-4;
  int max_steps = 100000;
};

struct SlurryPoint {
  int lift = 0;
  double solids = 0;
  double elevation = 0;
  double e = 0;
  double effective_stress = 0;
  double excess_pressure = 0;
  double k = 0;
};

struct SlurryProfile {
  double time = 0;
  std::vector<SlurryPoint> points;
};

struct SlurryStep {
  double time = 0;
  double height = 0;
  double deposited_height = 0;
  double base_excess_pressure = 0;
  double base_void_ratio = 0;
};

struct SlurryResults {
  std::vector<SlurryStep> steps;
  std::vector<SlurryProfile> profiles;
  double final_height = 0;
  SlurryProfile final_profile;
};

void validate(const SlurryDeposit& d);

SlurryProfile consolidated_profile(const SlurryDeposit& d, int cells);
double consolidated_height(const SlurryDeposit& d);

SlurryResults consolidate(const SlurryDeposit& d, const SlurryControl& control = {}, const SolveHooks& hooks = {});

}
