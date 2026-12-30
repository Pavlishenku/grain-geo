#pragma once
#include <array>
#include <optional>
#include <vector>

#include "grain/geo/strength_return.h"

namespace grain::geo {

struct KelvinUnit {
  double G = 0;
  double eta = 0;
  std::optional<double> K;
  double retardation_time() const { return eta / G; }
};

constexpr int kMaxKelvinUnits = 4;

struct Viscoelasticity {
  std::vector<KelvinUnit> units;
};

void validate_viscoelasticity(const Viscoelasticity& v);

struct LongTermElasticity {
  double E = 0, nu = 0;
};
LongTermElasticity long_term_elasticity(const Viscoelasticity& v, double E, double nu);

struct ViscoelasticState {
  bool started = false;
  Stress4 reference = Stress4::Zero();
  std::array<Strain4, kMaxKelvinUnits> strain{Strain4::Zero(), Strain4::Zero(), Strain4::Zero(), Strain4::Zero()};
  Stress4 rate = Stress4::Zero();
  Strain4 delayed() const { return strain[0] + strain[1] + strain[2] + strain[3]; }
};
double equivalent_delayed_strain(const ViscoelasticState& at);

struct ViscoelasticUpdate {
  StressUpdate update;
  ViscoelasticState state;
};
ViscoelasticUpdate viscoelastic_update(const Viscoelasticity& v, double E, double nu, const StrengthReturn& strength,
                                       const Stress4& sigma_n, const ViscoelasticState& start, const Strain4& d_eps, double dt);

double viscoelastic_step_error(const Viscoelasticity& v, double E, double nu, const ViscoelasticState& start, const Stress4& d_sigma, double dt);

}
