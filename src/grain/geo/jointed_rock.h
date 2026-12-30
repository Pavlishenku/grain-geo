#pragma once
#include <optional>
#include <vector>

#include "grain/geo/anisotropic_elasticity.h"
#include "grain/geo/cone_return.h"
#include "grain/geo/mohr_coulomb.h"

namespace grain::geo {

constexpr std::size_t kMaxJointSets = 3;

struct JointSet {
  double dip = 0;
  double c = 0;
  double phi = 0, psi = 0;
  std::optional<double> tensile_strength;
};

struct RockMatrix {
  double c = 0;
  double phi = 0, psi = 0;
  std::optional<double> tensile_strength;
};

struct JointedRockParameters {
  TransverseIsotropy rock;
  std::vector<JointSet> joints;
  std::optional<RockMatrix> matrix;
};

struct JointTraction {
  double normal = 0, shear = 0;
};
JointTraction joint_traction(double dip, const Stress4& sigma);

AnisotropicElasticity jointed_rock_elasticity(const JointedRockParameters& p);

double joint_tension_limit(const JointSet& j);

double matrix_tension_limit(const RockMatrix& m);

void validate_jointed_rock(const JointedRockParameters& p);

double jointed_rock_yield(const JointedRockParameters& p, const Stress4& sigma);

double jointed_rock_shear_strength(const JointedRockParameters& p, const Stress4& sigma);

struct JointLateralRange {
  double low = 0, high = 0;
  PlasticStatus opening = PlasticStatus::MohrCoulomb;
};
JointLateralRange jointed_rock_lateral_range(const JointedRockParameters& p, double sigma_v);

StressUpdate jointed_rock_update(const JointedRockParameters& p, const Stress4& sigma_n, const Strain4& d_eps);

}
