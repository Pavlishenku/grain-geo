#pragma once
#include <Eigen/Dense>

#include "grain/geo/principal_space.h"

namespace grain::geo {

struct MohrCoulombParameters {
  double E = 0, nu = 0;
  double c = 0;
  double phi = 0, psi = 0;
  double tensile_strength = 0;
};

enum class PlasticStatus { Elastic = 0, MohrCoulomb = 1, TensionCutOff = 2, Apex = 3, ShearHardening = 4, Cap = 5 };

struct StressUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  PlasticStatus status = PlasticStatus::Elastic;
};

Tangent4 elastic_matrix(double E, double nu);

StressUpdate mohr_coulomb_update(const MohrCoulombParameters& m, const Stress4& sigma_n, const Strain4& d_eps);

struct MohrCoulombReturn {
  StressUpdate update;
  Eigen::Matrix3d Q = Eigen::Matrix3d::Identity();
  Eigen::Vector3d shear_strain = Eigen::Vector3d::Zero(), tension_strain = Eigen::Vector3d::Zero();
  Eigen::Matrix3d d_shear = Eigen::Matrix3d::Zero(), d_tension = Eigen::Matrix3d::Zero();
};
MohrCoulombReturn mohr_coulomb_return(const MohrCoulombParameters& m, const Stress4& sigma_n, const Strain4& d_eps);

double mohr_coulomb_tension_limit(const MohrCoulombParameters& m);
PlasticStatus tension_status(const MohrCoulombParameters& m);

double mohr_coulomb_yield(const MohrCoulombParameters& m, const Stress4& sigma);

double mohr_coulomb_shear_strength(const MohrCoulombParameters& m, const Stress4& sigma);

}
