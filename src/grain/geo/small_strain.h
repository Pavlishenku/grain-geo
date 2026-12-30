#pragma once
#include <limits>

#include "grain/geo/principal_space.h"

namespace grain::geo {

constexpr double kReductionCurveA = 0.385;

struct SmallStrainParameters {
  double r_0 = 1;
  double gamma_07 = 0;
};

struct SmallStrainHistory {
  Stress4 H = Stress4::Zero();
  double G_m = std::numeric_limits<double>::infinity();
};

double reduction_curve(double r_0, double gamma_r, double gamma);
double reduction_tangent(double r_0, double gamma_r, double gamma);

struct SmallStrainStep {
  double stiffness = 1;
  double G_m = 1;
  double gamma_hist = 0;
  SmallStrainHistory end;
};

SmallStrainStep small_strain_step(const SmallStrainParameters& p, const SmallStrainHistory& h, const Strain4& d_eps);

}
