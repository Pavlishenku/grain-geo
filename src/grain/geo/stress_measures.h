#pragma once
#include "grain/geo/soil_point.h"

namespace grain::geo {

struct StressMeasures {
  double s_1 = 0, s_2 = 0, s_3 = 0;
  double direction = 0;
  double p = 0;
  double q = 0;
  double lode = 0;
};
StressMeasures stress_measures(const Stress4& sigma);

struct StrainMeasures {
  double e_1 = 0, e_2 = 0, e_3 = 0;
  double volumetric = 0;
  double deviatoric = 0;
  double shear = 0;
};
StrainMeasures strain_measures(const Strain4& eps);

double relative_shear(const PointModel& pm, const PointState& at);
double relative_shear(const PointModel& pm, const Stress4& sigma);

}
