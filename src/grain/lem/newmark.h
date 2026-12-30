#pragma once
#include <vector>

#include "grain/lem/slope.h"

namespace grain::lem {

double critical_acceleration(const SlopeModel& model, const SlipSurface& surface, const AnalysisOptions& options = {});

struct Accelerogram {
  std::vector<double> t, a;
};

struct SlidingHistory {
  double displacement = 0;
  double velocity = 0;
  std::vector<double> displacement_history;
};

SlidingHistory newmark_displacement(const Accelerogram& record, double k_c, double g = 9.81);

}
