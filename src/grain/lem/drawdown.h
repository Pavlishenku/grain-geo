#pragma once
#include <vector>

#include "grain/lem/slope.h"

namespace grain::lem {

struct DrawdownResult {
  double factor = kNotComputed;
  SlopeResult before, undrained, after;
  std::vector<double> undrained_strength;
  std::vector<bool> drained;
};

double undrained_strength(const SlopeMaterial& material, double sigma_fc, double tau_fc);

DrawdownResult rapid_drawdown(const SlopeModel& before, const geo::PhreaticLevel& after, const SlipSurface& surface,
                              const AnalysisOptions& options = {});

}
