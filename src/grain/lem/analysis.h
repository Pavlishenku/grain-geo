#pragma once
#include "grain/lem/sliced_mass.h"
#include "grain/lem/strength.h"

namespace grain::lem {

void check_options(const AnalysisOptions& options);

SlopeResult analyse_prepared(const PreparedSlope& slope, const SlipSurface& surface, const AnalysisOptions& options);

struct SlidingMass {
  SlicedMass sliced;
  Direction direction = Direction::Right;
  std::vector<ReinforcementForce> reinforcements;
};
SlidingMass sliding_mass(const PreparedSlope& slope, const SlipSurface& surface, const AnalysisOptions& options,
                         const std::vector<double>& abscissae = {});

std::vector<BaseStrength> base_strengths(const PreparedSlope& slope, const SlicedMass& mass,
                                         const std::vector<double>& effective_stress = {});

SlopeResult analyse_sliding(const PreparedSlope& slope, const SlipSurface& surface, const SlidingMass& mass,
                            const AnalysisOptions& options);

SlopeResult analyse_mass(const PreparedSlope& slope, const SlipSurface& surface, const SlidingMass& mass,
                         const std::vector<BaseStrength>& strength, const AnalysisOptions& options);

}
