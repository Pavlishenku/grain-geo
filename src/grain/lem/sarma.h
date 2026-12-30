#pragma once
#include <optional>
#include <vector>

#include "grain/lem/equilibrium.h"
#include "grain/lem/sliced_mass.h"

namespace grain::lem {

struct SarmaSide {
  Point2 bottom, top;
  double C = 0, T = 0, P = 0;
};

struct SarmaMass {
  CanonicalMass mass;
  std::vector<double> weight;
  std::vector<SarmaSide> sides;
};

struct SarmaState {
  double factor = kNotComputed, critical_acceleration = kNotComputed;
  std::vector<double> N, S, E, X;
  int iterations = 0;
};

SlicedMass inclined_blocks(const PreparedSlope& slope, const SlipSurface& surface);

SarmaMass sarma_mass(const PreparedSlope& slope, const SlicedMass& sliced, const std::vector<BaseStrength>& strength,
                     Direction direction, const std::vector<double>& side_angles);

SarmaState solve_sarma(const SarmaMass& mass, double k_h, const AnalysisOptions& options);

}
