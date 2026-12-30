#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "grain/lem/distributions.h"
#include "grain/lem/slope.h"
#include "grain/sampling.h"

namespace grain::lem {

struct RandomParameter {
  enum class Quantity {
    Cohesion,
    Friction,
    UnitWeight,
    PoreRatio,
    PhreaticShift,
    SeismicCoefficient
  };
  Quantity quantity = Quantity::Cohesion;
  int material = -1;
  Distribution distribution;
};

struct ReliabilityOptions {
  using Sampling = grain::Sampling;
  AnalysisOptions analysis;
  Sampling sampling = Sampling::LatinHypercube;
  int samples = 1000;
  std::uint64_t seed = 1;
  std::vector<std::vector<double>> correlation;
  int threads = 0;
  std::function<bool(int, int)> on_progress;
};

struct ReliabilityResult {
  std::vector<std::vector<double>> samples;
  std::vector<double> factors;
  double mean = 0, standard_deviation = 0;
  double failure_probability = 0;
  double coefficient_of_variation = 0;
  double beta = 0;
  int failed = 0;
  int bounded = 0;
  bool interrupted = false;
};

ReliabilityResult reliability(const SlopeModel& model, const SlipSurface& surface,
                              const std::vector<RandomParameter>& parameters, const ReliabilityOptions& options = {});

}
