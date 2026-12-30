#pragma once
#include <cstdint>
#include <vector>

#include "grain/core.h"
#include "grain/distributions.h"

namespace grain {

enum class Sampling { MonteCarlo, LatinHypercube };

MatX correlation_factor(const std::vector<Distribution>& laws, const std::vector<std::vector<double>>& correlation);

MatX normal_draws(Sampling sampling, int draws, const MatX& L, std::uint64_t seed);

struct Moments {
  double mean = 0, standard_deviation = 0;
  int count = 0;
};
Moments moments(const std::vector<double>& values);

double reliability_index(double probability);

struct FailureEstimate {
  double probability = 0;
  double coefficient_of_variation = 0;
  double beta = 0;
};
FailureEstimate failure_estimate(int failures, int draws);

}
