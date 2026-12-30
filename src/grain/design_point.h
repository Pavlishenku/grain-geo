#pragma once
#include <functional>
#include <string>
#include <vector>

#include "grain/core.h"

namespace grain {

using LimitStateFunction = std::function<std::vector<double>(const MatX& u)>;

struct DesignPointOptions {
  int iterations = 20;
  double tolerance = 0.01;
  double difference = 0.25;
};

struct DesignPoint {
  VecX u, alpha;
  double beta = 0, failure_probability = 0;
  int iterations = 0, evaluations = 0;
  bool converged = false;
  std::string message;
};

DesignPoint design_point(const LimitStateFunction& g, int variables, const DesignPointOptions& options = {});

}
