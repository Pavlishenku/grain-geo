#pragma once
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace grain {

struct BoundedParameter {
  double start = 0;
  double lower = -std::numeric_limits<double>::infinity();
  double upper = std::numeric_limits<double>::infinity();
};

using Residuals = std::function<std::optional<Eigen::VectorXd>(const Eigen::VectorXd& x)>;

struct GlobalSearch {
  int population = 0;
  int generations = 100;
  double weight = 0.7;
  double crossover = 0.9;
  std::uint64_t seed = 1;
};

struct LeastSquaresOptions {
  int iterations = 100;
  double tolerance = 1e-10;
  double difference = 1e-4;
  std::optional<GlobalSearch> global;
  std::function<bool(double share, double cost)> progress;
};

struct LeastSquaresFit {
  Eigen::VectorXd x, residuals;
  double cost = 0;
  std::vector<int> at_bound;
  bool identifiable = false;
  double variance = 0;
  Eigen::VectorXd deviation;
  Eigen::MatrixXd covariance, correlation;
  int iterations = 0, evaluations = 0;
  bool converged = false;
  std::string message;
};

LeastSquaresFit fit_least_squares(const Residuals& residuals, const std::vector<BoundedParameter>& parameters,
                                  const LeastSquaresOptions& options = {});

}
