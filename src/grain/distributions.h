#pragma once
#include <string>

namespace grain {

struct Distribution {
  enum class Law { Normal, Lognormal, Uniform, Beta };
  Law law = Law::Normal;
  double mean = 0, standard_deviation = 0;
  double minimum = 0, maximum = 0;
};

void validate_distribution(const Distribution& d, const std::string& who);

double normal_cdf(double z);
double normal_quantile(double p);
double quantile(const Distribution& d, double p);
double from_normal(const Distribution& d, double z);

double nataf_correlation(const Distribution& a, const Distribution& b, double correlation);

}
