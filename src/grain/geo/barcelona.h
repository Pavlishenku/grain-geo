#pragma once
#include <optional>

#include "grain/geo/principal_space.h"

namespace grain::geo {

struct BarcelonaParameters {
  enum class Stress { Bishop, Net };
  Stress stress = Stress::Bishop;
  double lambda_0 = 0, kappa = 0;
  double G = 0;
  double nu = 0.3;
  double M = 0;
  double r = 1;
  double beta = 0;
  double p_c = 0;
  double k = 0;
  double kappa_s = 0;
  double p_atm = 100e3;
  std::optional<double> alpha;
  struct SuctionIncrease {
    double lambda_s = 0;
    double s_0 = 0;
  };
  std::optional<SuctionIncrease> suction_increase;
};

void validate_barcelona(const BarcelonaParameters& p);

double barcelona_compressibility(const BarcelonaParameters& p, double s);
double barcelona_flow_coefficient(const BarcelonaParameters& p);
double barcelona_yield_pressure(const BarcelonaParameters& p, double p_0_star, double s);
double barcelona_saturated_pressure(const BarcelonaParameters& p, double p_0, double s);
double barcelona_equivalent_pressure(const BarcelonaParameters& p, const Stress4& sigma, double s);

struct BarcelonaModuli {
  double K = 0, G = 0;
};
BarcelonaModuli barcelona_moduli(const BarcelonaParameters& p, const Stress4& sigma, double e);

struct BarcelonaState {
  double p_0 = 0;
  double s_0 = 0;
  double e = 0;
};

enum class BarcelonaStatus { Elastic, LoadingCollapse, SuctionIncrease, Both };

struct BarcelonaUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  Stress4 D_s = Stress4::Zero();
  BarcelonaState state;
  BarcelonaStatus status = BarcelonaStatus::Elastic;
};

BarcelonaUpdate barcelona_update(const BarcelonaParameters& p, const Stress4& sigma_n, const BarcelonaState& start,
                                 double s_n, double s, const Strain4& d_eps);

}
