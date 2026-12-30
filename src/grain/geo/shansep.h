#pragma once

namespace grain::geo {

struct Shansep {
  double S = 0;
  double m = 0.8;
  double s_u_min = 0;
};

struct ConsolidationHistory {
  double sigma_v = 0, sigma_p = 0;
};

ConsolidationHistory consolidated(const ConsolidationHistory& before, double sigma_v);

double shansep_strength(const Shansep& p, const ConsolidationHistory& h);

void validate_shansep(const Shansep& p);

}
