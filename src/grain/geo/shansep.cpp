#include "grain/geo/shansep.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"

namespace grain::geo {

ConsolidationHistory consolidated(const ConsolidationHistory& before, double sigma_v) {
  return {sigma_v, std::min(before.sigma_p, sigma_v)};
}

double shansep_strength(const Shansep& p, const ConsolidationHistory& h) {
  if (h.sigma_v >= 0) return p.s_u_min;
  const double OCR = std::max(h.sigma_p / h.sigma_v, 1.0);
  return std::max(-p.S * h.sigma_v * std::pow(OCR, p.m), p.s_u_min);
}

void validate_shansep(const Shansep& p) {
  if (!(p.S > 0 && p.S <= 1)) throw Error("SHANSEP : le rapport de résistance S doit être compris dans ]0 ; 1]");
  if (!(p.m >= 0 && p.m <= 1)) throw Error("SHANSEP : l'exposant m doit être compris dans [0 ; 1]");
  if (!(p.s_u_min > 0 && std::isfinite(p.s_u_min)))
    throw Error("SHANSEP : la résistance minimale s_u,min doit être strictement positive");
}

}
