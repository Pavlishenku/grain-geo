#pragma once
#include "grain/model.h"

namespace grain {

struct CompositeState {
  double E_ref = 0, nu_ref = 0, rho = 0;
  SectionProps props;
  double zc = 0;
  std::vector<double> E;
};

CompositeState composite_state(const Model& model, Id bar, const std::vector<double>& E_parts);

void lower_composite_bar(Model& w, Id bar, const CompositeState& s);

Model composite_lowered(const Model& model);

}
