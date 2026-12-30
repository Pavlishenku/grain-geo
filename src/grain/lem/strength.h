#pragma once
#include "grain/lem/equilibrium.h"

namespace grain::lem {

struct BaseState {
  Point2 at;
  double u = 0;
  double angle = 0;
  double effective_stress = 0;
};

struct EnvelopePoint {
  double tau = 0, slope = 0;
};

bool nonlinear(const SlopeMaterial& material);

EnvelopePoint envelope_at(const SlopeMaterial& material, double effective_stress);

BaseStrength base_strength(const SlopeMaterial& material, const BaseState& state, double gamma_w);

void validate_strength(const SlopeMaterial& material);

}
