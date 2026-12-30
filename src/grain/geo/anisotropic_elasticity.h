#pragma once
#include <variant>

#include "grain/geo/anisotropy.h"
#include "grain/geo/principal_space.h"

namespace grain::geo {

struct AnisotropicElasticity {
  std::variant<TransverseIsotropy, Orthotropy> law;
  double dip = 0;
};

void validate_anisotropic_elasticity(const AnisotropicElasticity& a);

Tangent4 anisotropic_compliance(const AnisotropicElasticity& a);
Tangent4 anisotropic_stiffness(const AnisotropicElasticity& a);

struct IsotropicElasticity {
  double E = 0, nu = 0;
};
IsotropicElasticity isotropic_equivalent(const AnisotropicElasticity& a);

double anisotropic_k0(const AnisotropicElasticity& a);

}
