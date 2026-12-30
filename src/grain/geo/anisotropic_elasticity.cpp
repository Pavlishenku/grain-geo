#include "grain/geo/anisotropic_elasticity.h"

#include <cmath>
#include <initializer_list>

#include "grain/core.h"

namespace grain::geo {

namespace {

void require_valid(bool ok, const char* message) {
  if (!ok) throw Error(message);
}

bool all_positive(std::initializer_list<double> values) {
  for (const double v : values)
    if (!(v > 0) || !std::isfinite(v)) return false;
  return true;
}

Orthotropy orthotropic_form(const TransverseIsotropy& t) {
  return {t.E1, t.E2, t.E1, t.nu2 * t.E1 / t.E2, t.nu1, t.nu2, t.G2};
}
Orthotropy orthotropic_form(const Orthotropy& o) { return o; }

Tangent4 local_compliance(const AnisotropicElasticity& a) {
  const Orthotropy o = std::visit([](const auto& law) { return orthotropic_form(law); }, a.law);
  Tangent4 S = Tangent4::Zero();
  S(0, 0) = 1 / o.E1, S(1, 1) = 1 / o.E2, S(2, 2) = 1 / o.E3;
  S(0, 1) = S(1, 0) = -o.nu12 / o.E1;
  S(0, 2) = S(2, 0) = -o.nu13 / o.E1;
  S(1, 2) = S(2, 1) = -o.nu23 / o.E2;
  S(3, 3) = 1 / o.G12;
  return S;
}

Tangent4 strain_transformation(double dip) {
  const double c = std::cos(dip), s = std::sin(dip);
  Tangent4 T = Tangent4::Zero();
  T.row(0) << c * c, s * s, 0, c * s;
  T.row(1) << s * s, c * c, 0, -c * s;
  T(2, 2) = 1;
  T.row(3) << -2 * c * s, 2 * c * s, 0, c * c - s * s;
  return T;
}

}

void validate_anisotropic_elasticity(const AnisotropicElasticity& a) {
  require_valid(std::isfinite(a.dip), "élasticité anisotrope : pendage non fini");
  if (const auto* t = std::get_if<TransverseIsotropy>(&a.law)) {
    require_valid(all_positive({t->E1, t->E2, t->G2}),
                  "isotropie transverse : les modules E1, E2 et G2 doivent être strictement positifs");
    require_valid(t->nu1 > -1 && t->nu1 < 1, "isotropie transverse : nu1 hors de ]-1, 1[");
    require_valid(t->nu2 * t->nu2 < t->E2 / t->E1 * (1 - t->nu1) / 2,
                  "isotropie transverse : nu2 trop grand, |nu2| < racine de (E2/E1)(1 - nu1)/2 est requis");
    return;
  }
  const auto& o = std::get<Orthotropy>(a.law);
  require_valid(all_positive({o.E1, o.E2, o.E3, o.G12}),
                "orthotropie : les modules E1, E2, E3 et G12 doivent être strictement positifs");
  require_valid(std::isfinite(o.nu12) && std::isfinite(o.nu13) && std::isfinite(o.nu23),
                "orthotropie : coefficient de Poisson non fini");
  const double a12 = -o.nu12 * std::sqrt(o.E2 / o.E1), a13 = -o.nu13 * std::sqrt(o.E3 / o.E1),
               a23 = -o.nu23 * std::sqrt(o.E3 / o.E2);
  const double det = 1 + 2 * a12 * a13 * a23 - a12 * a12 - a13 * a13 - a23 * a23;
  require_valid(std::fabs(a12) < 1 && std::fabs(a13) < 1 && std::fabs(a23) < 1 && det > 0,
                "orthotropie : coefficients de Poisson trop grands (énergie de déformation non définie positive)");
}

Tangent4 anisotropic_compliance(const AnisotropicElasticity& a) {
  const Tangent4 back = strain_transformation(-a.dip);
  return back * local_compliance(a) * back.transpose();
}

Tangent4 anisotropic_stiffness(const AnisotropicElasticity& a) {
  const Tangent4 T = strain_transformation(a.dip);
  const Tangent4 D = T.transpose() * local_compliance(a).inverse() * T;
  return (D + D.transpose()) / 2;
}

IsotropicElasticity isotropic_equivalent(const AnisotropicElasticity& a) {
  const Tangent4 S = local_compliance(a);
  const double extension = S(0, 0) + S(1, 1) + S(2, 2), contraction = -(S(0, 1) + S(0, 2) + S(1, 2));
  return {3 / extension, contraction / extension};
}

double anisotropic_k0(const AnisotropicElasticity& a) {
  const Tangent4 S = anisotropic_compliance(a);
  return (S(2, 1) * S(0, 2) - S(0, 1) * S(2, 2)) / (S(0, 0) * S(2, 2) - S(0, 2) * S(0, 2));
}

}
