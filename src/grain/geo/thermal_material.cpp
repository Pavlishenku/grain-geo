#include "grain/geo/thermal_material.h"

#include <algorithm>
#include <cmath>

#include "grain/errors.h"

namespace grain::geo {

namespace {

bool positive(double v) { return std::isfinite(v) && v > 0; }

void validate(const FreezingCurve& c, const std::string& who) {
  const auto check = [&](bool ok, const char* what) { require(ok, who + " : " + what); };
  check(std::isfinite(c.impedance) && c.impedance >= 0, "l'impédance Ω de la glace doit être >= 0");
  if (c.kind == FreezingCurve::Kind::Exponential) {
    check(std::isfinite(c.freezing_temperature), "température de gel non finie");
    check(c.residual >= 0 && c.residual < 1, "la fraction d'eau non gelée résiduelle doit être dans [0, 1[");
    check(positive(c.width), "la largeur w de la courbe de gel doit être > 0 [K]");
    return;
  }
  const std::size_t n = c.temperatures.size();
  check(n >= 2 && c.fractions.size() == n, "courbe de gel : au moins deux couples (température, fraction non gelée)");
  for (std::size_t i = 0; i < n; ++i) {
    check(std::isfinite(c.temperatures[i]) && c.fractions[i] >= 0 && c.fractions[i] <= 1,
          "courbe de gel : températures finies et fractions dans [0, 1]");
    if (i > 0)
      check(c.temperatures[i] > c.temperatures[i - 1] && c.fractions[i] >= c.fractions[i - 1],
            "courbe de gel : températures croissantes, fractions non décroissantes");
  }
  check(c.fractions.back() == 1, "courbe de gel : la dernière fraction doit valoir 1 (eau liquide)");
}

}

UnfrozenFraction unfrozen_fraction(const FreezingCurve& c, double T) {
  if (c.kind == FreezingCurve::Kind::Exponential) {
    const double x = (c.freezing_temperature - T) / c.width;
    if (x <= 0) return {};
    const double e = (1 - c.residual) * std::exp(-x * x);
    return {c.residual + e, 2 * x / c.width * e};
  }
  if (T <= c.temperatures.front()) return {c.fractions.front(), 0};
  if (T >= c.temperatures.back()) return {};
  const auto k = static_cast<std::size_t>(std::upper_bound(c.temperatures.begin(), c.temperatures.end(), T) - c.temperatures.begin());
  const double slope = (c.fractions[k] - c.fractions[k - 1]) / (c.temperatures[k] - c.temperatures[k - 1]);
  return {c.fractions[k - 1] + slope * (T - c.temperatures[k - 1]), slope};
}

void validate(const ThermalMaterial& m, const std::string& who) {
  const auto check = [&](bool ok, const char* what) { require(ok, who + " : " + what); };
  check(positive(m.density), "la masse volumique des grains ρ_s doit être > 0 [kg/m3]");
  check(positive(m.specific_heat), "la chaleur massique c_s doit être > 0 [J/kg/K]");
  check(positive(m.conductivity_x) && positive(m.conductivity_y), "la conductivité λ_s doit être > 0 [W/m/K]");
  check(std::isfinite(m.expansion_x) && std::isfinite(m.expansion_y) && std::isfinite(m.expansion_z),
        "dilatation α_s non finie [1/K]");
  if (m.freezing) validate(*m.freezing, who);
}

ThermalState thermal_state(const ThermalMaterial& m, const WaterProperties& water, const IceProperties& ice, double porosity, double S,
                           double T) {
  const UnfrozenFraction u = m.freezing ? unfrozen_fraction(*m.freezing, T) : UnfrozenFraction{};
  const double liquid = porosity * S * u.value, frozen = porosity * S * (1 - u.value), solid = 1 - porosity;
  ThermalState s;
  s.capacity = solid * m.density * m.specific_heat + liquid * water.density_at(T) * water.specific_heat_at(T) +
               frozen * ice.density * ice.specific_heat;
  const double pores = liquid * water.conductivity_at(T) + frozen * ice.conductivity;
  s.conductivity << solid * m.conductivity_x + pores, solid * m.conductivity_y + pores;
  s.ice = S * (1 - u.value), s.ice_slope = -S * u.slope;
  return s;
}

double mobility(const ThermalMaterial& m, const WaterProperties& water, double porosity, double S, double T) {
  double out = water.permeability_factor(T);
  if (m.freezing) out *= std::pow(10, -m.freezing->impedance * porosity * S * (1 - unfrozen_fraction(*m.freezing, T).value));
  return out;
}

ThermalDilation thermal_dilation(const ThermalMaterial& m, const WaterProperties& water, const IceProperties& ice, double porosity,
                                 double S, double T0, double T1) {
  const double dT = T1 - T0;
  ThermalDilation d;
  d.skeleton << m.expansion_x * dT, m.expansion_y * dT, m.expansion_z * dT, 0;
  d.pores = S * (porosity * water.dilation(T0, T1) +
                 (1 - porosity) * (m.expansion_x + m.expansion_y + m.expansion_z) * dT);
  if (!m.freezing) return d;
  const double frozen = S * (unfrozen_fraction(*m.freezing, T0).value - unfrozen_fraction(*m.freezing, T1).value);
  const double swelling = porosity * frozen * (water.density_at(0) / ice.density - 1);
  d.skeleton.head<3>().array() += swelling / 3;
  d.pores += swelling;
  return d;
}

}
