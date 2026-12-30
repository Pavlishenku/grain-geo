#include "grain/geo/liquefaction.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"
#include "grain/geo/initial_stress.h"
#include "grain/geo/soil_point.h"
#include "grain/geo/soil_validation.h"

namespace grain::geo {

namespace {

constexpr const char* kWho = "résistance à la liquéfaction : ";
constexpr double kStrainStep = 1e-4;
constexpr double kReversalTolerance = 1e-6;
constexpr int kReversalIterations = 60;
constexpr double kFirstReversal = 0.25;
constexpr double kLargestStrain = 0.2;
constexpr double kReferenceCycles = 15;
constexpr double kLargestBlowCount = 37.5;
constexpr double kDensityOfBlowCount = 46, kModulusOfBlowCount = 167, kModulusOffset = 2.5;
constexpr double kResistanceTolerance = 1e-3;
constexpr double kSmallestRate = 1e-3, kLargestRate = 1e2;
constexpr double kSmallestFactor = 1e-2, kLargestFactor = 1e2;
constexpr double kResistanceJump = 0.02;
constexpr double kFirstCycles = 0.5;

void require(bool ok, const std::string& message) {
  if (!ok) throw Error(kWho + message);
}

void validate(const SoilMaterial& m, const LiquefactionTest& t) {
  validate_soil_material(m, kWho + ("matériau (" + m.name + ")"));
  require_user_library(m, kWho + ("matériau (" + m.name + ")"));
  require(m.model != SoilMaterial::Model::LinearElastic, "un sol élastique linéaire n'atteint aucun critère");
  require(carries_pore_pressure(m), "le matériau est en contraintes totales ou non poreux");
  require(!is_concrete(m), "un béton ne se liquéfie pas");
  require(!follows_time(m), "la loi flue, l'essai n'a pas de durée");
  require(t.vertical_pressure > 0 && std::isfinite(t.vertical_pressure), "la contrainte verticale doit être positive");
  require(!t.K0 || *t.K0 > 0, "K0 doit être positif");
  require(std::isfinite(t.static_shear), "cisaillement statique non fini");
  require(t.pressure_ratio > 0 && t.pressure_ratio < 1, "le rapport r_u doit être compris dans ]0 ; 1[");
  require(t.shear_strain > 0 && t.shear_strain < kLargestStrain, "la distorsion doit être comprise dans ]0 ; 0,2[");
  require(t.most_cycles >= 1, "au moins un cycle");
}

class Sample {
 public:
  Sample(const SoilMaterial& m, const LiquefactionTest& t) : sigma_vc_(t.vertical_pressure) {
    const double h = -(t.K0 ? *t.K0 : k0_coefficient(m)) * sigma_vc_;
    point_.sigma << h, -sigma_vc_, h, t.static_shear * sigma_vc_;
    PointModelOptions o;
    o.ignore_undrained = true;
    o.start = &point_;
    model_ = point_model(m, m.y_ref, o);
    point_.hardening = initial_history(model_, point_.sigma, Stress4::Zero());
  }
  double shear() const { return point_.sigma(3) / sigma_vc_; }
  double pressure_ratio() const { return 1 + point_.sigma(1) / sigma_vc_; }
  double strain() const { return gamma_; }

  bool advance(double step, double target, double sign) {
    PointState next = moved(step);
    const auto beyond = [&](const PointState& s) { return sign * (s.sigma(3) / sigma_vc_ - target); };
    const bool reached = beyond(next) >= 0;
    if (reached) {
      double low = 0, high = step, f_low = beyond(point_), f_high = beyond(next);
      for (int i = 0; i < kReversalIterations && std::fabs(beyond(next)) > kReversalTolerance; ++i) {
        step = i % 3 == 2 ? (low + high) / 2 : low - f_low * (high - low) / (f_high - f_low);
        next = moved(step);
        const double f = beyond(next);
        if (f >= 0) high = step, f_high = f;
        else low = step, f_low = f;
      }
    }
    point_ = next;
    gamma_ += step;
    return reached;
  }

 private:
  PointState moved(double step) const {
    const PointState next = update_point(model_, point_, Strain4(0, 0, 0, step));
    require(next.sigma.allFinite(), "la loi ne suit pas l'essai");
    return next;
  }
  double sigma_vc_;
  PointModel model_;
  PointState point_;
  double gamma_ = 0;
};

LiquefactionPoint run_test(const SoilMaterial& m, const LiquefactionTest& t, double stress_ratio) {
  require(stress_ratio > 0 && std::isfinite(stress_ratio), "le rapport de contrainte cyclique doit être positif");
  LiquefactionPoint out;
  out.stress_ratio = stress_ratio;
  Sample a(m, t);
  double reversals = 0, sign = 1;
  while (!out.cycles_to_strain || !out.cycles_to_pressure) {
    const bool reversed = a.advance(sign * kStrainStep, t.static_shear + sign * stress_ratio, sign);
    const double along = (sign * (a.shear() - t.static_shear) / stress_ratio + 1) / 2;
    const double cycles = std::max(kFirstReversal + (reversals + along - 1) / 2, 0.0);
    if (cycles > t.most_cycles) break;
    if (!out.cycles_to_pressure && a.pressure_ratio() >= t.pressure_ratio) out.cycles_to_pressure = cycles;
    if (!out.cycles_to_strain && std::fabs(a.strain()) >= t.shear_strain) out.cycles_to_strain = cycles;
    if (std::fabs(a.strain()) >= kLargestStrain) break;
    if (reversed) sign = -sign, ++reversals;
  }
  return out;
}

void tell(const LiquefactionProgress& progress, double share) { require(!progress || progress(share), "calcul interrompu"); }

bool fails_in(double cycles, const SoilMaterial& m, LiquefactionTest test, double stress_ratio) {
  test.most_cycles = std::min(test.most_cycles, static_cast<int>(std::ceil(cycles)));
  const LiquefactionPoint q = run_test(m, test, stress_ratio);
  return q.cycles_to_strain && *q.cycles_to_strain <= cycles;
}

bool liquefies_in(double cycles, const SoilMaterial& m, LiquefactionTest test, double stress_ratio) {
  test.most_cycles = std::min(test.most_cycles, static_cast<int>(std::ceil(cycles)));
  const LiquefactionPoint q = run_test(m, test, stress_ratio);
  return std::min(q.cycles_to_strain.value_or(cycles + 1), q.cycles_to_pressure.value_or(cycles + 1)) <= cycles;
}

double log_bisection(double low, double high, const std::function<bool(double)>& above, const LiquefactionProgress& progress) {
  const double all = std::log(std::log(high / low) / kResistanceTolerance);
  while (high / low > 1 + kResistanceTolerance) {
    tell(progress, 1 - std::log(std::log(high / low) / kResistanceTolerance) / all);
    const double middle = std::sqrt(low * high);
    (above(middle) ? high : low) = middle;
  }
  return std::sqrt(low * high);
}

void require_blow_count(double N) {
  require(N > 0 && N < kLargestBlowCount, "les corrélations valent pour (N1)60cs compris dans ]0 ; 37,5[");
}

SoilMaterial pm4sand_material(const Pm4SandParameters& p) {
  SoilMaterial m;
  m.name = "PM4Sand";
  m.model = SoilMaterial::Model::Pm4Sand;
  m.pm4sand = p;
  return m;
}
SoilMaterial pm4silt_material(const Pm4SiltParameters& p) {
  SoilMaterial m;
  m.name = "PM4Silt";
  m.model = SoilMaterial::Model::Pm4Silt;
  m.pm4silt = p;
  return m;
}
SoilMaterial ubc3d_material(const Ubc3dParameters& p) {
  SoilMaterial m;
  m.name = "UBC3D-PLM";
  m.model = SoilMaterial::Model::Ubc3dPlm;
  m.ubc3d = p;
  return m;
}

template <class Parameters>
double contraction_rate_of(SoilMaterial (*material)(const Parameters&), Parameters p, const LiquefactionTest& test,
                           double stress_ratio, double cycles, const LiquefactionProgress& progress) {
  p.h_p0 = 1;
  validate(material(p), test);
  const auto resists = [&](double h_p0) {
    p.h_p0 = h_p0;
    return !fails_in(cycles, material(p), test, stress_ratio);
  };
  require(cycles > kFirstReversal && cycles < test.most_cycles, "nombre de cycles hors de l'essai");
  require(!resists(kSmallestRate) && resists(kLargestRate), "aucun h_p0 ne donne la résistance demandée");
  return log_bisection(kSmallestRate, kLargestRate, resists, progress);
}

}

std::vector<LiquefactionPoint> liquefaction_curve(const SoilMaterial& m, const LiquefactionTest& test,
                                                  const std::vector<double>& stress_ratios,
                                                  const LiquefactionProgress& progress) {
  validate(m, test);
  require(!stress_ratios.empty(), "aucun rapport de contrainte cyclique");
  std::vector<LiquefactionPoint> out;
  for (const double r : stress_ratios) {
    out.push_back(run_test(m, test, r));
    tell(progress, static_cast<double>(out.size()) / static_cast<double>(stress_ratios.size()));
  }
  return out;
}

double cyclic_resistance(const SoilMaterial& m, const LiquefactionTest& test, double cycles, const LiquefactionProgress& progress) {
  validate(m, test);
  require(cycles > kFirstReversal && cycles <= test.most_cycles, "nombre de cycles hors de l'essai");
  const auto fails = [&](double ratio) { return fails_in(cycles, m, test, ratio); };
  constexpr double kSmallestRatio = 1e-3, kLargestRatio = 10;
  double high = 0.1;
  while (!fails(high)) {
    high *= 2;
    require(high < kLargestRatio, "l'échantillon n'atteint pas la distorsion demandée");
  }
  double low = high / 2;
  while (fails(low)) {
    low /= 2;
    require(low > kSmallestRatio, "l'échantillon n'a pas de résistance cyclique");
  }
  return log_bisection(low, high, fails, progress);
}

double cyclic_resistance_of_blow_count(double N) {
  require_blow_count(N);
  return std::exp(N / 14.1 + std::pow(N / 126, 2) - std::pow(N / 23.6, 3) + std::pow(N / 25.4, 4) - 2.8);
}

double relative_density_of_blow_count(double N) {
  require_blow_count(N);
  return std::sqrt(N / kDensityOfBlowCount);
}

double contraction_rate(Pm4SandParameters p, const LiquefactionTest& test, double stress_ratio, double cycles,
                        const LiquefactionProgress& progress) {
  return contraction_rate_of(pm4sand_material, p, test, stress_ratio, cycles, progress);
}
double contraction_rate(Pm4SiltParameters p, const LiquefactionTest& test, double stress_ratio, double cycles,
                        const LiquefactionProgress& progress) {
  return contraction_rate_of(pm4silt_material, p, test, stress_ratio, cycles, progress);
}

Pm4SandParameters pm4sand_of_blow_count(double N, const LiquefactionTest& test, const Pm4SandParameters& others,
                                        const LiquefactionProgress& progress) {
  Pm4SandParameters p = others;
  p.D_R = relative_density_of_blow_count(N);
  p.G_0 = kModulusOfBlowCount * std::sqrt(N + kModulusOffset);
  p.h_p0 = contraction_rate(p, test, cyclic_resistance_of_blow_count(N), kReferenceCycles, progress);
  return p;
}

double densification_factor(Ubc3dParameters p, const LiquefactionTest& test, double stress_ratio, double cycles,
                            const LiquefactionProgress& progress) {
  p.f_dens = 1;
  validate(ubc3d_material(p), test);
  require(cycles > kFirstReversal && cycles < test.most_cycles, "nombre de cycles hors de l'essai");
  const auto resists = [&](double f_dens, double ratio) {
    p.f_dens = f_dens;
    return !liquefies_in(cycles, ubc3d_material(p), test, ratio);
  };
  require(resists(kLargestFactor, stress_ratio), "aucun f_dens ne donne la résistance demandée");
  require(!resists(kSmallestFactor, stress_ratio),
          "aucun f_dens ne donne la résistance demandée, le sable tient toujours : réduisez f_Epost");
  const double found =
      log_bisection(kSmallestFactor, kLargestFactor, [&](double f) { return resists(f, stress_ratio); }, progress);
  const double above = (1 + kResistanceJump) * stress_ratio;
  require(!resists(found, above) && !liquefies_in(kFirstCycles * cycles, ubc3d_material(p), test, above),
          "la résistance saute par-dessus la valeur demandée quand f_dens varie : réduisez f_Epost");
  return found;
}

}
