#pragma once
#include <optional>

#include "grain/geo/principal_space.h"

namespace grain::geo {

struct HoekBrownConstants {
  double m_b = 0, s = 0, a = 0;
  double sigma_t = 0;
};

struct HoekBrownSoftening {
  struct Strength {
    double m_b = 0, s = 0, a = 0;
  };
  double eta_r = 0;
  std::optional<double> GSI;
  std::optional<Strength> strength;
  std::optional<double> psi_max;
  std::optional<double> length;
};

struct HoekBrownParameters {
  double E = 0, nu = 0;
  double sigma_ci = 0;
  double m_i = 0;
  double GSI = 0;
  double D = 0;
  double psi_max = 0;
  double sigma_psi = 0;
  std::optional<HoekBrownSoftening> softening;
};

enum class HoekBrownStatus { Elastic = 0, Failure = 1, TensionApex = 2 };

struct HoekBrownUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  HoekBrownStatus status = HoekBrownStatus::Elastic;
  double eta = 0;
};

void validate_hoek_brown(const HoekBrownParameters& p);

HoekBrownConstants hoek_brown_constants(const HoekBrownParameters& p, double eta = 0);

double hoek_brown_dilatancy(const HoekBrownParameters& p, double eta);

double hoek_diederichs_modulus(double E_i, double GSI, double D);

double mobilised_dilatancy(const HoekBrownParameters& p, const HoekBrownConstants& k, double s_i);

double hoek_brown_yield(const HoekBrownParameters& p, const Stress4& sigma);

double hoek_brown_minor_limit(const HoekBrownParameters& p, double s_major);
double hoek_brown_major_limit(const HoekBrownParameters& p, double s_minor);

HoekBrownUpdate hoek_brown_update(const HoekBrownParameters& p, const Stress4& sigma_n, const Strain4& d_eps,
                                  double eta_n = 0);

}
