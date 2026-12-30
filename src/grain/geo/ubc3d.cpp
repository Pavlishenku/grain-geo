#include "grain/geo/ubc3d.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace grain::geo {

namespace {

constexpr double kSmallestSubstep = 1e-8;
constexpr int kMostSubsteps = 20000;
constexpr int kCrossingIterations = 50;
constexpr double kSineTolerance = 1e-10;
constexpr double kLargestPressureChange = 0.3;
const Eigen::Vector4d kVolume(1, 1, 1, 0);

double pressure(const Stress4& s) { return (s(0) + s(1) + s(2)) / 3; }
double attraction(const Ubc3dParameters& par) { return par.c / std::tan(par.phi_p); }

double shear_modulus(const Ubc3dParameters& par, double p) {
  return par.K_G * par.p_A * std::pow(std::max(p, kUbcPressureFloor) / par.p_A, par.n_e);
}
double bulk_modulus(const Ubc3dParameters& par, double p) {
  return par.K_B * par.p_A * std::pow(std::max(p, kUbcPressureFloor) / par.p_A, par.m_e);
}

Tangent4 elasticity(const Ubc3dParameters& par, double p) {
  const double G = shear_modulus(par, p), K = bulk_modulus(par, p);
  Tangent4 D = (K - 2 * G / 3) * kVolume * kVolume.transpose();
  D.diagonal() += Eigen::Vector4d(2 * G, 2 * G, 2 * G, G);
  return D;
}

struct Mobilised {
  double sine = 0;
  Eigen::Vector4d slope = Eigen::Vector4d::Zero();
};
Mobilised mobilised(const Ubc3dParameters& par, const Stress4& s) {
  const double centre = (s(0) + s(1)) / 2, half = (s(0) - s(1)) / 2, radius = std::hypot(half, s(3));
  Eigen::Vector4d turn = Eigen::Vector4d::Zero();
  if (radius > 0) turn << half / (2 * radius), -half / (2 * radius), 0, s(3) / radius;
  const Eigen::Vector4d in_plane(0.5, 0.5, 0, 0), out_of_plane(0, 0, 1, 0);
  double major = centre + radius, minor = centre - radius;
  Eigen::Vector4d d_major = in_plane + turn, d_minor = in_plane - turn;
  if (s(2) > major) {
    major = s(2);
    d_major = out_of_plane;
  } else if (s(2) < minor) {
    minor = s(2);
    d_minor = out_of_plane;
  }
  const double sum = major + minor + 2 * attraction(par);
  Mobilised m;
  m.sine = (major - minor) / sum;
  m.slope = ((d_major - d_minor) - m.sine * (d_major + d_minor)) / sum;
  return m;
}

struct Motion {
  Tangent4 D = Tangent4::Zero();
  Stress4 velocity = Stress4::Zero();
  double loading = 0;
  double multiplier = 0;
  double sine = 0;
};

struct Point {
  const Ubc3dParameters& par;
  Strain4 strain;
  double sin_peak, sin_cv;

  Point(const Ubc3dParameters& p, const Strain4& e)
      : par(p), strain(e), sin_peak(std::sin(p.phi_p)), sin_cv(std::sin(p.phi_cv)) {}

  double hardening(const Ubc3dState& st, double sine, double p) const {
    if (sine >= sin_peak - kSineTolerance) return 0;
    const double K = par.K_Gp * ubc3d_plastic_factor(par, st);
    const double remaining = 1 - par.R_f * sine / sin_peak;
    return 1.5 * K * std::pow(p / par.p_A, par.n_p) * par.p_A / p * remaining * remaining;
  }

  Eigen::Vector4d flow(const Stress4& s, double sine) const {
    const double p = pressure(s), sin_psi = std::min(sine, sin_peak) - sin_cv;
    const Eigen::Vector4d dev = s - p * kVolume;
    const double q = std::sqrt(1.5 * (dev.head<3>().squaredNorm() + 2 * dev(3) * dev(3)));
    const double M = 6 * sin_psi / (3 - sin_psi);
    return 1.5 / q * Eigen::Vector4d(dev(0), dev(1), dev(2), 2 * dev(3)) - M / 3 * kVolume;
  }

  Motion motion(const Stress4& s, const Ubc3dState& st, bool elastic = false) const {
    const double p = std::max(pressure(s), kUbcPressureFloor);
    Motion m;
    m.D = elasticity(par, p);
    const Mobilised mob = mobilised(par, s);
    m.sine = mob.sine;
    const Eigen::RowVector4d normal = mob.slope.transpose() * m.D;
    m.loading = normal.dot(strain);
    if (!elastic && m.loading > 0) {
      const Eigen::Vector4d back = m.D * flow(s, mob.sine);
      const double resistance = hardening(st, mob.sine, p) + mob.slope.dot(back);
      if (!(resistance > 0))
        throw Error("UBC3D-PLM : la contraction plastique dépasse le chargement élastique ; augmentez K_G ou réduisez K_B");
      m.D -= back * normal / resistance;
      m.multiplier = m.loading / resistance;
    }
    m.velocity = m.D * strain;
    if (pressure(s) <= kUbcPressureFloor * (1 + kSineTolerance) && pressure(m.velocity) < 0) {
      m.D -= kVolume * (kVolume.transpose() * m.D) / 3;
      m.velocity = m.D * strain;
    }
    return m;
  }
};

void remember(const Ubc3dParameters& par, double sine, double multiplier, bool dilating, Ubc3dState* st) {
  if (dilating) st->dilation += std::sqrt(1.5) * multiplier;
  if (sine >= std::sin(par.phi_p) - kSineTolerance) st->peak_met = true;
  const double drop = st->rising ? st->sin_turn - sine : sine - st->sin_turn;
  if (drop > kUbcReversalDrop) {
    if (st->rising) ++st->reversals;
    st->rising = !st->rising;
    st->sin_turn = sine;
  } else if (drop < 0) {
    st->sin_turn = sine;
  }
}

Stress4 floored(const Stress4& compression) {
  return pressure(compression) >= kUbcPressureFloor ? compression : Stress4(kUbcPressureFloor * kVolume);
}

void bring_to_peak(const Point& at, Stress4* s) {
  constexpr int kIterations = 20;
  for (int k = 0; k < kIterations; ++k) {
    const Mobilised mob = mobilised(at.par, *s);
    const double excess = mob.sine - at.sin_peak;
    if (excess <= kSineTolerance / 10) return;
    const Eigen::Vector4d back = elasticity(at.par, pressure(*s)) * at.flow(*s, mob.sine);
    *s -= excess / mob.slope.dot(back) * back;
  }
}

Ubc3dStatus status_of(const Ubc3dState& st, const Motion& m, const Stress4& s, double sin_peak) {
  if (pressure(s) <= kUbcPressureFloor * (1 + kSineTolerance)) return Ubc3dStatus::PressureFloor;
  if (m.multiplier <= 0) return Ubc3dStatus::Elastic;
  if (m.sine >= sin_peak - kUbcTolerance) return Ubc3dStatus::Peak;
  return st.reversals < kDensifyingReversals ? Ubc3dStatus::Primary : Ubc3dStatus::Secondary;
}

}

Ubc3dParameters ubc3d_from_blow_count(double N1_60, double phi_cv) {
  if (!(N1_60 > 0)) throw Error("UBC3D-PLM : (N1)60 doit être positif");
  constexpr double kDegree = kPi / 180;
  Ubc3dParameters p;
  p.K_G = 21.7 * 20 * std::cbrt(N1_60);
  p.K_B = 0.7 * p.K_G;
  p.K_Gp = 0.003 * p.K_G * N1_60 * N1_60 + 100;
  p.phi_cv = phi_cv;
  p.phi_p = phi_cv + (N1_60 / 10 + std::max(0.0, (N1_60 - 15) / 5)) * kDegree;
  p.R_f = std::min(1.1 * std::pow(N1_60, -0.15), 0.99);
  p.N1_60 = N1_60;
  return p;
}

void validate_ubc3d(const Ubc3dParameters& p) {
  const auto need = [](bool ok, const char* message) {
    if (!ok) throw Error(std::string("UBC3D-PLM : ") + message);
  };
  const auto exponent = [](double x) { return x >= 0 && x <= 1; };
  need(p.K_G > 0, "le nombre K_G du module de cisaillement élastique doit être positif");
  need(p.K_B >= 2 * p.K_G / 3, "K_B doit être au moins égal à 2/3 K_G (coefficient de Poisson positif)");
  need(p.K_Gp > 0, "le nombre K_Gp du module de cisaillement plastique doit être positif");
  need(exponent(p.m_e) && exponent(p.n_e) && exponent(p.n_p), "les exposants m_e, n_e et n_p doivent être compris dans [0 ; 1]");
  need(p.phi_cv > 0 && p.phi_cv < kPi / 2, "phi_cv doit être compris dans ]0 ; 90°[");
  need(p.phi_p >= p.phi_cv && p.phi_p < kPi / 2, "phi_p doit être compris entre phi_cv et 90°");
  need(p.c >= 0, "la cohésion c doit être positive ou nulle");
  need(p.R_f >= 0 && p.R_f < 1, "le rapport de rupture R_f doit être compris dans [0 ; 1[");
  need(p.p_A > 0, "la pression de référence p_A doit être positive");
  need(p.N1_60 > 0, "(N1)60 doit être positif");
  need(p.f_dens > 0, "le facteur de densification f_dens doit être positif");
  need(p.f_Epost > 0 && p.f_Epost <= 1, "le facteur f_Epost doit être compris dans ]0 ; 1]");
}

double ubc3d_poisson(const Ubc3dParameters& p) { return (3 * p.K_B - 2 * p.K_G) / (6 * p.K_B + 2 * p.K_G); }

double ubc3d_mobilised_sine(const Ubc3dParameters& p, const Stress4& sigma) { return mobilised(p, floored(-sigma)).sine; }

double ubc3d_plastic_factor(const Ubc3dParameters& p, const Ubc3dState& state) {
  if (state.peak_met) return std::max(std::exp(-kUbcDegradationRate * state.dilation), p.f_Epost);
  if (state.reversals < kDensifyingReversals) return 1;
  return (4 + state.reversals / 2.0) * std::clamp(0.1 * p.N1_60, 0.5, 1.0) * p.f_dens;
}

double ubc3d_stress_level(const Ubc3dParameters& p, const Stress4& sigma) {
  return ubc3d_mobilised_sine(p, sigma) / std::sin(p.phi_p);
}

double ubc3d_shear_modulus(const Ubc3dParameters& p, const Stress4& sigma) { return shear_modulus(p, pressure(-sigma)); }
Tangent4 ubc3d_elastic_tangent(const Ubc3dParameters& p, const Stress4& sigma) { return elasticity(p, pressure(-sigma)); }

Ubc3dState ubc3d_initial_state(const Ubc3dParameters& p, const Stress4& sigma) {
  Ubc3dState st;
  st.initialised = true;
  st.sin_turn = std::min(ubc3d_mobilised_sine(p, sigma), std::sin(p.phi_p));
  st.peak_met = st.sin_turn >= std::sin(p.phi_p) - kSineTolerance;
  return st;
}

Ubc3dUpdate ubc3d_update(const Ubc3dParameters& par, const Stress4& sigma_n, const Ubc3dState& state,
                         const Strain4& d_eps) {
  Ubc3dUpdate out;
  out.state = state.initialised ? state : ubc3d_initial_state(par, sigma_n);
  const Point at(par, -d_eps);
  Stress4 s = floored(-sigma_n);
  bring_to_peak(at, &s);
  if (d_eps == Strain4::Zero()) {
    out.sigma = -s;
    out.D = elasticity(par, pressure(s));
    return out;
  }
  double done = 0, size = 1;
  while (1 - done > kSmallestSubstep) {
    if (++out.substeps > kMostSubsteps) throw Error("UBC3D-PLM : l'intégration de la loi ne converge pas ; réduisez le pas");
    size = std::min(size, 1 - done);
    const double p = pressure(s);
    const Motion first = at.motion(s, out.state);
    const bool elastic = !(first.loading > 0);
    const double fall = -pressure(first.velocity) * size, most = kLargestPressureChange * p;
    if (fall > most) size = std::max(size * most / fall, kSmallestSubstep);
    if (p > kUbcPressureFloor && p + size * pressure(first.velocity) < kUbcPressureFloor)
      size = std::max(size * (p - kUbcPressureFloor) / (size * -pressure(first.velocity)), kSmallestSubstep);
    const Motion second = at.motion(s + size * first.velocity, out.state, elastic);
    const double error = size / 2 * (first.velocity - second.velocity).norm() / std::max(p, kUbcPressureFloor);
    const double factor = std::clamp(0.9 * std::sqrt(kUbcTolerance / std::max(error, 1e-16)), 0.1, 2.0);
    if (error > kUbcTolerance && size > kSmallestSubstep) {
      size = std::max(size * factor, kSmallestSubstep);
      continue;
    }
    const auto reached = [&](double x) -> Stress4 { return s + x / 2 * (first.velocity + second.velocity); };
    double advance = size;
    if (elastic && at.motion(reached(size), out.state, true).loading > 0) {
      double low = 0, high = size;
      for (int k = 0; k < kCrossingIterations && high - low > kSmallestSubstep * size; ++k) {
        const double middle = (low + high) / 2;
        (at.motion(reached(middle), out.state, true).loading > 0 ? high : low) = middle;
      }
      advance = high;
    }
    s = reached(advance);
    if (pressure(s) < kUbcPressureFloor) s += (kUbcPressureFloor - pressure(s)) * kVolume;
    if (!elastic) bring_to_peak(at, &s);
    const double sine = mobilised(par, s).sine;
    remember(par, sine, advance / 2 * (first.multiplier + second.multiplier), (first.sine + sine) / 2 > at.sin_cv, &out.state);
    out.D += advance / 2 * (first.D + second.D);
    out.status = status_of(out.state, first, s, at.sin_peak);
    done += advance;
    size = advance < size ? size - advance : size * factor;
    size = std::max(size, kSmallestSubstep);
  }
  out.sigma = -s;
  return out;
}

}
