#include "grain/geo/ground_motion.h"

#include <algorithm>
#include <cmath>
#include <string>

#include <Eigen/Dense>

#include "grain/core.h"
#include "grain/wind_synthesis.h"

namespace grain::geo {

namespace {

constexpr double kStepRounding = 1e-9;
constexpr double kStartShare = 0.05, kEndShare = 0.95;
constexpr double kPadPeriods = 1.5;

void require_motion(bool ok, const std::string& message) {
  if (!ok) throw Error("mouvement du sol : " + message);
}

void validate(const Series& x, double dt) {
  require_motion(dt > 0 && std::isfinite(dt), "pas de temps <= 0");
  require_motion(x.size() >= 2, "au moins deux valeurs sont attendues");
  require_motion(std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); }), "valeur non finie");
}

double peak(const Series& x) {
  double m = 0;
  for (double v : x) m = std::max(m, std::abs(v));
  return m;
}

struct Section {
  double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
  void apply(Series& x) const {
    double s1 = 0, s2 = 0;
    for (double& v : x) {
      const double in = v;
      v = b0 * in + s1;
      s1 = b1 * in - a1 * v + s2;
      s2 = b2 * in - a2 * v;
    }
  }
};

Section second_order(double B0, double B1, double B2, double A1, double A2) {
  const double d = 1 + A1 + A2;
  return {(B0 + B1 + B2) / d, 2 * (B2 - B0) / d, (B0 - B1 + B2) / d, 2 * (A2 - 1) / d, (1 - A1 + A2) / d};
}
Section first_order(double B0, double B1, double A) {
  const double d = 1 + A;
  return {(B0 + B1) / d, (B1 - B0) / d, 0, (A - 1) / d, 0};
}

std::vector<Section> sections(const ButterworthFilter& f, double dt) {
  using C = std::complex<double>;
  const int N = f.order;
  const double wl = f.low ? std::tan(kPi * *f.low * dt) : 0, wh = f.high ? std::tan(kPi * *f.high * dt) : 0;
  const bool band = f.low && f.high;
  const double width = wh - wl, centre = wl * wh;
  std::vector<Section> out;
  const auto pair_at = [&](C s, double B0, double B1, double B2) {
    out.push_back(second_order(B0, B1, B2, -2 * s.real(), std::norm(s)));
  };
  for (int k = 0; k < N / 2; ++k) {
    const C p = std::polar(1.0, kPi * (2 * k + N + 1) / (2 * N));
    if (band) {
      const C half = p * width / 2.0, root = std::sqrt(half * half - centre);
      for (const C& s : {half + root, half - root}) pair_at(s, 0, width, 0);
    } else if (f.high) {
      pair_at(p * wh, 0, 0, wh * wh);
    } else {
      pair_at(wl / p, 1, 0, 0);
    }
  }
  if (N % 2 == 1) {
    if (band)
      out.push_back(second_order(0, width, 0, width, centre));
    else if (f.high)
      out.push_back(first_order(0, wh, wh));
    else
      out.push_back(first_order(1, 0, wl));
  }
  return out;
}

double slowest_corner(const ButterworthFilter& f) {
  if (f.low && f.high) return std::min(*f.low, (*f.high - *f.low) / 2);
  return f.low ? *f.low : *f.high;
}

std::size_t next_power_of_two(std::size_t n) {
  std::size_t p = 1;
  while (p < n) p *= 2;
  return p;
}

FourierSpectrum spectrum_of(const Series& x, double dt, std::size_t n) {
  std::vector<std::complex<double>> a(x.begin(), x.end());
  a.resize(n);
  fft(a, -1);
  FourierSpectrum s;
  for (std::size_t k = 0; k <= n / 2; ++k) {
    s.frequencies.push_back(double(k) / (double(n) * dt));
    s.values.push_back(a[k] * dt);
  }
  return s;
}

}

IntegratedMotion integrate_motion(const Series& a, double dt) {
  validate(a, dt);
  IntegratedMotion m{Series(a.size(), 0.0), Series(a.size(), 0.0)};
  auto& [v, u] = m;
  for (std::size_t k = 0; k + 1 < a.size(); ++k) {
    v[k + 1] = v[k] + dt * (a[k] + a[k + 1]) / 2;
    u[k + 1] = u[k] + dt * v[k] + dt * dt * (2 * a[k] + a[k + 1]) / 6;
  }
  return m;
}

Series baseline_corrected(const Series& a, double dt, int degree) {
  validate(a, dt);
  require_motion(degree >= 0 && degree <= kMaxBaselineDegree,
                 "degré de la correction de ligne de base attendu entre 0 et " + std::to_string(kMaxBaselineDegree));
  const auto n = static_cast<Eigen::Index>(a.size());
  require_motion(degree + 1 < n - 1, "trop peu de valeurs pour ce degré de correction");
  Eigen::MatrixXd P(n, degree + 1), U(n, degree + 1);
  for (int j = 0; j <= degree; ++j) {
    Series power(a.size());
    for (std::size_t k = 0; k < a.size(); ++k) power[k] = std::pow(double(k) / double(n - 1), j);
    const Series u = integrate_motion(power, dt).displacement;
    U.col(j) = Eigen::Map<const Eigen::VectorXd>(u.data(), n);
    P.col(j) = Eigen::Map<const Eigen::VectorXd>(power.data(), n) / U.col(j).norm();
    U.col(j).normalize();
  }
  const Series u = integrate_motion(a, dt).displacement;
  const Eigen::VectorXd c = U.colPivHouseholderQr().solve(Eigen::Map<const Eigen::VectorXd>(u.data(), n));
  const Eigen::VectorXd corrected = Eigen::Map<const Eigen::VectorXd>(a.data(), n) - P * c;
  return {corrected.data(), corrected.data() + n};
}

Series filtered(const Series& x, double dt, const ButterworthFilter& f) {
  validate(x, dt);
  require_motion(f.order >= 1 && f.order <= kMaxButterworthOrder,
                 "ordre du filtre attendu entre 1 et " + std::to_string(kMaxButterworthOrder));
  require_motion(f.low || f.high, "un filtre demande au moins une fréquence de coupure");
  for (const auto& corner : {f.low, f.high})
    require_motion(!corner || (*corner > 0 && *corner < 0.5 / dt),
                   "fréquence de coupure attendue entre 0 et la fréquence de Nyquist, 1 / (2 dt)");
  require_motion(!f.low || !f.high || *f.low < *f.high, "la coupure basse doit être inférieure à la coupure haute");
  const std::vector<Section> cascade = sections(f, dt);
  Series y = x;
  if (!f.zero_phase) {
    for (const Section& s : cascade) s.apply(y);
    return y;
  }
  y.resize(x.size() + static_cast<std::size_t>(std::ceil(kPadPeriods * f.order / (slowest_corner(f) * dt))), 0.0);
  for (int pass = 0; pass < 2; ++pass) {
    for (const Section& s : cascade) s.apply(y);
    std::reverse(y.begin(), y.end());
  }
  y.resize(x.size());
  return y;
}

Series resampled(const Series& times, const Series& x, double new_dt) {
  require_motion(new_dt > 0 && std::isfinite(new_dt), "pas de temps <= 0");
  require_motion(times.size() >= 2 && times.size() == x.size(), "au moins deux instants, et une valeur par instant, sont attendus");
  for (std::size_t k = 0; k < x.size(); ++k) {
    require_motion(std::isfinite(times[k]) && std::isfinite(x[k]), "valeur non finie");
    require_motion(k == 0 || times[k] > times[k - 1], "instants non strictement croissants");
  }
  const double duration = times.back() - times.front();
  const auto n = static_cast<std::size_t>(std::floor(duration / new_dt * (1 + kStepRounding))) + 1;
  Series y;
  y.reserve(n);
  std::size_t i = 0;
  for (std::size_t k = 0; k < n; ++k) {
    const double t = std::min(times.front() + double(k) * new_dt, times.back());
    while (i + 2 < times.size() && times[i + 1] <= t) ++i;
    const double r = (t - times[i]) / (times[i + 1] - times[i]);
    y.push_back(x[i] + r * (x[i + 1] - x[i]));
  }
  return y;
}

Series resampled(const Series& x, double dt, double new_dt) {
  validate(x, dt);
  Series times(x.size());
  for (std::size_t k = 0; k < x.size(); ++k) times[k] = double(k) * dt;
  return resampled(times, x, new_dt);
}

FourierSpectrum fourier_spectrum(const Series& x, double dt) {
  validate(x, dt);
  return spectrum_of(x, dt, next_power_of_two(x.size()));
}

TransferFunction transfer_function(const Series& in, const Series& out, double dt, double floor) {
  validate(in, dt);
  validate(out, dt);
  require_motion(floor > 0 && floor < 1, "seuil du spectre d'entrée attendu entre 0 et 1");
  const std::size_t n = next_power_of_two(std::max(in.size(), out.size()));
  const FourierSpectrum a = spectrum_of(in, dt, n), b = spectrum_of(out, dt, n);
  double largest = 0;
  for (const auto& v : a.values) largest = std::max(largest, std::abs(v));
  require_motion(largest > 0, "le mouvement d'entrée est nul");
  TransferFunction h;
  for (std::size_t k = 0; k < a.values.size(); ++k) {
    if (std::abs(a.values[k]) <= floor * largest) continue;
    h.frequencies.push_back(a.frequencies[k]);
    h.amplification.push_back(std::abs(b.values[k]) / std::abs(a.values[k]));
  }
  return h;
}

MotionMeasures motion_measures(const Series& a, double dt) {
  const IntegratedMotion m = integrate_motion(a, dt);
  MotionMeasures out;
  out.peak_acceleration = peak(a), out.peak_velocity = peak(m.velocity), out.peak_displacement = peak(m.displacement);
  out.cumulated.assign(a.size(), 0.0);
  for (std::size_t k = 0; k + 1 < a.size(); ++k)
    out.cumulated[k + 1] = out.cumulated[k] + kPi / (2 * grain::kGravity) * dt * (a[k] * a[k] + a[k] * a[k + 1] + a[k + 1] * a[k + 1]) / 3;
  out.arias_intensity = out.cumulated.back();
  if (!(out.arias_intensity > 0)) return out;
  const auto reached = [&](double share) {
    const double level = share * out.arias_intensity;
    const auto at = std::lower_bound(out.cumulated.begin(), out.cumulated.end(), level);
    const auto k = static_cast<std::size_t>(at - out.cumulated.begin());
    return dt * (double(k) - (*at - level) / (*at - out.cumulated[k - 1]));
  };
  out.start = reached(kStartShare), out.end = reached(kEndShare);
  return out;
}

}
