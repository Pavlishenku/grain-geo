#include "grain/geo/pm4_law.h"

#include <algorithm>
#include <cmath>

#include "grain/core.h"

namespace grain::geo {

namespace {

const double kSqrt2 = std::sqrt(2.0);

constexpr double kStressRatioEffect = 0.5;
constexpr double kStressRatioExponent = 4;
constexpr double kFabricModulusEffect = 2;
constexpr double kNoContraction = 2;
constexpr double kStiffnessOffset = 1.0 / 200;
constexpr double kInitialFabricPeak = 1e-5;
constexpr double kInitialFabricPressure = 1.0 / 100;
constexpr double kInitialFabricProduct = 1.0 / 50;

constexpr double kPm4Tolerance = 1e-4;
constexpr double kSmallestSubstep = 1e-6;
constexpr double kLargestPressureChange = 0.1;
constexpr double kPressureCut = 0.9;
constexpr double kLeastTurningDistance = 1e-3;
constexpr double kYieldTolerance = 1e-9;
constexpr int kMostSubsteps = 200000;

double positive(double x) { return std::max(x, 0.0); }
double contraction(const PlaneDeviator& a, const PlaneDeviator& b) { return 2 * a.dot(b); }
double length(const PlaneDeviator& a) { return kSqrt2 * a.norm(); }
double amplitude(const PlaneDeviator& a) { return a.norm(); }

struct PlaneStrain {
  double volumetric = 0;
  PlaneDeviator e = PlaneDeviator::Zero();
  PlaneStrain operator*(double f) const { return {f * volumetric, f * e}; }
};
PlaneStrain plane_strain(const Strain4& d) {
  return {-(d(0) + d(1)), PlaneDeviator(-(d(0) - d(1)) / 2, -d(3) / 2)};
}

struct Moduli {
  double G = 0, K = 0;
};
Moduli elastic_moduli(const Pm4Law& law, const Pm4State& st, const PlaneStress& at, double M_b) {
  const Pm4Constants& c = law.c;
  const double C_SR = std::min(pm4_stress_ratio_effect(plane_stress_ratio(at.ratio()), M_b) / st.stress_ratio_factor, 1.0);
  const double fabric = st.z_cum / st.z_max;
  const double level = at.p / c.p_A;
  const double power = c.n_G == 0.5 ? std::sqrt(level) : std::pow(level, c.n_G);
  const double G = c.G_0 * c.p_A * power * C_SR * (1 + fabric) / (1 + fabric * c.C_GD);
  return {G, 2 * (1 + c.nu) / (3 * (1 - 2 * c.nu)) * G};
}

PlaneDeviator apparent_initial_ratio(const Pm4State& st, const PlaneDeviator& n) {
  PlaneDeviator app;
  for (int k = 0; k < 2; ++k)
    app(k) = n(k) > 0 ? std::min(st.alpha_in(k), positive(st.alpha_in_min(k)))
                      : std::max(st.alpha_in(k), std::min(st.alpha_in_max(k), 0.0));
  return app;
}

double fabric_reversal(const Pm4State& st, double zn, const PlaneDeviator& n) {
  return 1 - std::exp(-2 * std::fabs(contraction(st.z_in, n) - zn) / st.z_max);
}

double plastic_modulus(const Pm4Constants& c, const Pm4State& st, double p, double G, double b,
                       const PlaneDeviator& n) {
  if (!(b > 0)) return 0;
  const double offset = kStiffnessOffset * c.h_0;
  const double apparent = contraction(st.alpha - apparent_initial_ratio(st, n), n);
  const double true_distance = positive(contraction(st.alpha - st.alpha_in, n));
  double denominator = std::exp(positive(apparent)) - 1 + offset;
  if (contraction(st.alpha - st.alpha_in_previous, n) <= 0 && apparent > true_distance)
    denominator = std::max(denominator * true_distance / apparent, offset);
  const double C_zpk1 = st.z_peak / (st.z_cum + st.z_max / 5);
  const double C_zpk2 = std::min(st.z_peak / (st.z_cum + st.z_max / 100), 1.0);
  const double below = positive(st.p_zp - p);
  const double C_pzp2 = below / (below + st.p_min);
  const double shear = 2.5 * true_distance;
  const double C_Ka = 1 + c.C_Kaf / (1 + shear * shear) * C_pzp2 * C_zpk1;
  return G * c.h_0 * std::sqrt(b) / denominator * C_Ka /
         (1 + kFabricModulusEffect * st.z_peak / st.z_max * b * std::sqrt(1 - C_zpk2));
}

double contraction_dilatancy(const Pm4Law& law, const Pm4State& st, double p, double h_p, double zn, double d,
                             const PlaneDeviator& n) {
  const double C_rot2 = 1 - std::min(st.z_peak / (st.z_cum + st.z_max / 100), 1.0);
  const double C_dz = std::max((1 - C_rot2 * kSqrt2 * st.z_peak / st.z_max) * st.z_max / (st.z_max + C_rot2 * st.z_cum),
                               law.least_fabric_factor(st));
  const double A_dc = st.A_d0 * (1 + positive(zn)) / (h_p * C_dz);
  const double C_in = 2 * positive(zn) / (kSqrt2 * st.z_max);
  const double C_pmin2 =
      std::clamp((p - kNoContraction * st.p_min) / ((law.c.full_contraction - kNoContraction) * st.p_min), 0.0, 1.0);
  const double shear = contraction(st.alpha - apparent_initial_ratio(st, n), n) + C_in;
  const double transition = d / (d + law.c.C_D);
  const double bound = law.c.contraction_bound * st.A_d0 * (law.c.bound_fades ? C_pmin2 : 1);
  return std::min(A_dc * shear * shear * C_pmin2, bound) * transition;
}

double dilation_dilatancy(const Pm4Constants& c, const Pm4State& st, double p, double zn, double C_zin1,
                          double d, double d_rot, double to_bounding) {
  const double unfavourable = positive(-zn);
  const double remaining = positive(1 - unfavourable / (kSqrt2 * st.z_peak));
  const double C_pzp = 1 / (1 + std::pow(2.5 * p / st.p_zp, 5));
  const double C_pmin = 1 / (1 + (st.p_min2 / p) * (st.p_min2 / p));
  const double spread = C_zin1 * positive(st.z_cum - st.z_peak) / (3 * st.z_max);
  const double C_zin2 = (1 + spread) / (1 + 3 * spread);
  const double A_d = st.A_d0 * C_zin2 /
                     (st.z_cum * st.z_cum / st.z_max * remaining * remaining * remaining * st.C_eps * st.C_eps * C_pzp *
                          C_pmin * C_zin1 +
                      1);
  const double rotated = A_d * unfavourable / (kSqrt2 * st.z_max) * d_rot / c.C_DR;
  const double plain = A_d * std::min(d, 0.0);
  if (plain < rotated) return plain;
  return plain + (rotated - plain) * positive(to_bounding) / (positive(to_bounding) + 0.01);
}

struct Flow {
  Moduli e;
  double K_p = 0, D = 0;
  double b = 0;
  double bounding = 0;
  bool fabric_grows = false;
  PlaneDeviator n = PlaneDeviator::Zero(), r = PlaneDeviator::Zero();
  double hardening() const { return K_p + 2 * e.G - e.K * D * contraction(n, r); }
};
Flow flow(const Pm4Law& law, const Pm4State& st, const PlaneStress& at) {
  Flow f;
  const Pm4Surfaces m = law.surfaces(st, at.p);
  f.e = elastic_moduli(law, st, at, m.M_b);
  f.r = at.ratio();
  const PlaneDeviator gap = f.r - st.alpha;
  f.n = length(gap) > 0 ? PlaneDeviator(gap / length(gap)) : PlaneDeviator(0, 1 / kSqrt2);
  const double along = contraction(st.alpha, f.n);
  f.bounding = (m.M_b - law.c.m) / kSqrt2;
  f.b = f.bounding - along;
  f.K_p = plastic_modulus(law.c, st, at.p, f.e.G, f.b, f.n);
  const double zn = contraction(st.z, f.n);
  const double C_zin1 = fabric_reversal(st, zn, f.n);
  const bool rotated = m.index <= 0 || law.c.loose_rotation;
  const double C_rot1 = rotated ? 1 + 2 * positive(-zn) / (kSqrt2 * st.z_max) * (1 - C_zin1) : 1;
  const double d = (m.M_d - law.c.m) / kSqrt2 - along, d_rot = (m.M_d / C_rot1 - law.c.m) / kSqrt2 - along;
  f.D = d_rot >= 0 ? contraction_dilatancy(law, st, at.p, law.contraction_divider(m, f.b), zn, d, f.n)
                   : dilation_dilatancy(law.c, st, at.p, zn, C_zin1, d, d_rot, m.M_b - plane_stress_ratio(f.r));
  if (at.p < 2 * st.p_min)
    f.D = std::min(f.D, -3.5 * st.A_d0 * positive(m.M_b - m.M_d) * (2 * st.p_min - at.p) / st.p_min);
  f.fabric_grows = d < 0 && f.D < 0;
  return f;
}

struct Increment {
  double p = 0, z_cum = 0;
  PlaneDeviator s = PlaneDeviator::Zero(), alpha = PlaneDeviator::Zero(), z = PlaneDeviator::Zero();
};
Increment mean(const Increment& a, const Increment& b) {
  return {(a.p + b.p) / 2, (a.z_cum + b.z_cum) / 2, (a.s + b.s) / 2, (a.alpha + b.alpha) / 2, (a.z + b.z) / 2};
}

PlaneDeviator ratio_direction(const Flow& f, const PlaneDeviator& alpha) {
  const PlaneDeviator across = alpha - contraction(alpha, f.n) * f.n;
  return f.n - across / std::max(f.b, kLeastTurningDistance);
}

Increment plastic_increment(const Pm4Law& law, const Pm4State& st, const PlaneStress& at,
                            const PlaneStrain& de) {
  const Flow f = flow(law, st, at);
  const double nr = contraction(f.n, f.r);
  const double loading = 2 * f.e.G * contraction(f.n, de.e) - nr * f.e.K * de.volumetric;
  const double L = positive(loading) / f.hardening();
  Increment d;
  d.p = f.e.K * (de.volumetric - L * f.D);
  d.s = 2 * f.e.G * (de.e - L * f.n);
  if (f.K_p > 0) d.alpha = L * f.K_p / at.p * ratio_direction(f, st.alpha);
  if (f.fabric_grows) {
    d.z = -law.c.c_z / std::max(1.0, st.z_cum / (2 * st.z_max)) * L * (st.z_max * f.n + st.z);
    d.z_cum = amplitude(d.z);
  }
  return d;
}

struct Point {
  PlaneStress stress;
  Pm4State state;
};
Point advanced(const Point& from, const Increment& d, const PlaneStrain& de) {
  Point to = from;
  to.stress.p = std::max(from.stress.p + d.p, from.state.p_min);
  to.stress.s += d.s;
  to.state.alpha += d.alpha;
  to.state.z += d.z;
  to.state.z_cum += d.z_cum;
  to.state.volumetric_strain += de.volumetric;
  return to;
}

void note_reversal(const PlaneDeviator& n, Pm4State* st) {
  if (contraction(st->alpha - st->alpha_in, n) >= 0) return;
  st->alpha_in_previous = st->alpha_in;
  st->alpha_in = st->alpha;
  st->alpha_in_min = st->alpha_in_min.cwiseMin(st->alpha);
  st->alpha_in_max = st->alpha_in_max.cwiseMax(st->alpha);
  st->z_in = st->z;
}

void note_fabric(double p, Pm4State* st) {
  const double size = amplitude(st->z);
  st->z_peak = std::max(st->z_peak, size);
  if (size * p <= st->zp_peak) return;
  st->zp_peak = size * p;
  st->p_zp = p;
}

bool restore_consistency(const Pm4Law& law, Point* at) {
  const double radius = law.c.m / kSqrt2;
  const double limit = law.largest_ratio(law.surfaces(at->state, at->stress.p));
  PlaneDeviator r = at->stress.ratio();
  const bool outside = plane_stress_ratio(r) > limit;
  if (outside) r *= limit / plane_stress_ratio(r);
  at->stress.s = r * at->stress.p;
  const PlaneDeviator gap = r - at->state.alpha;
  if (length(gap) > 0) at->state.alpha = r - radius / length(gap) * gap;
  return outside;
}

double elastic_fraction(const Pm4Law& law, const Point& from, double dp, const PlaneDeviator& ds) {
  const PlaneDeviator A = from.stress.s - from.stress.p * from.state.alpha, B = ds - dp * from.state.alpha;
  const double k = law.c.m * law.c.m / 4;
  const double a = B.squaredNorm() - k * dp * dp;
  const double b = A.dot(B) - k * from.stress.p * dp;
  const double c = A.squaredNorm() - k * from.stress.p * from.stress.p;
  if (!(a > 0)) return 0;
  return std::clamp((-b + std::sqrt(positive(b * b - a * c))) / a, 0.0, 1.0);
}

bool beyond_yield(const Pm4Law& law, const PlaneStress& stress, const PlaneDeviator& alpha) {
  return length(stress.ratio() - alpha) > law.c.m / kSqrt2 + kYieldTolerance;
}

double local_error(const Increment& a, const Increment& b, const Point& at) {
  const double stress = std::max(std::fabs(a.p - b.p), length(a.s - b.s)) / (2 * at.stress.p);
  const double ratio = length(a.alpha - b.alpha) / 2;
  const double fabric = length(a.z - b.z) / (2 * at.state.z_max);
  return std::max({stress, ratio, fabric});
}

Tangent4 tangent(const Pm4Law& law, const Point& at, bool plastic) {
  const Flow f = flow(law, at.state, at.stress);
  const double kz = at.state.out_of_plane;
  const Eigen::Vector4d volumetric(1, 1, 0, 0);
  const Eigen::Vector4d pressure(1, 1, kz, 0);
  const Eigen::Vector4d normal(f.n(0), -f.n(0), 0, f.n(1));
  Tangent4 D = f.e.K * pressure * volumetric.transpose();
  D(0, 0) += f.e.G, D(1, 1) += f.e.G, D(0, 1) -= f.e.G, D(1, 0) -= f.e.G, D(3, 3) += f.e.G;
  if (!plastic) return D;
  const Eigen::Vector4d loading = 2 * f.e.G * normal - contraction(f.n, f.r) * f.e.K * volumetric;
  return D - (2 * f.e.G * normal + f.e.K * f.D * pressure) * loading.transpose() / f.hardening();
}

Point point_at(const Pm4Law& law, const Stress4& sigma, const Pm4State& state) {
  Point at{plane_stress(sigma), state.initialised ? state : law.initial_state(sigma)};
  if (at.stress.p < at.state.p_min) at.stress = {at.state.p_min, at.state.p_min * at.state.alpha};
  return at;
}

Stress4 kernel_stress(const Point& at) {
  const PlaneStress& c = at.stress;
  return -Stress4(c.p + c.s(0), c.p - c.s(0), at.state.out_of_plane * c.p, c.s(1));
}

}

PlaneStress plane_stress(const Stress4& sigma) {
  return {-(sigma(0) + sigma(1)) / 2, PlaneDeviator(-(sigma(0) - sigma(1)) / 2, -sigma(3))};
}
double plane_stress_ratio(const PlaneDeviator& r) { return kSqrt2 * length(r); }

double pm4_stress_ratio_effect(double M_cur, double M_b) {
  return 1 - kStressRatioEffect * std::pow(std::min(M_cur / M_b, 1.0), kStressRatioExponent);
}

void pm4_start_memory(const PlaneDeviator& alpha, const PlaneDeviator& alpha_in, double p_0, Pm4State* st) {
  st->alpha = alpha;
  st->alpha_in = st->alpha_in_previous = st->alpha_in_min = st->alpha_in_max = alpha_in;
  st->z_peak = kInitialFabricPeak * st->z_max;
  st->p_zp = kInitialFabricPressure * p_0;
  st->zp_peak = kInitialFabricProduct * st->z_max * p_0;
}

double pm4_shear_modulus(const Pm4Law& law, const Stress4& sigma, const Pm4State& state) {
  const Point at = point_at(law, sigma, state);
  return elastic_moduli(law, at.state, at.stress, law.surfaces(at.state, at.stress.p).M_b).G;
}

Tangent4 pm4_elastic_tangent(const Pm4Law& law, const Stress4& sigma, const Pm4State& state) {
  return tangent(law, point_at(law, sigma, state), false);
}

Pm4Update pm4_update(const Pm4Law& law, const Stress4& sigma_n, const Pm4State& state, const Strain4& d_eps) {
  Point at = point_at(law, sigma_n, state);
  Pm4Update out;
  const PlaneStrain total = plane_strain(d_eps);
  double done = 0, size = 1;
  bool plastic = false;
  bool on_yield = false;
  while (1 - done > kYieldTolerance) {
    if (++out.substeps > kMostSubsteps) throw Error(std::string(law.c.name) + " : l'intégration de la loi ne converge pas ; réduisez le pas");
    size = std::min(size, 1 - done);
    const PlaneStrain de = total * size;
    const Moduli e = elastic_moduli(law, at.state, at.stress, law.surfaces(at.state, at.stress.p).M_b);
    const double dp = e.K * de.volumetric;
    const PlaneDeviator ds = 2 * e.G * de.e;
    if (std::fabs(dp) > kLargestPressureChange * at.stress.p && size > kSmallestSubstep) {
      size = std::max(size * kPressureCut * kLargestPressureChange * at.stress.p / std::fabs(dp), kSmallestSubstep);
      continue;
    }
    const PlaneStress trial{std::max(at.stress.p + dp, at.state.p_min), at.stress.s + ds};
    if (!beyond_yield(law, trial, at.state.alpha)) {
      at.stress = trial;
      at.state.volumetric_strain += de.volumetric;
      plastic = on_yield = false;
      done += size;
      size *= 2;
      continue;
    }
    const double elastic = on_yield ? 0 : elastic_fraction(law, at, dp, ds);
    on_yield = true;
    if (elastic > kYieldTolerance) {
      at.stress.p = std::max(at.stress.p + elastic * dp, at.state.p_min);
      at.stress.s += elastic * ds;
      at.state.volumetric_strain += elastic * de.volumetric;
      done += elastic * size;
      size *= 1 - elastic;
      continue;
    }
    note_reversal(flow(law, at.state, at.stress).n, &at.state);
    const Increment first = plastic_increment(law, at.state, at.stress, de);
    const Point guess = advanced(at, first, de);
    const Increment second = plastic_increment(law, guess.state, guess.stress, de);
    const double error = local_error(first, second, at);
    const double factor = std::clamp(0.9 * std::sqrt(kPm4Tolerance / std::max(error, 1e-16)), 0.1, 2.0);
    if (error > kPm4Tolerance && size > kSmallestSubstep) {
      size = std::max(size * factor, kSmallestSubstep);
      continue;
    }
    at = advanced(at, mean(first, second), de);
    note_fabric(at.stress.p, &at.state);
    if (restore_consistency(law, &at)) out.status = Pm4Status::Bounding;
    else out.status = Pm4Status::Plastic;
    plastic = true;
    on_yield = false;
    done += size;
    size *= factor;
  }
  out.sigma = kernel_stress(at);
  out.state = at.state;
  out.D = tangent(law, at, plastic);
  if (!plastic) out.status = Pm4Status::Elastic;
  return out;
}

}
