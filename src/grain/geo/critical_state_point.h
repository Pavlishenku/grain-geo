#pragma once
#include <algorithm>
#include <cmath>
#include <string>

#include "grain/core.h"
#include "grain/geo/principal_space.h"

namespace grain::geo::critical_state {

using Variables = Eigen::Matrix<double, 6, 1>;
using Rate = Eigen::Matrix<double, 6, 4>;
using Jacobian = Eigen::Matrix<double, 6, 6>;
inline const Eigen::Vector4d kVolume(1, 1, 1, 0);
inline constexpr int kHardeningPressure = 4, kVoid = 5;

inline constexpr double kPressureFloor = 100;
inline constexpr double kSubstepTolerance = 1e-4;
inline constexpr double kTangentTolerance = 1e-2;
inline constexpr double kYieldTolerance = 1e-9;
inline constexpr double kSmallestSubstep = 1e-7;
inline constexpr int kMostSubsteps = 5000;
inline constexpr int kCrossingIterations = 60;
inline constexpr double kSensitivityStep = 1e-6;
inline constexpr double kLargestPressureChange = 0.3;

inline Stress4 stress_of(const Variables& y) { return y.head<4>(); }
inline double pressure(const Variables& y) { return -(y(0) + y(1) + y(2)) / 3; }

inline Stress4 floored(const Stress4& sigma) {
  const double p = -(sigma(0) + sigma(1) + sigma(2)) / 3;
  return p >= kPressureFloor ? sigma : Stress4(-kPressureFloor * kVolume);
}

struct Invariants {
  double p = 0, q = 0, x = 0;
  Eigen::Vector4d dq, dx;
};
Invariants invariants(const Stress4& sigma, double vertex);

Tangent4 isotropic_elasticity(double K, double G);
Rate elastic_rate(const Tangent4& D, double e);

struct Plasticity {
  Rate elastic;
  Eigen::RowVector4d loading;
  Variables back;
  double hardening = 0;
  Rate rate() const { return elastic + back * loading / hardening; }
};

struct Traveller {
  Variables y;
  Rate dy = Rate::Zero();
};

enum class Status { Elastic, Yield, PressureFloor };

struct Outcome {
  Variables y;
  Tangent4 D = Tangent4::Zero();
  Status status = Status::Elastic;
  int substeps = 0;
};

template <class Law>
struct Path {
  const Law& law;
  Strain4 strain;
  bool plastic = false;

  Rate rate(const Variables& y) const {
    if (!plastic) return law.elastic_rate(y);
    const Plasticity k = law.plasticity(y);
    if (!(k.hardening > 0)) throw Error(law.locked());
    return k.rate();
  }
  Variables velocity(const Variables& y) const { return rate(y) * strain; }
  Jacobian gradient(const Variables& y, const Variables& at) const {
    Jacobian J;
    const double stress = std::max(y.head<4>().cwiseAbs().maxCoeff(), kPressureFloor);
    for (int k = 0; k < 6; ++k) {
      const double h = kSensitivityStep * (k < kHardeningPressure ? stress : y(k));
      Variables z = y;
      z(k) += h;
      J.col(k) = (velocity(z) - at) / h;
    }
    return J;
  }
};

inline double local_error(const Variables& a, const Variables& b, const Variables& at) {
  const double p = std::max(pressure(at), kPressureFloor);
  return std::max((a - b).head<4>().norm() / p, std::fabs(a(kHardeningPressure) - b(kHardeningPressure)) / at(kHardeningPressure)) / 2;
}

template <class Law>
double advance(const Path<Law>& path, double size, const Variables& k1, const Variables& k2, const Variables& guess, Traveller* at) {
  const Rate d1 = path.rate(at->y) + path.gradient(at->y, k1) * at->dy;
  const Rate d2 = path.rate(guess) + path.gradient(guess, k2) * (at->dy + size * d1);
  at->y += size / 2 * (k1 + k2);
  at->dy += size / 2 * (d1 + d2);
  return size / 2 * (d1 - d2).template topRows<4>().norm();
}

template <class Law>
void remove_drift(const Law& law, Variables* y) {
  const double f = law.yield_value(*y) * pressure(*y);
  const Plasticity k = law.plasticity(*y);
  if (k.hardening > 0) *y += f / k.hardening * k.back;
}

template <class Law>
void keep_pressure(const Law& law, Traveller* at) {
  const Eigen::Vector4d shift = (kPressureFloor - pressure(at->y)) * kVolume;
  at->y.head<4>() -= shift;
  const Eigen::RowVector4d mean = (at->dy.row(0) + at->dy.row(1) + at->dy.row(2)) / 3;
  for (int k = 0; k < 3; ++k) at->dy.row(k) -= mean;
  const Invariants v = law.invariants(at->y);
  const double most = law.largest_deviator(at->y);
  if (v.q <= most) return;
  at->y.head<4>() = most / v.q * (at->y.head<4>() + v.p * kVolume) - v.p * kVolume;
  at->dy.topRows<4>() *= most / v.q;
}

template <class Law>
Outcome integrate(const Law& law, const Variables& start, const Strain4& d_eps) {
  Traveller at{start};
  Path<Law> path{law, d_eps};
  Outcome out;
  out.D = law.elastic_rate(at.y).template topRows<4>();
  double done = 0, size = 1;
  bool crossed = false;
  while (d_eps != Strain4::Zero() && 1 - done > kSmallestSubstep) {
    if (++out.substeps > kMostSubsteps) throw Error(std::string(law.name()) + " : l'intégration de la loi ne converge pas ; réduisez le pas");
    size = std::min(size, 1 - done);
    const Plasticity here = law.plasticity(at.y);
    const bool open = pressure(at.y) <= kPressureFloor * (1 + kYieldTolerance) &&
                      pressure(law.elastic_rate(at.y) * d_eps) <= 0;
    path.plastic = crossed || (!open && law.yield_value(at.y) >= -kYieldTolerance && here.loading.dot(d_eps) > 0);
    const Variables k1 = path.velocity(at.y);
    const double change = std::fabs(pressure(k1)) * size, most = kLargestPressureChange * pressure(at.y);
    if (change > most && !open) size = std::max(size * most / change, kSmallestSubstep);
    Variables guess = at.y + size * k1;
    if (pressure(guess) < kPressureFloor && size > kSmallestSubstep && !open) {
      size *= std::clamp((pressure(at.y) - kPressureFloor) / (pressure(at.y) - pressure(guess)), kSmallestSubstep, 1.0);
      guess = at.y + size * k1;
    }
    if (pressure(guess) <= kPressureFloor * (1 + kYieldTolerance)) {
      at.dy += size * path.rate(at.y);
      at.y = guess;
      keep_pressure(law, &at);
      out.status = Status::PressureFloor;
      done += size;
      size = 1 - done;
      continue;
    }
    Variables k2 = path.velocity(guess);
    const double error = local_error(size * k1, size * k2, at.y);
    const double factor = std::clamp(0.9 * std::sqrt(kSubstepTolerance / std::max(error, 1e-16)), 0.1, 2.0);
    if (error > kSubstepTolerance && size > kSmallestSubstep) {
      size = std::max(size * factor, kSmallestSubstep);
      continue;
    }
    if (!path.plastic) {
      const auto value = [&](double x) {
        const Variables g = at.y + x * k1;
        return law.yield_value(at.y + x / 2 * (k1 + path.velocity(g)));
      };
      if (value(size) > kYieldTolerance) {
        double low = 0, high = size;
        for (int k = 0; k < kCrossingIterations && high - low > 1e-15 * size; ++k) {
          const double middle = (low + high) / 2;
          (value(middle) > 0 ? high : low) = middle;
        }
        if (low > 0) {
          guess = at.y + low * k1;
          k2 = path.velocity(guess);
          advance(path, low, k1, k2, guess, &at);
        }
        done += low;
        const Plasticity on = law.plasticity(at.y);
        const double approach = on.loading.dot(d_eps);
        if (approach > 0 && on.hardening > 0) {
          Eigen::Matrix<double, 1, 4> df = Eigen::Matrix<double, 1, 4>::Zero();
          for (int k = 0; k < 6; ++k) {
            const double h = kSensitivityStep * (k < kHardeningPressure ? pressure(at.y) : at.y(k));
            Variables z = at.y;
            z(k) += h;
            df += (law.yield_value(z) - law.yield_value(at.y)) * pressure(at.y) / h * at.dy.row(k);
          }
          at.dy += on.back * df / on.hardening;
        }
        crossed = true;
        size = std::max(size - low, kSmallestSubstep);
        const double gap = law.yield_value(at.y);
        if (gap < 0) at.y(kHardeningPressure) *= std::exp(gap / law.hardening_slope(at.y));
        continue;
      }
      advance(path, size, k1, k2, guess, &at);
      out.status = Status::Elastic;
    } else {
      Traveller next = at;
      const double tangent_error = advance(path, size, k1, k2, guess, &next) / here.elastic.template topRows<4>().norm();
      if (tangent_error > kTangentTolerance && size > kSmallestSubstep) {
        size = std::max(size * std::clamp(0.9 * std::sqrt(kTangentTolerance / tangent_error), 0.1, 0.9), kSmallestSubstep);
        continue;
      }
      at = next;
      remove_drift(law, &at.y);
      crossed = false;
      out.status = Status::Yield;
    }
    done += size;
    size *= factor;
  }
  if (!(at.y(kVoid) > 0)) throw Error(std::string(law.name()) + " : l'indice des vides devient négatif");
  out.y = at.y;
  if (out.substeps > 0) out.D = at.dy.topRows<4>();
  return out;
}

}
