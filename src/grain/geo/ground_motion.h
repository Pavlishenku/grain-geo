#pragma once
#include <complex>
#include <optional>
#include <vector>

namespace grain::geo {

using Series = std::vector<double>;

struct IntegratedMotion {
  Series velocity, displacement;
};
IntegratedMotion integrate_motion(const Series& acceleration, double dt);

inline constexpr int kMaxBaselineDegree = 8;
Series baseline_corrected(const Series& acceleration, double dt, int degree);

struct ButterworthFilter {
  int order = 4;
  std::optional<double> low, high;
  bool zero_phase = true;
};
inline constexpr int kMaxButterworthOrder = 10;
Series filtered(const Series& values, double dt, const ButterworthFilter& filter);

Series resampled(const Series& values, double dt, double new_dt);
Series resampled(const Series& times, const Series& values, double new_dt);

struct FourierSpectrum {
  Series frequencies;
  std::vector<std::complex<double>> values;
};
FourierSpectrum fourier_spectrum(const Series& values, double dt);

struct TransferFunction {
  Series frequencies, amplification;
};
inline constexpr double kTransferFloor = 1e-3;
TransferFunction transfer_function(const Series& input, const Series& output, double dt, double floor = kTransferFloor);

struct MotionMeasures {
  double peak_acceleration = 0, peak_velocity = 0, peak_displacement = 0;
  double arias_intensity = 0;
  double start = 0, end = 0;
  Series cumulated;
};
MotionMeasures motion_measures(const Series& acceleration, double dt);

}
