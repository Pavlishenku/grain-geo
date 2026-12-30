#pragma once
#include <optional>

#include "grain/geo/principal_space.h"

namespace grain::geo {

inline constexpr double kCasmVertex = 1e-2;

struct CasmParameters {
  enum class Dilatancy { Rowe, Yu };
  double lambda = 0, kappa = 0;
  double nu = 0.3;
  double M = 0;
  double n = 1, r = 2.718281828459045;
  std::optional<double> M_e;
  Dilatancy dilatancy = Dilatancy::Yu;
  std::optional<double> m;
};

enum class CasmStatus { Elastic = 0, Yield = 1, PressureFloor = 2 };

struct CasmUpdate {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  double p_0 = 0;
  double e = 0;
  CasmStatus status = CasmStatus::Elastic;
};

void validate_casm(const CasmParameters& p);

double casm_critical_ratio(const CasmParameters& p, double x);
double casm_flow_constant(const CasmParameters& p);
double casm_dilatancy(const CasmParameters& p, double eta, double M_x);
double casm_equivalent_pressure(const CasmParameters& p, const Stress4& sigma);
double casm_preconsolidation(const CasmParameters& p, double Gamma, const Stress4& sigma, double e);
double casm_modulus(const CasmParameters& p, const Stress4& sigma, double e);
double casm_stress_level(const CasmParameters& p, const Stress4& sigma);

CasmUpdate casm_update(const CasmParameters& p, const Stress4& sigma_n, double p_0_n, double e_n, const Strain4& d_eps);

}
