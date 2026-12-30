#pragma once
#include "grain/core.h"
#include "grain/geo/principal_space.h"

namespace grain::geo {

using PlaneDeviator = Eigen::Vector2d;

struct PlaneStress {
  double p = 0;
  PlaneDeviator s = PlaneDeviator::Zero();
  PlaneDeviator ratio() const { return s / p; }
};
PlaneStress plane_stress(const Stress4& sigma);
double plane_stress_ratio(const PlaneDeviator& r);

struct Pm4State {
  bool initialised = false;
  double p_min = 0;
  double p_min2 = 0;
  double A_d0 = 0, z_max = 0;
  double C_eps = 0;
  double critical_pressure = 0;
  double stress_ratio_factor = 1;
  double out_of_plane = 0;
  double volumetric_strain = 0;
  PlaneDeviator alpha = PlaneDeviator::Zero();
  PlaneDeviator alpha_in = PlaneDeviator::Zero(), alpha_in_previous = PlaneDeviator::Zero();
  PlaneDeviator alpha_in_min = PlaneDeviator::Zero(), alpha_in_max = PlaneDeviator::Zero();
  PlaneDeviator z = PlaneDeviator::Zero(), z_in = PlaneDeviator::Zero();
  double z_cum = 0, z_peak = 0;
  double p_zp = 0;
  double zp_peak = 0;
};

enum class Pm4Status { Elastic = 0, Plastic = 1, Bounding = 2 };

struct Pm4Update {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  Pm4State state;
  Pm4Status status = Pm4Status::Elastic;
  int substeps = 0;
};

struct Pm4Constants {
  const char* name = "";
  double G_0 = 0, n_G = 0.5;
  double p_A = 101.3e3;
  double nu = 0.3;
  double C_GD = 1;
  double h_0 = 0;
  double C_Kaf = 0;
  double C_DR = 1;
  double c_z = 0;
  double m = 0.01;
  double C_D = 0.1;
  double contraction_bound = 1;
  bool bound_fades = false;
  bool loose_rotation = true;
  double full_contraction = 8;
};

struct Pm4Surfaces {
  double index = 0;
  double M_b = 0, M_d = 0;
};

class Pm4Law {
 public:
  explicit Pm4Law(const Pm4Constants& constants) : c(constants) {}
  virtual ~Pm4Law() = default;
  virtual Pm4Surfaces surfaces(const Pm4State& st, double p) const = 0;
  virtual double largest_ratio(const Pm4Surfaces& at) const = 0;
  virtual double contraction_divider(const Pm4Surfaces& at, double b) const = 0;
  virtual double least_fabric_factor(const Pm4State& st) const = 0;
  virtual Pm4State initial_state(const Stress4& sigma) const = 0;

  const Pm4Constants c;
};

double pm4_stress_ratio_effect(double M_cur, double M_b);
void pm4_start_memory(const PlaneDeviator& alpha, const PlaneDeviator& alpha_in, double p_0, Pm4State* st);

Pm4Update pm4_update(const Pm4Law& law, const Stress4& sigma_n, const Pm4State& state, const Strain4& d_eps);
Tangent4 pm4_elastic_tangent(const Pm4Law& law, const Stress4& sigma, const Pm4State& state);
double pm4_shear_modulus(const Pm4Law& law, const Stress4& sigma, const Pm4State& state);

}
