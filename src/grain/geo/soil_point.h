#pragma once
#include <memory>
#include <optional>

#include "grain/geo/anisotropic_elasticity.h"
#include "grain/geo/barcelona.h"
#include "grain/geo/casm.h"
#include "grain/geo/concrete.h"
#include "grain/geo/hardening_soil.h"
#include "grain/geo/hoek_brown.h"
#include "grain/geo/hypoplasticity.h"
#include "grain/geo/jointed_rock.h"
#include "grain/geo/modified_cam_clay.h"
#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/ngi_adp.h"
#include "grain/geo/norsand.h"
#include "grain/geo/pm4sand.h"
#include "grain/geo/project.h"
#include "grain/geo/rock_creep.h"
#include "grain/geo/sanisand_ms.h"
#include "grain/geo/viscoelastic.h"
#include "grain/geo/sekiguchi_ohta.h"
#include "grain/geo/shansep.h"
#include "grain/geo/soft_soil.h"
#include "grain/geo/swelling.h"
#include "grain/geo/user_model.h"

namespace grain::geo {

struct CamClayModel {
  ModifiedCamClayParameters p;
  double e0 = 0;
};

double critical_state_sine(double M);

struct ConcreteModel {
  ConcreteParameters p;
  double L_eq = 1;
};

struct BarcelonaModel {
  BarcelonaParameters p;
  double e_0 = 0;
  std::optional<double> p_0_star;
};

struct CasmModel {
  CasmParameters p;
  double e_0 = 0;
  std::optional<double> Gamma;
};

struct PointSuction {
  double s = 0;
  double active = 0;
  double slope = 0;
};

using PointSuctions = std::vector<std::vector<PointSuction>>;

struct UnsaturatedState {
  bool started = false;
  double e = 0, s_0 = 0;
  PointSuction suction;
  Stress4 D_s = Stress4::Zero();
};

struct PointModel {
  double E = 0, nu = 0;
  bool plastic = false;
  MohrCoulombParameters strength;
  double water_stiffness = 0;
  std::shared_ptr<const HardeningSoilModel> hardening;
  std::shared_ptr<const SoftSoilModel> soft_soil;
  std::optional<CamClayModel> cam_clay;
  std::optional<HoekBrownParameters> hoek_brown;
  std::optional<Tangent4> anisotropic;
  std::optional<JointedRockParameters> jointed_rock;
  std::optional<NgiAdpParameters> ngi_adp;
  std::optional<SekiguchiOhtaParameters> sekiguchi_ohta;
  std::optional<Pm4SandParameters> pm4sand;
  std::optional<NorSandParameters> norsand;
  std::optional<Ubc3dParameters> ubc3d;
  std::optional<Pm4SiltParameters> pm4silt;
  std::optional<ConcreteModel> concrete;
  std::optional<HypoplasticParameters> hypoplastic;
  std::optional<RockCreep> rock_creep;
  StepTemperature celsius;
  std::shared_ptr<const UserLaw> user;
  UserPoint user_point;
  std::optional<BarcelonaModel> barcelona;
  std::optional<CasmModel> casm;
  std::optional<Swelling> swelling;
  std::optional<Viscoelasticity> viscoelasticity;
  std::optional<SanisandMsParameters> sanisand_ms;
};

struct PointState;
struct PointModelOptions {
  bool ignore_undrained = false;
  double msf = 1;
  bool safety = false;
  const PointState* start = nullptr;
  std::optional<double> element_length;
  int element = 0, point = 0, phase = 0;
  double x = 0;
};

double skeleton_poisson(const SoilMaterial& m);
double skeleton_modulus(const SoilMaterial& m, double y, const PointState& at);

double undrained_poisson(const SoilMaterial& m);
double water_stiffness(const SoilMaterial& m, double y, const PointState& at);
double cohesion_at(const SoilMaterial& m, double y);
double undrained_strength_at(const SoilMaterial& m, double y, const PointState& at);
double modulus_at(const SoilMaterial& m, double y);
bool carries_pore_pressure(const SoilMaterial& m);
bool generates_excess_pressure(const SoilMaterial& m);
bool consolidates(const SoilMaterial& m, const Phase& phase);
HardeningSoilParameters hardening_parameters(const SoilMaterial& m, double y);
std::shared_ptr<const HardeningSoilModel> calibrated_hardening(const HardeningSoilParameters& p);
HardeningState initial_hardening(const HardeningSoilModel& m, const Stress4& sigma, const Stress4& preconsolidation);
SoftSoilParameters soft_soil_parameters(const SoilMaterial& m, double y);
bool is_creeping(const SoilMaterial& m);
bool is_concrete(const SoilMaterial& m);
bool is_user_defined(const SoilMaterial& m);
bool follows_time(const SoilMaterial& m);
std::shared_ptr<const SoftSoilModel> calibrated_soft_soil(const SoftSoilParameters& p);
double initial_cap_pressure(const SoftSoilModel& m, const Stress4& sigma, const Stress4& preconsolidation);

CamClayModel cam_clay_model(const SoilMaterial& m);
double cam_clay_void_ratio(const CamClayModel& m, const HardeningState& k);
double initial_cam_clay_pressure(const CamClayModel& m, const Stress4& sigma, const Stress4& preconsolidation);

double initial_casm_pressure(const CasmModel& m, const Stress4& sigma, const Stress4& preconsolidation);

SekiguchiOhtaParameters sekiguchi_ohta_parameters(const SoilMaterial& m);
double initial_sekiguchi_ohta_pressure(const SekiguchiOhtaParameters& p, const Stress4& sigma,
                                       const Stress4& preconsolidation);

HoekBrownParameters hoek_brown_parameters(const SoilMaterial& m);
bool starts_from_stress_in_place(const SoilMaterial& m);
bool plane_strain_only(const SoilMaterial& m);
std::string sand_law_name(const SoilMaterial& m);
std::string sand_law_soil(const SoilMaterial& m);
std::string the_sand_law(const SoilMaterial& m);
std::optional<AnisotropicElasticity> anisotropic_elasticity(const SoilMaterial& m);
JointedRockParameters jointed_rock_parameters(const SoilMaterial& m, double msf = 1);
NgiAdpParameters ngi_adp_parameters_of(const SoilMaterial& m, double s_u, double msf = 1);
NgiAdpParameters ngi_adp_parameters(const SoilMaterial& m, double y, double msf = 1);
double point_shear_strength(const PointModel& pm, const Stress4& sigma, double gamma_p = 0);
bool has_shear_hardening(const SoilMaterial& m);
bool has_preconsolidation(const SoilMaterial& m);
PointModel point_model(const SoilMaterial& m, double y, const PointModelOptions& options);

struct PointState {
  Stress4 sigma = Stress4::Zero();
  Tangent4 D = Tangent4::Zero();
  PlasticStatus status = PlasticStatus::Elastic;
  double p_excess = 0;
  std::optional<double> p_water;
  double saturation = 1;
  HardeningState hardening;
  double stiffness_ratio = 1;
  ConsolidationHistory consolidation;
  Pm4SandState pm4sand;
  NorSandState norsand;
  Ubc3dState ubc3d;
  Pm4SiltState pm4silt;
  ConcreteState concrete;
  double volumetric_strain = 0;
  double creep_strain = 0;
  UserState user;
  HypoplasticState hypoplastic;
  UnsaturatedState barcelona;
  SwellingState swelling;
  ViscoelasticState viscoelastic;
  SanisandMsState sanisand_ms;
};

std::vector<double> user_state_variables(const PointModel& pm, const PointState& state);

Tangent4 elastic_tangent(const PointModel& pm, const PointState& state);

Tangent4 vibration_tangent(const PointModel& pm, const PointState& state);

PointState update_point(const PointModel& pm, const PointState& committed, const Strain4& d_eps, double dt = 0, int iteration = 1,
                        const PointSuction* suction = nullptr);

bool is_barcelona(const SoilMaterial& m);
bool is_casm(const SoilMaterial& m);
double wetting_overshoot(const PointState& before, double p_w);
void count_suction(const SoilMaterial& m, double active, PointState& point);
void start_barcelona(const PointModel& pm, PointSuction suction, const Stress4& preconsolidation, PointState& point);

double deviatoric_stress(const PointState& point);
bool creeps_as_rock(const PointModel& pm);
double creep_error(const PointModel& pm, const PointState& before, const PointState& after, double dt);
double swelling_error_ratio(const PointModel& pm, const PointState& before, const PointState& after, double dt);

}
