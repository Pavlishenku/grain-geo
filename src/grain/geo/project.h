#pragma once
#include <array>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "anisotropy.h"
#include "dynamic_control.h"
#include "flow_conditions.h"
#include "heat_conditions.h"
#include "hydraulic.h"
#include "barcelona.h"
#include "calculation_journal.h"
#include "casm.h"
#include "hypoplasticity.h"
#include "hoek_brown.h"
#include "point.h"
#include "rock_creep.h"
#include "swelling.h"
#include "viscoelastic.h"
#include "norsand.h"
#include "sanisand_ms.h"
#include "ubc3d.h"
#include "pm4sand.h"
#include "pm4silt.h"
#include "concrete.h"
#include "user_model.h"
#include "shansep.h"
#include "structures.h"
#include "thermal_material.h"
#include "water_properties.h"

namespace grain::geo {

struct SoilMaterial {
  std::string name;
  enum class Model { LinearElastic, MohrCoulomb, HardeningSoil, SoftSoil, ModifiedCamClay, HoekBrown, JointedRock, NgiAdp, SekiguchiOhta, Pm4Sand, NorSand, Ubc3dPlm, Pm4Silt, Concrete, UserDefined, Hypoplastic, Barcelona, Casm, SanisandMs };
  Model model = Model::MohrCoulomb;
  double gamma_unsat = 18e3, gamma_sat = 20e3;
  double E = 20e6, nu = 0.3;
  double c = 1e3, phi = 30.0, psi = 0.0;
  double tensile_strength = 0;
  std::optional<double> K0;
  enum class Drainage { Drained, UndrainedA, UndrainedB, UndrainedC, NonPorous };
  Drainage drainage = Drainage::Drained;
  double nu_u = 0.495;
  double E_u = 0;
  double c_inc = 0, y_ref = 0;
  double OCR = 1, POP = 0;
  std::optional<double> K0_z;
  double E_inc = 0;
  std::optional<double> skempton_B;
  double k_x = 0, k_y = 0;
  HydraulicModel hydraulic;
  double porosity = 0.3;
  struct HardeningSoil {
    double E50_ref = 0, Eoed_ref = 0, Eur_ref = 0;
    double m = 0.5, nu_ur = 0.2, p_ref = 100e3;
    std::optional<double> K0_nc;
    double R_f = 0.9;
    double e_init = 0, e_max = std::numeric_limits<double>::infinity();
    struct SmallStrain {
      double G0_ref = 0, gamma_07 = 0;
    };
    std::optional<SmallStrain> small_strain;
  };
  HardeningSoil hardening;
  struct SoftSoil {
    struct Creep {
      double mu_star = 0, tau = 86400;
    };
    double lambda_star = 0, kappa_star = 0, nu_ur = 0.15;
    std::optional<double> K0_nc;
    std::optional<Creep> creep;
  };
  SoftSoil soft_soil;
  struct ModifiedCamClay {
    double lambda = 0, kappa = 0, M = 0, e0 = 0;
  };
  ModifiedCamClay modified_cam_clay;
  struct HoekBrown {
    double sigma_ci = 0, m_i = 0, GSI = 0, D = 0, psi_max = 0, sigma_psi = 0;
    std::optional<HoekBrownSoftening> softening;
  };
  HoekBrown hoek_brown;
  struct Anisotropy {
    std::variant<TransverseIsotropy, Orthotropy> law;
    double dip = 0;
  };
  std::optional<Anisotropy> anisotropy;
  struct JointedRock {
    struct Joint {
      double dip = 0, c = 0, phi = 0, psi = 0;
      std::optional<double> tensile_strength;
    };
    struct Matrix {
      double c = 0, phi = 0, psi = 0;
      std::optional<double> tensile_strength;
    };
    TransverseIsotropy rock;
    std::vector<Joint> joints;
    std::optional<Matrix> matrix;
  };
  JointedRock jointed_rock;
  struct NgiAdp {
    double shear_modulus_ratio = 0;
    double gamma_f_compression = 0, gamma_f_extension = 0, gamma_f_simple_shear = 0;
    double passive_ratio = 0, simple_shear_ratio = 0, compression_ratio = 0.99;
    double mobilisation = 0.7;
  };
  NgiAdp ngi_adp;
  struct SekiguchiOhta {
    struct Viscosity {
      double alpha_star = 0, reference_rate = 0;
    };
    double lambda_star = 0, kappa_star = 0, nu_ur = 0.15, M = 0;
    std::optional<double> K0_nc;
    std::optional<Viscosity> viscosity;
  };
  SekiguchiOhta sekiguchi_ohta;
  Pm4SandParameters pm4sand;
  NorSandParameters norsand;
  Ubc3dParameters ubc3d;
  Pm4SiltParameters pm4silt;
  std::optional<Shansep> shansep;
  RayleighDamping rayleigh;
  std::optional<ThermalMaterial> thermal;
  ConcreteParameters concrete;
  std::optional<double> c_k;
  std::optional<RockCreep> rock_creep;
  UserModel user;
  HypoplasticParameters hypoplastic;
  struct Barcelona {
    BarcelonaParameters law;
    double e_0 = 0;
    std::optional<double> p_0_star;
  };
  Barcelona barcelona;
  struct Casm {
    CasmParameters law;
    double e_0 = 0;
    std::optional<double> Gamma;
  };
  Casm casm;
  std::optional<Swelling> swelling;
  std::optional<Viscoelasticity> viscoelasticity;
  SanisandMsParameters sanisand_ms;
};

enum class ElementType { T6, T15 };

struct Mesh {
  std::vector<Point2> nodes;
  std::vector<std::vector<int>> elements;
  std::vector<int> element_cluster;
  int cluster_count = 0;
  ElementType element_type = ElementType::T6;
  struct LineEdge {
    int line = -1;
    std::vector<int> nodes, left, right;
    bool curved = false;
  };
  std::vector<LineEdge> line_edges;
  std::vector<int> point_nodes;
};

int node_count(ElementType type);

Mesh mesh_layered_rectangle(double x0, double x1, double y_bottom, double y_top,
                            const std::vector<double>& layer_boundaries, const std::vector<double>& vertical_cuts,
                            double h);

struct PhreaticLevel {
  std::vector<Point2> points;
};

enum class LoadCategory { PermanentUnfavourable, PermanentFavourable, VariableUnfavourable, VariableFavourable, Accidental };

struct LineLoad {
  Point2 a, b;
  double qx = 0, qy = 0;
  std::optional<double> qx_b, qy_b;
  enum class Frame { Global, Local };
  Frame frame = Frame::Global;
  double qx_inc = 0, qy_inc = 0, y_ref = 0;
  double arc_angle = 0;
  LoadCategory category = LoadCategory::PermanentUnfavourable;
};

struct PointLoad {
  int point = -1;
  double Fx = 0, Fy = 0;
  LoadCategory category = LoadCategory::PermanentUnfavourable;
};

struct PhaseControl {
  std::optional<int> max_steps, max_iterations;
  std::optional<double> tolerance, first_step;
  std::optional<bool> local_error;
  enum class Stiffness { Newton, ModifiedNewton, Elastic };
  Stiffness stiffness = Stiffness::Newton;
  int subspace = 3;
  double over_relaxation = 1;
  bool graded_tolerance = false;
};

struct ConsolidationControl {
  enum class Until { TimeInterval, MinimumExcessPressure, DegreeOfConsolidation };
  Until until = Until::TimeInterval;
  double time_interval = 0;
  double minimum_excess_pressure = 1e3;
  double degree = 0.9;
  double theta = 1;
  std::optional<double> first_time_step, max_time_step;
  bool closed_x_min = false, closed_x_max = false, closed_y_min = true, closed_y_max = false;
};
struct FlowDeformationControl {
  double time_interval = 0;
  double theta = 1;
  std::optional<double> first_time_step, max_time_step;
  bool reference_flow = false;
  FlowConditions conditions;
};

struct DynamicControl {
  double duration = 1;
  std::optional<double> time_step;
  std::optional<int> substeps;
  TimeIntegration integration;
  DynamicBoundaries boundaries;
  std::vector<DynamicLoad<LineLoad>> line_loads;
  std::vector<DynamicLoad<PointLoad>> point_loads;
  std::vector<LineMotion> line_motions;
  Point2 initial_velocity{0, 0};
  DynamicOutput output;
  std::optional<DynamicDrainage> consolidation;
};

struct ThermalControl {
  enum class Temperature { Parent, Gradient, Steady, Transient };
  Temperature temperature = Temperature::Parent;
  double surface_temperature = 10, surface_level = 0, gradient = 0;
  HeatConditions conditions;
  HeatOptions options;
  double time_interval = 0;
  int time_steps = 50;
  double coupling_tolerance = 1e-3;
};

struct PrescribedDisplacement {
  int line = -1;
  std::optional<double> ux, uy;
  std::optional<double> rotation;
};

struct Phase {
  std::string name;
  int parent = -1;
  enum class Type { K0Procedure, GravityLoading, Plastic, Safety, Consolidation, FullyCoupled, Dynamic, Modal, Thermal };
  Type type = Type::Plastic;
  std::vector<bool> cluster_active;
  std::vector<int> cluster_material;
  PhreaticLevel phreatic;
  std::vector<LineLoad> loads;
  bool reset_displacements = false;
  bool ignore_undrained = false;
  bool arc_length = true;
  double msf_increment = 0.1;
  std::vector<bool> cluster_unreduced;
  std::vector<bool> plate_active, geogrid_active, interface_active, anchor_active;
  std::vector<std::optional<double>> anchor_prestress;
  std::vector<PointLoad> point_loads;
  std::vector<PrescribedDisplacement> prescribed_displacements;
  std::vector<double> cluster_volumetric_strain;
  PhaseControl control;
  std::vector<bool> embedded_active;
  std::vector<bool> point_spring_active, line_spring_active;
  std::vector<double> steady_pore_pressure;
  ConsolidationControl consolidation;
  FlowDeformationControl flow_deformation;
  bool reset_small_strain = false;
  double time_interval = 0;
  DynamicControl dynamics;
  ModalControl modal;
  std::vector<HydrodynamicMass> added_masses;
  std::vector<double> plate_contraction;
  double sum_m_stage = 1;
  std::vector<int> interface_material;
  ThermalControl thermal;
  struct Heating {
    double change = 0, difference = 0;
  };
  std::vector<Heating> plate_heating;
  std::vector<double> anchor_heating, embedded_heating;
  bool updated_mesh = false;
  bool updated_water = false;
  std::vector<double> cable_prestress;
  std::vector<std::optional<double>> cluster_suction;
};

inline bool has_pressure_field(const Phase& p) {
  return p.type == Phase::Type::Consolidation || p.type == Phase::Type::FullyCoupled ||
         (p.type == Phase::Type::Dynamic && p.dynamics.consolidation);
}

inline bool keeps_construction(Phase::Type t) {
  return t == Phase::Type::Safety || t == Phase::Type::Modal || t == Phase::Type::Thermal;
}
inline bool ends_branch(Phase::Type t) { return t == Phase::Type::Safety || t == Phase::Type::Modal; }

struct BoundaryConditions {
  enum class Fixity { Free, Normal, Full };
  Fixity x_min = Fixity::Normal, x_max = Fixity::Normal, y_min = Fixity::Full, y_max = Fixity::Free;
};

struct TrackedPoints {
  std::vector<Point2> nodes, stress_points;
  bool empty() const { return nodes.empty() && stress_points.empty(); }
};

struct Project {
  std::string title;
  std::vector<SoilMaterial> materials;
  Mesh mesh;
  std::vector<Phase> phases;
  double gamma_w = 9.81e3;
  Structures structures;
  BoundaryConditions boundary;
  bool axisymmetric = false;
  TrackedPoints tracked;
  WaterProperties water;
  IceProperties ice;
};

const Phase& construction_phase(const Project& project, const Phase& ph);

struct RunOptions {
  int max_steps = 250;
  int max_iterations = 60;
  double tolerance = 0.01;
  double first_step = 0.1;
  int safety_window = 5;
  double safety_tolerance = 1e-3;
  struct Progress {
    int phase = 0, step = 0, iterations = 0;
    double sum_m_stage = 0, sum_msf = 1;
    double time = 0;
  };
  std::function<bool(const Progress&)> on_step;
  bool local_error = true;
  int threads = 0;
  int kept_steps = 0;
};

struct DynamicResult {
  std::vector<double> times;
  struct NodeHistory {
    int node = -1;
    Point2 position;
    std::vector<Point2> displacement, velocity, acceleration;
  };
  std::vector<NodeHistory> nodes;
  struct StressHistory {
    int element = -1, point = -1;
    Point2 position;
    std::vector<double> sxx, syy, szz, sxy, p_excess, exx, eyy, gxy;
  };
  std::vector<StressHistory> stresses;
  struct Snapshot {
    double time = 0;
    std::vector<Point2> displacement;
  };
  std::vector<Snapshot> snapshots;
  std::vector<Point2> velocity, acceleration;
  std::vector<Point2> peak_displacement, peak_velocity, peak_acceleration;
  double time_step = 0;
  int substeps = 0;
  double critical_time_step = 0;
  double max_frequency = 0;
};

struct ModalResult {
  struct Mode {
    double frequency = 0;
    std::vector<Point2> shape;
    Point2 participation;
    Point2 effective_mass;
  };
  std::vector<Mode> modes;
  Point2 total_mass;
};

struct ThermalResult {
  std::vector<double> temperature;
  std::vector<double> outflow;
  std::vector<HeatExchangerState> exchangers;
  struct Step {
    double time = 0;
    double stored = 0;
    std::vector<double> outlet, extracted;
  };
  std::vector<Step> history;
};

struct UnrestrainedPart {
  std::vector<int> nodes;
  std::vector<int> clusters;
  Point2 centre;
  bool x = false, y = false, rotation = false;
  bool internal = false;
};

struct PhaseResult {
  bool completed = false;
  double sum_m_stage = 0;
  int steps = 0, iterations = 0;
  std::string message;
  std::vector<Point2> displacement;
  std::vector<Point2> mesh_motion;
  struct StressPoint {
    Point2 position;
    double sxx = 0, syy = 0, szz = 0, sxy = 0;
    double p_w = 0;
    int status = 0;
    double p_excess = 0;
    double p_water = 0, saturation = 1;
    double stiffness_ratio = 1;
    double undrained_strength = 0;
    double exx = 0, eyy = 0, ezz = 0, gxy = 0;
    double relative_shear = 0;
    double gamma_p = 0, preconsolidation = 0;
    double temperature = std::numeric_limits<double>::quiet_NaN(), ice = std::numeric_limits<double>::quiet_NaN();
    struct ConcreteValues {
      double age = 0, modulus = 0, compressive_strength = 0, tensile_strength = 0;
      double hardening = 0, softening = 0;
      double compressive_utilisation = 0, tensile_utilisation = 0;
    };
    std::optional<ConcreteValues> concrete;
    double permeability_ratio = std::numeric_limits<double>::quiet_NaN();
    double creep_strain = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> user_state;
    double suction = std::numeric_limits<double>::quiet_NaN(), largest_suction = std::numeric_limits<double>::quiet_NaN();
    double void_ratio = std::numeric_limits<double>::quiet_NaN();
    double swelling_strain = std::numeric_limits<double>::quiet_NaN();
  };
  std::vector<std::vector<StressPoint>> stress;
  std::vector<bool> element_active;
  double sum_msf = 1;
  struct Step {
    double sum_m_stage = 0, sum_msf = 1;
    double max_displacement = 0;
    int iterations = 0;
    double time = 0;
  };
  std::vector<Step> history;
  StructureResults structures;
  std::vector<Point2> reaction;
  double time = 0;
  std::vector<double> pore_pressure;
  DynamicResult dynamics;
  ModalResult modal;
  struct TrackedNode {
    int node = -1;
    Point2 position;
    std::vector<Point2> displacement;
    std::vector<double> temperature;
  };
  struct TrackedStressPoint {
    int element = -1, point = -1;
    Point2 position;
    std::vector<StressPoint> states;
  };
  std::vector<TrackedNode> tracked_nodes;
  std::vector<TrackedStressPoint> tracked_stress_points;
  ThermalResult thermal;
  std::vector<UnrestrainedPart> unrestrained;
  std::vector<PhaseResult> kept_steps;
  PhaseJournal journal;
};

struct Results {
  std::vector<PhaseResult> phases;
};

Results run(const Project& project, const RunOptions& options = {});

}
