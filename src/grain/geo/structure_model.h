#pragma once
#include <Eigen/Dense>
#include <array>
#include <functional>
#include <optional>
#include <vector>

#include "grain/geo/embedded_beam.h"
#include "grain/geo/mohr_coulomb.h"
#include "grain/geo/pore_water.h"
#include "grain/geo/project.h"
#include "grain/geo/skin_friction.h"
#include "grain/geo/soil_point.h"
#include "grain/geo/structure_elements.h"
#include "grain/geo/structure_temperature.h"

namespace grain::geo {

constexpr int kNodeDofs = 3;
inline int node_dof(int node, int k) { return kNodeDofs * node + k; }
std::vector<std::array<int, 2>> hinge_numbers(const Structures& s);
int hinge_count(const Structures& s);
inline int hinge_dof(const Mesh& mesh, int hinge) { return kNodeDofs * static_cast<int>(mesh.nodes.size()) + hinge; }

struct StructureMesh {
  std::vector<std::vector<int>> edges_of_line;
  std::vector<std::array<int, 2>> side_element;
  double mean_element_size = 0;
  std::vector<EmbeddedLayout> embedded;
  int hinges = 0;
};
StructureMesh structure_mesh(const Mesh& mesh);
inline int embedded_dof(const Mesh& mesh, const StructureMesh& sm, int node, int k) {
  return kNodeDofs * (static_cast<int>(mesh.nodes.size()) + node) + sm.hinges + k;
}
std::size_t dof_count(const Project& project, const StructureMesh& sm);

void validate_structures(const Project& project, const StructureMesh& sm);
void validate_axisymmetric_plates(const Project& project);
void validate_phase_structures(const Project& project, const StructureMesh& sm, std::size_t phase);

struct StructureState {
  std::vector<std::vector<std::vector<PlatePoint>>> plates;
  std::vector<std::vector<std::vector<BarPoint>>> geogrids;
  std::vector<std::vector<std::vector<InterfacePoint>>> interfaces;
  std::vector<AnchorPoint> anchors;
  std::vector<std::vector<bool>> plate_active, geogrid_active, interface_active;
  std::vector<bool> anchor_active;
  std::vector<AnchorPoint> hinges;
  std::vector<bool> hinge_active;
  struct Embedded {
    std::vector<std::vector<PlatePoint>> beam;
    std::vector<std::vector<AnchorPoint>> axial, lateral;
    std::vector<std::vector<SkinLimit>> skin;
    AnchorPoint foot;
  };
  std::vector<Embedded> embedded;
  std::vector<bool> embedded_active;
  std::vector<std::array<AnchorPoint, 3>> point_springs;
  std::vector<std::vector<std::vector<std::array<AnchorPoint, 2>>>> line_springs;
  std::vector<bool> point_spring_active, line_spring_active;
};
StructureState initial_structure_state(const Project& project, const StructureMesh& sm);

struct SoilView {
  const std::vector<bool>& active;
  const std::vector<const SoilMaterial*>& material;
  const std::vector<bool>& reduced;
  const PoreWater& water;
  const std::vector<std::vector<StressPointGeometry>>& geometry;
};

struct PlateElement {
  int plate = -1, edge = -1;
  std::vector<int> nodes, dofs;
  std::vector<Point2> x;
  std::vector<LinePoint> points;
  PlateSection section;
  double w = 0;
  SectionExpansion expansion;
  std::optional<std::array<std::vector<int>, 2>> faces;
  std::vector<double> node_r;
  RayleighDamping rayleigh;
};
struct GeogridElement {
  int geogrid = -1, edge = -1;
  std::vector<int> nodes, dofs;
  std::vector<Point2> x;
  std::vector<LinePoint> points;
  double EA = 0, Np = 0;
  SectionExpansion expansion;
};
struct InterfaceStrength {
  bool plastic = false;
  double c = 0, tan_phi = 0, psi = 0, sigma_t = 0;
  double residual = 1;
  bool gap_closure = false;
};
struct InterfacePair {
  std::array<int, 4> dofs{};
  double weight = 0;
  Point2 s, n;
  double p_w = 0;
  InterfaceStrength strength;
  Point2 x;
  Point2 at;
};
struct InterfaceElement {
  int interface = -1, edge = -1;
  double side = 1;
  double k_n = 0, k_s = 0;
  bool reduced = false;
  std::vector<InterfacePair> pairs;
  int soil_element = -1;
};
struct AnchorElement {
  int anchor = -1;
  std::vector<int> dofs;
  Point2 axis;
  AnchorLaw law;
  std::optional<double> prestress;
  double free_elongation = 0;
  Point2 from, to;
};

struct HingeElement {
  int hinge = -1, plate = -1, end = 0, node = -1;
  std::array<int, 2> dofs{};
  AnchorLaw law;
  bool spring = false;
};

struct EmbeddedSpring {
  std::vector<int> dofs;
  Eigen::Matrix<double, 2, Eigen::Dynamic> B;
  double weight = 0;
  AnchorLaw axial, lateral;
  SkinResistance skin;
  int host = -1;
  Eigen::VectorXd stress_weights;
  Eigen::RowVector4d pressure;
};
struct EmbeddedElement {
  int beam = -1, element = -1;
  std::vector<int> dofs;
  std::vector<Point2> x;
  std::vector<LinePoint> points;
  PlateSection section;
  double w = 0;
  std::vector<LinePoint> skin_points;
  std::vector<EmbeddedSpring> springs;
  std::optional<EmbeddedSpring> foot;
  RayleighDamping rayleigh;
  SectionExpansion expansion;
  std::vector<HostPoint> hosts;
  std::optional<AnchorLaw> cable;
};

struct PointSpringElement {
  int spring = -1;
  std::array<int, 3> dofs{};
  std::array<double, 3> k{};
};
struct LineSpringElement {
  int spring = -1, edge = -1;
  std::vector<int> nodes, dofs;
  std::vector<Point2> x;
  std::vector<LinePoint> points;
  double k_s = 0, k_n = 0;
};

struct StructureSetup {
  std::vector<PlateElement> plates;
  std::vector<GeogridElement> geogrids;
  std::vector<InterfaceElement> interfaces;
  std::vector<AnchorElement> anchors;
  std::vector<std::array<int, 2>> ties;
  std::vector<bool> node_active;
  std::vector<bool> rotation_free;
  std::vector<HingeElement> hinges;
  std::vector<EmbeddedElement> embedded;
  std::vector<std::array<int, 2>> dof_ties;
  std::vector<int> embedded_dofs;
  std::vector<PointSpringElement> point_springs;
  std::vector<LineSpringElement> line_springs;
  StructureStrains free_strain;
};
StructureElementId id_of(const PlateElement& el);
StructureElementId id_of(const GeogridElement& el);
StructureElementId id_of(const EmbeddedElement& el);

std::string keeping_subject(Phase::Type t);

StructureSetup structure_setup(const Project& project, const Phase& phase, const Phase& construction,
                               const StructureMesh& sm, const SoilView& soil);

void add_structure_loads(const StructureSetup& setup, Eigen::VectorXd& f);
void add_plate_weight(const StructureSetup& setup, Eigen::VectorXd& f);
void add_prestress(const StructureSetup& setup, Eigen::VectorXd& f);

using SoilStressAt = std::function<Stress4(int element, const Point2& x)>;
StructureState starting_structure_state(const StructureState& parent, const StructureSetup& setup,
                                        const SoilStressAt& soil_stress);

using MatrixSink = std::function<void(const std::vector<int>& dofs, const Eigen::MatrixXd& K)>;

struct StructureStep {
  double msf = 1, d_lambda = 0;
  const StructureStrains& strain;
  bool finite_rotation = false;
  const std::vector<std::vector<PointState>>* soil = nullptr;
};
StructureState update_structures(const StructureSetup& setup, const StructureState& committed, const Eigen::VectorXd& du,
                                 const StructureStep& step);
bool has_free_strain(const StructureSetup& setup);

enum class StructurePosition { End, Middle };
StructureSetup moved_structures(const StructureSetup& setup, const Eigen::VectorXd& u, StructurePosition position);
void add_structure_initial_stress(const StructureSetup& setup, const StructureState& state, const MatrixSink& sink);
void add_structure_forces(const StructureSetup& setup, const StructureState& state, Eigen::VectorXd& f);
void add_structure_tangent(const StructureSetup& setup, const StructureState& state, bool elastic, const MatrixSink& sink);

using StressMatrixAt = std::function<Eigen::Matrix<double, 4, Eigen::Dynamic>(std::size_t element, std::size_t point)>;
void add_skin_friction_tangent(const StructureSetup& setup, const StructureState& state, const StressMatrixAt& soil,
                               const std::function<void(const std::vector<int>& rows, const std::vector<int>& columns, const Eigen::MatrixXd& K)>& sink);

void add_structure_dynamics(const StructureSetup& setup, double gravity, const MatrixSink& mass, const MatrixSink& damping);

void finish_prestress(const StructureSetup& setup, double sum_m_stage, StructureState& state);

StructureResults structure_results(const Project& project, const StructureMesh& sm, const StructureSetup& setup,
                                   const StructureState& state, const std::vector<Point2>& displacement,
                                   const Eigen::VectorXd& u_reported);

Stress4 linear_stress_fit(const std::vector<Point2>& at, const std::vector<Stress4>& sigma, const Point2& x);

}
