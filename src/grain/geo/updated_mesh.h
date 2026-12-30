#pragma once
#include <Eigen/Dense>
#include <vector>

#include "grain/geo/phase_solver.h"

namespace grain::geo {

ElementGeometry moved_element(const Mesh& mesh, std::size_t element, const std::vector<Point2>& position,
                              const ElementGeometry& drawn, bool axisymmetric);

double step_rotation(const StrainMatrix& B_mid, const Eigen::Ref<const Eigen::VectorXd>& du);
PointState turned(const PointState& point, double angle);
Strain4 turned_strain(const Strain4& strain, double angle);

using ElementMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, kMaxTriangleDofs, kMaxTriangleDofs>;
ElementMatrix initial_stress_stiffness(const StressPointGeometry& at, const Stress4& total, bool axisymmetric);

Strain4 logarithmic_strain(const Eigen::Matrix2d& F, double hoop_stretch);

bool follows_updated_mesh(const SoilMaterial& m);

struct NewSoil {
  const Mesh& mesh;
  const std::vector<ElementGeometry>& drawn;
  const std::vector<bool>&active, &was_active;
  const std::vector<std::array<int, 2>>& pairs;
  const std::vector<bool>& held;
  const std::vector<bool>& supported;
  bool axisymmetric = false;
};
std::vector<Point2> moved_nodes(const Mesh& mesh, const MeshMotion& motion);
MeshMotion place_new_soil(const NewSoil& soil, const MeshMotion& before);

}
