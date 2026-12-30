#pragma once
#include <Eigen/Sparse>
#include <array>
#include <cstddef>
#include <functional>
#include <set>
#include <utility>
#include <vector>

#include "grain/geo/project.h"
#include "grain/geo/soil_point.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

struct PressureFieldInput {
  const Mesh& mesh;
  const std::vector<std::vector<StressPointGeometry>>& geometry;
  const std::vector<bool>& active;
  const std::vector<const SoilMaterial*>& material;
  const std::set<std::pair<int, int>>& closed_faces;
  const std::vector<std::array<int, 2>>& ties;
  const ConsolidationControl& control;
  double gamma_w = 0;
  double tolerance = 0;
};

struct PressureField {
  int order = 1;
  int nodes = 0;
  std::vector<std::vector<int>> element_nodes;
  std::vector<Point2> position;
  std::vector<int> equation;
  int free_count = 0;
  std::vector<std::vector<Eigen::VectorXd>> N;
  std::vector<std::vector<Eigen::Matrix<double, 2, Eigen::Dynamic>>> grad;
  double gamma_w = 0;
};

PressureField pressure_field(const PressureFieldInput& in);

void free_all_nodes(PressureField& f);

using PointWeights = std::vector<std::vector<double>>;

using PressureRow = std::function<Eigen::RowVectorXd(std::size_t e, std::size_t qi)>;

Eigen::SparseMatrix<double> coupling_matrix(const PressureField& f, const PressureFieldInput& in,
                                            const std::vector<int>& equation, int rows, const std::vector<int>& column,
                                            int columns, const PressureRow& row);
Eigen::SparseMatrix<double> coupling_matrix(const PressureField& f, const PressureFieldInput& in,
                                            const std::vector<int>& equation, int rows, const std::vector<int>& column,
                                            int columns, const PointWeights& w);

PointWeights water_compressibility(const PressureField& f, const PressureFieldInput& in,
                                   const std::vector<std::vector<PointState>>& start);

Eigen::SparseMatrix<double> permeability_matrix(const PressureField& f, const PressureFieldInput& in,
                                                const PointWeights& ratio);

struct CoupledMatrices {
  Eigen::SparseMatrix<double> Q, S, H;
};
CoupledMatrices coupled_matrices(const PressureField& f, const PressureFieldInput& in, const std::vector<int>& equation,
                                 int free_displacements, const PointWeights& compressibility);

Eigen::VectorXd volumetric_change(const PressureField& f, const PressureFieldInput& in, const Eigen::VectorXd& du,
                                  const PointWeights& w = {});

Eigen::VectorXd nodal_volume(const PressureField& f, const PressureFieldInput& in, const PointWeights& d);

void set_point_pressures(const PressureField& f, const Eigen::VectorXd& p,
                         std::vector<std::vector<PointState>>& points);

Eigen::VectorXd project_pressures(const PressureField& f, const PressureFieldInput& in,
                                  const std::vector<std::vector<PointState>>& points);

std::vector<double> mesh_to_pressure_nodes(const PressureField& f, const Mesh& mesh, const std::vector<double>& nodal);
std::vector<double> pressure_to_mesh_nodes(const PressureField& f, const Mesh& mesh, const std::vector<double>& p);

double element_height(const Mesh& mesh, std::size_t element);
double diffusion_time_step(ElementType type, double height, double c);
double critical_time_step(const PressureField& f, const PressureFieldInput& in,
                          const std::vector<std::vector<PointState>>& start);

Eigen::SparseMatrix<double> coupled_matrix(const Eigen::SparseMatrix<double>& K, const Eigen::SparseMatrix<double>& Q_u,
                                           const Eigen::SparseMatrix<double>& Q_p, const Eigen::SparseMatrix<double>& A,
                                           double a);
double pressure_scaling(const Eigen::SparseMatrix<double>& K, const Eigen::SparseMatrix<double>& A);

}
