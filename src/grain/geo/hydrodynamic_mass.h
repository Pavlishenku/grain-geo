#pragma once
#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <string>
#include <vector>

#include "grain/geo/dynamic_control.h"
#include "grain/geo/project.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

double zangar_coefficient(double theta);
constexpr double kZangarMaxAngle = 75;

double face_angle(const HydrodynamicMass& h);

double added_mass(const HydrodynamicMass& h, double rho_w, double y);

Eigen::MatrixXd added_mass_matrix(const HydrodynamicMass& h, double rho_w, const TriangleElement& element,
                                  const Point2& x0, const Point2& x1);

Eigen::SparseMatrix<double> added_mass(const Project& p, const Phase& phase, const Phase& construction,
                                       const std::vector<bool>& element_active, double tolerance, Eigen::Index dof_count);

void validate_added_masses(const Project& p, const Phase& phase, const std::string& who);

}
