#pragma once
#include <vector>

#include "grain/geo/mesh_locator.h"
#include "grain/geo/project.h"
#include "grain/geo/stress_recovery.h"

namespace grain::geo {

struct MeshSection {
  struct Piece {
    int element = -1;
    double start = 0, end = 0;
  };
  Point2 a, b;
  std::vector<Piece> pieces;

  double length() const;
  Point2 at(double s) const;
};

MeshSection mesh_section(const Mesh& mesh, const Point2& a, const Point2& b, const std::vector<bool>& active = {});

struct SectionPoint {
  double s = 0;
  int piece = -1;
  MeshPoint at;
};
std::vector<SectionPoint> section_points(const Mesh& mesh, const MeshSection& section);

ShapeVector shape_at(const Mesh& mesh, const MeshPoint& p);
double field_at(const Mesh& mesh, const ElementNodeValues& values, const MeshPoint& p);
double field_at(const Mesh& mesh, const std::vector<double>& nodal, const MeshPoint& p);

struct StressField2 {
  ElementNodeValues xx, yy, xy;
};
struct SectionForces {
  double normal = 0, shear = 0;
  double moment = 0;
  double length = 0;
};
SectionForces section_forces(const Mesh& mesh, const MeshSection& section, const StressField2& stress,
                             bool axisymmetric = false);

}
