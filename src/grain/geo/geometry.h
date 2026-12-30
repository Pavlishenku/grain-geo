#pragma once
#include <array>
#include <functional>
#include <vector>

#include "arc.h"
#include "project.h"

namespace grain::geo {

constexpr double kRelativeTolerance = 1e-9;

struct SoilPolygon {
  std::vector<Point2> vertices;
  double refinement = 1.0;
  std::vector<double> arc_angles;
};

struct GeometryLine {
  Point2 a, b;
  double refinement = 1.0;
  bool interface_left = false, interface_right = false;
  double arc_angle = 0;
};

struct GeometryPoint {
  Point2 position;
  double refinement = 1.0;
};

struct Geometry {
  std::vector<SoilPolygon> polygons;
  std::vector<GeometryLine> lines;
  std::vector<GeometryPoint> points;
};

struct Cluster {
  std::vector<std::vector<Point2>> boundary;
  int polygon = -1;
  double area = 0;
  Point2 interior;
};

struct Partition {
  std::vector<Cluster> clusters;
  std::vector<std::array<Point2, 2>> segments;
  double model_size = 0;
};

Partition partition(const Geometry& geometry);

enum class Coarseness { VeryCoarse, Coarse, Medium, Fine, VeryFine };
constexpr double kMediumSizeFactor = 0.06;

struct MeshOptions {
  ElementType element_type = ElementType::T15;
  Coarseness coarseness = Coarseness::Medium;
  double min_angle = 25.0;
  double gradation = 0.3;
  int max_elements = 200000;
  std::function<bool(double)> on_progress;
};

constexpr int kQualityClasses = 10;

struct MeshReport {
  std::vector<double> quality;
  double min_angle = 0;
  std::vector<int> small_angle_elements;
  std::vector<int> quality_histogram;
};

MeshReport mesh_report(const Mesh& mesh, double min_angle);

struct GeometryMesh {
  Mesh mesh;
  Partition partition;
  MeshReport report;
};

GeometryMesh mesh_geometry(const Geometry& geometry, const MeshOptions& options = {});

}
