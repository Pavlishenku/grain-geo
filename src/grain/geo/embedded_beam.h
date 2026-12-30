#pragma once
#include <vector>

#include "grain/geo/project.h"
#include "grain/geo/triangle_element.h"

namespace grain::geo {

struct HostPoint {
  int element = -1;
  std::vector<int> nodes;
  ShapeVector N;
};
HostPoint host_point(const Mesh& mesh, int element, const Point2& x);

struct EmbeddedLayout {
  struct Element {
    std::vector<Point2> x;
    std::vector<int> nodes;
    int host = -1;
  };
  std::vector<Element> elements;
  int first_node = 0, node_count = 0;
};
std::vector<EmbeddedLayout> embedded_layout(const Project& project);
int embedded_node_count(const std::vector<EmbeddedLayout>& layout);

double isf_rs(double spacing, double D);
double isf_kf(double spacing, double D);

}
