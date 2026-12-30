#pragma once
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "geometry.h"
#include "project.h"
#include "tunnel_section.h"

namespace grain::geo {

struct TunnelSupports {
  std::optional<int> lining;
  std::optional<double> interface_factor;
  std::optional<int> temporary;
  std::optional<int> bolt;
  EmbeddedBeam::Connection bolt_connection = EmbeddedBeam::Connection::Hinged;
  double free_length = 0;
  std::optional<int> free_part;
};

struct Tunnel {
  std::string name;
  TunnelSection section;
  TunnelLayout layout;
  int contour_polygon = -1, intrados_polygon = -1;
  std::vector<int> contour_lines;
  std::vector<int> divider_lines;
  std::vector<int> lining_plates, lining_interfaces;
  std::vector<int> divider_plates;
  std::vector<int> bolts;
  std::vector<int> free_parts;
  std::vector<int> axis_springs;
  std::vector<Point2> axis_points;
};

Tunnel add_tunnel(Geometry& geometry, Structures& structures, const std::string& name, const TunnelSection& section,
                  const TunnelSupports& supports);
constexpr double kAxisStiffness = 1e6;

struct TunnelRegion {
  std::vector<int> core;
  std::vector<int> lining;
  std::vector<int> sides;
  std::vector<int> dividers;
  Point2 centre;
};
std::vector<TunnelRegion> tunnel_regions(const Tunnel& tunnel, const Partition& partition);

struct Deconfinement {
  double ratio = 0.3;
};
struct LiningContraction {
  double loss = 0.005;
};
struct ShieldTunnelling {
  double loss = 0.005;
  double pressure = 0;
  double pressure_inc = 0;
};
struct TunnelSequence {
  std::variant<Deconfinement, LiningContraction, ShieldTunnelling> method;
  std::vector<std::vector<int>> stages;
  std::optional<int> lining_soil;
};

std::vector<Phase> tunnel_phases(const Project& project, const Partition& partition, const Tunnel& tunnel,
                                 const TunnelSequence& sequence, int parent);

double panet_deconfinement(double distance, double radius);

}
