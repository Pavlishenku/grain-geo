#pragma once
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "dynamic_control.h"
#include "point.h"

namespace grain::geo {

constexpr double kUnbounded = std::numeric_limits<double>::infinity();

enum class PlateInteraction { Diamond, Ellipse };

struct PlateMaterial {
  std::string name;
  double EA = 1e9;
  double EI = 1e7;
  double nu = 0.0;
  double w = 0.0;
  bool elastoplastic = false;
  double Np_c = kUnbounded, Np_t = kUnbounded;
  double Mp = kUnbounded;
  PlateInteraction interaction = PlateInteraction::Diamond;
  std::optional<double> EA2;
  RayleighDamping rayleigh;
  double expansion = 0;
  std::optional<double> thermal_thickness;
};

struct GeogridMaterial {
  std::string name;
  double EA = 1e6;
  double Np = kUnbounded;
  double expansion = 0;
};

struct AnchorMaterial {
  std::string name;
  double EA = 1e8;
  double spacing = 1.0;
  double F_max_t = kUnbounded;
  double F_max_c = kUnbounded;
  std::optional<double> F_res_t, F_res_c;
  std::vector<std::pair<double, double>> table;
  double expansion = 0;
};

struct PlateConnection {
  double k_phi = 0.0;
  double M_max = kUnbounded;
};

struct Plate {
  std::string name;
  int line = -1;
  int material = -1;
  std::optional<PlateConnection> hinge_a, hinge_b;
  bool prevent_punching = false;
};

struct Geogrid {
  std::string name;
  int line = -1;
  int material = -1;
};

struct Interface {
  std::string name;
  int line = -1;
  enum class Side { Left, Right };
  Side side = Side::Left;
  double R_inter = 1.0;
  std::optional<double> R_inter_res;
  double delta_v = 0.1;
  std::optional<int> material;
  bool gap_closure = false;
};

struct Anchor {
  std::string name;
  int point_a = -1;
  std::optional<int> point_b;
  Point2 direction{1, 0};
  double L_eq = 1.0;
  int material = -1;
  std::optional<int> embedded_b;
};

struct EmbeddedBeamMaterial {
  std::string name;
  double E = 30e9;
  double A = 0.196;
  double I = 3.07e-3;
  double nu = 0.0;
  double gamma = 0.0;
  double D = 0.5;
  double spacing = 1.0;
  double T_max_head = kUnbounded, T_max_foot = kUnbounded;
  double F_max = kUnbounded;
  std::optional<double> R_S, R_N;
  std::optional<double> K_F;
  enum class Behaviour { Pile, GroutBody, Cable };
  Behaviour behaviour = Behaviour::Pile;
  RayleighDamping rayleigh;
  double expansion = 0;
  enum class Skin { HeadToFoot, Table, SoilStrength, Bond };
  Skin skin = Skin::HeadToFoot;
  std::vector<std::pair<double, double>> T_max_table;
  double R_inter = 1.0;
  double c_bond = 0, phi_bond = 0;
  double N_max_t = kUnbounded, N_max_c = kUnbounded;
};

struct EmbeddedBeam {
  std::string name;
  Point2 head, foot;
  int material = -1;
  std::optional<int> head_point;
  enum class Connection { Rigid, Hinged };
  Connection connection = Connection::Rigid;
};

struct PointSpring {
  std::string name;
  int point = -1;
  double k_x = 0, k_y = 0;
  double k_phi = 0;
};

struct LineSpring {
  std::string name;
  int line = -1;
  double k_s = 0, k_n = 0;
};

struct Structures {
  std::vector<PlateMaterial> plate_materials;
  std::vector<GeogridMaterial> geogrid_materials;
  std::vector<AnchorMaterial> anchor_materials;
  std::vector<Plate> plates;
  std::vector<Geogrid> geogrids;
  std::vector<Interface> interfaces;
  std::vector<Anchor> anchors;
  std::vector<EmbeddedBeamMaterial> embedded_materials;
  std::vector<EmbeddedBeam> embedded_beams;
  std::vector<PointSpring> point_springs;
  std::vector<LineSpring> line_springs;
};

struct LineForces {
  std::vector<int> edges;
  std::vector<std::vector<double>> N;
  std::vector<std::vector<double>> Q;
  std::vector<std::vector<double>> M;
  std::vector<std::vector<bool>> plastic;
  std::vector<std::vector<double>> N_hoop;
  std::vector<std::vector<double>> M_hoop;
};

struct InterfaceStresses {
  std::vector<int> edges;
  std::vector<std::vector<double>> sigma_n;
  std::vector<std::vector<double>> tau;
  std::vector<std::vector<double>> slip;
  std::vector<std::vector<double>> opening;
  std::vector<std::vector<int>> status;
};

struct HingeForces {
  int plate = -1;
  int end = 0;
  double rotation = 0;
  double M = 0;
  bool plastic = false;
};

struct EmbeddedBeamForces {
  std::vector<std::vector<Point2>> x;
  std::vector<std::vector<Point2>> displacement;
  std::vector<std::vector<double>> N, Q, M;
  std::vector<std::vector<double>> skin;
  std::vector<std::vector<double>> lateral;
  double foot_force = 0;
  std::vector<std::vector<double>> skin_limit;
};

struct SpringForces {
  double Fx = 0, Fy = 0, M = 0;
};

struct LineSpringTractions {
  std::vector<int> edges;
  std::vector<std::vector<double>> t_s, t_n;
};

struct StructureResults {
  std::vector<LineForces> plates;
  std::vector<LineForces> geogrids;
  std::vector<InterfaceStresses> interfaces;
  std::vector<double> anchor_forces;
  std::vector<double> rotation;
  std::vector<HingeForces> hinges;
  std::vector<EmbeddedBeamForces> embedded_beams;
  std::vector<SpringForces> point_springs;
  std::vector<LineSpringTractions> line_springs;
};

}
