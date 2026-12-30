#include "grain/geo/result_export.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string_view>

#include "grain/core.h"
#include "grain/geo/stress_measures.h"

namespace grain::geo {
namespace {

using StressPoint = PhaseResult::StressPoint;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

constexpr int kVertex = 1, kLine = 3, kQuadraticEdge = 21, kQuadraticTriangle = 22, kLagrangeCurve = 68, kLagrangeTriangle = 69;

double number(int index) { return index + 1; }

struct PointQuantity {
  const char* name;
  std::function<double(const StressPoint&)> value;
};

const std::vector<PointQuantity>& point_quantities() {
  const auto stress = [](const StressPoint& s) { return stress_measures({s.sxx, s.syy, s.szz, s.sxy}); };
  const auto strain = [](const StressPoint& s) { return strain_measures({s.exx, s.eyy, s.ezz, s.gxy}); };
  static const std::vector<PointQuantity> all{
      {"sxx [Pa]", [](const StressPoint& s) { return s.sxx; }},
      {"syy [Pa]", [](const StressPoint& s) { return s.syy; }},
      {"szz [Pa]", [](const StressPoint& s) { return s.szz; }},
      {"sxy [Pa]", [](const StressPoint& s) { return s.sxy; }},
      {"p_w [Pa]", [](const StressPoint& s) { return s.p_w; }},
      {"p_excess [Pa]", [](const StressPoint& s) { return s.p_excess; }},
      {"p_water [Pa]", [](const StressPoint& s) { return s.p_water; }},
      {"saturation", [](const StressPoint& s) { return s.saturation; }},
      {"s_1 [Pa]", [stress](const StressPoint& s) { return stress(s).s_1; }},
      {"s_2 [Pa]", [stress](const StressPoint& s) { return stress(s).s_2; }},
      {"s_3 [Pa]", [stress](const StressPoint& s) { return stress(s).s_3; }},
      {"p [Pa]", [stress](const StressPoint& s) { return stress(s).p; }},
      {"q [Pa]", [stress](const StressPoint& s) { return stress(s).q; }},
      {"exx", [](const StressPoint& s) { return s.exx; }},
      {"eyy", [](const StressPoint& s) { return s.eyy; }},
      {"ezz", [](const StressPoint& s) { return s.ezz; }},
      {"gxy", [](const StressPoint& s) { return s.gxy; }},
      {"volumetric_strain", [strain](const StressPoint& s) { return strain(s).volumetric; }},
      {"shear_strain", [strain](const StressPoint& s) { return strain(s).shear; }},
      {"relative_shear", [](const StressPoint& s) { return s.relative_shear; }},
      {"gamma_p", [](const StressPoint& s) { return s.gamma_p; }},
      {"preconsolidation [Pa]", [](const StressPoint& s) { return s.preconsolidation; }},
      {"undrained_strength [Pa]", [](const StressPoint& s) { return s.undrained_strength > 0 ? s.undrained_strength : kNaN; }},
      {"stiffness_ratio", [](const StressPoint& s) { return s.stiffness_ratio; }},
      {"permeability_ratio", [](const StressPoint& s) { return s.permeability_ratio; }},
      {"creep_strain", [](const StressPoint& s) { return s.creep_strain; }},
      {"swelling_strain", [](const StressPoint& s) { return s.swelling_strain; }},
  };
  return all;
}

void add_field(ExportGrid& grid, std::string name, std::vector<double> values, int components = 1) {
  for (double v : values)
    if (std::isfinite(v)) {
      grid.fields.push_back({std::move(name), components, std::move(values)});
      return;
    }
}

struct SoilNodes {
  std::vector<int> node;
  std::vector<int> cluster;
  std::vector<int> element, local;
};

SoilNodes soil_nodes(const Mesh& mesh, const PhaseResult& r, ExportGrid& grid) {
  SoilNodes out;
  std::map<std::pair<int, int>, int> known;
  const int type = mesh.element_type == ElementType::T6 ? kQuadraticTriangle : kLagrangeTriangle;
  for (std::size_t e = 0; e < mesh.elements.size(); ++e) {
    if (e >= r.element_active.size() || !r.element_active[e]) continue;
    std::vector<int> cell;
    for (std::size_t i = 0; i < mesh.elements[e].size(); ++i) {
      const int n = mesh.elements[e][i], c = mesh.element_cluster[e];
      const auto [at, added] = known.try_emplace({n, c}, int(out.node.size()));
      if (added) {
        out.node.push_back(n), out.cluster.push_back(c);
        out.element.push_back(int(e)), out.local.push_back(int(i));
        grid.points.push_back(mesh.nodes[std::size_t(n)]);
      }
      cell.push_back(at->second);
    }
    grid.cells.push_back(std::move(cell));
    grid.cell_types.push_back(type);
  }
  return out;
}

void add_node_vector(ExportGrid& grid, const SoilNodes& at, const std::string& name, const std::vector<Point2>& values) {
  if (values.empty()) return;
  std::vector<double> v;
  for (int n : at.node) v.insert(v.end(), {values[std::size_t(n)].x, values[std::size_t(n)].y, 0});
  add_field(grid, name, std::move(v), 3);
}

ExportGrid soil_grid(const Project& p, const PhaseResult& r, const Phase& phase, Recovery recovery) {
  ExportGrid grid;
  const Mesh& mesh = p.mesh;
  const SoilNodes at = soil_nodes(mesh, r, grid);
  std::vector<double> cluster, material;
  for (int c : at.cluster) cluster.push_back(number(c)), material.push_back(number(phase.cluster_material[std::size_t(c)]));
  add_field(grid, "cluster", std::move(cluster));
  add_field(grid, "material", std::move(material));
  add_node_vector(grid, at, "displacement [m]", r.displacement);
  add_node_vector(grid, at, "velocity [m/s]", r.dynamics.velocity);
  add_node_vector(grid, at, "acceleration [m/s2]", r.dynamics.acceleration);
  add_node_vector(grid, at, "peak_displacement [m]", r.dynamics.peak_displacement);
  add_node_vector(grid, at, "peak_velocity [m/s]", r.dynamics.peak_velocity);
  add_node_vector(grid, at, "peak_acceleration [m/s2]", r.dynamics.peak_acceleration);
  for (std::size_t m = 0; m < r.modal.modes.size(); ++m) add_node_vector(grid, at, "mode_" + std::to_string(m + 1), r.modal.modes[m].shape);
  if (r.stress.empty()) return grid;
  for (const PointQuantity& q : point_quantities()) {
    PointValues values(mesh.elements.size());
    for (std::size_t e = 0; e < r.stress.size(); ++e)
      if (r.element_active[e])
        for (const StressPoint& s : r.stress[e]) values[e].push_back(q.value(s));
    const ElementNodeValues nodal = recovered_values(mesh, values, recovery);
    std::vector<double> field;
    for (std::size_t i = 0; i < at.node.size(); ++i) {
      const auto& element = nodal[std::size_t(at.element[i])];
      field.push_back(element.empty() ? kNaN : element[std::size_t(at.local[i])]);
    }
    add_field(grid, q.name, std::move(field));
  }
  return grid;
}

ExportGrid stress_point_grid(const Project& p, const PhaseResult& r, const Phase& phase) {
  ExportGrid grid;
  std::vector<const StressPoint*> points;
  std::vector<double> element, cluster, material, status;
  for (std::size_t e = 0; e < r.stress.size(); ++e) {
    if (!r.element_active[e]) continue;
    const int c = p.mesh.element_cluster[e];
    for (const StressPoint& s : r.stress[e]) {
      grid.cells.push_back({int(points.size())});
      grid.cell_types.push_back(kVertex);
      grid.points.push_back(s.position);
      points.push_back(&s);
      element.push_back(double(e)), cluster.push_back(number(c)), status.push_back(s.status);
      material.push_back(number(phase.cluster_material[std::size_t(c)]));
    }
  }
  add_field(grid, "element", std::move(element));
  add_field(grid, "cluster", std::move(cluster));
  add_field(grid, "material", std::move(material));
  add_field(grid, "status", std::move(status));
  for (const PointQuantity& q : point_quantities()) {
    std::vector<double> field;
    for (const StressPoint* s : points) field.push_back(q.value(*s));
    add_field(grid, q.name, std::move(field));
  }
  return grid;
}

std::size_t edge_position(std::size_t k, std::size_t count) { return k == 0 ? 0 : k == 1 ? count - 1 : k - 1; }

class StructureGrid {
 public:
  StructureGrid(const Project& p, const PhaseResult& r) : p_(p), r_(r) {}

  using Rows = std::vector<std::vector<double>>;
  struct Column {
    const char* name;
    const Rows* rows;
  };
  void lines(ExportedStructure kind, int index, const std::vector<int>& edges, const std::vector<Column>& columns) {
    for (std::size_t k = 0; k < edges.size(); ++k) {
      const auto& nodes = p_.mesh.line_edges[std::size_t(edges[k])].nodes;
      std::vector<Point2> at, moved;
      for (int n : nodes) at.push_back(p_.mesh.nodes[std::size_t(n)]), moved.push_back(displacement(n));
      cell(kind, index, at, moved);
      for (const Column& c : columns) set_edge(c.name, *c.rows, k);
    }
  }
  void beam(int index, const EmbeddedBeamForces& f) {
    for (std::size_t k = 0; k < f.x.size(); ++k) {
      cell(ExportedStructure::EmbeddedBeam, index, f.x[k], f.displacement[k]);
      for (const Column& c : std::vector<Column>{{"N [N/m]", &f.N}, {"Q [N/m]", &f.Q}, {"M [N m/m]", &f.M}, {"skin [N/m2]", &f.skin},
                                                 {"lateral [N/m2]", &f.lateral}})
        set_edge(c.name, *c.rows, k);
    }
  }
  void anchor(int index, const Anchor& a, double force) {
    const int n = p_.mesh.point_nodes[std::size_t(a.point_a)];
    const Point2 from = p_.mesh.nodes[std::size_t(n)];
    Point2 to, moved{0, 0};
    if (a.point_b) {
      const int b = p_.mesh.point_nodes[std::size_t(*a.point_b)];
      to = p_.mesh.nodes[std::size_t(b)], moved = displacement(b);
    } else if (a.embedded_b) {
      const auto& beam = r_.structures.embedded_beams[std::size_t(*a.embedded_b)];
      if (beam.x.empty()) return;
      to = beam.x.front().front(), moved = beam.displacement.front().front();
    } else {
      const double length = std::hypot(a.direction.x, a.direction.y);
      to = {from.x + a.direction.x / length * a.L_eq, from.y + a.direction.y / length * a.L_eq};
    }
    cell(ExportedStructure::Anchor, index, {from, to}, {displacement(n), moved});
    set("N [N/m]", {force, force});
  }
  void spring(int index, const PointSpring& s, const SpringForces& f) {
    const int n = p_.mesh.point_nodes[std::size_t(s.point)];
    cell(ExportedStructure::PointSpring, index, {p_.mesh.nodes[std::size_t(n)]}, {displacement(n)});
    set("spring_x [N/m]", {f.Fx}), set("spring_y [N/m]", {f.Fy}), set("M [N m/m]", {f.M});
  }

  ExportGrid take() {
    const std::size_t n = grid_.points.size();
    add_field(grid_, "kind", std::move(kind_));
    add_field(grid_, "index", std::move(index_));
    add_field(grid_, "displacement [m]", std::move(moved_), 3);
    for (const std::string& name : order_) {
      auto& v = columns_[name];
      v.resize(n, kNaN);
      add_field(grid_, name, std::move(v));
    }
    return std::move(grid_);
  }

 private:
  Point2 displacement(int node) const { return r_.displacement.empty() ? Point2{kNaN, kNaN} : r_.displacement[std::size_t(node)]; }

  void cell(ExportedStructure kind, int index, const std::vector<Point2>& at, const std::vector<Point2>& moved) {
    first_ = grid_.points.size();
    std::vector<int> points;
    for (std::size_t k = 0; k < at.size(); ++k) {
      const std::size_t i = edge_position(k, at.size());
      points.push_back(int(grid_.points.size()));
      grid_.points.push_back(at[i]);
      kind_.push_back(int(kind)), index_.push_back(number(index));
      moved_.insert(moved_.end(), {moved[i].x, moved[i].y, 0});
    }
    grid_.cells.push_back(std::move(points));
    grid_.cell_types.push_back(at.size() == 1 ? kVertex : at.size() == 2 ? kLine : at.size() == 3 ? kQuadraticEdge : kLagrangeCurve);
  }
  void set(const std::string& name, const std::vector<double>& along) {
    if (!columns_.count(name)) order_.push_back(name);
    auto& v = columns_[name];
    v.resize(first_, kNaN);
    for (std::size_t k = 0; k < along.size(); ++k) v.push_back(along[edge_position(k, along.size())]);
  }
  void set_edge(const std::string& name, const Rows& rows, std::size_t k) {
    if (k < rows.size()) set(name, rows[k]);
  }

  const Project& p_;
  const PhaseResult& r_;
  ExportGrid grid_;
  std::size_t first_ = 0;
  std::vector<double> kind_, index_, moved_;
  std::map<std::string, std::vector<double>> columns_;
  std::vector<std::string> order_;
};

template <class T>
StructureGrid::Rows as_numbers(const std::vector<std::vector<T>>& rows) {
  StructureGrid::Rows out;
  for (const auto& row : rows) out.emplace_back(row.begin(), row.end());
  return out;
}

bool is_on(const std::vector<bool>& active, std::size_t i) { return i < active.size() && active[i]; }

ExportGrid structure_grid(const Project& p, const PhaseResult& r, const Phase& phase) {
  StructureGrid out(p, r);
  const StructureResults& s = r.structures;
  for (std::size_t i = 0; i < s.plates.size(); ++i) {
    const LineForces& f = s.plates[i];
    const auto plastic = as_numbers(f.plastic);
    out.lines(ExportedStructure::Plate, int(i), f.edges,
              {{"N [N/m]", &f.N}, {"Q [N/m]", &f.Q}, {"M [N m/m]", &f.M}, {"N_hoop [N/m]", &f.N_hoop}, {"M_hoop [N m/m]", &f.M_hoop},
               {"plastic", &plastic}});
  }
  for (std::size_t i = 0; i < s.geogrids.size(); ++i) {
    const auto plastic = as_numbers(s.geogrids[i].plastic);
    out.lines(ExportedStructure::Geogrid, int(i), s.geogrids[i].edges, {{"N [N/m]", &s.geogrids[i].N}, {"plastic", &plastic}});
  }
  for (std::size_t i = 0; i < s.interfaces.size(); ++i) {
    const InterfaceStresses& f = s.interfaces[i];
    const auto status = as_numbers(f.status);
    out.lines(ExportedStructure::Interface, int(i), f.edges,
              {{"sigma_n [Pa]", &f.sigma_n}, {"tau [Pa]", &f.tau}, {"slip [m]", &f.slip}, {"opening [m]", &f.opening}, {"status", &status}});
  }
  for (std::size_t i = 0; i < s.embedded_beams.size(); ++i) out.beam(int(i), s.embedded_beams[i]);
  for (std::size_t i = 0; i < s.anchor_forces.size(); ++i)
    if (is_on(phase.anchor_active, i)) out.anchor(int(i), p.structures.anchors[i], s.anchor_forces[i]);
  for (std::size_t i = 0; i < s.point_springs.size(); ++i)
    if (is_on(phase.point_spring_active, i)) out.spring(int(i), p.structures.point_springs[i], s.point_springs[i]);
  for (std::size_t i = 0; i < s.line_springs.size(); ++i)
    out.lines(ExportedStructure::LineSpring, int(i), s.line_springs[i].edges,
              {{"spring_s [N/m2]", &s.line_springs[i].t_s}, {"spring_n [N/m2]", &s.line_springs[i].t_n}});
  return out.take();
}

template <class T>
void append_little_endian(std::string& bytes, T value) {
  std::uint64_t bits;
  static_assert(sizeof(T) == sizeof bits);
  std::memcpy(&bits, &value, sizeof bits);
  for (int k = 0; k < 8; ++k) bytes += char(bits >> (8 * k) & 0xff);
}

std::string base64(const std::string& bytes) {
  static constexpr char kDigits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  for (std::size_t i = 0; i < bytes.size(); i += 3) {
    const std::size_t given = std::min<std::size_t>(3, bytes.size() - i);
    std::uint32_t group = 0;
    for (std::size_t k = 0; k < 3; ++k) group = group << 8 | (k < given ? std::uint8_t(bytes[i + k]) : 0u);
    for (std::size_t k = 0; k < 4; ++k) out += k <= given ? kDigits[group >> (18 - 6 * k) & 63] : '=';
  }
  return out;
}

template <class T>
std::string data_array(std::string_view type, const std::string& name, int components, const std::vector<T>& values) {
  std::string bytes;
  bytes.reserve(8 * (values.size() + 1));
  append_little_endian(bytes, std::uint64_t(8 * values.size()));
  for (T v : values) append_little_endian(bytes, v);
  return "<DataArray type=\"" + std::string(type) + "\" Name=\"" + name + "\" NumberOfComponents=\"" + std::to_string(components) +
         "\" format=\"binary\">" + base64(bytes) + "</DataArray>\n";
}

constexpr const char* kVtkHeader = "<?xml version=\"1.0\"?>\n<VTKFile type=\"";
constexpr const char* kVtkOrder = "\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n";

std::string shortest(double v, char decimal) {
  if (!std::isfinite(v)) return {};
  std::array<char, 32> buffer;
  const auto end = std::to_chars(buffer.data(), buffer.data() + buffer.size(), v).ptr;
  std::string out(buffer.data(), end);
  if (const auto dot = out.find('.'); dot != std::string::npos) out[dot] = decimal;
  return out;
}

std::string component_name(const std::string& name, const char* suffix) {
  const auto unit = name.find(" [");
  return unit == std::string::npos ? name + suffix : name.substr(0, unit) + suffix + name.substr(unit);
}

void write_file(const std::string& path, const std::string& text) {
  std::ofstream f(path, std::ios::binary);
  f << text;
  f.close();
  if (!f) throw Error("impossible d'écrire « " + path + " »");
}

std::string three_digits(std::size_t n) {
  std::ostringstream s;
  s << std::setw(3) << std::setfill('0') << n;
  return s.str();
}

struct CollectionEntry {
  double time;
  std::string file;
};
std::string pvd_text(const std::vector<CollectionEntry>& entries) {
  std::string out = std::string(kVtkHeader) + "Collection" + kVtkOrder + "<Collection>\n";
  const auto escaped = [](const std::string& s) {
    std::string t;
    for (char c : s) t += c == '&' ? "&amp;" : c == '"' ? "&quot;" : c == '<' ? "&lt;" : std::string(1, c);
    return t;
  };
  for (const auto& e : entries)
    out += "<DataSet timestep=\"" + shortest(e.time, '.') + "\" part=\"0\" file=\"" + escaped(e.file) + "\"/>\n";
  return out + "</Collection>\n</VTKFile>\n";
}

class ParaviewWriter {
 public:
  explicit ParaviewWriter(const std::string& base) : base_(base), name_(std::filesystem::path(base).filename().string()) {}
  void add(std::vector<CollectionEntry>& collection, double time, const std::string& suffix, const ExportGrid& grid) {
    if (grid.points.empty()) return;
    write_file(base_ + suffix + ".vtu", vtu_text(grid));
    files_.push_back(base_ + suffix + ".vtu");
    collection.push_back({time, name_ + suffix + ".vtu"});
  }
  void close(const std::string& suffix, const std::vector<CollectionEntry>& collection) {
    if (collection.empty()) return;
    write_file(base_ + suffix + ".pvd", pvd_text(collection));
    collections_.push_back(base_ + suffix + ".pvd");
  }
  void remove_written() const {
    std::error_code ignored;
    for (const std::string& f : written()) std::filesystem::remove(f, ignored);
  }
  std::vector<std::string> written() const {
    std::vector<std::string> out = collections_;
    out.insert(out.end(), files_.begin(), files_.end());
    return out;
  }

 private:
  std::string base_, name_;
  std::vector<std::string> collections_, files_;
};

void write_views_in_time(ParaviewWriter& writer, const Project& p, const PhaseResult& r, const std::string& suffix) {
  ExportGrid bare;
  const SoilNodes at = soil_nodes(p.mesh, r, bare);
  std::vector<CollectionEntry> views;
  for (std::size_t k = 0; k < r.dynamics.snapshots.size(); ++k) {
    ExportGrid grid = bare;
    add_node_vector(grid, at, "displacement [m]", r.dynamics.snapshots[k].displacement);
    writer.add(views, r.dynamics.snapshots[k].time, suffix + "_" + three_digits(k), grid);
  }
  writer.close(suffix, views);
}

bool calculated(const PhaseResult& r) { return !r.element_active.empty(); }

ExportGrid result_grid(const Project& project, const PhaseResult& r, const Phase& ph, ExportContent content, Recovery recovery) {
  if (!calculated(r)) return {};
  switch (content) {
    case ExportContent::Soil: return soil_grid(project, r, ph, recovery);
    case ExportContent::StressPoints: return stress_point_grid(project, r, ph);
    case ExportContent::Structures: return structure_grid(project, r, ph);
  }
  return {};
}

}

ExportGrid export_grid(const Project& project, const Results& results, int phase, ExportContent content, Recovery recovery) {
  if (phase < 0 || std::size_t(phase) >= results.phases.size() || std::size_t(phase) >= project.phases.size())
    throw Error("export : la phase " + std::to_string(phase) + " n'existe pas");
  return result_grid(project, results.phases[std::size_t(phase)], project.phases[std::size_t(phase)], content, recovery);
}

std::string vtu_text(const ExportGrid& grid) {
  std::vector<double> xyz;
  for (const Point2& p : grid.points) xyz.insert(xyz.end(), {p.x, p.y, 0});
  std::vector<std::int64_t> connectivity, offsets;
  for (const auto& c : grid.cells) {
    connectivity.insert(connectivity.end(), c.begin(), c.end());
    offsets.push_back(std::int64_t(connectivity.size()));
  }
  const std::vector<std::int64_t> types(grid.cell_types.begin(), grid.cell_types.end());
  std::string out = std::string(kVtkHeader) + "UnstructuredGrid" + kVtkOrder;
  out += "<UnstructuredGrid>\n<Piece NumberOfPoints=\"" + std::to_string(grid.points.size()) + "\" NumberOfCells=\"" +
         std::to_string(grid.cells.size()) + "\">\n<PointData>\n";
  for (const ExportField& f : grid.fields) out += data_array("Float64", f.name, f.components, f.values);
  out += "</PointData>\n<Points>\n" + data_array("Float64", "Points", 3, xyz) + "</Points>\n<Cells>\n";
  out += data_array("Int64", "connectivity", 1, connectivity) + data_array("Int64", "offsets", 1, offsets) + data_array("Int64", "types", 1, types);
  return out + "</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n";
}

std::string csv_text(const ExportGrid& grid, const CsvFormat& format) {
  constexpr std::string_view kOfNumbers = "0123456789+-.eE\"\r\n";
  if (format.separator == format.decimal || kOfNumbers.find(format.separator) != std::string_view::npos)
    throw Error(std::string("export CSV : le séparateur « ") + format.separator + " » se confond avec l'écriture d'un nombre");
  if (format.decimal != '.' && format.decimal != ',') throw Error("export CSV : la marque décimale est « . » ou « , »");
  const std::string sep(1, format.separator);
  std::string out = "x [m]" + sep + "y [m]";
  for (const ExportField& f : grid.fields)
    out += f.components == 1 ? sep + f.name : sep + component_name(f.name, "_x") + sep + component_name(f.name, "_y");
  out += '\n';
  for (std::size_t i = 0; i < grid.points.size(); ++i) {
    out += shortest(grid.points[i].x, format.decimal) + sep + shortest(grid.points[i].y, format.decimal);
    for (const ExportField& f : grid.fields) {
      const std::size_t at = i * std::size_t(f.components);
      out += sep + shortest(f.values[at], format.decimal);
      if (f.components > 1) out += sep + shortest(f.values[at + 1], format.decimal);
    }
    out += '\n';
  }
  return out;
}

std::vector<std::string> write_paraview(const Project& project, const Results& results, const std::string& base, Recovery recovery,
                                        const std::function<void(int phase)>& before_phase) {
  struct Kind {
    ExportContent content;
    const char* suffix;
    std::vector<CollectionEntry> collection;
  };
  std::vector<Kind> kinds{{ExportContent::Soil, "_sol", {}}, {ExportContent::Structures, "_structures", {}}, {ExportContent::StressPoints, "_points", {}}};
  ParaviewWriter writer(base);
  for (std::size_t i = 0; i < std::min(project.phases.size(), results.phases.size()); ++i) {
    if (before_phase) {
      try {
        before_phase(int(i));
      } catch (...) {
        writer.remove_written();
        throw;
      }
    }
    const std::string phase = three_digits(std::size_t(number(int(i))));
    const PhaseResult& end = results.phases[i];
    for (Kind& k : kinds) {
      const std::string suffix = std::string(k.suffix) + "_" + phase;
      for (const PhaseResult& r : end.kept_steps)
        writer.add(k.collection, number(int(i)) - 1 + double(r.steps) / end.steps, suffix + "_" + three_digits(std::size_t(r.steps)),
                   result_grid(project, r, project.phases[i], k.content, recovery));
      writer.add(k.collection, number(int(i)), suffix, result_grid(project, end, project.phases[i], k.content, recovery));
    }
    if (!results.phases[i].dynamics.snapshots.empty()) write_views_in_time(writer, project, results.phases[i], "_dynamique_" + phase);
  }
  for (const Kind& k : kinds) writer.close(k.suffix, k.collection);
  return writer.written();
}

}
