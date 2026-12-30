#include "grain/dxf_entities.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "grain/core.h"

namespace grain {

namespace {

struct DxfPair {
  int code = 0;
  std::string value;
};

std::string trim(const std::string& s) {
  std::size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  std::size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

double dxf_number(const std::string& v, const char* what) {
  try {
    std::size_t used = 0;
    double d = std::stod(v, &used);
    require(std::isfinite(d), std::string("dxf: non-finite ") + what);
    return d;
  } catch (const Error&) {
    throw;
  } catch (const std::exception&) {
    fail(std::string("dxf: cannot read ") + what + " from '" + v + "'");
  }
}

std::vector<DxfPair> tokenise(const std::string& text) {
  std::vector<DxfPair> pairs;
  std::istringstream in(text);
  std::string a, b;
  while (std::getline(in, a)) {
    if (!std::getline(in, b)) break;
    std::string ca = trim(a);
    if (ca.empty()) continue;
    DxfPair p;
    p.code = static_cast<int>(dxf_number(ca, "group code"));
    p.value = trim(b);
    pairs.push_back(p);
  }
  require(!pairs.empty(), "dxf: empty or non-ASCII DXF stream");
  return pairs;
}

enum class Reading { Other, LwPoly, Poly, Vertex, Line, Arc, Circle, Point };

class EntityReader {
 public:
  DxfEntities read(const std::vector<DxfPair>& pairs) {
    for (const DxfPair& p : pairs) {
      if (p.code == 0) {
        start(p.value);
      } else if (p.code == 2 && expect_section_name_) {
        expect_section_name_ = false;
        in_entities_ = p.value == "ENTITIES";
      } else if (in_entities_ && reading_ != Reading::Other) {
        group(p);
      }
    }
    finish();
    finish_polyline();
    return std::move(out_);
  }

 private:
  void start(const std::string& e) {
    finish();
    if (e == "SECTION") {
      expect_section_name_ = true;
      reading_ = Reading::Other;
      return;
    }
    if (e == "ENDSEC" || e == "EOF") {
      finish_polyline();
      in_entities_ = false;
      reading_ = Reading::Other;
      return;
    }
    if (!in_entities_) {
      reading_ = Reading::Other;
      return;
    }
    if (e == "VERTEX") {
      reading_ = Reading::Vertex;
      return;
    }
    if (e == "SEQEND") {
      finish_polyline();
      reading_ = Reading::Other;
      return;
    }
    finish_polyline();
    current_ = DxfEntity{};
    if (e == "LWPOLYLINE") {
      reading_ = Reading::LwPoly;
    } else if (e == "POLYLINE") {
      reading_ = Reading::Poly;
      poly_active_ = true;
    } else if (e == "LINE") {
      reading_ = Reading::Line;
      current_.kind = DxfKind::Line;
    } else if (e == "ARC") {
      reading_ = Reading::Arc;
      current_.kind = DxfKind::Arc;
    } else if (e == "CIRCLE") {
      reading_ = Reading::Circle;
      current_.kind = DxfKind::Circle;
    } else if (e == "POINT") {
      reading_ = Reading::Point;
      current_.kind = DxfKind::Point;
    } else {
      reading_ = Reading::Other;
      if (std::find(out_.skipped.begin(), out_.skipped.end(), e) == out_.skipped.end()) out_.skipped.push_back(e);
    }
  }

  void group(const DxfPair& p) {
    switch (p.code) {
      case 8:
        if (reading_ != Reading::Vertex) current_.layer = p.value;
        break;
      case 70:
        if (reading_ != Reading::Vertex) current_.flags = static_cast<int>(dxf_number(p.value, "flags"));
        break;
      case 42: {
        const double b = dxf_number(p.value, "bulge");
        if (b != 0.0) {
          require((reading_ == Reading::LwPoly || reading_ == Reading::Vertex) && !current_.bulges.empty(),
                  "dxf: bulge outside a polyline vertex");
          current_.bulges.back() = b;
        }
        break;
      }
      case 40:
        if (reading_ == Reading::Arc || reading_ == Reading::Circle) {
          current_.radius = dxf_number(p.value, "arc radius");
          have_radius_ = true;
        }
        break;
      case 50:
        if (reading_ == Reading::Arc) {
          current_.start_angle = dxf_number(p.value, "arc start angle");
          have_start_ = true;
        }
        break;
      case 51:
        if (reading_ == Reading::Arc) {
          current_.end_angle = dxf_number(p.value, "arc end angle");
          have_end_ = true;
        }
        break;
      case 10:
        if (reading_ == Reading::Poly) break;
        x_ = dxf_number(p.value, "x");
        have_x_ = true;
        break;
      case 20:
        if (reading_ == Reading::Poly) break;
        require(have_x_, "dxf: y ordinate without a preceding x");
        current_.points.push_back({x_, dxf_number(p.value, "y")});
        current_.bulges.push_back(0.0);
        have_x_ = false;
        break;
      case 11:
        x1_ = dxf_number(p.value, "x2");
        have_x1_ = true;
        break;
      case 21:
        require(have_x1_, "dxf: LINE end y without x");
        y1_ = dxf_number(p.value, "y2");
        break;
      default: break;
    }
  }

  void finish() {
    switch (reading_) {
      case Reading::LwPoly: emit(); break;
      case Reading::Line:
        require(!current_.points.empty() && have_x1_, "dxf: LINE without both end points");
        current_.points.resize(1);
        current_.points.push_back({x1_, y1_});
        emit();
        break;
      case Reading::Arc:
        require(!current_.points.empty() && have_radius_ && have_start_ && have_end_,
                "dxf: ARC without centre, radius or angles");
        current_.points.resize(1);
        emit();
        break;
      case Reading::Circle:
        require(!current_.points.empty() && have_radius_, "dxf: CIRCLE without centre or radius");
        current_.points.resize(1);
        emit();
        break;
      case Reading::Point:
        require(!current_.points.empty(), "dxf: POINT without position");
        current_.points.resize(1);
        emit();
        break;
      default: break;
    }
    have_x_ = have_x1_ = false;
  }

  void finish_polyline() {
    if (!poly_active_) return;
    poly_active_ = false;
    emit();
  }

  void emit() {
    if (current_.kind != DxfKind::Polyline) current_.bulges.clear();
    out_.entities.push_back(std::move(current_));
    current_ = DxfEntity{};
    have_radius_ = have_start_ = have_end_ = false;
  }

  DxfEntities out_;
  DxfEntity current_;
  Reading reading_ = Reading::Other;
  bool in_entities_ = false, expect_section_name_ = false, poly_active_ = false;
  bool have_x_ = false, have_x1_ = false, have_radius_ = false, have_start_ = false, have_end_ = false;
  double x_ = 0, x1_ = 0, y1_ = 0;
};

}

DxfEntities read_dxf_entities(const std::string& text) { return EntityReader().read(tokenise(text)); }

std::string read_dxf_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  require(f.good(), "dxf: cannot open '" + path + "'");
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}
