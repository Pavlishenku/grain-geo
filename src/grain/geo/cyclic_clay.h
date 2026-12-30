#pragma once
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "grain/geo/project.h"

namespace grain::geo {

struct StrainContour {
  double strain = 0;
  std::vector<double> cycles;
  std::vector<double> stress_ratio;
};
struct CyclicContours {
  std::vector<StrainContour> contours;
};
void validate_cyclic_contours(const CyclicContours& c);

std::optional<double> cyclic_strain(const CyclicContours& c, double stress_ratio, double cycles);
std::optional<double> cycles_to_strain(const CyclicContours& c, double stress_ratio, double strain);

struct LoadParcel {
  double load_ratio = 0;
  double cycles = 0;
};
struct ParcelAccumulation {
  double stress_ratio = 0;
  double start_strain = 0, start_cycles = 0;
  double end_strain = 0, end_cycles = 0;
};
struct StrainAccumulation {
  double scale = 0;
  std::vector<ParcelAccumulation> parcels;
  bool failed = false;
  double equivalent_cycles() const { return parcels.empty() ? 0 : parcels.back().end_cycles; }
};
StrainAccumulation accumulate_strain(const CyclicContours& c, const std::vector<LoadParcel>& storm, double scale);
StrainAccumulation storm_at_failure(const CyclicContours& c, const std::vector<LoadParcel>& storm);

struct ContourDiagram {
  double cycles = 1;
  std::vector<double> average_strain;
  std::vector<double> cyclic_strain;
  std::vector<std::vector<std::array<double, 2>>> nodes;
};
void validate_contour_diagram(const ContourDiagram& d);
ContourDiagram diagram_at(const std::vector<ContourDiagram>& diagrams, double cycles);
double mobilisation_in_place(const ContourDiagram& d);

struct ContourPoint {
  double average_stress = 0, cyclic_stress = 0;
  double average_strain = 0, cyclic_strain = 0;
};
std::vector<ContourPoint> contour_path(const ContourDiagram& d, double slope, int steps);

enum class CyclicCurve { Cyclic, Average, Total };
struct StressStrainPoint {
  double strain = 0, stress = 0;
};
std::vector<StressStrainPoint> stress_strain_curve(const std::vector<ContourPoint>& path, CyclicCurve type, bool extension);

struct CyclicTest {
  std::vector<StressStrainPoint> curve;
};
struct CyclicClayFit {
  double shear_modulus = 0;
  double strength_compression = 0, strength_simple_shear = 0, strength_extension = 0;
  double gamma_f_compression = 0, gamma_f_simple_shear = 0, gamma_f_extension = 0;
  double tau_0 = 0;
  double gap = 0;
};
CyclicClayFit fit_cyclic_clay(const CyclicTest& compression, const CyclicTest& simple_shear, const CyclicTest& extension,
                              std::optional<double> shear_modulus = std::nullopt);
struct CyclicNgiAdp {
  double active_strength = 0;
  SoilMaterial::NgiAdp ngi_adp;
};
CyclicNgiAdp ngi_adp_of(const CyclicClayFit& fit, double compression_ratio = 0.99);
double cyclic_clay_stress(double strain, double shear_modulus, double strength, double gamma_f, double tau_0);

CyclicContours read_cyclic_contours(std::string_view text);
struct ContourDiagrams {
  std::vector<ContourDiagram> triaxial, simple_shear;
};
ContourDiagrams read_contour_diagrams(std::string_view text);

}
