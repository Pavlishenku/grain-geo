namespace geo_py {

using grain::geo::TunnelSection;

grain::geo::TunnelSegment tunnel_segment_of(const py::dict& d) {
  StrictDict s(d, "tunnel segment");
  grain::geo::TunnelSegment o;
  o.turn = s.get<double>("turn");
  if (s.has("radius")) {
    o.kind = grain::geo::TunnelSegment::Kind::Arc;
    o.radius = s.get<double>("radius"), o.angle = s.get<double>("angle");
  } else {
    o.kind = grain::geo::TunnelSegment::Kind::Line;
    o.length = s.get<double>("length");
  }
  s.done();
  return o;
}

TunnelSection::Symmetry tunnel_symmetry_of(const std::string& name) {
  if (name == "none") return TunnelSection::Symmetry::None;
  if (name == "mirrored") return TunnelSection::Symmetry::Mirrored;
  if (name == "half_model") return TunnelSection::Symmetry::HalfModel;
  throw py::value_error("tunnel section: symmetry 'none', 'mirrored' or 'half_model', got '" + name + "'");
}

TunnelSection tunnel_section_of(const py::dict& d) {
  using Pair = std::pair<double, double>;
  StrictDict s(d, "tunnel section");
  TunnelSection o;
  o.origin = point_of(s.get<Pair>("origin")), o.start = point_of(s.get<Pair>("start"));
  o.start_direction = s.get<double>("start_direction");
  for (const auto& item : s.get<py::list>("segments")) o.segments.push_back(tunnel_segment_of(item.cast<py::dict>()));
  o.symmetry = tunnel_symmetry_of(s.get<std::string>("symmetry"));
  o.lining_thickness = s.get<double>("lining_thickness");
  for (const auto& [a, b] : s.get<std::vector<std::pair<Pair, Pair>>>("dividers")) o.dividers.push_back({point_of(a), point_of(b)});
  for (const auto& [count, length, from, to] : s.get<std::vector<std::tuple<int, double, double, double>>>("bolts"))
    o.bolts.push_back({count, length, from, to});
  o.refinement = s.get<double>("refinement");
  s.done();
  return o;
}

struct LoneTunnel {
  grain::geo::Geometry geometry;
  grain::geo::Structures structures;
  grain::geo::Tunnel tunnel;
};

LoneTunnel lone_tunnel_of(const std::string& name, const py::dict& section, const py::dict& supports) {
  LoneTunnel o;
  grain::geo::TunnelSupports t;
  StrictDict s(supports, "tunnel supports");
  const auto material = [&](const char* key, auto read, auto& list) -> std::optional<int> {
    const py::object m = s.get<py::object>(key);
    if (m.is_none()) return std::nullopt;
    list.push_back(read(m.cast<py::dict>()));
    return static_cast<int>(list.size()) - 1;
  };
  t.lining = material("lining", plate_material_of, o.structures.plate_materials);
  t.temporary = material("temporary", plate_material_of, o.structures.plate_materials);
  t.bolt = material("bolt", embedded_material_of, o.structures.embedded_materials);
  t.free_part = material("free_part", anchor_material_of, o.structures.anchor_materials);
  t.interface_factor = optional_of(s.get<py::object>("interface_factor"));
  t.free_length = s.get<double>("free_length");
  const std::string connection = s.get<std::string>("bolt_connection");
  if (connection != "rigid" && connection != "hinged")
    throw py::value_error("tunnel supports: bolt_connection 'rigid' or 'hinged', got '" + connection + "'");
  t.bolt_connection = connection == "rigid" ? grain::geo::EmbeddedBeam::Connection::Rigid : grain::geo::EmbeddedBeam::Connection::Hinged;
  s.done();
  const TunnelSection sec = tunnel_section_of(section);
  o.tunnel = engine([&] { return grain::geo::add_tunnel(o.geometry, o.structures, name, sec, t); });
  return o;
}

py::list tunnel_sides_list(const std::vector<grain::geo::TunnelSide>& sides) {
  py::list out;
  for (const auto& s : sides) out.append(py::make_tuple(tuple_of(s.a), tuple_of(s.b), s.arc_angle, s.on_axis));
  return out;
}

py::dict tunnel_layout_dict(const grain::geo::TunnelLayout& l) {
  py::list dividers, bolts;
  for (const auto& p : l.dividers) dividers.append(py::make_tuple(tuple_of(p.a), tuple_of(p.b), p.divider));
  for (const auto& b : l.bolts) bolts.append(py::make_tuple(tuple_of(b.head), tuple_of(b.foot), b.row));
  py::dict d;
  d["contour"] = tunnel_sides_list(l.contour);
  d["intrados"] = tunnel_sides_list(l.intrados);
  d["dividers"] = dividers;
  d["bolts"] = bolts;
  d["area"] = l.area;
  d["inner_area"] = l.inner_area;
  d["lining_length"] = l.lining_length;
  d["y_min"] = l.y_min;
  d["y_max"] = l.y_max;
  return d;
}

py::dict tunnel_dict(const LoneTunnel& o) {
  const auto& s = o.structures;
  const auto& t = o.tunnel;
  const auto at = [](int i) { return static_cast<std::size_t>(i); };
  const auto plates = [&](const std::vector<int>& indices) {
    py::list out;
    for (const int p : indices)
      if (p < 0) out.append(py::none());
      else out.append(py::make_tuple(s.plates[at(p)].name, s.plates[at(p)].line));
    return out;
  };
  py::list interfaces, bolts, free_parts, springs;
  for (const int i : t.lining_interfaces)
    if (i < 0) interfaces.append(py::none());
    else interfaces.append(py::make_tuple(s.interfaces[at(i)].name, s.interfaces[at(i)].line, s.interfaces[at(i)].R_inter));
  for (const int b : t.bolts) {
    const auto& beam = s.embedded_beams[at(b)];
    const py::object point = beam.head_point ? py::object(py::int_(*beam.head_point)) : py::object(py::none());
    bolts.append(py::make_tuple(beam.name, tuple_of(beam.head), tuple_of(beam.foot), point));
  }
  for (const int a : t.free_parts)
    if (a < 0) free_parts.append(py::none());
    else free_parts.append(py::make_tuple(s.anchors[at(a)].name, s.anchors[at(a)].point_a));
  for (const int k : t.axis_springs)
    springs.append(py::make_tuple(s.point_springs[at(k)].name, s.point_springs[at(k)].point, s.point_springs[at(k)].k_phi));
  py::dict d;
  d["layout"] = tunnel_layout_dict(t.layout);
  d["geometry"] = geometry_dict(o.geometry);
  d["lining"] = plates(t.lining_plates);
  d["dividers"] = plates(t.divider_plates);
  d["interfaces"] = interfaces;
  d["bolts"] = bolts;
  d["free_parts"] = free_parts;
  d["springs"] = springs;
  return d;
}

grain::geo::Partition clusters_at(const std::vector<std::pair<double, double>>& interiors) {
  grain::geo::Partition p;
  for (const auto& at : interiors) {
    grain::geo::Cluster c;
    c.interior = point_of(at);
    p.clusters.push_back(c);
  }
  return p;
}

decltype(grain::geo::TunnelSequence::method) tunnel_method_of(const py::tuple& m) {
  const std::string kind = m[0].cast<std::string>();
  if (kind == "deconfinement") return grain::geo::Deconfinement{m[1].cast<double>()};
  if (kind == "contraction") return grain::geo::LiningContraction{m[1].cast<double>()};
  if (kind == "shield") return grain::geo::ShieldTunnelling{m[1].cast<double>(), m[2].cast<double>(), m[3].cast<double>()};
  throw py::value_error("tunnel method: 'deconfinement', 'contraction' or 'shield', got '" + kind + "'");
}

std::vector<grain::geo::Phase> lone_tunnel_phases(const LoneTunnel& o, const grain::geo::Partition& partition, const std::vector<bool>& active,
                                                  const grain::geo::TunnelSequence& sequence) {
  grain::geo::Project project;
  project.structures = o.structures;
  project.materials.resize(2);
  grain::geo::Phase before;
  before.cluster_active = active;
  before.cluster_material.assign(active.size(), 0);
  project.phases = {before};
  return grain::geo::tunnel_phases(project, partition, o.tunnel, sequence, 0);
}

py::dict tunnel_phase_dict(const grain::geo::Phase& p) {
  py::list grout;
  for (const auto& l : p.loads) grout.append(py::make_tuple(tuple_of(l.a), tuple_of(l.b), l.arc_angle, l.qy, l.qy_inc, l.y_ref));
  std::vector<bool> lined;
  for (const int m : p.cluster_material) lined.push_back(m == 1);
  py::dict d;
  d["name"] = p.name;
  d["sum_m_stage"] = p.sum_m_stage;
  d["cluster_active"] = p.cluster_active;
  d["cluster_lined"] = lined;
  d["plates"] = p.plate_active;
  d["interfaces"] = p.interface_active;
  d["bolts"] = p.embedded_active;
  d["free_parts"] = p.anchor_active;
  d["springs"] = p.point_spring_active;
  d["contraction"] = p.plate_contraction;
  d["grout"] = grout;
  return d;
}

using LiningPartTuple = std::tuple<std::string, double, double, double, double, double, double, double>;
std::vector<grain::geo::LiningPart> lining_parts_of(const std::vector<LiningPartTuple>& parts) {
  std::vector<grain::geo::LiningPart> out;
  for (const auto& [name, E, nu, A, I, height, spacing, gamma] : parts) out.push_back({name, E, nu, A, I, height, spacing, gamma});
  return out;
}

}

void bind_geo_tunnel(py::module_& mod) {
  using Interiors = std::vector<std::pair<double, double>>;
  mod.def(
      "geo_tunnel",
      [](const std::string& name, const py::dict& section, const py::dict& supports) {
        return geo_py::tunnel_dict(geo_py::lone_tunnel_of(name, section, supports));
      },
      py::arg("name"), py::arg("section"), py::arg("supports"),
      "A tunnel section with its supports: dict(layout, geometry, lining, dividers, interfaces, bolts, free_parts, springs), "
      "the supports by the indices of their lines and points in the geometry dict.");
  mod.def(
      "geo_tunnel_closing_arc",
      [](const py::dict& section) {
        const auto s = geo_py::tunnel_section_of(section);
        const auto arc = engine([&] { return grain::geo::tunnel_closing_arc(s); });
        return std::make_tuple(arc.radius, arc.angle, arc.turn);
      },
      py::arg("section"), "The tangent arc (radius, angle, turn) that closes the segments of a section on its axis.");
  mod.def(
      "geo_tunnel_regions",
      [](const std::string& name, const py::dict& section, const py::dict& supports, const Interiors& interiors) {
        const auto t = geo_py::lone_tunnel_of(name, section, supports);
        const auto regions = engine([&] { return grain::geo::tunnel_regions(t.tunnel, geo_py::clusters_at(interiors)); });
        py::list out;
        for (const auto& r : regions) {
          py::dict d;
          d["core"] = r.core, d["lining"] = r.lining, d["sides"] = r.sides, d["dividers"] = r.dividers;
          d["centre"] = geo_py::tuple_of(r.centre);
          out.append(d);
        }
        return out;
      },
      py::arg("name"), py::arg("section"), py::arg("supports"), py::arg("interiors"),
      "The parts of the excavation from the top: dict(core, lining, sides, dividers, centre), the clusters numbered from 0 "
      "in the order of their interior points.");
  mod.def(
      "geo_tunnel_phases",
      [](const std::string& name, const py::dict& section, const py::dict& supports, const Interiors& interiors,
         const std::vector<bool>& active, const py::tuple& method, const std::vector<std::vector<int>>& stages, bool lining_soil) {
        const auto t = geo_py::lone_tunnel_of(name, section, supports);
        grain::geo::TunnelSequence sequence{geo_py::tunnel_method_of(method), stages, std::nullopt};
        if (lining_soil) sequence.lining_soil = 1;
        const auto phases = engine([&] { return geo_py::lone_tunnel_phases(t, geo_py::clusters_at(interiors), active, sequence); });
        py::list out;
        for (const auto& p : phases) out.append(geo_py::tunnel_phase_dict(p));
        return out;
      },
      py::arg("name"), py::arg("section"), py::arg("supports"), py::arg("interiors"), py::arg("active"), py::arg("method"),
      py::arg("stages"), py::arg("lining_soil"),
      "The phases of the construction of a tunnel after a phase whose active clusters are given: method ('deconfinement', "
      "ratio), ('contraction', loss) or ('shield', loss, pressure, pressure_inc); lining_soil: a thick lining has a material.");
  mod.def(
      "geo_panet_deconfinement",
      [](double distance, double radius) { return engine([&] { return grain::geo::panet_deconfinement(distance, radius); }); },
      py::arg("distance"), py::arg("radius"),
      "The deconfinement ratio at a distance behind the face of an unsupported circular tunnel (Panet, 1995).");
  mod.def(
      "geo_combined_lining",
      [](const std::string& name, const std::vector<geo_py::LiningPartTuple>& parts) {
        const auto m = engine([&] { return grain::geo::combined_lining(name, geo_py::lining_parts_of(parts)); });
        return std::make_tuple(m.EA, m.EI, m.w);
      },
      py::arg("name"), py::arg("parts"),
      "(EA, EI, w) of a lining of parts (name, E, nu, A, I, height, spacing, gamma) working together.");
  mod.def(
      "geo_lining_part_forces",
      [](const std::vector<geo_py::LiningPartTuple>& parts, double N, double Q, double M) {
        std::vector<std::tuple<double, double, double, double, double>> out;
        for (const auto& f : engine([&] { return grain::geo::lining_part_forces(geo_py::lining_parts_of(parts), N, Q, M); }))
          out.emplace_back(f.N, f.Q, f.M, f.sigma_left, f.sigma_right);
        return out;
      },
      py::arg("parts"), py::arg("N"), py::arg("Q"), py::arg("M"),
      "(N, Q, M, sigma_left, sigma_right) of each part of a combined lining from the forces of the plate.");
}
