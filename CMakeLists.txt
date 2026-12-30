cmake_minimum_required(VERSION 3.26)
project(grain VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(GRAIN_NATIVE "Build with -march=native" OFF)
option(GRAIN_SANITIZE "Build with -fsanitize=address,undefined" OFF)
if(GRAIN_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(grain STATIC
  src/grain/least_squares.cpp
  src/grain/distributions.cpp
  src/grain/sampling.cpp
  src/grain/design_point.cpp
  src/grain/json.cpp
  src/grain/json_patch.cpp
  src/grain/http_message.cpp
  src/grain/local_server.cpp
  src/grain/model.cpp
  src/grain/sections.cpp
  src/grain/element.cpp
  src/grain/assembly.cpp
  src/grain/linsolve.cpp
  src/grain/ordering.cpp
  src/grain/supernodal.cpp
  src/grain/supernodal_tree.cpp
  src/grain/supernodal_lu.cpp
  src/grain/drying.cpp
  src/grain/statics.cpp
  src/grain/section_cut.cpp
  src/grain/plastic_hinge.cpp
  src/grain/rc_beam_nl.cpp
  src/grain/shell_plastic.cpp
  src/grain/profiles.cpp
  src/grain/pushover.cpp
  src/grain/nldyn.cpp
  src/grain/thermal_profile.cpp
  src/grain/ec3.cpp
  src/grain/ec4.cpp
  src/grain/composite.cpp
  src/grain/ec2_section.cpp
  src/grain/contour_integrals.cpp
  src/grain/section_losses.cpp
  src/grain/section_service.cpp
  src/grain/section_sls.cpp
  src/grain/resal.cpp
  src/grain/wood_armer.cpp
  src/grain/soil_springs.cpp
  src/grain/link_history.cpp
  src/grain/track_bridge.cpp
  src/grain/qp.cpp
  src/grain/cable_tuning.cpp
  src/grain/rail_dynamics.cpp
  src/grain/nldyn_model.cpp
  src/grain/capped_dyn.cpp
  src/grain/traffic_surface.cpp
  src/grain/link_nl.cpp
  src/grain/area_load.cpp
  src/grain/shell_tendon.cpp
  src/grain/edge_springs.cpp
  src/grain/corot_warping.cpp
  src/grain/ec2_design.cpp
  src/grain/warping.cpp
  src/grain/eigsolve.cpp
  src/grain/dynamics.cpp
  src/grain/nonlinear.cpp
  src/grain/cable.cpp
  src/grain/influence.cpp
  src/grain/launching.cpp
  src/grain/footbridge.cpp
  src/grain/tangent.cpp
  src/grain/accidental.cpp
  src/grain/traffic.cpp
  src/grain/prestress.cpp
  src/grain/prestress_tools.cpp
  src/grain/phasing.cpp
  src/grain/phasing_check.cpp
  src/grain/traveler.cpp
  src/grain/creep.cpp
  src/grain/envelope.cpp
  src/grain/etude.cpp
  src/grain/combos_ec0.cpp
  src/grain/fiber.cpp
  src/grain/fire.cpp
  src/grain/wind.cpp
  src/grain/diagnostics.cpp
  src/grain/legacy.cpp
  src/grain/legacy_lang.cpp
  src/grain/legacy_run.cpp
  src/grain/legacy_syntaxe.cpp
  src/grain/legacy_cables.cpp
  src/grain/legacy_trace.cpp
  src/grain/legacy_domains.cpp
  src/grain/legacy_edit.cpp
  src/grain/tapered.cpp
  src/grain/bef.cpp
  src/grain/matlaws.cpp
  src/grain/surch.cpp
  src/grain/draw.cpp
  src/grain/soilzones.cpp
  src/grain/eig_ext.cpp
  src/grain/heat2d.cpp
  src/grain/substructure.cpp
  src/grain/rotating.cpp
  src/grain/hinge_law.cpp
  src/grain/continuum.cpp
  src/grain/geo/mohr_coulomb.cpp
  src/grain/geo/hardening_soil.cpp
  src/grain/geo/modified_cam_clay.cpp
  src/grain/geo/barcelona.cpp
  src/grain/geo/casm.cpp
  src/grain/geo/critical_state_point.cpp
  src/grain/geo/norsand.cpp
  src/grain/geo/sanisand_ms.cpp
  src/grain/geo/hypoplasticity.cpp
  src/grain/geo/ubc3d.cpp
  src/grain/geo/large_strain_consolidation.cpp
  src/grain/geo/monopile.cpp
  src/grain/geo/monopile_beam.cpp
  src/grain/geo/monopile_curves.cpp
  src/grain/geo/monopile_modes.cpp
  src/grain/geo/pm4_law.cpp
  src/grain/geo/pm4sand.cpp
  src/grain/geo/pm4silt.cpp
  src/grain/geo/concrete.cpp
  src/grain/geo/rock_creep.cpp
  src/grain/geo/swelling.cpp
  src/grain/geo/viscoelastic.cpp
  src/grain/geo/shared_library.cpp
  src/grain/geo/user_model.cpp
  src/grain/geo/sekiguchi_ohta.cpp
  src/grain/geo/shansep.cpp
  src/grain/geo/hoek_brown.cpp
  src/grain/geo/anisotropic_elasticity.cpp
  src/grain/geo/jointed_rock.cpp
  src/grain/geo/cone_return.cpp
  src/grain/geo/ngi_adp.cpp
  src/grain/geo/small_strain.cpp
  src/grain/geo/soft_soil.cpp
  src/grain/geo/principal_space.cpp
  src/grain/geo/principal_return.cpp
  src/grain/geo/initial_stress.cpp
  src/grain/geo/calibration.cpp
  src/grain/geo/lab_test.cpp
  src/grain/geo/cyclic_clay.cpp
  src/grain/geo/liquefaction.cpp
  src/grain/geo/mesh.cpp
  src/grain/geo/project.cpp
  src/grain/geo/consolidation.cpp
  src/grain/geo/permeability.cpp
  src/grain/geo/cpt.cpp
  src/grain/geo/cpt_reader.cpp
  src/grain/geo/hydraulic_sets.cpp
  src/grain/geo/dynamic_model.cpp
  src/grain/geo/dynamic_phase.cpp
  src/grain/geo/excess_pressure.cpp
  src/grain/geo/hydrodynamic_mass.cpp
  src/grain/geo/modal_phase.cpp
  src/grain/geo/dynamic_signal.cpp
  src/grain/geo/ground_motion.cpp
  src/grain/geo/motion_record.cpp
  src/grain/geo/free_field.cpp
  src/grain/geo/phase_equations.cpp
  src/grain/geo/phase_solver.cpp
  src/grain/geo/soil_point.cpp
  src/grain/geo/soil_validation.cpp
  src/grain/geo/arc_length.cpp
  src/grain/geo/subspace_accelerator.cpp
  src/grain/geo/mechanism.cpp
  src/grain/geo/triangle_element.cpp
  src/grain/geo/predicates.cpp
  src/grain/geo/arc.cpp
  src/grain/geo/tunnel_section.cpp
  src/grain/geo/tunnel_project.cpp
  src/grain/geo/combined_lining.cpp
  src/grain/geo/design_approach.cpp
  src/grain/geo/soil_parameter.cpp
  src/grain/geo/study_run.cpp
  src/grain/geo/parameter_study.cpp
  src/grain/geo/reliability.cpp
  src/grain/geo/partition.cpp
  src/grain/geo/delaunay.cpp
  src/grain/geo/geometry_mesh.cpp
  src/grain/geo/structure_elements.cpp
  src/grain/geo/structure_model.cpp
  src/grain/geo/structure_validation.cpp
  src/grain/geo/material_file.cpp
  src/grain/geo/material_library.cpp
  src/grain/geo/embedded_beam.cpp
  src/grain/geo/skin_friction.cpp
  src/grain/geo/boreholes.cpp
  src/grain/geo/dxf_geometry.cpp
  src/grain/geo/mesh_edges.cpp
  src/grain/geo/mesh_locator.cpp
  src/grain/geo/stress_measures.cpp
  src/grain/geo/step_record.cpp
  src/grain/geo/calculation_journal.cpp
  src/grain/geo/calculation_queue.cpp
  src/grain/geo/stress_recovery.cpp
  src/grain/geo/result_export.cpp
  src/grain/geo/mesh_section.cpp
  src/grain/geo/pore_water.cpp
  src/grain/geo/hydraulic.cpp
  src/grain/geo/flow.cpp
  src/grain/geo/flow_system.cpp
  src/grain/geo/advection.cpp
  src/grain/geo/water_properties.cpp
  src/grain/geo/transport.cpp
  src/grain/geo/updated_mesh.cpp
  src/grain/geo/thermal_phase.cpp
  src/grain/geo/structure_temperature.cpp
  src/grain/geo/thermal_material.cpp
  src/grain/geo/heat_system.cpp
  src/grain/geo/heat.cpp
  src/grain/geo/fully_coupled.cpp
  src/grain/lem/soil_columns.cpp
  src/grain/lem/sliced_mass.cpp
  src/grain/lem/strength.cpp
  src/grain/lem/loads.cpp
  src/grain/lem/equilibrium.cpp
  src/grain/lem/sarma.cpp
  src/grain/lem/slope.cpp
  src/grain/lem/drawdown.cpp
  src/grain/lem/newmark.cpp
  src/grain/lem/search.cpp
  src/grain/lem/stress_field.cpp
  src/grain/lem/reliability.cpp
  src/grain/traffic_groups.cpp
  src/grain/traffic_fatigue.cpp
  src/grain/rail_fatigue.cpp
  src/grain/traffic_multi.cpp
  src/grain/traffic_transverse.cpp
  src/grain/rail_actions.cpp
  src/grain/intensity_law.cpp
  src/grain/influence_scatter.cpp
  src/grain/wind_turbulence.cpp
  src/grain/wind_buffeting.cpp
  src/grain/wind_equivalent.cpp
  src/grain/wind_flutter.cpp
  src/grain/wind_synthesis.cpp
  src/grain/combination.cpp
  src/grain/firechain.cpp
  src/grain/springmass.cpp
  src/grain/io.cpp
  src/grain/mesh2d.cpp
  src/grain/suspension.cpp
  src/grain/influence_surface.cpp
  src/grain/section_exact.cpp
  src/grain/dxf_entities.cpp
  src/grain/section_stress.cpp
  src/grain/thinwall.cpp
  src/grain/thinwall_morphology.cpp
  src/grain/shell.cpp
  src/grain/hereditary.cpp
  src/grain/fiber_frame.cpp
  src/grain/rc.cpp
  src/grain/slabmesh.cpp
  src/grain/fiber_hyst.cpp
  src/grain/catalog.cpp
  src/grain/parallel.cpp
  src/grain/script.cpp
  src/grain/param/value.cpp
  src/grain/param/helpers.cpp
  src/grain/param/components_model.cpp
  src/grain/param/components_analyze.cpp
  src/grain/param/document.cpp
  src/grain/param/expr.cpp
  src/grain/param/components_math.cpp
  src/grain/param/components_lists.cpp
  src/grain/param/components_sets.cpp
  src/grain/param/components_grid.cpp
  src/grain/param/components_stability.cpp
  src/grain/param/components_results.cpp
  src/grain/param/components_section.cpp
  src/grain/param/components_prestress.cpp
  src/grain/param/components_import.cpp
  src/grain/param/components_baked.cpp
  src/grain/param/components_cluster.cpp
  src/grain/param/units.cpp
  src/grain/param/diff.cpp
  src/grain/param/components_moving.cpp
)
target_include_directories(grain PUBLIC src third_party/eigen)
find_package(Threads REQUIRED)
target_link_libraries(grain PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
  target_link_libraries(grain PUBLIC ws2_32)
endif()
if(MSVC)
  target_compile_options(grain PUBLIC /bigobj /utf-8 /permissive- /W3)
  target_compile_definitions(grain PUBLIC _USE_MATH_DEFINES NOMINMAX)
  target_compile_options(grain PRIVATE /MP)
else()
  target_compile_options(grain PRIVATE -Wall -Wextra)
endif()
target_compile_definitions(grain PRIVATE GRAIN_VERSION="${PROJECT_VERSION}")
if(GRAIN_NATIVE)
  target_compile_options(grain PUBLIC -march=native -ffp-contract=off)
endif()

add_executable(grain_cli cli/main.cpp)
target_link_libraries(grain_cli PRIVATE grain)
target_compile_definitions(grain_cli PRIVATE GRAIN_VERSION="${PROJECT_VERSION}")
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/grain_bench.cpp)
  add_executable(grain_bench EXCLUDE_FROM_ALL bench/grain_bench.cpp)
  target_link_libraries(grain_bench PRIVATE grain)
endif()
set_target_properties(grain_cli PROPERTIES OUTPUT_NAME grain)
if(SKBUILD)
  install(TARGETS grain_cli RUNTIME DESTINATION ${SKBUILD_SCRIPTS_DIR})
endif()

option(GRAIN_PYTHON "Build the grain Python module" ON)
if(GRAIN_PYTHON AND NOT GRAIN_SANITIZE)
  find_package(Python3 COMPONENTS Interpreter Development.Module)
  if(Python3_Development.Module_FOUND)
    set_target_properties(grain PROPERTIES POSITION_INDEPENDENT_CODE ON)
    Python3_add_library(_grain MODULE WITH_SOABI src/grain/py/grain_py.cpp)
    target_include_directories(_grain PRIVATE third_party/pybind11/include)
    target_link_libraries(_grain PRIVATE grain)
    target_compile_definitions(_grain PRIVATE GRAIN_VERSION="${PROJECT_VERSION}")
    set_target_properties(_grain PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python/grain
      CXX_VISIBILITY_PRESET hidden)
    add_custom_target(grain_python ALL
      COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different
              ${CMAKE_SOURCE_DIR}/python/grain ${CMAKE_BINARY_DIR}/python/grain
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              ${CMAKE_SOURCE_DIR}/src/grain/geo/udsm.h ${CMAKE_BINARY_DIR}/python/grain/udsm.h
      DEPENDS _grain
      COMMENT "grain: python/grain -> build/python/grain")
    if(SKBUILD)
      install(TARGETS _grain LIBRARY DESTINATION grain)
      install(DIRECTORY ${CMAKE_SOURCE_DIR}/python/grain/ DESTINATION grain
              PATTERN "__pycache__" EXCLUDE PATTERN "*.pyc" EXCLUDE)
      install(FILES ${CMAKE_SOURCE_DIR}/src/grain/geo/udsm.h DESTINATION grain)
    endif()
  else()
    message(STATUS "grain: Python development files not found — the Python module is not built")
  endif()
endif()
