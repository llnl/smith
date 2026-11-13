// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file lce_rotating_director_buckling.cpp
 * @brief Buckle and heat an LCE beam whose director rotates continuously through its thickness.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <memory>
#include <numbers>
#include <vector>

#include "axom/CLI11.hpp"
#include "axom/slic.hpp"
#include "mfem.hpp"

#include "smith/smith_config.hpp"

#include "smith/differentiable_numerics/differentiable_physics.hpp"
#include "smith/differentiable_numerics/paraview_writer.hpp"
#include "smith/differentiable_numerics/solid_mechanics_system.hpp"
#include "smith/infrastructure/application_manager.hpp"
#include "smith/infrastructure/logger.hpp"
#include "smith/numerics/functional/geometry.hpp"
#include "smith/numerics/solver_config.hpp"
#include "smith/physics/mesh.hpp"
#include "smith/physics/state/state_manager.hpp"

#include "thermoelastic_material.hpp"

namespace {

constexpr int DIM = 3;
constexpr int ORDER = 1;
constexpr double BEAM_LENGTH = 10.0;
constexpr double BEAM_THICKNESS = 0.2;
constexpr double BEAM_WIDTH = 0.4;
constexpr double Y_MIN = 0.0;
constexpr double Y_MAX = Y_MIN + BEAM_THICKNESS;
constexpr double COLD_TEMPERATURE = 300.0;
constexpr double HOT_TEMPERATURE = 400.0;
constexpr double BUCKLING_DURATION = 1.0;
constexpr double HEATING_DURATION = 1.0;
constexpr double HEATING_RAMP_FRACTION = 0.75;
constexpr double FINAL_END_SHORTENING = 0.6;
constexpr double DOWNWARD_BRANCH_SELECTION_TRACTION = 1.0e-4;
constexpr int BUCKLING_STEPS = 20;
constexpr int HEATING_STEPS = 40;

double temperatureAtTime(double time)
{
  const double heating_fraction =
      std::clamp((time - BUCKLING_DURATION) / (HEATING_RAMP_FRACTION * HEATING_DURATION), 0.0, 1.0);
  return COLD_TEMPERATURE + heating_fraction * (HOT_TEMPERATURE - COLD_TEMPERATURE);
}

}  // namespace

int main(int argc, char* argv[])
{
  smith::ApplicationManager application_manager(argc, argv);

  int in_plane_mesh_scale = 10;
  axom::CLI::App app{"Three-dimensional rotating-director LCE buckling example"};
  app.add_option("--in-plane-mesh-scale", in_plane_mesh_scale, "Multiplier for the x and y element counts")
      ->check(axom::CLI::PositiveNumber);
  app.set_help_flag("--help");
  CLI11_PARSE(app, argc, argv);

  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "lce_rotating_director_buckling");

  auto mesh = std::make_shared<smith::Mesh>(
      mfem::Mesh::MakeCartesian3D(in_plane_mesh_scale * 80, in_plane_mesh_scale * 4, 2, mfem::Element::HEXAHEDRON,
                                  BEAM_LENGTH, BEAM_THICKNESS, BEAM_WIDTH),
      "lce_rotating_director_mesh", 0, 0);

  constexpr double boundary_tolerance = 1.0e-8;
  mesh->addDomainOfBoundaryElements("left_end", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[0] < boundary_tolerance;
  });
  mesh->addDomainOfBoundaryElements("right_end", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[0] > BEAM_LENGTH - boundary_tolerance;
  });
  mesh->addDomainOfBoundaryElements("y_min_face", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[1] < Y_MIN + boundary_tolerance;
  });
  mesh->addDomainOfBoundaryElements("y_max_face", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[1] > Y_MAX - boundary_tolerance;
  });

  smith::LinearSolverOptions linear_options{.linear_solver = smith::LinearSolver::CG,
                                            .preconditioner = smith::Preconditioner::HypreJacobi,
                                            .relative_tol = 1.0e-10,
                                            .absolute_tol = 1.0e-14,
                                            .max_iterations = 10000,
                                            .print_level = 0};
  smith::NonlinearSolverOptions nonlinear_options{
      .nonlin_solver = smith::NonlinearSolver::TrustRegion,
      .relative_tol = 1.0e-8,
      .absolute_tol = 1.0e-10,
      .max_iterations = 200,
      .print_level = 1,
      .subspace_option = smith::SubSpaceOptions::WHEN_INDEFINITE_OR_BOUNDARY,
      .num_leftmost = 2,
      .num_previous_steps = 4};

  smith::SolidMechanicsOptions solid_options{.enable_stress_output = true, .output_cauchy_stress = true};
  auto solid_system = smith::buildSolidMechanicsSystem<DIM, ORDER, smith::QuasiStaticSecondOrderTimeIntegrationRule>(
      nonlinear_options, linear_options, solid_options, mesh, smith::FieldType<smith::H1<ORDER>>("temperature"),
      smith::FieldType<smith::H1<ORDER>>("director_angle"));

  smith::examples::kevin::RotatingDirectorThermomechanicalLCE<DIM> material;
  material.T0 = COLD_TEMPERATURE;
  material.reference_temperature = COLD_TEMPERATURE;
  material.alpha = 0.1;
  solid_system->setMaterial(material, mesh->entireBodyName());

  solid_system->setDisplacementBC(mesh->domain("left_end"));
  solid_system->disp_bc->setVectorBCs<DIM>(
      mesh->domain("right_end"), std::vector<int>{0}, [](double time, smith::tensor<double, DIM>) {
        smith::tensor<double, DIM> displacement{};
        displacement[0] = -FINAL_END_SHORTENING * std::clamp(time / BUCKLING_DURATION, 0.0, 1.0);
        return displacement;
      });
  solid_system->disp_bc->setFixedVectorBCs<DIM>(mesh->domain("right_end"), std::vector<int>{1, 2});

  solid_system->addTraction("y_max_face", [](double time, auto position, auto, auto, auto, auto, auto... /*unused*/) {
    auto traction = 0.0 * position;
    const double buckling_fraction = std::clamp(time / BUCKLING_DURATION, 0.0, 1.0);
    if (time < BUCKLING_DURATION) {
      traction[1] = -4.0 * DOWNWARD_BRANCH_SELECTION_TRACTION * buckling_fraction * (1.0 - buckling_fraction);
    }
    return traction;
  });

  auto field_store = solid_system->field_store;
  auto temperature = field_store->getParameter("param_temperature");
  auto director_angle = field_store->getParameter("param_director_angle");
  director_angle.get()->setFromFieldFunction([](smith::tensor<double, DIM> position) {
    return 0.5 * std::numbers::pi * (position[1] - Y_MIN) / (Y_MAX - Y_MIN);
  });
  auto update_temperature = [&](double time) {
    const double prescribed_temperature = temperatureAtTime(time);
    temperature.get()->setFromFieldFunction([=](smith::tensor<double, DIM>) { return prescribed_temperature; });
  };

  auto initial_displacement = [](smith::tensor<double, DIM>) { return smith::tensor<double, DIM>{}; };
  field_store->getField("displacement_solve_state").get()->setFromFieldFunction(initial_displacement);
  field_store->getField("displacement").get()->setFromFieldFunction(initial_displacement);
  *field_store->getField("velocity").get() = 0.0;
  *field_store->getField("acceleration").get() = 0.0;

  const double dt = BUCKLING_DURATION / BUCKLING_STEPS;
  update_temperature(0.0);
  {
    const smith::TimeInfo initial_time_info(-dt, dt);
    SLIC_INFO_ROOT("Solving the cold rotating-director initial equilibrium");
    smith::logger::flush();
    const auto initial_solution = solid_system->solve(initial_time_info).front();
    *field_store->getField("displacement_solve_state").get() = *initial_solution.get();
    *field_store->getField("displacement").get() = *initial_solution.get();

    const auto initial_stress = solid_system->stress_output_system->solve(initial_time_info).front();
    *field_store->getField("stress").get() = *initial_stress.get();
  }
  field_store->graph()->reset_graph();

  auto physics = smith::makeDifferentiablePhysics(solid_system, "lce_rotating_director_buckling");
  auto writer = smith::createParaviewWriter(
      *mesh, physics->getFieldStatesAndParamStates(), "paraview_lce_rotating_director_buckling",
      smith::ParaviewWriter::Options{.write_duals = false});

  auto write_output = [&]() {
    writer.write(physics->cycle(), physics->time(), physics->getFieldStatesAndParamStates());
    const double maximum_temperature = smith::max(physics->parameter("param_temperature"));
    SLIC_INFO_ROOT(std::format("cycle {}: time = {}, temperature = {}", physics->cycle(), physics->time(),
                               maximum_temperature));
    smith::logger::flush();
  };

  write_output();
  for (int step = 0; step < BUCKLING_STEPS; ++step) {
    update_temperature(physics->time() + dt);
    physics->advanceTimestep(dt);
    write_output();
  }

  const double heating_dt = HEATING_DURATION / HEATING_STEPS;
  for (int step = 0; step < HEATING_STEPS; ++step) {
    update_temperature(physics->time() + heating_dt);
    physics->advanceTimestep(heating_dt);
    write_output();
  }

  return 0;
}
