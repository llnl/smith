// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file lce_bilayer_buckling.cpp
 * @brief Buckle a cold three-dimensional passive/LCE bilayer downward, then invert it by heating the LCE.
 */

#include <algorithm>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <utility>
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
constexpr double BEAM_WIDTH = 1.0;
constexpr double ACTIVE_LAYER_FRACTION = 0.25;
constexpr double COLD_TEMPERATURE = 300.0;
constexpr double HOT_TEMPERATURE = 410.0;
constexpr double BUCKLING_DURATION = 1.0;
constexpr double HEATING_DURATION = 1.0;
constexpr double HEATING_RAMP_FRACTION = 0.75;
constexpr double FINAL_END_SHORTENING = 0.2;
constexpr double PASSIVE_TO_LCE_STIFFNESS_RATIO = 10.0;
constexpr double DOWNWARD_BRANCH_SELECTION_TRACTION = 1.0e-4;
constexpr double UPWARD_BRANCH_SELECTION_TRACTION = 1.0e-2;
constexpr int BUCKLING_STEPS = 30;
constexpr int HEATING_STEPS = 80;

double temperatureAtTime(double time)
{
  const double heating_fraction =
      std::clamp((time - BUCKLING_DURATION) / (HEATING_RAMP_FRACTION * HEATING_DURATION), 0.0, 1.0);
  return COLD_TEMPERATURE + heating_fraction * (HOT_TEMPERATURE - COLD_TEMPERATURE);
}

std::pair<double, double> displacementExtrema(const smith::FiniteElementState& displacement, int component)
{
  const auto& space = displacement.space();
  const auto& grid_function = displacement.gridFunction();
  double local_minimum = std::numeric_limits<double>::max();
  double local_maximum = std::numeric_limits<double>::lowest();
  for (int degree_of_freedom = 0; degree_of_freedom < space.GetNDofs(); ++degree_of_freedom) {
    const double value = grid_function[space.DofToVDof(degree_of_freedom, component)];
    local_minimum = std::min(local_minimum, value);
    local_maximum = std::max(local_maximum, value);
  }

  double global_minimum = 0.0;
  double global_maximum = 0.0;
  MPI_Allreduce(&local_minimum, &global_minimum, 1, MPI_DOUBLE, MPI_MIN, displacement.comm());
  MPI_Allreduce(&local_maximum, &global_maximum, 1, MPI_DOUBLE, MPI_MAX, displacement.comm());
  return {global_minimum, global_maximum};
}

}  // namespace

int main(int argc, char* argv[])
{
  smith::ApplicationManager application_manager(argc, argv);

  int in_plane_mesh_scale = 1;
  axom::CLI::App app{"Three-dimensional LCE bilayer buckling example"};
  app.add_option("--in-plane-mesh-scale", in_plane_mesh_scale, "Multiplier for the x and y element counts")
      ->check(axom::CLI::PositiveNumber);
  app.set_help_flag("--help");
  CLI11_PARSE(app, argc, argv);

  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "lce_bilayer_buckling");

  auto mesh = std::make_shared<smith::Mesh>(
      mfem::Mesh::MakeCartesian3D(in_plane_mesh_scale * 80, in_plane_mesh_scale * 4, 2, mfem::Element::HEXAHEDRON,
                                  BEAM_LENGTH, BEAM_THICKNESS, BEAM_WIDTH),
      "lce_bilayer_mesh", 0, 0);

  constexpr double boundary_tolerance = 1.0e-8;
  mesh->addDomainOfBoundaryElements("left_end", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[0] < boundary_tolerance;
  });
  mesh->addDomainOfBoundaryElements("right_end", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[0] > BEAM_LENGTH - boundary_tolerance;
  });
  mesh->addDomainOfBoundaryElements("top_face", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[1] > BEAM_THICKNESS - boundary_tolerance;
  });
  mesh->addDomainOfBodyElements("lce_layer", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[1] < ACTIVE_LAYER_FRACTION * BEAM_THICKNESS;
  });
  mesh->addDomainOfBodyElements("passive_layer", [](std::vector<smith::vec3> vertices, int) {
    return smith::average(vertices)[1] >= ACTIVE_LAYER_FRACTION * BEAM_THICKNESS;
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
      nonlinear_options, linear_options, solid_options, mesh, smith::FieldType<smith::H1<ORDER>>("temperature"));

  smith::examples::kevin::ThermomechanicalLCE<DIM> lce_material;
  // T0 is the constitutive reference used in the spontaneous stretch. Matching it to the initial temperature makes
  // the undeformed cold layer stress-free. The milder coupling keeps the heated laminate globally compressed.
  lce_material.T0 = COLD_TEMPERATURE;
  lce_material.reference_temperature = COLD_TEMPERATURE;
  lce_material.alpha = 0.5;

  auto passive_material = lce_material;
  passive_material.Smax = 0.0;
  passive_material.youngs_modulus = PASSIVE_TO_LCE_STIFFNESS_RATIO * lce_material.youngs_modulus;

  solid_system->setMaterial(lce_material, "lce_layer");
  solid_system->setMaterial(passive_material, "passive_layer");

  solid_system->setDisplacementBC(mesh->domain("left_end"));
  solid_system->disp_bc->setVectorBCs<DIM>(
      mesh->domain("right_end"), std::vector<int>{0}, [](double time, smith::tensor<double, DIM>) {
        smith::tensor<double, DIM> displacement{};
        const double compression_fraction = std::clamp(time / BUCKLING_DURATION, 0.0, 1.0);
        displacement[0] = -FINAL_END_SHORTENING * compression_fraction;
        return displacement;
      });
  solid_system->disp_bc->setFixedVectorBCs<DIM>(mesh->domain("right_end"), std::vector<int>{1, 2});

  // Small transverse loads select the desired branch near each instability. The upward load is retained as a geometric
  // imperfection surrogate so that the quasistatic root finder does not track the unstable flat equilibrium.
  solid_system->addTraction("top_face", [](double time, auto position, auto, auto, auto, auto, auto... /*unused*/) {
    auto traction = 0.0 * position;
    const double buckling_fraction = std::clamp(time / BUCKLING_DURATION, 0.0, 1.0);
    if (time < BUCKLING_DURATION) {
      traction[1] = -4.0 * DOWNWARD_BRANCH_SELECTION_TRACTION * buckling_fraction * (1.0 - buckling_fraction);
    } else {
      const double heating_fraction =
          std::clamp((time - BUCKLING_DURATION) / (HEATING_RAMP_FRACTION * HEATING_DURATION), 0.0, 1.0);
      traction[1] = UPWARD_BRANCH_SELECTION_TRACTION * heating_fraction;
    }
    return traction;
  });

  auto field_store = solid_system->field_store;
  auto temperature = field_store->getParameter("param_temperature");
  auto update_temperature = [&](double time) {
    const double prescribed_temperature = temperatureAtTime(time);
    temperature.get()->setFromFieldFunction([=](smith::tensor<double, DIM>) { return prescribed_temperature; });
  };

  // Change this function to provide a non-flat initial displacement. It seeds both the nonlinear solve and the
  // quasistatic history. A nonzero field is an initial deformation, not automatically a stress-free reference shape.
  auto initial_displacement = [](smith::tensor<double, DIM>) { return smith::tensor<double, DIM>{}; };
  field_store->getField("displacement_solve_state").get()->setFromFieldFunction(initial_displacement);
  field_store->getField("displacement").get()->setFromFieldFunction(initial_displacement);
  *field_store->getField("velocity").get() = 0.0;
  *field_store->getField("acceleration").get() = 0.0;

  const double dt = BUCKLING_DURATION / BUCKLING_STEPS;
  update_temperature(0.0);
  {
    const smith::TimeInfo initial_time_info(-dt, dt);
    SLIC_INFO_ROOT("Solving the flat, cold, stress-free initial equilibrium");
    const auto initial_solution = solid_system->solve(initial_time_info).front();
    *field_store->getField("displacement_solve_state").get() = *initial_solution.get();
    *field_store->getField("displacement").get() = *initial_solution.get();

    const auto initial_stress = solid_system->stress_output_system->solve(initial_time_info).front();
    *field_store->getField("stress").get() = *initial_stress.get();
  }
  field_store->graph()->reset_graph();

  auto physics = smith::makeDifferentiablePhysics(solid_system, "lce_bilayer_buckling");
  auto writer =
      smith::createParaviewWriter(*mesh, physics->getFieldStatesAndParamStates(), "paraview_lce_bilayer_buckling",
                                  smith::ParaviewWriter::Options{.write_duals = false});

  std::ofstream history;
  if (mfem::Mpi::Root()) {
    history.open("lce_bilayer_buckling.csv");
    SLIC_ERROR_ROOT_IF(!history, "Unable to open lce_bilayer_buckling.csv.");
    history.precision(17);
    history << "cycle,time,phase,temperature,min_vertical_displacement,max_vertical_displacement,"
               "min_out_of_plane_displacement,max_out_of_plane_displacement\n";
  }

  auto write_output = [&](const char* phase) {
    writer.write(physics->cycle(), physics->time(), physics->getFieldStatesAndParamStates());
    const auto [minimum_vertical_displacement, maximum_vertical_displacement] =
        displacementExtrema(physics->state("displacement"), 1);
    const auto [minimum_out_of_plane_displacement, maximum_out_of_plane_displacement] =
        displacementExtrema(physics->state("displacement"), 2);
    const double current_temperature = smith::max(physics->parameter("param_temperature"));
    if (mfem::Mpi::Root()) {
      history << physics->cycle() << ',' << physics->time() << ',' << phase << ',' << current_temperature << ','
              << minimum_vertical_displacement << ',' << maximum_vertical_displacement << ','
              << minimum_out_of_plane_displacement << ',' << maximum_out_of_plane_displacement << '\n';
      history.flush();
    }
    SLIC_INFO_ROOT(std::format(
        "cycle {}: phase = {}, time = {}, temperature = {}, vertical displacement = [{}, {}], out-of-plane "
        "displacement = [{}, {}]",
        physics->cycle(), phase, physics->time(), current_temperature, minimum_vertical_displacement,
        maximum_vertical_displacement, minimum_out_of_plane_displacement, maximum_out_of_plane_displacement));
    smith::logger::flush();
  };

  write_output("initial");
  for (int step = 0; step < BUCKLING_STEPS; ++step) {
    update_temperature(physics->time() + dt);
    physics->advanceTimestep(dt);
    write_output("buckling");
  }

  const double heating_dt = HEATING_DURATION / HEATING_STEPS;
  for (int step = 0; step < HEATING_STEPS; ++step) {
    update_temperature(physics->time() + heating_dt);
    physics->advanceTimestep(heating_dt);
    write_output("heating");
  }

  return 0;
}
