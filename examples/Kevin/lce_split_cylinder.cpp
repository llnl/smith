/**
 * @file lce_split_cylinder.cpp
 * @brief Heat a CSV-twisted split passive/LCE cylinder with its z-minimum face fixed.
 */

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "axom/CLI11.hpp"
#include "axom/slic.hpp"
#include "mfem.hpp"

#include "smith/smith_config.hpp"

#include "smith/differentiable_numerics/differentiable_physics.hpp"
#include "smith/differentiable_numerics/field_store.hpp"
#include "smith/differentiable_numerics/nonlinear_block_solver.hpp"
#include "smith/differentiable_numerics/paraview_writer.hpp"
#include "smith/differentiable_numerics/solid_mechanics_system.hpp"
#include "smith/differentiable_numerics/system_solver.hpp"
#include "smith/infrastructure/application_manager.hpp"
#include "smith/infrastructure/logger.hpp"
#include "smith/mesh_utils/mesh_utils.hpp"
#include "smith/numerics/equation_solver.hpp"
#include "smith/numerics/solver_config.hpp"
#include "smith/physics/mesh.hpp"
#include "smith/physics/state/state_manager.hpp"

#include "cylinder_twist.hpp"
#include "thermoelastic_material.hpp"
#include "zhang_lce_material.hpp"

namespace {

constexpr int DIM = 3;
constexpr int ORDER = 1;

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

  std::string mesh_file = SMITH_REPO_DIR "/examples/Kevin/split_cylinder.g";
  std::string theta_csv_file = SMITH_REPO_DIR "/examples/Kevin/lce_constraint.csv";
  std::string output_prefix = "lce_split_cylinder";
  std::string lce_model = "thermotropic";
  double theta_scale = 1.0;
  double low_temperature = 300.0;
  double high_temperature = 400.0;
  double ramp_duration = 1.0;
  double passive_stiffness_ratio = 1.0;
  int heating_steps = 400;
  int director_axis = 2;

  axom::CLI::App app{"Quasistatic temperature actuation of a split passive/LCE cylinder"};
  app.add_option("--mesh", mesh_file, "Exodus mesh with passive block 1 and active block 2")
      ->check(axom::CLI::ExistingFile);
  app.add_option("--theta-csv", theta_csv_file, "Reference twist: rest_arclength and theta (radians) columns")
      ->check(axom::CLI::ExistingFile);
  app.add_option("--theta-scale", theta_scale, "Multiplier for the unwrapped reference theta profile (default: 1)");
  app.add_option("--lce-model", lce_model, "Active material: thermotropic or zhang (default: thermotropic)")
      ->check(axom::CLI::IsMember({"thermotropic", "zhang"}));
  app.add_option("--low-temperature", low_temperature, "Initial, stress-free temperature in kelvin (default: 300)")
      ->check(axom::CLI::PositiveNumber);
  app.add_option("--high-temperature", high_temperature, "Final temperature in kelvin (default: 400)")
      ->check(axom::CLI::PositiveNumber);
  app.add_option("--ramp-duration", ramp_duration, "Duration of the prescribed ramp (default: 1)")
      ->check(axom::CLI::PositiveNumber);
  app.add_option("--steps", heating_steps, "Number of equal heating increments (default: 100)")
      ->check(axom::CLI::PositiveNumber);
  app.add_option("--passive-stiffness-ratio", passive_stiffness_ratio, "Passive/LCE Young's modulus ratio (default: 1)")
      ->check(axom::CLI::PositiveNumber);
  app.add_option("--director-axis", director_axis, "LCE director: 0 = x, 1 = y, 2 = z (default: 2)")
      ->check(axom::CLI::Range(0, DIM - 1));
  app.add_option("--output-prefix", output_prefix, "Prefix for CSV and ParaView output (default: lce_split_cylinder)");
  app.set_help_flag("--help");
  CLI11_PARSE(app, argc, argv);

  SLIC_ERROR_ROOT_IF(
      !std::isfinite(low_temperature) || !std::isfinite(high_temperature) || high_temperature <= low_temperature,
      "Temperatures must be finite, with high-temperature greater than low-temperature.");
  SLIC_ERROR_ROOT_IF(!std::isfinite(ramp_duration) || !std::isfinite(passive_stiffness_ratio),
                     "Ramp duration and passive stiffness ratio must be finite.");
  SLIC_ERROR_ROOT_IF(!std::isfinite(theta_scale), "The theta scale must be finite.");

  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "lce_split_cylinder");

  auto serial_mesh = smith::buildMeshFromFile(mesh_file);
  SLIC_ERROR_ROOT_IF(serial_mesh.Dimension() != DIM || serial_mesh.SpaceDimension() != DIM,
                     "The split-cylinder driver requires a three-dimensional volume mesh.");
  SLIC_ERROR_ROOT_IF(
      serial_mesh.attributes.Size() != 2 || serial_mesh.attributes.Find(1) < 0 || serial_mesh.attributes.Find(2) < 0,
      "The mesh must contain exactly material attributes 1 (passive) and 2 (active LCE).");
  if (!serial_mesh.HasBoundaryElements()) {
    serial_mesh.GenerateBoundaryElements();
    serial_mesh.SetAttributes(false, true);
  }

  mfem::Vector minimum_corner;
  mfem::Vector maximum_corner;
  serial_mesh.GetBoundingBox(minimum_corner, maximum_corner);
  const double z_min = minimum_corner[2];
  const double boundary_tolerance = 1.0e-8 * (maximum_corner[2] - z_min);
  try {
    std::ifstream theta_csv(theta_csv_file);
    if (!theta_csv) {
      throw std::invalid_argument("Unable to open the theta CSV");
    }
    const smith::examples::kevin::CylinderTwist twist(theta_csv, z_min, maximum_corner[2], theta_scale);
    serial_mesh.Transform([&twist](const mfem::Vector& original, mfem::Vector& rotated) {
      const auto point = twist.rotate({original[0], original[1], original[2]});
      rotated.SetSize(DIM);
      for (int component = 0; component < DIM; ++component) {
        rotated[component] = point[component];
      }
    });
    SLIC_INFO_ROOT(
        std::format("Twisting the reference mesh using '{}': CSV arc length [{}, {}] maps to z [{}, {}], "
                    "with theta scale {} and endpoint rotations [{}, {}] radians",
                    theta_csv_file, twist.minArcLength(), twist.maxArcLength(), z_min, maximum_corner[2], theta_scale,
                    twist.angle(z_min), twist.angle(maximum_corner[2])));
  } catch (const std::exception& error) {
    SLIC_ERROR_ROOT(std::format("Cannot twist the mesh using '{}': {}", theta_csv_file, error.what()));
  }
  auto mesh = std::make_shared<smith::Mesh>(std::move(serial_mesh), "mesh", 0, 0);
  mesh->addDomainOfBodyElements("passive", smith::by_attr<DIM>(1));
  mesh->addDomainOfBodyElements("active_lce", smith::by_attr<DIM>(2));
  mesh->addDomainOfBoundaryElements("z_min", [=](std::vector<smith::vec3> vertices, int) {
    return std::all_of(vertices.begin(), vertices.end(),
                       [=](const auto& vertex) { return std::abs(vertex[2] - z_min) <= boundary_tolerance; });
  });

  int local_fixed_faces = mesh->domain("z_min").total_elements();
  int global_fixed_faces = 0;
  MPI_Allreduce(&local_fixed_faces, &global_fixed_faces, 1, MPI_INT, MPI_SUM, mesh->getComm());
  SLIC_ERROR_ROOT_IF(global_fixed_faces == 0, "No boundary faces were found at z_min.");
  SLIC_INFO_ROOT(std::format("Clamping all displacement components on {} faces at z = {}", global_fixed_faces, z_min));

  smith::LinearSolverOptions linear_options{.linear_solver = smith::LinearSolver::CG,
                                            .preconditioner = smith::Preconditioner::HypreAMG,
                                            .relative_tol = 1.0e-10,
                                            .absolute_tol = 1.0e-14,
                                            .max_iterations = 10000,
                                            .print_level = 0};
  smith::NonlinearSolverOptions nonlinear_options{.nonlin_solver = smith::NonlinearSolver::TrustRegion,
                                                  .relative_tol = 1.0e-8,
                                                  .absolute_tol = 1.0e-10,
                                                  .max_iterations = 200,
                                                  .print_level = 1};
  smith::SolidMechanicsOptions solid_options{.enable_stress_output = true, .output_cauchy_stress = true};
  auto field_store = std::make_shared<smith::FieldStore>(mesh);
  auto mechanics_solver = smith::buildNonlinearBlockSolver(nonlinear_options, linear_options, *mesh);
  auto system_solver = std::make_shared<smith::SystemSolver>(mechanics_solver);
  auto solid_fields = smith::registerSolidMechanicsFields<DIM, ORDER, smith::QuasiStaticSecondOrderTimeIntegrationRule>(
      field_store, solid_options);
  auto temperature_fields =
      smith::registerParameterFields(field_store, smith::FieldType<smith::H1<ORDER>>("temperature"));
  auto solid_system = smith::buildSolidMechanicsSystem(system_solver, solid_options, solid_fields, temperature_fields);
  auto require_convergence = [&](double prescribed_temperature) {
    const auto& nonlinear_solver = mechanics_solver->nonlinear_solver_->nonlinearSolver();
    SLIC_ERROR_ROOT_IF(
        !nonlinear_solver.GetConverged() && nonlinear_solver.GetInitialNorm() != 0.0,
        std::format("Mechanics did not converge at {} K. Try increasing --steps.", prescribed_temperature));
  };

  smith::examples::kevin::ThermomechanicalLCE<DIM> active_material;
  active_material.T0 = low_temperature;
  active_material.reference_temperature = low_temperature;
  active_material.thermal_expansion = 0.0;
  active_material.normal = {};
  active_material.normal[director_axis] = 1.0;

  auto passive_material = active_material;
  passive_material.Smax = 0.0;
  passive_material.youngs_modulus *= passive_stiffness_ratio;

  solid_system->setMaterial(passive_material, "passive");
  if (lce_model == "zhang") {
    const smith::examples::kevin::ThermomechanicalZhangLCE zhang_material(low_temperature, director_axis);
    solid_system->setMaterial(zhang_material, "active_lce");
    SLIC_INFO_ROOT(std::format("Active LCE model: zhang (mu = {}, bulk = {}, S0 = {}, omega = {})",
                               zhang_material.shear_mod_, zhang_material.bulk_mod_, zhang_material.initial_order_param_,
                               zhang_material.omega_param_));
  } else {
    solid_system->setMaterial(active_material, "active_lce");
    SLIC_INFO_ROOT("Active LCE model: thermotropic");
  }
  solid_system->setDisplacementBC(mesh->domain("z_min"));

  auto temperature = field_store->getParameter("param_temperature");
  auto update_temperature = [&](int step) {
    const double fraction = static_cast<double>(step) / heating_steps;
    const double prescribed_temperature = std::lerp(low_temperature, high_temperature, fraction);
    temperature.get()->setFromFieldFunction([=](smith::tensor<double, DIM>) { return prescribed_temperature; });
  };

  const double dt = ramp_duration / heating_steps;
  *field_store->getField("displacement_solve_state").get() = 0.0;
  *field_store->getField("displacement").get() = 0.0;
  *field_store->getField("velocity").get() = 0.0;
  *field_store->getField("acceleration").get() = 0.0;
  update_temperature(0);
  {
    const smith::TimeInfo initial_time_info(-dt, dt);
    const auto initial_solution = solid_system->solve(initial_time_info).front().get();
    require_convergence(low_temperature);
    *field_store->getField("displacement_solve_state").get() = *initial_solution;
    *field_store->getField("displacement").get() = *initial_solution;

    const auto initial_stress = solid_system->stress_output_system->solve(initial_time_info).front();
    *field_store->getField("stress").get() = *initial_stress.get();
  }
  field_store->graph()->reset_graph();

  auto physics = smith::makeDifferentiablePhysics(solid_system, "lce_split_cylinder");
  auto writer = smith::createParaviewWriter(*mesh, physics->getFieldStatesAndParamStates(), output_prefix + "_paraview",
                                            smith::ParaviewWriter::Options{.write_duals = false});
  std::ofstream history;
  if (mfem::Mpi::Root()) {
    history.open(output_prefix + ".csv");
    SLIC_ERROR_ROOT_IF(!history, std::format("Unable to open {}.csv", output_prefix));
    history.precision(17);
    history << "cycle,time,temperature,min_displacement_x,max_displacement_x,min_displacement_y,max_displacement_y,"
               "min_displacement_z,max_displacement_z\n";
  }

  auto write_output = [&]() {
    const auto& displacement = physics->state("displacement");
    const double current_temperature = smith::max(physics->parameter("param_temperature"));
    require_convergence(current_temperature);
    writer.write(physics->cycle(), physics->time(), physics->getFieldStatesAndParamStates());
    if (mfem::Mpi::Root()) {
      history << physics->cycle() << ',' << physics->time() << ',' << current_temperature;
    }
    for (int component = 0; component < DIM; ++component) {
      const auto [minimum, maximum] = displacementExtrema(displacement, component);
      if (mfem::Mpi::Root()) {
        history << ',' << minimum << ',' << maximum;
      }
    }
    if (mfem::Mpi::Root()) {
      history << '\n';
      history.flush();
    }
    SLIC_INFO_ROOT(
        std::format("cycle {}: time = {}, temperature = {} K", physics->cycle(), physics->time(), current_temperature));
    smith::logger::flush();
  };

  write_output();
  for (int step = 1; step <= heating_steps; ++step) {
    update_temperature(step);
    physics->advanceTimestep(dt);
    write_output();
  }

  return 0;
}
