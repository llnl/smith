// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file composable_solid_mechanics.cpp
 * @brief Dynamic solid-mechanics example using composable differentiable numerics systems.
 */

#include "smith/smith_config.hpp"

#include <format>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

// _includes_start
#include "smith/infrastructure/application_manager.hpp"
#include "smith/physics/state/state_manager.hpp"
#include "smith/physics/mesh.hpp"
#include "smith/numerics/solver_config.hpp"
#include "smith/physics/functional_objective.hpp"
#include "smith/differentiable_numerics/nonlinear_block_solver.hpp"
#include "smith/differentiable_numerics/system_solver.hpp"
#include "smith/differentiable_numerics/solid_mechanics_system.hpp"
#ifdef SMITH_USE_ENZYME
#include "smith/physics/dfem_solid_mechanics_system.hpp"
#include "smith/numerics/mfem_tensor.hpp"
#endif
#include "smith/differentiable_numerics/differentiable_physics.hpp"
#include "smith/differentiable_numerics/evaluate_objective.hpp"
#include "smith/differentiable_numerics/differentiable_test_utils.hpp"
#include "smith/differentiable_numerics/paraview_writer.hpp"
#include "smith/physics/materials/solid_material.hpp"
// _includes_end

namespace {

template <int dim>
struct YoungsModulusNeoHookeanWithTimeInfo {
  using State = smith::solid_mechanics::NeoHookean::State;

  double density;
  double nu;

  // The gradients are dim-by-dim tensor types; a tensor concept could constrain them later.
  SMITH_HOST_DEVICE auto operator()(const smith::TimeInfo&, [[maybe_unused]] State& state, const auto& grad_u,
                                    const auto&, const auto& youngs_modulus) const
  {
    using std::log1p;
    auto I = 0.0 * grad_u;
    for (int i = 0; i < dim; ++i) {
      I[i][i] = 1.0;
    }
    auto E = get<0>(youngs_modulus);
    auto G = E / (2.0 * (1.0 + nu));
    auto K = E / (3.0 * (1.0 - 2.0 * nu));
    auto lambda = K - (2.0 / dim) * G;
    auto B_minus_I = grad_u * transpose(grad_u) + transpose(grad_u) + grad_u;
    auto logJ = log1p(detApIm1(grad_u));
    auto TK = lambda * logJ * I + G * B_minus_I;
    auto F = grad_u + I;
    return dot(TK, inv(transpose(F)));
  }
};

}  // namespace

int main(int argc, char* argv[])
{
  // _init_start
  smith::ApplicationManager application_manager(argc, argv);
  bool use_dfem = false;
  mfem::OptionsParser args(argc, argv);
  args.AddOption(&use_dfem, "-dfem", "--dfem", "-no-dfem", "--no-dfem", "Use the DFEM solid mechanics implementation.");
  args.Parse();
  if (!args.Good()) {
    args.PrintUsage(std::cerr);
    return 1;
  }
#ifndef SMITH_USE_ENZYME
  if (use_dfem) {
    std::cerr << "--dfem requires a build with SMITH_USE_ENZYME enabled.\n";
    return 1;
  }
#endif

  SLIC_INFO_ROOT("Solid mechanics backend: " << (use_dfem ? "DFEM" : "Functional"));

  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "composable_solid_mechanics");
  // _init_end

  // _mesh_start
  constexpr int dim = 3;
  constexpr int order = 1;

  // Build a slender beam mesh and name the loaded and fixed boundaries.
  auto mesh = std::make_shared<smith::Mesh>(
      mfem::Mesh::MakeCartesian3D(8, 2, 2, mfem::Element::HEXAHEDRON, 1.0, 0.1, 0.1), "mesh", 0, 0);
  mesh->addDomainOfBoundaryElements("left", smith::by_attr<dim>(3));
  mesh->addDomainOfBoundaryElements("right", smith::by_attr<dim>(5));
  // _mesh_end

  // _solver_start
  smith::LinearSolverOptions linear_options{.linear_solver = smith::LinearSolver::CG,
                                            .preconditioner = smith::Preconditioner::HypreAMG,
                                            .relative_tol = 1e-6,
                                            .absolute_tol = 1e-10,
                                            .max_iterations = 80,
                                            .print_level = 0};
  smith::NonlinearSolverOptions nonlinear_options{.nonlin_solver = smith::NonlinearSolver::TrustRegion,
                                                  .relative_tol = 1e-7,
                                                  .absolute_tol = 1e-8,
                                                  .max_iterations = 15,
                                                  .print_level = 0};

  smith::SolidMechanicsOptions output_options{.enable_stress_output = true, .output_cauchy_stress = true};
  // _solver_end

  // _build_start
  constexpr double E = 100.0;
  constexpr double nu = 0.25;
  auto configure = [&](auto solid_system) {
    solid_system->setMaterial(YoungsModulusNeoHookeanWithTimeInfo<dim>{.density = 1.0, .nu = nu},
                              mesh->entireBodyName());
    // _bc_start
    // Clamp selected components on the left and load the beam through body force and traction terms.
    solid_system->setDisplacementBC(mesh->domain("left"), std::vector<int>{0, 2});
    solid_system->addBodyForce(mesh->entireBodyName(), [](double, auto X, auto, auto, auto, auto... /*args*/) {
      auto body_force = 0.0 * X;
      body_force[1] = -0.02;
      return body_force;
    });
    solid_system->addTraction("right", [](double, auto X, auto, auto, auto, auto, auto... /*args*/) {
      auto traction = 0.0 * X;
      traction[0] = -0.01;
      return traction;
    });
    // _bc_end

    if (solid_system->cycle_zero_systems.empty()) {
      throw std::runtime_error("Expected cycle-zero solve for implicit dynamics.");
    }

    return smith::makeDifferentiablePhysics(solid_system, "composable_solid_mechanics");
  };

  // Build a dynamic solid system with Young's modulus as a differentiable field parameter.
  auto physics = [&]() {
#ifdef SMITH_USE_ENZYME
    if (use_dfem) {
      return configure(smith::buildDfemSolidMechanicsSystem<dim, order>(
          nonlinear_options, linear_options,
          smith::DfemSolidMechanicsOptions{.enable_stress_output = output_options.enable_stress_output,
                                           .output_cauchy_stress = output_options.output_cauchy_stress},
          mesh, smith::FieldType<smith::L2<0>>("youngs_modulus")));
    }
#endif
    return configure(smith::buildSolidMechanicsSystem<dim, order>(
        nonlinear_options, linear_options, output_options, mesh, smith::FieldType<smith::L2<0>>("youngs_modulus")));
  }();
  // _build_end

  // _ic_start
  physics->getFieldParam("param_youngs_modulus").get()->setFromFieldFunction([=](smith::tensor<double, dim>) {
    return E;
  });

  auto initial_displacement = [](smith::tensor<double, dim> X) {
    auto displacement = 0.0 * X;
    displacement[0] = 1.0e-3 * X[0];
    return displacement;
  };
  auto initial_velocity = [](smith::tensor<double, dim> X) {
    auto velocity = 0.0 * X;
    velocity[1] = 2.0e-2 * X[0];
    return velocity;
  };

  // Seed all time-integration states before the initial acceleration solve.
  physics->getInitialFieldState("displacement_solve_state").get()->setFromFieldFunction(initial_displacement);
  physics->getInitialFieldState("displacement").get()->setFromFieldFunction(initial_displacement);
  physics->getInitialFieldState("velocity").get()->setFromFieldFunction(initial_velocity);
  physics->getInitialFieldState("acceleration").get()->setFromFieldFunction([](smith::tensor<double, dim>) {
    return smith::tensor<double, dim>{};
  });
  // _ic_end

  // _run_start
  using DispSpace = smith::H1<order, dim>;
  // Accumulate a scalar QoI over the trajectory for reverse-mode sensitivity checks.
  const auto qoi_fields = std::vector<smith::FieldState>{physics->getInitialFieldState("displacement"),
                                                         physics->getInitialFieldState("velocity")};
  smith::FunctionalObjective<dim, smith::Parameters<DispSpace, DispSpace>> qoi("solid_dynamic_energy_proxy", mesh,
                                                                               smith::spaces(qoi_fields));
  qoi.addBodyIntegral(mesh->entireBodyName(), [](const smith::TimeInfo&, auto, auto U, auto V) {
    auto u = smith::get<smith::VALUE>(U);
    auto v = smith::get<smith::VALUE>(V);
    return 0.5 * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) + 0.05 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  });

  constexpr double dt = 0.25;
  constexpr int num_steps = 3;
  auto current_qoi_fields = [&]() {
    return std::vector<smith::FieldState>{physics->getFieldState("displacement"), physics->getFieldState("velocity")};
  };
  auto qoi_state =
      0.0 * smith::evaluateObjective(qoi, physics->getShapeDispFieldState(), qoi_fields,
                                     smith::TimeInfo(physics->time(), dt, static_cast<size_t>(physics->cycle())));
  for (int step = 0; step < num_steps; ++step) {
    physics->advanceTimestep(dt);
    qoi_state = qoi_state +
                smith::evaluateObjective(qoi, physics->getShapeDispFieldState(), current_qoi_fields(),
                                         smith::TimeInfo(physics->time(), dt, static_cast<size_t>(physics->cycle())));
  }

  // Evaluate graph states and compute distributed diagnostics on every rank before logging.
  auto report_norm = [](const char* name, const smith::FiniteElementDual& field) {
    const double norm = mfem::ParNormlp(field, 2.0, field.comm());
    SLIC_INFO_ROOT(std::format("{} norm: {}", name, norm));
  };
  report_norm("reaction", *physics->getReactionStates().front().get());
  gretl::set_as_objective(qoi_state);
  const double qoi_value = qoi_state.get();
  SLIC_INFO_ROOT(std::format("QoI value: {}", qoi_value));
  qoi_state.data_store().back_prop();
  auto shape_displacement = physics->getShapeDispFieldState();
  auto initial_displacement_state = physics->getInitialFieldState("displacement");
  auto initial_velocity_state = physics->getInitialFieldState("velocity");
  auto youngs_modulus_state = physics->getFieldParam("param_youngs_modulus");
  report_norm("dQoI/d(shape)", *shape_displacement.get_dual());
  report_norm("dQoI/d(youngs_modulus)", *youngs_modulus_state.get_dual());
  report_norm("dQoI/d(initial displacement)", *initial_displacement_state.get_dual());
  report_norm("dQoI/d(initial velocity)", *initial_velocity_state.get_dual());

  auto report_fd_rate = [&qoi_state](const char* name, smith::FieldState& input, double eps) {
    const double rate = smith::checkGradWrt(qoi_state, input, eps, 4, false);
    SLIC_INFO_ROOT(std::format("{} FD rate: {}", name, rate));
  };
  report_fd_rate("shape", shape_displacement, 1.0e-2);
  report_fd_rate("youngs_modulus", youngs_modulus_state, 5.0e-2);
  report_fd_rate("initial displacement", initial_displacement_state, 5.0e-3);
  report_fd_rate("initial velocity", initial_velocity_state, 5.0e-3);
  // _run_end

  // _output_start
  auto writer =
      smith::createParaviewWriter(*mesh, physics->getFieldStatesAndParamStates(), "paraview_composable_solid_mechanics",
                                  smith::ParaviewWriter::Options{.write_duals = false});
  writer.write(physics->cycle(), physics->time(), physics->getFieldStatesAndParamStates());
  SLIC_INFO_ROOT("ParaView output: paraview_composable_solid_mechanics");
  // _output_end

  return 0;
}
