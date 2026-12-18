// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#include "gtest/gtest.h"

#include "gretl/data_store.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "smith/infrastructure/application_manager.hpp"
#include "smith/numerics/solver_config.hpp"

#include "smith/physics/state/state_manager.hpp"
#include "smith/physics/functional_objective.hpp"
#include "smith/physics/boundary_conditions/boundary_condition_manager.hpp"
#include "smith/physics/materials/parameterized_solid_material.hpp"
#include "smith/physics/materials/solid_material.hpp"

#include "smith/differentiable_numerics/nonlinear_block_solver.hpp"
#include "smith/differentiable_numerics/system_solver.hpp"
#include "smith/differentiable_numerics/dirichlet_boundary_conditions.hpp"
#include "smith/differentiable_numerics/paraview_writer.hpp"
#include "smith/differentiable_numerics/differentiable_test_utils.hpp"
#include "smith/differentiable_numerics/solid_mechanics_system.hpp"
#include "smith/differentiable_numerics/make_time_info_material.hpp"

namespace smith {

/**
 * @brief Verify that reaction forces are zero at non-Dirichlet DOFs.
 * @param reaction The reaction field to check.
 * @param bc_manager Boundary condition manager to identify Dirichlet DOFs.
 * @param tolerance Absolute tolerance for zero check.
 */
inline void checkUnconstrainedReactions(const FiniteElementDual& reaction, const BoundaryConditionManager& bc_manager,
                                        double tolerance = 1e-8)
{
  FiniteElementState unconstrained_reactions(reaction.space(), "unconstrained_reactions");
  unconstrained_reactions = reaction;
  unconstrained_reactions.SetSubVector(bc_manager.allEssentialTrueDofs(), 0.0);

  double max_unconstrained = unconstrained_reactions.Normlinf();
  EXPECT_LT(max_unconstrained, tolerance)
      << "Reaction forces should be zero at non-Dirichlet DOFs. Max violation: " << max_unconstrained;
}

static constexpr int dim = 3;
static constexpr int order = 1;

using ShapeDispSpace = H1<1, dim>;
using VectorSpace = H1<order, dim>;
using ScalarParameterSpace = L2<0>;

namespace {

constexpr int prescribed_bc_dim = 2;

struct LinearIsotropicIgnoringParameters {
  using State = Empty;

  template <typename GradUType, typename GradVType, typename... ParameterTypes>
  SMITH_HOST_DEVICE auto operator()(const TimeInfo&, State& state, const GradUType& grad_u, const GradVType&,
                                    const ParameterTypes&...) const
  {
    return solid_mechanics::LinearIsotropic{.density = density, .K = bulk_modulus, .G = shear_modulus}(state, grad_u);
  }

  double density;
  double bulk_modulus;
  double shear_modulus;
};

bool allNodesAtX(const std::vector<vec2>& nodes, double x)
{
  constexpr double tol = 1.0e-12;
  return std::all_of(nodes.begin(), nodes.end(), [=](const vec2& node) { return std::abs(node[0] - x) < tol; });
}

}  // namespace

struct SolidMechanicsMeshFixture : public testing::Test {
  LinearSolverOptions solid_linear_options{.linear_solver = LinearSolver::CG,
                                           .preconditioner = Preconditioner::HypreJacobi,
                                           .relative_tol = 1e-11,
                                           .absolute_tol = 1e-11,
                                           .max_iterations = 10000,
                                           .print_level = 0};

  NonlinearSolverOptions solid_nonlinear_opts{.nonlin_solver = NonlinearSolver::TrustRegion,
                                              .relative_tol = 1.0e-10,
                                              .absolute_tol = 1.0e-10,
                                              .max_iterations = 500,
                                              .print_level = 0};

  double length = 1.0;
  double width = 0.04;
  int num_elements_x = 12;
  int num_elements_y = 2;
  int num_elements_z = 2;
  double elem_size = length / num_elements_x;

  void SetUp()
  {
    StateManager::initialize(datastore, "solid");
    auto mfem_shape = mfem::Element::HEXAHEDRON;
    mesh = std::make_shared<smith::Mesh>(
        mfem::Mesh::MakeCartesian3D(num_elements_x, num_elements_y, num_elements_z, mfem_shape, length, width, width),
        "mesh", 0, 0);
    mesh->addDomainOfBoundaryElements("left", by_attr<dim>(3));
    mesh->addDomainOfBoundaryElements("right", by_attr<dim>(5));
  }

  static constexpr double total_simulation_time_ = 1.1;
  static constexpr size_t num_steps_ = 4;
  static constexpr double dt_ = total_simulation_time_ / num_steps_;

  axom::sidre::DataStore datastore;
  std::shared_ptr<smith::Mesh> mesh;
};

// Verifies the cycle-zero contract: rules that report requiresInitialAccelerationSolve()
// produce a non-empty cycle_zero_systems; rules that don't (QuasiStatic) produce empty.
TEST_F(SolidMechanicsMeshFixture, CycleZeroSystemPresenceMatchesRuleContract)
{
  auto makeSolver = [&] {
    return std::make_shared<SystemSolver>(buildNonlinearBlockSolver(solid_nonlinear_opts, solid_linear_options, *mesh));
  };
  {
    auto field_store = fieldStore(mesh, 200, "impl");
    auto solid_fields =
        registerSolidMechanicsFields<dim, order, ImplicitNewmarkSecondOrderTimeIntegrationRule>(field_store);
    auto solid_system = buildSolidMechanicsSystem(makeSolver(), SolidMechanicsOptions{}, solid_fields);
    EXPECT_EQ(solid_system->cycle_zero_systems.size(), 1u)
        << "ImplicitNewmark should emit a cycle-zero initial acceleration solve";
  }
  {
    auto field_store = fieldStore(mesh, 200, "qs");
    auto solid_fields =
        registerSolidMechanicsFields<dim, order, QuasiStaticSecondOrderTimeIntegrationRule>(field_store);
    auto solid_system = buildSolidMechanicsSystem(makeSolver(), SolidMechanicsOptions{}, solid_fields);
    EXPECT_TRUE(solid_system->cycle_zero_systems.empty()) << "QuasiStatic has no initial acceleration solve";
  }
}

TEST_F(SolidMechanicsMeshFixture, CycleZeroSolverUsesOwnedSingleStepPolicy)
{
  auto main_stage_solver = buildNonlinearBlockSolver(solid_nonlinear_opts, solid_linear_options, *mesh);
  auto solver = std::make_shared<SystemSolver>(7, false);
  solver->addSubsystemSolver({0}, main_stage_solver, 0.8);

  auto field_store = std::make_shared<FieldStore>(mesh, 100, "cycle_zero_policy");
  using TimeRule = ImplicitNewmarkSecondOrderTimeIntegrationRule;
  auto solid_fields = registerSolidMechanicsFields<dim, order, TimeRule>(field_store);
  auto solid_system = buildSolidMechanicsSystem(solver, SolidMechanicsOptions{}, solid_fields);

  ASSERT_EQ(solid_system->cycle_zero_systems.size(), 1u);
  const auto& cz = solid_system->cycle_zero_systems[0];
  ASSERT_NE(cz->solver, nullptr);
  EXPECT_EQ(cz->solver->maxStaggeredIterations(), 1);
  EXPECT_TRUE(cz->solver->exactStaggeredSteps());
}

TEST_F(SolidMechanicsMeshFixture, CycleZeroSolverFallbackBuildsWithoutMainSolver)
{
  auto field_store = std::make_shared<FieldStore>(mesh, 100, "cycle_zero_fallback");
  using TimeRule = ImplicitNewmarkSecondOrderTimeIntegrationRule;
  auto solid_fields = registerSolidMechanicsFields<dim, order, TimeRule>(field_store);
  auto solid_system = buildSolidMechanicsSystem(nullptr, SolidMechanicsOptions{}, solid_fields);

  ASSERT_EQ(solid_system->cycle_zero_systems.size(), 1u);
  const auto& cz = solid_system->cycle_zero_systems[0];
  ASSERT_NE(cz->solver, nullptr);
  EXPECT_EQ(cz->solver->maxStaggeredIterations(), 1);
  EXPECT_FALSE(cz->solver->exactStaggeredSteps());
}

TEST(PrescribedFieldBoundaryConditions, MixedSolidDisplacementSources)
{
  axom::sidre::DataStore datastore;
  StateManager::reset();
  StateManager::initialize(datastore, "prescribed_field_solid_bcs");

  auto mfem_mesh = mfem::Mesh::MakeCartesian2D(4, 4, mfem::Element::QUADRILATERAL, true, 1.0, 1.0);
  auto mesh = std::make_shared<Mesh>(std::move(mfem_mesh), "prescribed_field_solid_mesh");
  mesh->addDomainOfBoundaryElements("left", [](std::vector<vec2> nodes, int) { return allNodesAtX(nodes, 0.0); });
  mesh->addDomainOfBoundaryElements("right", [](std::vector<vec2> nodes, int) { return allNodesAtX(nodes, 1.0); });

  NonlinearSolverOptions nonlinear_options{
      .nonlin_solver = NonlinearSolver::Newton, .relative_tol = 1.0e-12, .absolute_tol = 1.0e-12};
  LinearSolverOptions linear_options{.linear_solver = LinearSolver::SuperLU};
  auto solid_system = buildSolidMechanicsSystem<prescribed_bc_dim, 1, QuasiStaticSecondOrderTimeIntegrationRule>(
      nonlinear_options, linear_options, SolidMechanicsOptions{}, mesh,
      FieldType<H1<1, prescribed_bc_dim>>("prescribed_displacement"));

  constexpr double youngs_modulus = 100.0;
  constexpr double poisson_ratio = 0.25;
  constexpr double shear_modulus = youngs_modulus / (2.0 * (1.0 + poisson_ratio));
  constexpr double bulk_modulus = youngs_modulus / (3.0 * (1.0 - 2.0 * poisson_ratio));
  constexpr double lambda = bulk_modulus - 2.0 * shear_modulus / 3.0;
  constexpr double extension = 0.01;
  constexpr double lateral_contraction = lambda * extension / (lambda + 2.0 * shear_modulus);

  solid_system->setMaterial(
      LinearIsotropicIgnoringParameters{.density = 1.0, .bulk_modulus = bulk_modulus, .shear_modulus = shear_modulus},
      mesh->entireBodyName());

  auto prescribed_displacement = solid_system->field_store->getParameterFields()[0];
  mfem::VectorFunctionCoefficient left_displacement(prescribed_bc_dim,
                                                    [=](const mfem::Vector& X, mfem::Vector& displacement) {
                                                      displacement[0] = extension * X[0];
                                                      displacement[1] = -lateral_contraction * X[1];
                                                    });
  mfem::FunctionCoefficient right_transverse_displacement(
      [=](const mfem::Vector& X) { return -lateral_contraction * X[1]; });
  prescribed_displacement.get()->project(left_displacement, mesh->domain("left"));
  auto right_dofs = mesh->domain("right").dof_list(&prescribed_displacement.get()->space());
  prescribed_displacement.get()->project(right_transverse_displacement, right_dofs, 1);

  solid_system->disp_bc->registerPrescribedField(prescribed_displacement);
  solid_system->disp_bc->setVectorBCsFromPrescribedField(mesh->domain("left"));
  solid_system->disp_bc->setVectorBCsFromPrescribedField(mesh->domain("right"), {1});
  solid_system->disp_bc->setVectorBCs<prescribed_bc_dim>(mesh->domain("right"), {0},
                                                         [=](double, tensor<double, prescribed_bc_dim>) {
                                                           tensor<double, prescribed_bc_dim> displacement{};
                                                           displacement[0] = extension;
                                                           return displacement;
                                                         });

  auto [new_states, reactions] =
      makeAdvancer(solid_system)
          ->advanceState(TimeInfo(0.0, 1.0), solid_system->field_store->getShapeDisp(),
                         solid_system->field_store->getAllFields(), solid_system->field_store->getParameterFields());

  auto displacement = new_states[solid_system->field_store->getFieldIndex("displacement")];
  mfem::VectorFunctionCoefficient exact_displacement(prescribed_bc_dim,
                                                     [=](const mfem::Vector& X, mfem::Vector& value) {
                                                       value[0] = extension * X[0];
                                                       value[1] = -lateral_contraction * X[1];
                                                     });
  EXPECT_LT(computeL2Error(*displacement.get(), exact_displacement), 1.0e-10);

  // Verify that sensitivity is restricted to the vector-valued BC on the left and the component-only BC on the right.
  auto objective = 0.5 * innerProduct(displacement, displacement);
  gretl::set_as_objective(objective);
  objective.data_store().back_prop();

  const auto& prescribed_dofs = solid_system->disp_bc->getBoundaryConditionManager().prescribedFieldTrueDofs();
  mfem::Array<int> prescribed_marker(prescribed_displacement.get()->Size());
  mfem::FiniteElementSpace::ListToMarker(prescribed_dofs, prescribed_displacement.get()->Size(), prescribed_marker);
  const auto prescribed_sensitivity = prescribed_displacement.get_dual();
  double prescribed_sensitivity_norm_squared = 0.0;
  for (int dof = 0; dof < prescribed_displacement.get()->Size(); ++dof) {
    if (prescribed_marker[dof] != 0) {
      prescribed_sensitivity_norm_squared += (*prescribed_sensitivity)[dof] * (*prescribed_sensitivity)[dof];
    } else {
      EXPECT_NEAR((*prescribed_sensitivity)[dof], 0.0, 1.0e-12);
    }
  }
  EXPECT_GT(prescribed_sensitivity_norm_squared, 0.0);
  EXPECT_GT(checkGradWrt(objective, prescribed_displacement, 1.0e-4, 4, true), 0.9);

  StateManager::reset();
}

TEST(ImplicitNewmarkSecondOrderRule, CycleZeroModeUsesFourthArgumentAsCurrentAcceleration)
{
  ImplicitNewmarkSecondOrderTimeIntegrationRule rule;
  TimeInfo regular_time(0.0, 2.0, 0);
  TimeInfo cycle_zero_time(0.0, 2.0, 0, TimeInfo::EvaluationMode::CycleZero);

  const double u_new = 10.0;
  const double u_old = 4.0;
  const double v_old = 3.0;
  const double a_arg = 7.0;

  EXPECT_DOUBLE_EQ(rule.value(regular_time, u_new, u_old, v_old, a_arg), u_new);
  EXPECT_DOUBLE_EQ(rule.dot(regular_time, u_new, u_old, v_old, a_arg), 3.0);
  EXPECT_DOUBLE_EQ(rule.ddot(regular_time, u_new, u_old, v_old, a_arg), -7.0);

  EXPECT_DOUBLE_EQ(rule.value(cycle_zero_time, u_new, u_old, v_old, a_arg), u_old);
  EXPECT_DOUBLE_EQ(rule.dot(cycle_zero_time, u_new, u_old, v_old, a_arg), v_old);
  EXPECT_DOUBLE_EQ(rule.ddot(cycle_zero_time, u_new, u_old, v_old, a_arg), a_arg);

  EXPECT_DOUBLE_EQ(rule.value(regular_time, u_old, u_old, v_old, a_arg), u_old);
  EXPECT_DOUBLE_EQ(rule.dot(regular_time, u_old, u_old, v_old, a_arg), -v_old);
  EXPECT_DOUBLE_EQ(rule.ddot(regular_time, u_old, u_old, v_old, a_arg), -6.0 - a_arg);
}

TEST_F(SolidMechanicsMeshFixture, TransientConstantGravity)
{
  SMITH_MARK_FUNCTION;

  SolidMechanicsOptions solid_opts{.enable_stress_output = true};
  auto solid_system = buildSolidMechanicsSystem<dim, order>(solid_nonlinear_opts, solid_linear_options, solid_opts,
                                                            mesh, FieldType<ScalarParameterSpace>("bulk"),
                                                            FieldType<ScalarParameterSpace>("shear"));

  static constexpr double gravity = -9.0;

  double E = 100.0;
  double nu = 0.25;
  auto K = E / (3.0 * (1.0 - 2.0 * nu));
  auto G = E / (2.0 * (1.0 + nu));
  solid_mechanics::ParameterizedNeoHookeanSolid material_base{.density = 1.0, .K0 = K, .G0 = G};
  auto material = makeTimeInfoMaterial(material_base);

  // Set parameters
  auto params = solid_system->field_store->getParameterFields();
  params[0].get()->setFromFieldFunction([=](tensor<double, dim>) { return material_base.K0; });
  params[1].get()->setFromFieldFunction([=](tensor<double, dim>) { return material_base.G0; });

  solid_system->setMaterial(material, mesh->entireBodyName());

  // Add gravity body force
  solid_system->addBodyForce(mesh->entireBodyName(),
                             [](double /*time*/, auto /*X*/, auto /*u*/, auto /*v*/, auto /*a*/, auto... /*params*/) {
                               tensor<double, dim> b{};
                               b[1] = gravity;
                               return b;
                             });

  // Add dummy traction to test compilation
  solid_system->addTraction("right", [](double /*time*/, auto /*X*/, auto /*n*/, auto /*u*/, auto /*v*/, auto /*a*/,
                                        auto... /*params*/) { return tensor<double, dim>{}; });

  auto shape_disp = solid_system->field_store->getShapeDisp();
  auto states = solid_system->field_store->getStateFields();
  auto output_states = solid_system->field_store->getOutputFieldStates();

  std::string pv_dir = "paraview_solid";
  auto pv_fields = std::vector<FieldState>{output_states[0], params[0], params[1]};
  auto pv_writer = createParaviewWriter(*mesh, pv_fields, pv_dir);
  pv_writer.write(0, 0.0, pv_fields);

  double time = 0.0;
  size_t cycle = 0;
  std::vector<ReactionState> reactions;

  auto advancer = makeAdvancer(solid_system);

  for (size_t m = 0; m < num_steps_; ++m) {
    TimeInfo t_info(time, dt_, cycle);
    std::tie(states, reactions) = advancer->advanceState(t_info, shape_disp, states, params);
    output_states = solid_system->field_store->getOutputFieldStates();
    pv_fields = {output_states[0], params[0], params[1]};
    time += dt_;
    cycle++;
    pv_writer.write(m + 1, time, pv_fields);
  }

  double a_exact = gravity;
  double v_exact = gravity * total_simulation_time_;
  double u_exact = 0.5 * gravity * total_simulation_time_ * total_simulation_time_;

  TimeInfo endTimeInfo(time, dt_, cycle);

  // Test acceleration (states[3] is acceleration)
  FunctionalObjective<dim, Parameters<VectorSpace>> accel_error("accel_error", mesh, spaces({states[3]}));
  accel_error.addBodyIntegral(mesh->entireBodyName(), [a_exact](auto /*t*/, auto /*X*/, auto A) {
    auto a = get<VALUE>(A);
    auto da0 = a[0];
    auto da1 = a[1] - a_exact;
    return da0 * da0 + da1 * da1;
  });
  double a_err = accel_error.evaluate(endTimeInfo, shape_disp.get().get(), getConstFieldPointers({states[3]}));
  EXPECT_NEAR(0.0, a_err, 1e-12);

  // Test velocity (states[2] is velocity)
  FunctionalObjective<dim, Parameters<VectorSpace>> velo_error("velo_error", mesh, spaces({states[2]}));
  velo_error.addBodyIntegral(mesh->entireBodyName(), [v_exact](auto /*t*/, auto /*X*/, auto V) {
    auto v = get<VALUE>(V);
    auto dv0 = v[0];
    auto dv1 = v[1] - v_exact;
    return dv0 * dv0 + dv1 * dv1;
  });
  double v_err = velo_error.evaluate(TimeInfo(0.0, 1.0, 0), shape_disp.get().get(), getConstFieldPointers({states[2]}));
  EXPECT_NEAR(0.0, v_err, 1e-12);

  // Test displacement (states[1] is displacement)
  FunctionalObjective<dim, Parameters<VectorSpace>> disp_error("disp_error", mesh, spaces({states[1]}));
  disp_error.addBodyIntegral(mesh->entireBodyName(), [u_exact](auto /*t*/, auto /*X*/, auto U) {
    auto u = get<VALUE>(U);
    auto du0 = u[0];
    auto du1 = u[1] - u_exact;
    return du0 * du0 + du1 * du1;
  });
  double u_err = disp_error.evaluate(TimeInfo(0.0, 1.0, 0), shape_disp.get().get(), getConstFieldPointers({states[0]}));
  EXPECT_NEAR(0.0, u_err, 1e-14);
}

TEST_F(SolidMechanicsMeshFixture, TransientFreefallWithConsistentBoundaryConditions)
{
  SolidMechanicsOptions solid_options{.enable_stress_output = true};
  auto solid_system =
      buildSolidMechanicsSystem<dim, order>(solid_nonlinear_opts, solid_linear_options, solid_options, mesh);

  static constexpr double gravity = -9.0;
  double E = 100.0;
  double nu = 0.25;
  auto K = E / (3.0 * (1.0 - 2.0 * nu));
  auto G = E / (2.0 * (1.0 + nu));
  solid_system->setMaterial(makeTimeInfoMaterial(solid_mechanics::NeoHookean{.density = 1.0, .K = K, .G = G}),
                            mesh->entireBodyName());

  solid_system->addBodyForce(mesh->entireBodyName(),
                             [](double /*time*/, auto /*X*/, auto /*u*/, auto /*v*/, auto /*a*/) {
                               tensor<double, dim> b{};
                               b[1] = gravity;
                               return b;
                             });

  solid_system->disp_bc->setVectorBCs<dim>(mesh->entireBoundary(), [](double t, tensor<double, dim> /*X*/) {
    tensor<double, dim> u{};
    u[1] = 0.5 * gravity * t * t;
    return u;
  });

  ASSERT_FALSE(solid_system->cycle_zero_systems.empty());

  const double dt = 1.0e-3;
  const size_t num_steps = 4;

  auto physics = makeDifferentiablePhysics(solid_system, "freefall");
  for (size_t step = 0; step < num_steps; ++step) {
    physics->advanceTimestep(dt);
  }

  auto states = physics->getFieldStates();
  auto shape_disp = physics->getShapeDispFieldState();
  double time = num_steps * dt;
  auto vector_error = [&](const std::string& name, const FieldState& state, double y_exact) {
    auto state_vec = std::vector<FieldState>{state};
    FunctionalObjective<dim, Parameters<VectorSpace>> error(name, mesh, spaces(state_vec));
    error.addBodyIntegral(mesh->entireBodyName(), [y_exact](auto /*t*/, auto /*X*/, auto U) {
      auto u = get<VALUE>(U);
      return u[0] * u[0] + (u[1] - y_exact) * (u[1] - y_exact) + u[2] * u[2];
    });
    return error.evaluate(TimeInfo(time, dt, 0), shape_disp.get().get(), getConstFieldPointers(state_vec));
  };

  double u_exact = 0.5 * gravity * time * time;
  double v_exact = gravity * time;
  EXPECT_NEAR(0.0, vector_error("freefall_displacement_error", states[0], u_exact), 1e-12);
  EXPECT_NEAR(0.0, vector_error("freefall_velocity_error", states[2], v_exact), 1e-11);
  EXPECT_NEAR(0.0, vector_error("freefall_acceleration_error", states[3], gravity), 1e-6);
}

auto createSolidMechanicsBasePhysics(std::string physics_name, std::shared_ptr<smith::Mesh> mesh,
                                     const NonlinearSolverOptions& nonlinear_opts,
                                     const LinearSolverOptions& linear_opts)
{
  auto field_store = std::make_shared<FieldStore>(mesh, 100, physics_name);

  auto param_fields = registerParameterFields(field_store, FieldType<ScalarParameterSpace>("bulk"),
                                              FieldType<ScalarParameterSpace>("shear"));
  auto solid_fields =
      registerSolidMechanicsFields<dim, order, ImplicitNewmarkSecondOrderTimeIntegrationRule>(field_store);
  auto solver = std::make_shared<SystemSolver>(buildNonlinearBlockSolver(nonlinear_opts, linear_opts, *mesh));
  auto solid_system = buildSolidMechanicsSystem(solver, SolidMechanicsOptions{}, solid_fields, param_fields);

  auto physics = makeDifferentiablePhysics(solid_system, physics_name);
  auto bcs = solid_system->disp_bc;

  bcs->setFixedVectorBCs<dim>(mesh->domain("right"));
  bcs->setVectorBCs<dim>(mesh->domain("left"), [](double t, tensor<double, dim> X) {
    auto bc = 0.0 * X;
    bc[0] = 0.01 * t;
    bc[1] = -0.05 * t;
    return bc;
  });

  double E = 100.0;
  double nu = 0.25;
  auto K = E / (3.0 * (1.0 - 2 * nu));
  auto G = E / (2.0 * (1.0 + nu));
  solid_mechanics::ParameterizedNeoHookeanSolid material_base{.density = 10.0, .K0 = K, .G0 = G};
  auto material = makeTimeInfoMaterial(material_base);

  solid_system->setMaterial(material, mesh->entireBodyName());

  auto shape_disp = physics->getShapeDispFieldState();
  auto params = physics->getFieldParams();
  auto states = physics->getInitialFieldStates();

  params[0].get()->setFromFieldFunction([=](tensor<double, dim>) {
    double scaling = 1.0;
    return scaling * material_base.K0;
  });

  params[1].get()->setFromFieldFunction([=](tensor<double, dim>) {
    double scaling = 1.0;
    return scaling * material_base.G0;
  });

  physics->resetStates();

  return std::make_tuple(std::move(physics), shape_disp, states, params, bcs);
}

TEST_F(SolidMechanicsMeshFixture, SensitivitiesGretl)
{
  SMITH_MARK_FUNCTION;
  std::string physics_name = "solid";
  auto [physics, shape_disp, initial_states, params, bcs] =
      createSolidMechanicsBasePhysics(physics_name, mesh, solid_nonlinear_opts, solid_linear_options);

  auto pv_writer = smith::createParaviewWriter(*mesh, physics->getFieldStatesAndParamStates(), physics_name);
  pv_writer.write(0, physics->time(), physics->getFieldStatesAndParamStates());
  for (size_t m = 0; m < num_steps_; ++m) {
    physics->advanceTimestep(dt_);
    pv_writer.write(m + 1, physics->time(), physics->getFieldStatesAndParamStates());
  }

  auto reactions = physics->getReactionStates();

  // Check that reaction forces are zero away from Dirichlet DOFs
  checkUnconstrainedReactions(*reactions[0].get(), bcs->getBoundaryConditionManager());

  auto reaction_squared = 0.5 * innerProduct(reactions[0], reactions[0]);

  gretl::set_as_objective(reaction_squared);

  EXPECT_GT(checkGradWrt(reaction_squared, shape_disp, 1.1e-2, 4, true), 0.7);
  EXPECT_GT(checkGradWrt(reaction_squared, params[0], 6.2e-1, 4, true), 0.7);
  EXPECT_GT(checkGradWrt(reaction_squared, params[1], 6.2e-1, 4, true), 0.7);

  // re-evaluate the final objective value, and backpropagate again
  reaction_squared.get();
  gretl::set_as_objective(reaction_squared);
  reaction_squared.data_store().back_prop();

  for (auto s : initial_states) {
    SLIC_INFO_ROOT(axom::fmt::format("{} {} {}", s.get()->name(), s.get()->Norml2(), s.get_dual()->Norml2()));
  }

  SLIC_INFO_ROOT(axom::fmt::format("{} {} {}", shape_disp.get()->name(), shape_disp.get()->Norml2(),
                                   shape_disp.get_dual()->Norml2()));

  for (size_t p = 0; p < params.size(); ++p) {
    SLIC_INFO_ROOT(axom::fmt::format("{} {} {}", params[p].get()->name(), params[p].get()->Norml2(),
                                     params[p].get_dual()->Norml2()));
  }
}

// these functions mimic the BasePhysics style of running smith

void resetAndApplyInitialConditions(BasePhysics& physics) { physics.resetStates(); }

double integrateForward(BasePhysics& physics, size_t num_steps, double dt, std::string reaction_name)
{
  resetAndApplyInitialConditions(physics);
  for (size_t m = 0; m < num_steps; ++m) {
    physics.advanceTimestep(dt);
  }
  FiniteElementDual reaction = physics.dual(reaction_name);

  return 0.5 * innerProduct(reaction, reaction);
}

void adjointBackward(BasePhysics& physics, smith::FiniteElementDual& shape_sensitivity,
                     std::vector<smith::FiniteElementDual>& parameter_sensitivities, std::string reaction_name)
{
  smith::FiniteElementDual reaction = physics.dual(reaction_name);
  smith::FiniteElementState reaction_dual(reaction.space(), reaction_name + "_dual");
  reaction_dual = reaction;

  physics.resetAdjointStates();

  physics.setDualAdjointBcs({{reaction_name, reaction_dual}});

  while (physics.cycle() > 0) {
    physics.reverseAdjointTimestep();
    shape_sensitivity += physics.computeTimestepShapeSensitivity();
    for (size_t param_index = 0; param_index < parameter_sensitivities.size(); ++param_index) {
      parameter_sensitivities[param_index] += physics.computeTimestepSensitivity(param_index);
    }
  }
}

TEST_F(SolidMechanicsMeshFixture, SensitivitiesBasePhysics)
{
  SMITH_MARK_FUNCTION;
  std::string physics_name = "solid";
  auto [physics, shape_disp, initial_states, params, bcs] =
      createSolidMechanicsBasePhysics(physics_name, mesh, solid_nonlinear_opts, solid_linear_options);

  double qoi = integrateForward(*physics, num_steps_, dt_, physics_name + "_reactions");
  SLIC_INFO_ROOT(axom::fmt::format("{}", qoi));

  // Check that reaction forces are zero away from Dirichlet DOFs
  auto reactions = physics->getReactionStates();
  checkUnconstrainedReactions(*reactions[0].get(), bcs->getBoundaryConditionManager());

  size_t num_params = physics->parameterNames().size();

  smith::FiniteElementDual shape_sensitivity(*shape_disp.get_dual());
  std::vector<smith::FiniteElementDual> parameter_sensitivities;
  for (size_t p = 0; p < num_params; ++p) {
    parameter_sensitivities.emplace_back(*params[p].get_dual());
  }

  adjointBackward(*physics, shape_sensitivity, parameter_sensitivities, physics_name + "_reactions");

  auto state_sensitivities = physics->computeInitialConditionSensitivity();
  for (auto name_and_state_sensitivity : state_sensitivities) {
    SLIC_INFO_ROOT(
        axom::fmt::format("{} {}", name_and_state_sensitivity.first, name_and_state_sensitivity.second.Norml2()));
  }

  SLIC_INFO_ROOT(axom::fmt::format("{} {}", shape_sensitivity.name(), shape_sensitivity.Norml2()));

  for (size_t p = 0; p < num_params; ++p) {
    SLIC_INFO_ROOT(axom::fmt::format("{} {}", parameter_sensitivities[p].name(), parameter_sensitivities[p].Norml2()));
  }
}

TEST_F(SolidMechanicsMeshFixture, SensitivitiesComparison)
{
  SMITH_MARK_FUNCTION;
  std::string physics_name = "solid";

  // 1. Calculate sensitivities using Gretl
  auto [physicsGretl, shape_dispG, initial_statesG, paramsG, bcsG] =
      createSolidMechanicsBasePhysics(physics_name + "_gretl", mesh, solid_nonlinear_opts, solid_linear_options);

  // Forward pass
  for (size_t m = 0; m < num_steps_; ++m) {
    physicsGretl->advanceTimestep(dt_);
  }

  auto reactionsG = physicsGretl->getReactionStates();
  auto reaction_squaredG = 0.5 * innerProduct(reactionsG[0], reactionsG[0]);

  // Backprop
  gretl::set_as_objective(reaction_squaredG);
  reaction_squaredG.data_store().back_prop();

  // 2. Calculate sensitivities using BasePhysics manual adjoint
  auto [physicsBase, shape_dispB, initial_statesB, paramsB, bcsB] =
      createSolidMechanicsBasePhysics(physics_name + "_base", mesh, solid_nonlinear_opts, solid_linear_options);

  // Forward pass
  double qoiB = integrateForward(*physicsBase, num_steps_, dt_, physics_name + "_base_reactions");

  // Adjoint pass
  size_t num_params = physicsBase->parameterNames().size();
  smith::FiniteElementDual shape_sensitivityB(*shape_dispB.get_dual());
  shape_sensitivityB = 0.0;
  std::vector<smith::FiniteElementDual> parameter_sensitivitiesB;
  for (size_t p = 0; p < num_params; ++p) {
    parameter_sensitivitiesB.emplace_back(*paramsB[p].get_dual());
    parameter_sensitivitiesB.back() = 0.0;
  }

  adjointBackward(*physicsBase, shape_sensitivityB, parameter_sensitivitiesB, physics_name + "_base_reactions");
  auto initial_condition_sensitivitiesB = physicsBase->computeInitialConditionSensitivity();

  // 3. Compare sensitivities
  double tol = 1e-12;

  // Compare objective values
  EXPECT_NEAR(reaction_squaredG.get(), qoiB, tol);

  auto diff_norm = [](const mfem::Vector& a, const mfem::Vector& b) {
    mfem::Vector diff = a;
    diff -= b;
    return diff.Norml2();
  };

  // Compare shape sensitivities
  double shape_diff = diff_norm(*shape_dispG.get_dual(), shape_sensitivityB);
  SLIC_INFO_ROOT(axom::fmt::format("Shape sensitivity difference: {:.6e}", shape_diff));
  EXPECT_LT(shape_diff, tol);

  // Compare parameter sensitivities
  for (size_t p = 0; p < num_params; ++p) {
    double param_diff = diff_norm(*paramsG[p].get_dual(), parameter_sensitivitiesB[p]);
    SLIC_INFO_ROOT(axom::fmt::format("Parameter {} sensitivity difference: {:.6e}", p, param_diff));
    EXPECT_LT(param_diff, tol);
  }

  // Compare initial condition sensitivities
  std::vector<std::string> state_suffixes = {"displacement", "velocity", "acceleration"};
  for (const auto& suffix : state_suffixes) {
    std::string nameG = physics_name + "_gretl_" + suffix;
    std::string nameB = physics_name + "_base_" + suffix;
    SLIC_INFO_ROOT(axom::fmt::format("Comparing sensitivity for {}: {} vs {}", suffix, nameG, nameB));

    // Find Gretl dual
    const FiniteElementDual* dualG = nullptr;
    for (auto const& s : initial_statesG) {
      if (s.get()->name() == nameG) {
        dualG = s.get_dual().get();
        break;
      }
    }
    ASSERT_NE(dualG, nullptr) << "Could not find Gretl dual for " << nameG;

    double state_diff = diff_norm(*dualG, initial_condition_sensitivitiesB.at(nameB));
    SLIC_INFO_ROOT(axom::fmt::format("Initial state {} sensitivity difference: {:.6e}", suffix, state_diff));
    EXPECT_LT(state_diff, tol);
  }
}

}  // namespace smith

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  smith::ApplicationManager applicationManager(argc, argv);
  return RUN_ALL_TESTS();
}
