// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#include "smith/smith_config.hpp"

#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "smith/differentiable_numerics/solid_mechanics_system.hpp"
#include "smith/differentiable_numerics/thermal_system.hpp"
#include "smith/infrastructure/application_manager.hpp"
#include "smith/physics/dfem_solid_mechanics_system.hpp"
#include "smith/physics/state/state_manager.hpp"

namespace {

constexpr int DIM = 2;
constexpr int ORDER = 2;
using QuasiStaticRule = smith::QuasiStaticSecondOrderTimeIntegrationRule;

struct GradientMaterial {
  struct State {};
  double density = 1.0;

  template <typename Gradient, typename VelocityGradient>
  SMITH_HOST_DEVICE auto operator()(const smith::TimeInfo&, State&, const Gradient& gradient,
                                    const VelocityGradient&) const
  {
    return gradient;
  }
};

struct DfemSolidMechanicsSystemFixture : testing::Test {
  void SetUp() override
  {
    smith::StateManager::initialize(datastore, "dfem_solid_mechanics_system");
    mesh = std::make_shared<smith::Mesh>(
        mfem::Mesh::MakeCartesian2D(2, 2, mfem::Element::QUADRILATERAL, true, 1.0, 1.0), "mesh", 0, 0);
  }

  template <typename Fields>
  auto inputFields(const Fields& fields) const
  {
    std::vector<smith::ConstFieldPtr> inputs;
    std::apply(
        [&](const auto&... field) { (inputs.push_back(fields.field_store->getField(field.name).get().get()), ...); },
        fields.fields);
    return inputs;
  }

  axom::sidre::DataStore datastore;
  std::shared_ptr<smith::Mesh> mesh;
};

TEST_F(DfemSolidMechanicsSystemFixture, CycleZeroSystemMatchesTimeRuleAndUsesOwnedSolverPolicy)
{
  auto solver = std::make_shared<smith::SystemSolver>(7, false);
  auto main_solver =
      smith::buildNonlinearBlockSolver(smith::NonlinearSolverOptions{}, smith::LinearSolverOptions{}, *mesh);
  solver->addSubsystemSolver({0}, main_solver, 0.8);

  auto dynamic_store = smith::fieldStore(mesh, 20, "dynamic");
  auto dynamic_fields =
      smith::registerDfemSolidMechanicsFields<DIM, ORDER, smith::ImplicitNewmarkSecondOrderTimeIntegrationRule>(
          dynamic_store);
  auto dynamic_system =
      smith::buildDfemSolidMechanicsSystem(solver, smith::DfemSolidMechanicsOptions{}, dynamic_fields);
  ASSERT_EQ(dynamic_system->cycle_zero_systems.size(), 1u);
  const auto& cycle_zero = dynamic_system->cycle_zero_systems[0];
  ASSERT_NE(cycle_zero->solver, nullptr);
  EXPECT_EQ(cycle_zero->solver->maxStaggeredIterations(), 1);
  EXPECT_TRUE(cycle_zero->solver->exactStaggeredSteps());
  EXPECT_EQ(cycle_zero->solve_result_field_names, std::vector<std::string>{dynamic_store->prefix("acceleration")});
  EXPECT_EQ(cycle_zero->solve_input_field_names[0].size(), 4u);

  auto static_store = smith::fieldStore(mesh, 20, "static");
  auto static_fields = smith::registerDfemSolidMechanicsFields<DIM, ORDER, QuasiStaticRule>(static_store);
  auto static_system = smith::buildDfemSolidMechanicsSystem(nullptr, smith::DfemSolidMechanicsOptions{}, static_fields);
  EXPECT_TRUE(static_system->cycle_zero_systems.empty());
}

TEST_F(DfemSolidMechanicsSystemFixture, BuildsWithCoupledPhysicsAndParameterFields)
{
  for (int variant = 0; variant < 4; ++variant) {
    auto store = smith::fieldStore(mesh, 20, "variant_" + std::to_string(variant));
    auto fields = smith::registerDfemSolidMechanicsFields<DIM, ORDER, QuasiStaticRule>(store);
    auto thermal_fields =
        smith::registerThermalFields<DIM, 1, smith::BackwardEulerFirstOrderTimeIntegrationRule>(store);
    auto coupled = smith::couplingFields(thermal_fields);
    auto params = smith::registerParameterFields(store, smith::FieldType<smith::L2<0>>("density"));
    auto check_system = [&](const auto& system, size_t expected_inputs) {
      EXPECT_NE(system->solid_weak_form, nullptr);
      EXPECT_NE(system->disp_bc, nullptr);
      EXPECT_EQ(system->field_store, store);
      EXPECT_EQ(
          store->getStatesFromVectors(store->prefix("reactions"), store->getStateFields(), store->getParameterFields())
              .size(),
          expected_inputs);
    };
    if (variant == 0) {
      check_system(smith::buildDfemSolidMechanicsSystem(nullptr, smith::DfemSolidMechanicsOptions{}, fields), 4);
    } else if (variant == 1) {
      check_system(smith::buildDfemSolidMechanicsSystem(nullptr, smith::DfemSolidMechanicsOptions{}, fields, coupled),
                   6);
    } else if (variant == 2) {
      check_system(smith::buildDfemSolidMechanicsSystem(nullptr, smith::DfemSolidMechanicsOptions{}, fields, params),
                   5);
    } else {
      auto system =
          smith::buildDfemSolidMechanicsSystem(nullptr, smith::DfemSolidMechanicsOptions{}, fields, coupled, params);
      check_system(system, 7);
      *store->getField(std::get<0>(thermal_fields.fields).name).get() = 2.0;
      *store->getField(std::get<1>(thermal_fields.fields).name).get() = 1.0;
      *store->getParameter(std::get<0>(params.fields).name).get() = 3.0;
      system->addBodyForce(mesh->entireBodyName(),
                           [](double, auto, auto, auto, auto, auto temp, auto temp_dot, auto p) {
                             static_assert(std::is_same_v<decltype(temp), double>);
                             static_assert(std::is_same_v<decltype(temp_dot), double>);
                             static_assert(std::is_same_v<decltype(p), double>);
                             return (temp + temp_dot + p) * mfem::future::tensor<double, DIM>{1.0, 2.0};
                           });
      auto inputs =
          store->getStatesFromVectors(store->prefix("reactions"), store->getStateFields(), store->getParameterFields());
      std::vector<smith::ConstFieldPtr> input_ptrs;
      for (const auto& input : inputs) input_ptrs.push_back(input.get().get());
      auto residual = system->solid_weak_form->residual(smith::TimeInfo(0.5, 0.5, 1), store->getShapeDisp().get().get(),
                                                        input_ptrs);
      const auto& space = inputs[0].get()->space();
      for (int component = 0; component < DIM; ++component) {
        double total = 0.0;
        for (int dof = 0; dof < space.GetNDofs(); ++dof) total += residual[space.DofToVDof(dof, component)];
        EXPECT_NEAR(total, -7.0 * (component + 1), 1.0e-12);
      }
    }
  }
}

TEST_F(DfemSolidMechanicsSystemFixture, BodyForceReceivesInterpolatedValuesAndVelocities)
{
  auto store = smith::fieldStore(mesh);
  auto fields = smith::registerDfemSolidMechanicsFields<DIM, ORDER, QuasiStaticRule>(store);
  auto system = smith::buildDfemSolidMechanicsSystem(nullptr, smith::DfemSolidMechanicsOptions{}, fields);
  auto displacement = store->getField(store->prefix("displacement_solve_state")).get();
  displacement->setFromFieldFunction([](smith::tensor<double, DIM> x) { return 0.1 * x; });
  *store->getField(store->prefix("displacement")).get() = 0.0;
  *store->getField(store->prefix("velocity")).get() = 0.0;
  system->setMaterial(GradientMaterial{}, mesh->entireBodyName());
  system->addBodyForce(mesh->entireBodyName(), [](double, auto, auto u, auto v, auto) {
    static_assert(std::is_same_v<decltype(u), mfem::future::tensor<double, DIM>>);
    static_assert(std::is_same_v<decltype(v), mfem::future::tensor<double, DIM>>);
    return (u[0] + u[1] + 0.1 * (v[0] + v[1])) * mfem::future::tensor<double, DIM>{1.0, 2.0};
  });

  auto residual = system->solid_weak_form->residual(smith::TimeInfo(0.1, 0.1, 1), store->getShapeDisp().get().get(),
                                                    inputFields(fields));
  const auto& space = displacement->space();
  for (int component = 0; component < DIM; ++component) {
    double total = 0.0;
    for (int dof = 0; dof < space.GetNDofs(); ++dof) total += residual[space.DofToVDof(dof, component)];
    EXPECT_NEAR(total, -0.2 * (component + 1), 1.0e-12);
  }
}

TEST_F(DfemSolidMechanicsSystemFixture, RegistersStressProjectionWithGradientOrder)
{
  auto store = smith::fieldStore(mesh);
  smith::DfemSolidMechanicsOptions options{.enable_stress_output = true, .output_cauchy_stress = true};
  auto fields = smith::registerDfemSolidMechanicsFields<DIM, ORDER, QuasiStaticRule>(store, options);
  auto system = smith::buildDfemSolidMechanicsSystem(nullptr, options, fields);
  ASSERT_NE(system->stress_weak_form, nullptr);
  ASSERT_NE(system->stress_output_system, nullptr);
  ASSERT_EQ(system->post_solve_systems.size(), 1u);
  EXPECT_EQ(system->post_solve_systems[0], system->stress_output_system);
  EXPECT_TRUE(system->output_cauchy_stress);

  auto stress = store->getField(store->prefix("stress")).get();
  EXPECT_EQ(stress->space().GetMaxElementOrder(), ORDER - 1);
  EXPECT_EQ(stress->space().GetVDim(), DIM * DIM);
  auto displacement = store->getField(store->prefix("displacement_solve_state")).get();
  displacement->setFromFieldFunction([](smith::tensor<double, DIM> x) { return 0.1 * x; });
  stress->setFromFieldFunction(
      [](smith::tensor<double, DIM>) { return smith::tensor<double, DIM * DIM>{0.1 / 1.1, 0.0, 0.0, 0.1 / 1.1}; });
  system->setMaterial(GradientMaterial{}, mesh->entireBodyName());
  auto inputs = inputFields(fields);
  inputs.insert(inputs.begin(), stress.get());
  auto residual =
      system->stress_weak_form->residual(smith::TimeInfo(0.1, 0.1, 1), store->getShapeDisp().get().get(), inputs);
  EXPECT_NEAR(residual.Norml2(), 0.0, 1.0e-12);
}

TEST_F(DfemSolidMechanicsSystemFixture, BuildsFromSolverOptionsAndInlineParameters)
{
  auto system = smith::buildDfemSolidMechanicsSystem<DIM, ORDER, QuasiStaticRule>(
      smith::NonlinearSolverOptions{}, smith::LinearSolverOptions{}, smith::DfemSolidMechanicsOptions{}, mesh,
      smith::FieldType<smith::L2<0>>("density"));
  EXPECT_NE(system->solver, nullptr);
  EXPECT_TRUE(system->field_store->hasField("param_density"));
  EXPECT_TRUE(system->cycle_zero_systems.empty());
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  smith::ApplicationManager application_manager(argc, argv);
  return RUN_ALL_TESTS();
}
