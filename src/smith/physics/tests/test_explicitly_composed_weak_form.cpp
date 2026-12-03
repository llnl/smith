// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "mfem.hpp"

#include "smith/infrastructure/application_manager.hpp"
#include "smith/numerics/functional/finite_element.hpp"
#include "smith/physics/explicitly_composed_weak_form.hpp"
#include "smith/physics/functional_weak_form.hpp"
#include "smith/physics/mesh.hpp"
#include "smith/physics/state/state_manager.hpp"

namespace {

constexpr int dimension = 2;
constexpr int order = 1;
constexpr double parameter_projection_scale = 0.4;
constexpr double shape_projection_scale = 0.15;
constexpr double residual_quadratic_scale = 0.3;
constexpr double residual_parameter_scale = 0.2;

using ScalarSpace = smith::H1<order>;
using PrimaryWeakForm =
    smith::FunctionalWeakForm<dimension, ScalarSpace, smith::Parameters<ScalarSpace, ScalarSpace, ScalarSpace>>;

void expectVectorsNear(const mfem::Vector& actual, const mfem::Vector& expected, double tolerance)
{
  ASSERT_EQ(actual.Size(), expected.Size());
  mfem::Vector difference(actual);
  difference -= expected;
  EXPECT_LE(difference.Norml2(), tolerance);
}

std::shared_ptr<mfem::HypreParMatrix> assembleProjection(const mfem::ParFiniteElementSpace& space)
{
  auto* mutable_space = const_cast<mfem::ParFiniteElementSpace*>(&space);
  mfem::ParBilinearForm projection(mutable_space);
  projection.AddDomainIntegrator(new mfem::MassIntegrator());
  projection.Assemble();
  projection.Finalize();
  return std::shared_ptr<mfem::HypreParMatrix>(projection.ParallelAssemble());
}

void addShapeProjection(smith::ConstFieldPtr shape_input, double scale, mfem::Vector& output)
{
  if (shape_input == nullptr) {
    return;
  }
  const int mapped_size = std::min(shape_input->Size(), output.Size());
  for (int i = 0; i < mapped_size; ++i) output[i] += scale * (*shape_input)[i];
}

void addShapeProjectionTranspose(const smith::FiniteElementDual& derived_seed, double scale,
                                 smith::DualFieldPtr shape_sensitivity)
{
  if (shape_sensitivity == nullptr) {
    return;
  }
  const int mapped_size = std::min(derived_seed.Size(), shape_sensitivity->Size());
  for (int i = 0; i < mapped_size; ++i) (*shape_sensitivity)[i] += scale * derived_seed[i];
}

class ExplicitCompositionFixture : public testing::Test {
 protected:
  void SetUp() override
  {
    smith::StateManager::initialize(datastore, "explicit_composition");
    mesh = std::make_shared<smith::Mesh>(
        mfem::Mesh::MakeCartesian2D(3, 2, mfem::Element::QUADRILATERAL, true, 1.0, 0.75), "explicit_composition");
    alpha = std::make_unique<smith::FiniteElementState>(mesh->mfemParMesh(), ScalarSpace{}, "alpha");
    parameter = std::make_unique<smith::FiniteElementState>(mesh->mfemParMesh(), ScalarSpace{}, "parameter");
    shape = std::make_unique<smith::FiniteElementState>(mesh->newShapeDisplacement());

    alpha->setFromFieldFunction([](smith::tensor<double, dimension> x) { return 0.2 + 0.1 * x[0] - 0.05 * x[1]; });
    parameter->setFromFieldFunction(
        [](smith::tensor<double, dimension> x) { return -0.1 + 0.03 * x[0] + 0.08 * x[1]; });
    *shape = 0.0;

    projection = assembleProjection(alpha->space());
    calculation_count = std::make_shared<int>(0);

    const std::vector<const mfem::ParFiniteElementSpace*> primary_spaces{&alpha->space(), &parameter->space(),
                                                                         &alpha->space()};
    auto primary = std::make_shared<PrimaryWeakForm>("projected_residual", mesh, alpha->space(), primary_spaces);
    primary->addBodySource(mesh->entireBodyName(), [](const smith::TimeInfo&, auto /*position*/, auto alpha_value,
                                                      auto parameter_value, auto projected_value) {
      return alpha_value * projected_value + residual_quadratic_scale * projected_value * projected_value +
             residual_parameter_scale * parameter_value;
    });

    smith::FiniteElementState projected_field(alpha->space(), "projected_alpha");
    auto derived_field = makeDerivedField(std::move(projected_field));
    composed =
        std::make_shared<smith::ExplicitlyComposedWeakForm>("explicit_projection", primary, std::move(derived_field));
  }

  smith::ExplicitlyComposedWeakForm::DerivedFieldCalculation makeDerivedField(smith::FiniteElementState projected_field)
  {
    auto calculate = [matrix = projection, count = calculation_count](
                         const smith::TimeInfo&, smith::ConstFieldPtr shape_input,
                         const std::vector<smith::ConstFieldPtr>& fields,
                         const std::vector<smith::ConstQuadratureFieldPtr>&, smith::FieldPtr derived_field) {
      ++(*count);
      matrix->Mult(*fields.at(0), *derived_field);
      mfem::Vector parameter_projection(derived_field->Size());
      matrix->Mult(*fields.at(1), parameter_projection);
      derived_field->Add(parameter_projection_scale, parameter_projection);
      addShapeProjection(shape_input, shape_projection_scale, *derived_field);
    };

    auto jacobian = [matrix = projection](
                        const smith::TimeInfo&, smith::ConstFieldPtr, const std::vector<smith::ConstFieldPtr>&,
                        const std::vector<double>& field_weights, const std::vector<smith::ConstQuadratureFieldPtr>&) {
      const double scale = field_weights.at(0) + parameter_projection_scale * field_weights.at(1);
      if (scale == 0.0) {
        return std::unique_ptr<mfem::HypreParMatrix>{};
      }
      auto derivative = std::make_unique<mfem::HypreParMatrix>(*matrix);
      *derivative *= scale;
      return derivative;
    };

    auto jvp = [matrix = projection](
                   const smith::TimeInfo&, smith::ConstFieldPtr, const std::vector<smith::ConstFieldPtr>&,
                   const std::vector<smith::ConstQuadratureFieldPtr>&, smith::ConstFieldPtr shape_tangent,
                   const std::vector<smith::ConstFieldPtr>& field_tangents,
                   const std::vector<smith::ConstQuadratureFieldPtr>&, smith::FieldPtr derived_tangent) {
      *derived_tangent = 0.0;
      mfem::Vector contribution(derived_tangent->Size());
      if (field_tangents.at(0) != nullptr) {
        matrix->Mult(*field_tangents[0], contribution);
        derived_tangent->Add(1.0, contribution);
      }
      if (field_tangents.at(1) != nullptr) {
        matrix->Mult(*field_tangents[1], contribution);
        derived_tangent->Add(parameter_projection_scale, contribution);
      }
      addShapeProjection(shape_tangent, shape_projection_scale, *derived_tangent);
    };

    auto vjp = [matrix = projection](
                   const smith::TimeInfo&, smith::ConstFieldPtr, const std::vector<smith::ConstFieldPtr>&,
                   const std::vector<smith::ConstQuadratureFieldPtr>&, smith::ConstDualFieldPtr derived_seed,
                   smith::DualFieldPtr shape_sensitivity, const std::vector<smith::DualFieldPtr>& field_sensitivities,
                   const std::vector<smith::QuadratureFieldPtr>&) {
      mfem::Vector contribution(matrix->Width());
      matrix->MultTranspose(*derived_seed, contribution);
      if (field_sensitivities.at(0) != nullptr) {
        field_sensitivities[0]->Add(1.0, contribution);
      }
      if (field_sensitivities.at(1) != nullptr) {
        field_sensitivities[1]->Add(parameter_projection_scale, contribution);
      }
      addShapeProjectionTranspose(*derived_seed, shape_projection_scale, shape_sensitivity);
    };

    return {std::move(projected_field), std::move(calculate), std::move(jacobian), std::move(jvp), std::move(vjp)};
  }

  std::vector<smith::ConstFieldPtr> inputs(const smith::FiniteElementState& alpha_input,
                                           const smith::FiniteElementState& parameter_input) const
  {
    return {&alpha_input, &parameter_input};
  }

  smith::FiniteElementState alphaDirection() const
  {
    smith::FiniteElementState direction(alpha->space(), "alpha_direction");
    direction.setFromFieldFunction([](smith::tensor<double, dimension> x) { return 0.04 + 0.2 * x[0] + 0.1 * x[1]; });
    return direction;
  }

  smith::FiniteElementState parameterDirection() const
  {
    smith::FiniteElementState direction(parameter->space(), "parameter_direction");
    direction.setFromFieldFunction(
        [](smith::tensor<double, dimension> x) { return -0.02 + 0.05 * x[0] - 0.12 * x[1]; });
    return direction;
  }

  smith::FiniteElementState shapeDirection() const
  {
    smith::FiniteElementState direction(shape->space(), "shape_direction");
    direction.setFromFieldFunction([](smith::tensor<double, dimension> x) { return 0.03 * x; });
    return direction;
  }

  smith::TimeInfo time_info{0.4, 0.1, 3};
  axom::sidre::DataStore datastore;
  std::shared_ptr<smith::Mesh> mesh;
  std::unique_ptr<smith::FiniteElementState> alpha;
  std::unique_ptr<smith::FiniteElementState> parameter;
  std::unique_ptr<smith::FiniteElementState> shape;
  std::shared_ptr<mfem::HypreParMatrix> projection;
  std::shared_ptr<int> calculation_count;
  std::shared_ptr<smith::ExplicitlyComposedWeakForm> composed;
};

TEST_F(ExplicitCompositionFixture, RetainsDifferentDerivedFieldsForInterleavedEvaluations)
{
  smith::FiniteElementState first_alpha(*alpha);
  smith::FiniteElementState second_alpha(*alpha);
  second_alpha.setFromFieldFunction([](smith::tensor<double, dimension> x) { return -0.3 + 0.15 * x[0] + 0.2 * x[1]; });

  auto first_evaluation = composed->evaluate(time_info, shape.get(), inputs(first_alpha, *parameter));
  const mfem::Vector first_residual(first_evaluation->residual());
  auto second_evaluation = composed->evaluate(time_info, shape.get(), inputs(second_alpha, *parameter));
  EXPECT_EQ(*calculation_count, 2);

  const auto direction = alphaDirection();
  const std::vector<smith::ConstFieldPtr> tangents{&direction, nullptr};
  smith::FiniteElementDual first_action(alpha->space(), "first_action");
  smith::FiniteElementDual second_action(alpha->space(), "second_action");
  smith::FiniteElementDual repeated_first_action(alpha->space(), "repeated_first_action");
  first_evaluation->jvp(nullptr, tangents, {}, &first_action);
  second_evaluation->jvp(nullptr, tangents, {}, &second_action);
  first_evaluation->jvp(nullptr, tangents, {}, &repeated_first_action);

  expectVectorsNear(first_evaluation->residual(), first_residual, 0.0);
  expectVectorsNear(repeated_first_action, first_action, 1.0e-12);
  second_action -= first_action;
  EXPECT_GT(second_action.Norml2(), 1.0e-10);
  EXPECT_EQ(*calculation_count, 2);
}

TEST_F(ExplicitCompositionFixture, JvpMatchesTotalFiniteDifferenceIncludingShapeAndParameter)
{
  const auto alpha_tangent = alphaDirection();
  const auto parameter_tangent = parameterDirection();
  const auto shape_tangent = shapeDirection();
  const auto field_tangents = inputs(alpha_tangent, parameter_tangent);
  auto evaluation = composed->evaluate(time_info, shape.get(), inputs(*alpha, *parameter));

  smith::FiniteElementDual jvp(alpha->space(), "total_jvp");
  evaluation->jvp(&shape_tangent, field_tangents, {}, &jvp);

  constexpr double perturbation = 1.0e-6;
  smith::FiniteElementState alpha_plus(*alpha);
  smith::FiniteElementState alpha_minus(*alpha);
  smith::FiniteElementState parameter_plus(*parameter);
  smith::FiniteElementState parameter_minus(*parameter);
  smith::FiniteElementState shape_plus(*shape);
  smith::FiniteElementState shape_minus(*shape);
  alpha_plus.Add(perturbation, alpha_tangent);
  alpha_minus.Add(-perturbation, alpha_tangent);
  parameter_plus.Add(perturbation, parameter_tangent);
  parameter_minus.Add(-perturbation, parameter_tangent);
  shape_plus.Add(perturbation, shape_tangent);
  shape_minus.Add(-perturbation, shape_tangent);

  mfem::Vector finite_difference = composed->residual(time_info, &shape_plus, inputs(alpha_plus, parameter_plus));
  finite_difference -= composed->residual(time_info, &shape_minus, inputs(alpha_minus, parameter_minus));
  finite_difference /= 2.0 * perturbation;

  const double tolerance = 1.0e-7 * finite_difference.Norml2() + 1.0e-10;
  expectVectorsNear(jvp, finite_difference, tolerance);
}

TEST_F(ExplicitCompositionFixture, VjpMatchesJvpTransposeAndAccumulates)
{
  const auto alpha_tangent = alphaDirection();
  const auto parameter_tangent = parameterDirection();
  const auto shape_tangent = shapeDirection();
  const auto field_tangents = inputs(alpha_tangent, parameter_tangent);
  auto evaluation = composed->evaluate(time_info, shape.get(), inputs(*alpha, *parameter));

  smith::FiniteElementDual residual_tangent(alpha->space(), "residual_tangent");
  evaluation->jvp(&shape_tangent, field_tangents, {}, &residual_tangent);

  smith::FiniteElementState residual_seed(alpha->space(), "residual_seed");
  residual_seed.Randomize(31);
  smith::FiniteElementDual shape_sensitivity(shape->space(), "shape_sensitivity");
  smith::FiniteElementDual alpha_sensitivity(alpha->space(), "alpha_sensitivity");
  smith::FiniteElementDual parameter_sensitivity(parameter->space(), "parameter_sensitivity");
  shape_sensitivity = 0.5;
  alpha_sensitivity = -0.25;
  parameter_sensitivity = 0.75;
  const smith::FiniteElementDual initial_shape_sensitivity(shape_sensitivity);
  const smith::FiniteElementDual initial_alpha_sensitivity(alpha_sensitivity);
  const smith::FiniteElementDual initial_parameter_sensitivity(parameter_sensitivity);
  const std::vector<smith::DualFieldPtr> field_sensitivities{&alpha_sensitivity, &parameter_sensitivity};

  evaluation->vjp(&residual_seed, &shape_sensitivity, field_sensitivities, {});
  shape_sensitivity -= initial_shape_sensitivity;
  alpha_sensitivity -= initial_alpha_sensitivity;
  parameter_sensitivity -= initial_parameter_sensitivity;

  const MPI_Comm comm = alpha->space().GetComm();
  const double forward_product = mfem::InnerProduct(comm, residual_seed, residual_tangent);
  const double reverse_product = mfem::InnerProduct(comm, shape_tangent, shape_sensitivity) +
                                 mfem::InnerProduct(comm, alpha_tangent, alpha_sensitivity) +
                                 mfem::InnerProduct(comm, parameter_tangent, parameter_sensitivity);
  const double tolerance = 1.0e-10 * std::max(std::abs(forward_product), std::abs(reverse_product)) + 1.0e-12;
  EXPECT_NEAR(forward_product, reverse_product, tolerance);
}

TEST_F(ExplicitCompositionFixture, AssembledJacobianMatchesJvpWithoutRecalculatingDerivedField)
{
  auto evaluation = composed->evaluate(time_info, shape.get(), inputs(*alpha, *parameter));
  EXPECT_EQ(*calculation_count, 1);

  const std::vector<double> field_weights{1.0, -0.35};
  const auto direction = alphaDirection();
  smith::FiniteElementState alpha_tangent(direction);
  smith::FiniteElementState parameter_tangent(direction);
  alpha_tangent *= field_weights[0];
  parameter_tangent *= field_weights[1];
  const auto field_tangents = inputs(alpha_tangent, parameter_tangent);

  smith::FiniteElementDual jvp(alpha->space(), "weighted_jvp");
  evaluation->jvp(nullptr, field_tangents, {}, &jvp);
  auto jacobian = evaluation->jacobian(field_weights);
  ASSERT_NE(jacobian, nullptr);
  mfem::Vector matrix_action(jacobian->Height());
  jacobian->Mult(direction, matrix_action);

  expectVectorsNear(matrix_action, jvp, 1.0e-11);
  EXPECT_EQ(*calculation_count, 1);
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  smith::ApplicationManager application_manager(argc, argv);
  return RUN_ALL_TESTS();
}
