// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#include "smith/smith_config.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "smith/infrastructure/application_manager.hpp"
#include "smith/physics/differentiable_operator_weak_form.hpp"
#include "smith/physics/state/state_manager.hpp"
#include "smith/physics/tests/physics_test_utils.hpp"

namespace {

template <int dim>
struct ConstantBoundaryIntegrand {
  template <typename Position, typename... Fields>
  SMITH_HOST_DEVICE auto operator()(const smith::TimeInfo&, const Position&, const Fields&...) const
  {
    mfem::future::tensor<double, dim> result{};
    for (int i = 0; i < dim; ++i) result[i] = -(i + 1.0);
    return result;
  }
};

template <int dim>
struct BoundaryStateIntegrand {
  template <typename Position, typename Scalar, typename Vector>
  SMITH_HOST_DEVICE auto operator()(const smith::TimeInfo& time, const Position& position, const Scalar& scalar,
                                    const Vector& vector) const
  {
    const auto& J = mfem::future::get<smith::DERIVATIVE>(position);
    static_assert(std::is_same_v<std::decay_t<decltype(J)>, mfem::future::tensor<double, dim, dim - 1>>);
    static_assert(std::is_same_v<std::decay_t<decltype(mfem::future::get<smith::VALUE>(scalar))>, double>);
    static_assert(std::is_same_v<std::decay_t<decltype(mfem::future::get<smith::DERIVATIVE>(scalar))>,
                                 mfem::future::tensor<double, dim - 1>>);
    static_assert(std::is_same_v<std::decay_t<decltype(mfem::future::get<smith::DERIVATIVE>(vector))>,
                                 mfem::future::tensor<double, dim, dim - 1>>);
    const auto JT = mfem::future::transpose(J);
    const auto inverse_metric = mfem::future::inv(mfem::future::dot(JT, J));
    const auto inverse_J = mfem::future::dot(inverse_metric, JT);
    const auto scalar_gradient = mfem::future::dot(mfem::future::get<smith::DERIVATIVE>(scalar), inverse_J);
    const auto vector_gradient = mfem::future::dot(mfem::future::get<smith::DERIVATIVE>(vector), inverse_J);
    const double time_factor =
        time.time() + time.dt() + static_cast<double>(time.cycle()) + (time.isCycleZeroEvaluation() ? 1.0 : 0.0);
    const double factor = time_factor * (mfem::future::get<smith::VALUE>(scalar) + mfem::future::tr(vector_gradient) +
                                         scalar_gradient[0]);
    mfem::future::tensor<double, dim> result{};
    for (int i = 0; i < dim; ++i) result[i] = factor * (i + 1.0);
    return result;
  }
};

template <int dim>
struct AllBoundaryStateIntegrand {
  template <typename Position, typename Vector, typename Scalar>
  SMITH_HOST_DEVICE auto operator()(const smith::TimeInfo& time, const Position& position, const Vector& vector,
                                    const Scalar& scalar) const
  {
    return BoundaryStateIntegrand<dim>{}(time, position, scalar, vector);
  }
};

template <int dim>
struct BoundaryStateFlux {
  template <typename Position, typename Normal, typename Scalar, typename Vector>
  SMITH_HOST_DEVICE auto operator()(const smith::TimeInfo& time, const Position& position, const Normal& normal,
                                    const Scalar& scalar, const Vector& vector) const
  {
    static_assert(std::is_same_v<Position, mfem::future::tensor<double, dim>>);
    static_assert(std::is_same_v<Normal, mfem::future::tensor<double, dim>>);
    static_assert(std::is_same_v<Scalar, double>);
    static_assert(std::is_same_v<Vector, mfem::future::tensor<double, dim>>);
    const double time_factor =
        time.time() + time.dt() + static_cast<double>(time.cycle()) + (time.isCycleZeroEvaluation() ? 1.0 : 0.0);
    const double factor = time_factor * (scalar + vector[0] + position[0]) * normal[1];
    mfem::future::tensor<double, dim> result{};
    for (int i = 0; i < dim; ++i) result[i] = factor * (i + 1.0);
    return result;
  }
};

template <typename Dimension>
struct DfemBoundaryIntegralFixture : testing::Test {
  static constexpr int DIM = Dimension::value;
  static constexpr double SCALE = 1.2;
  using VectorSpace = smith::H1<1, DIM>;
  using ScalarSpace = smith::H1<1>;
  using WeakForm = smith::DifferentiableOperatorWeakForm<DIM, VectorSpace, smith::Parameters<VectorSpace, ScalarSpace>>;

  void SetUp() override
  {
    smith::StateManager::initialize(datastore, "dfem_boundary_integral");
    if constexpr (DIM == 2) {
      mesh = std::make_shared<smith::Mesh>(
          mfem::Mesh::MakeCartesian2D(2, 2, mfem::Element::QUADRILATERAL, true, 1.0, 1.0), "mesh", 0, 0);
    } else {
      mesh = std::make_shared<smith::Mesh>(
          mfem::Mesh::MakeCartesian3D(2, 2, 2, mfem::Element::HEXAHEDRON, 1.0, 1.0, 1.0), "mesh", 0, 0);
    }
    mesh->addDomainOfBoundaryElements("bottom", [](std::vector<smith::tensor<double, DIM>> nodes, int) {
      return std::all_of(nodes.begin(), nodes.end(), [](const auto& node) { return node[1] == 0.0; });
    });
    mesh->addDomainOfBoundaryElements("empty", [](std::vector<smith::tensor<double, DIM>>, int) { return false; });
    vector = std::make_unique<smith::FiniteElementState>(
        smith::StateManager::newState(VectorSpace{}, "vector", mesh->tag()));
    scalar = std::make_unique<smith::FiniteElementState>(
        smith::StateManager::newState(ScalarSpace{}, "scalar", mesh->tag()));
    vector->setFromFieldFunction([](smith::tensor<double, DIM> x) { return 0.1 * x; });
    scalar->setFromFieldFunction([](smith::tensor<double, DIM> x) {
      double value = 1.0;
      for (int i = 0; i < DIM; ++i) value += (i + 1.0) * x[i];
      return value;
    });
    shape = std::make_unique<smith::FiniteElementState>(mesh->newShapeDisplacement());
    shape->setFromFieldFunction([](smith::tensor<double, DIM> x) { return (SCALE - 1.0) * x; });
  }

  auto makeWeakForm(const std::string& name) const
  {
    return std::make_unique<WeakForm>(name, mesh, vector->space(),
                                      typename WeakForm::SpacesT{&vector->space(), &scalar->space()});
  }

  std::vector<smith::ConstFieldPtr> fields() const { return {vector.get(), scalar.get()}; }

  void expectComponentTotals(const mfem::Vector& residual, double factor) const
  {
    const auto& space = vector->space();
    for (int component = 0; component < DIM; ++component) {
      double total = 0.0;
      for (int dof = 0; dof < space.GetNDofs(); ++dof) total += residual[space.DofToVDof(dof, component)];
      EXPECT_NEAR(total, factor * (component + 1.0), 1.0e-10);
    }
  }

  axom::sidre::DataStore datastore;
  std::shared_ptr<smith::Mesh> mesh;
  std::unique_ptr<smith::FiniteElementState> vector, scalar, shape;
  smith::TimeInfo time_info{0.3, 0.1, 4, smith::TimeInfo::EvaluationMode::CycleZero};
};

using Dimensions = testing::Types<std::integral_constant<int, 2>, std::integral_constant<int, 3>>;
TYPED_TEST_SUITE(DfemBoundaryIntegralFixture, Dimensions);

TYPED_TEST(DfemBoundaryIntegralFixture, MeasuresBoundarySubsetsAndCombinesBodyTerms)
{
  constexpr int dim = TestFixture::DIM;
  constexpr double scale = TestFixture::SCALE;
  auto boundary = this->makeWeakForm("boundary");
  boundary->addBoundaryIntegral(smith::DependsOn<>{}, this->mesh->entireBoundaryName(),
                                ConstantBoundaryIntegrand<dim>{});
  this->expectComponentTotals(boundary->residual(this->time_info, this->shape.get(), this->fields()),
                              -2.0 * dim * std::pow(scale, dim - 1));

  auto subset = this->makeWeakForm("subset");
  subset->addBoundaryIntegral(smith::DependsOn<>{}, "bottom", ConstantBoundaryIntegrand<dim>{});
  this->expectComponentTotals(subset->residual(this->time_info, this->shape.get(), this->fields()),
                              -std::pow(scale, dim - 1));
  subset->addBodyIntegral(smith::DependsOn<>{}, this->mesh->entireBodyName(),
                          [] SMITH_HOST_DEVICE(const smith::TimeInfo& time, auto position) {
                            return mfem::future::tuple{ConstantBoundaryIntegrand<dim>{}(time, position),
                                                       mfem::future::zero{}};
                          });
  this->expectComponentTotals(subset->residual(this->time_info, this->shape.get(), this->fields()),
                              -std::pow(scale, dim - 1) - std::pow(scale, dim));

  auto empty = this->makeWeakForm("empty");
  empty->addBoundaryIntegral(smith::DependsOn<>{}, "empty", ConstantBoundaryIntegrand<dim>{});
  EXPECT_DOUBLE_EQ(empty->residual(this->time_info, this->shape.get(), this->fields()).Norml2(), 0.0);
}

TYPED_TEST(DfemBoundaryIntegralFixture, ForwardsTimeAndOrientedFaceDerivativesInCallbackOrder)
{
  constexpr int dim = TestFixture::DIM;
  constexpr double scale = TestFixture::SCALE;
  auto selected = this->makeWeakForm("selected");
  selected->addBoundaryIntegral(smith::DependsOn<1, 0>{}, "bottom", BoundaryStateIntegrand<dim>{});
  const auto residual = selected->residual(this->time_info, this->shape.get(), this->fields());
  const double average_scalar = dim == 2 ? 1.5 : 3.0;
  const double time_factor = this->time_info.time() + this->time_info.dt() + this->time_info.cycle() + 1.0;
  this->expectComponentTotals(
      residual, time_factor * (average_scalar + (0.1 * (dim - 1) + 1.0) / scale) * std::pow(scale, dim - 1));

  auto all = this->makeWeakForm("all");
  all->addBoundaryIntegral("bottom", AllBoundaryStateIntegrand<dim>{});
  auto difference = all->residual(this->time_info, this->shape.get(), this->fields());
  difference -= residual;
  EXPECT_NEAR(difference.Norml2(), 0.0, 1.0e-12);
}

TYPED_TEST(DfemBoundaryIntegralFixture, AssemblesMultipleDomainAndBoundaryIntegrators)
{
  auto combined = this->makeWeakForm("combined_integrators");
  auto reference = this->makeWeakForm("reference_integrators");
  auto add_terms = [&](auto& weak_form, double coefficient) {
    weak_form.addBodyIntegral(smith::DependsOn<0>{}, this->mesh->entireBodyName(),
                              [coefficient] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto, auto vector) {
                                return mfem::future::tuple{coefficient * mfem::future::get<smith::VALUE>(vector),
                                                           mfem::future::zero{}};
                              });
    weak_form.addBoundaryIntegral(smith::DependsOn<0>{}, "bottom",
                                  [coefficient] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto, auto vector) {
                                    return coefficient * mfem::future::get<smith::VALUE>(vector);
                                  });
  };
  add_terms(*combined, 1.0);
  add_terms(*combined, 2.0);
  add_terms(*reference, 3.0);

  smith::FiniteElementState tangent(*this->vector);
  pseudoRand(tangent);
  auto reference_jacobian = reference->jacobian(this->time_info, this->shape.get(), this->fields(), {1.0, 0.0});
  ASSERT_NE(reference_jacobian, nullptr);
  mfem::Vector expected(tangent.Size());
  reference_jacobian->Mult(tangent, expected);
  for (int repeat = 0; repeat < 2; ++repeat) {
    auto jacobian = combined->jacobian(this->time_info, this->shape.get(), this->fields(), {1.0, 0.0});
    ASSERT_NE(jacobian, nullptr);
    mfem::Vector actual(tangent.Size());
    jacobian->Mult(tangent, actual);
    actual -= expected;
    EXPECT_NEAR(actual.Norml2(), 0.0, 1.0e-11);
  }
}

TYPED_TEST(DfemBoundaryIntegralFixture, FieldAndShapeDerivativesMatchFiniteDifferencesAndAdjoints)
{
  constexpr int dim = TestFixture::DIM;
  auto weak_form = this->makeWeakForm("derivatives");
  weak_form->addBoundaryIntegral(smith::DependsOn<1, 0>{}, "bottom", BoundaryStateIntegrand<dim>{});
  weak_form->addBodySource(smith::DependsOn<0>{}, this->mesh->entireBodyName(),
                           [] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto, auto vector) { return 0.25 * vector; });
  smith::FiniteElementState vector_tangent(*this->vector), scalar_tangent(*this->scalar), shape_tangent(*this->shape);
  pseudoRand(vector_tangent);
  pseudoRand(scalar_tangent);
  pseudoRand(shape_tangent);
  smith::FiniteElementDual result(this->vector->space(), "jvp");
  weak_form->jvp(this->time_info, this->shape.get(), this->fields(), {}, &shape_tangent,
                 {&vector_tangent, &scalar_tangent}, {}, &result);

  constexpr double epsilon = 1.0e-6;
  smith::FiniteElementState vector_plus(*this->vector), vector_minus(*this->vector);
  smith::FiniteElementState scalar_plus(*this->scalar), scalar_minus(*this->scalar);
  smith::FiniteElementState shape_plus(*this->shape), shape_minus(*this->shape);
  vector_plus.Add(epsilon, vector_tangent);
  vector_minus.Add(-epsilon, vector_tangent);
  scalar_plus.Add(epsilon, scalar_tangent);
  scalar_minus.Add(-epsilon, scalar_tangent);
  shape_plus.Add(epsilon, shape_tangent);
  shape_minus.Add(-epsilon, shape_tangent);
  auto finite_difference = weak_form->residual(this->time_info, &shape_plus, {&vector_plus, &scalar_plus});
  finite_difference -= weak_form->residual(this->time_info, &shape_minus, {&vector_minus, &scalar_minus});
  finite_difference /= 2.0 * epsilon;
  finite_difference -= result;
  EXPECT_NEAR(finite_difference.Norml2(), 0.0, 1.0e-7);

  smith::FiniteElementState seed(*this->vector);
  pseudoRand(seed);
  smith::FiniteElementDual vector_sensitivity(this->vector->space(), "vector_sensitivity");
  smith::FiniteElementDual scalar_sensitivity(this->scalar->space(), "scalar_sensitivity");
  auto shape_sensitivity = this->mesh->newShapeDisplacementDual();
  vector_sensitivity = 0.0;
  scalar_sensitivity = 0.0;
  shape_sensitivity = 0.0;
  weak_form->vjp(this->time_info, this->shape.get(), this->fields(), {}, &seed, &shape_sensitivity,
                 {&vector_sensitivity, &scalar_sensitivity}, {});
  const auto comm = this->mesh->getComm();
  const double lhs = mfem::InnerProduct(comm, seed, result);
  const double rhs = mfem::InnerProduct(comm, vector_tangent, vector_sensitivity) +
                     mfem::InnerProduct(comm, scalar_tangent, scalar_sensitivity) +
                     mfem::InnerProduct(comm, shape_tangent, shape_sensitivity);
  EXPECT_NEAR(lhs, rhs, 1.0e-10 * std::max({1.0, std::abs(lhs), std::abs(rhs)}));

  const std::vector<smith::ConstFieldPtr> tangents{&vector_tangent, &scalar_tangent};
  for (size_t i = 0; i < tangents.size(); ++i) {
    std::vector<double> weights(tangents.size(), 0.0);
    weights[i] = 1.0;
    auto jacobian = weak_form->jacobian(this->time_info, this->shape.get(), this->fields(), weights);
    ASSERT_NE(jacobian, nullptr);
    mfem::Vector assembled(result.Size());
    jacobian->Mult(*tangents[i], assembled);
    std::vector<smith::ConstFieldPtr> selected_tangents(tangents.size(), nullptr);
    selected_tangents[i] = tangents[i];
    weak_form->jvp(this->time_info, this->shape.get(), this->fields(), {}, nullptr, selected_tangents, {}, &result);
    assembled -= result;
    EXPECT_NEAR(assembled.Norml2(), 0.0, 1.0e-10);
  }
}

TYPED_TEST(DfemBoundaryIntegralFixture, FaceNormalsPointOutward)
{
  constexpr int dim = TestFixture::DIM;
  auto weak_form = this->makeWeakForm("normals");
  weak_form->addBoundaryIntegral(smith::DependsOn<>{}, this->mesh->entireBoundaryName(),
                                 [] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto position) {
                                   return mfem::future::get<smith::VALUE>(position)[0] *
                                          mfem::future::normal(mfem::future::get<smith::DERIVATIVE>(position), 1.0);
                                 });
  const auto residual = weak_form->residual(this->time_info, this->shape.get(), this->fields());
  const auto& space = this->vector->space();
  for (int component = 0; component < dim; ++component) {
    double total = 0.0;
    for (int dof = 0; dof < space.GetNDofs(); ++dof) total += residual[space.DofToVDof(dof, component)];
    EXPECT_NEAR(total, component == 0 ? std::pow(TestFixture::SCALE, dim) : 0.0, 1.0e-12);
  }
}

TYPED_TEST(DfemBoundaryIntegralFixture, SupportsScalarResiduals)
{
  constexpr int dim = TestFixture::DIM;
  using ScalarSpace = typename TestFixture::ScalarSpace;
  using WeakForm = smith::DifferentiableOperatorWeakForm<dim, ScalarSpace, smith::Parameters<ScalarSpace>>;
  WeakForm weak_form("scalar", this->mesh, this->scalar->space(), {&this->scalar->space()});
  weak_form.addBoundaryIntegral("bottom", [] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto, auto scalar) {
    return mfem::future::get<smith::VALUE>(scalar);
  });
  const auto residual = weak_form.residual(this->time_info, this->shape.get(), {this->scalar.get()});
  EXPECT_NEAR(residual.Sum(), (dim == 2 ? 1.5 : 3.0) * std::pow(TestFixture::SCALE, dim - 1), 1.0e-12);
}

TYPED_TEST(DfemBoundaryIntegralFixture, RejectsPartialAttributeSubsetsAndBodyDomains)
{
  constexpr int dim = TestFixture::DIM;
  this->mesh->addDomainOfBoundaryElements("partial", [](std::vector<smith::tensor<double, dim>> nodes, int) {
    double center_x = 0.0;
    for (const auto& node : nodes) center_x += node[0];
    return center_x / nodes.size() < 0.5 &&
           std::all_of(nodes.begin(), nodes.end(), [](const auto& node) { return node[1] == 0.0; });
  });
  auto weak_form = this->makeWeakForm("invalid_domain");
  axom::slic::ScopedAbortToThrow abort_to_throw;
  EXPECT_THROW(weak_form->addBoundaryIntegral(smith::DependsOn<>{}, "partial", ConstantBoundaryIntegrand<dim>{}),
               axom::slic::SlicAbortException);
  EXPECT_THROW(weak_form->addBoundaryIntegral(smith::DependsOn<>{}, this->mesh->entireBodyName(),
                                              ConstantBoundaryIntegrand<dim>{}),
               axom::slic::SlicAbortException);
}

TYPED_TEST(DfemBoundaryIntegralFixture, ZeroIntegrandDoesNotRestrictUnselectedL2Inputs)
{
  constexpr int dim = TestFixture::DIM;
  using VectorSpace = typename TestFixture::VectorSpace;
  using DensitySpace = smith::L2<0>;
  using WeakForm = smith::DifferentiableOperatorWeakForm<dim, VectorSpace, smith::Parameters<DensitySpace>>;
  auto density = smith::StateManager::newState(DensitySpace{}, "density", this->mesh->tag());
  WeakForm weak_form("zero", this->mesh, this->vector->space(), {&density.space()});
  weak_form.addBoundaryIntegral(smith::DependsOn<>{}, this->mesh->entireBoundaryName(),
                                [] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto) { return mfem::future::zero{}; });
  EXPECT_DOUBLE_EQ(weak_form.residual(this->time_info, this->shape.get(), {&density}).Norml2(), 0.0);
  smith::FiniteElementDual result(this->vector->space(), "zero_jvp");
  weak_form.jvp(this->time_info, this->shape.get(), {&density}, {}, this->shape.get(), {nullptr}, {}, &result);
  EXPECT_DOUBLE_EQ(result.Norml2(), 0.0);
}

TYPED_TEST(DfemBoundaryIntegralFixture, BoundaryFluxUsesOutwardUnitNormalsAndDifferentiatesShape)
{
  constexpr int dim = TestFixture::DIM;
  auto weak_form = this->makeWeakForm("normal_flux");
  weak_form->addBoundaryFlux(
      smith::DependsOn<>{}, this->mesh->entireBoundaryName(),
      [] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto position, auto normal) { return position[0] * normal; });
  const auto residual = weak_form->residual(this->time_info, this->shape.get(), this->fields());
  const auto& space = this->vector->space();
  for (int component = 0; component < dim; ++component) {
    double total = 0.0;
    for (int dof = 0; dof < space.GetNDofs(); ++dof) total += residual[space.DofToVDof(dof, component)];
    EXPECT_NEAR(total, component == 0 ? -std::pow(TestFixture::SCALE, dim) : 0.0, 1.0e-12);
  }

  smith::FiniteElementState shape_tangent(*this->shape);
  pseudoRand(shape_tangent);
  smith::FiniteElementDual result(space, "flux_shape_jvp");
  weak_form->jvp(this->time_info, this->shape.get(), this->fields(), {}, &shape_tangent, {nullptr, nullptr}, {},
                 &result);
  constexpr double epsilon = 1.0e-6;
  smith::FiniteElementState shape_plus(*this->shape), shape_minus(*this->shape);
  shape_plus.Add(epsilon, shape_tangent);
  shape_minus.Add(-epsilon, shape_tangent);
  auto finite_difference = weak_form->residual(this->time_info, &shape_plus, this->fields());
  finite_difference -= weak_form->residual(this->time_info, &shape_minus, this->fields());
  finite_difference /= 2.0 * epsilon;
  finite_difference -= result;
  EXPECT_NEAR(finite_difference.Norml2(), 0.0, 1.0e-7);
}

TYPED_TEST(DfemBoundaryIntegralFixture, BoundaryFluxForwardsTimeAndValuesInCallbackOrder)
{
  constexpr int dim = TestFixture::DIM;
  constexpr double scale = TestFixture::SCALE;
  auto selected = this->makeWeakForm("selected_flux");
  selected->addBoundaryFlux(smith::DependsOn<1, 0>{}, "bottom", BoundaryStateFlux<dim>{});
  const auto residual = selected->residual(this->time_info, this->shape.get(), this->fields());
  const double time_factor = this->time_info.time() + this->time_info.dt() + this->time_info.cycle() + 1.0;
  const double average_scalar = dim == 2 ? 1.5 : 3.0;
  this->expectComponentTotals(residual, time_factor * (average_scalar + 0.05 + 0.5 * scale) * std::pow(scale, dim - 1));

  auto all = this->makeWeakForm("all_flux");
  all->addBoundaryFlux("bottom", [] SMITH_HOST_DEVICE(const smith::TimeInfo& time, auto position, auto normal,
                                                      auto vector, auto scalar) {
    return BoundaryStateFlux<dim>{}(time, position, normal, scalar, vector);
  });
  auto difference = all->residual(this->time_info, this->shape.get(), this->fields());
  difference -= residual;
  EXPECT_NEAR(difference.Norml2(), 0.0, 1.0e-12);

  smith::FiniteElementState vector_tangent(*this->vector), scalar_tangent(*this->scalar);
  vector_tangent = 0.2;
  scalar_tangent = 1.0;
  smith::FiniteElementDual result(this->vector->space(), "flux_field_jvp");
  selected->jvp(this->time_info, this->shape.get(), this->fields(), {}, nullptr, {&vector_tangent, &scalar_tangent}, {},
                &result);
  this->expectComponentTotals(result, time_factor * 1.2 * std::pow(scale, dim - 1));
}

TYPED_TEST(DfemBoundaryIntegralFixture, BoundaryFluxSupportsScalarAndZeroResults)
{
  constexpr int dim = TestFixture::DIM;
  using ScalarSpace = typename TestFixture::ScalarSpace;
  using WeakForm = smith::DifferentiableOperatorWeakForm<dim, ScalarSpace, smith::Parameters<ScalarSpace>>;
  WeakForm scalar_flux("scalar_flux", this->mesh, this->scalar->space(), {&this->scalar->space()});
  scalar_flux.addBoundaryFlux("bottom",
                              [] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto position, auto normal, double scalar) {
                                return scalar + position[0] * normal[1];
                              });
  const auto residual = scalar_flux.residual(this->time_info, this->shape.get(), {this->scalar.get()});
  EXPECT_NEAR(residual.Sum(),
              -((dim == 2 ? 1.5 : 3.0) - 0.5 * TestFixture::SCALE) * std::pow(TestFixture::SCALE, dim - 1), 1.0e-12);

  auto zero_flux = this->makeWeakForm("zero_flux");
  zero_flux->addBoundaryFlux(smith::DependsOn<>{}, this->mesh->entireBoundaryName(),
                             [] SMITH_HOST_DEVICE(const smith::TimeInfo&, auto, auto) { return mfem::future::zero{}; });
  EXPECT_DOUBLE_EQ(zero_flux->residual(this->time_info, this->shape.get(), this->fields()).Norml2(), 0.0);
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  smith::ApplicationManager application_manager(argc, argv);
  return RUN_ALL_TESTS();
}
