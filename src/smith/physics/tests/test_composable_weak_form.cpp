// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)
//
//
// @file test_composable_weak_form.cpp
// @brief Manufactured-solution DG diffusion test for auxiliary-field elimination.
// For reference see:
// Unified Analysis of Discontinuous Galerkin Methods for Elliptic Problems Arnold et al.
// 2002 Siam J. Numerical Analysis Vol. 39, No. 5, pp. 1749-1779

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include <numbers>

#include "gtest/gtest.h"
#include "mfem.hpp"

#include "smith/smith_config.hpp"
#include "smith/infrastructure/application_manager.hpp"
#include "smith/numerics/equation_solver.hpp"
#include "smith/numerics/functional/finite_element.hpp"
#include "smith/numerics/functional/tensor.hpp"
#include "smith/numerics/functional/tuple.hpp"
#include "smith/physics/composable-weak-form.hpp"
#include "smith/physics/functional_weak_form.hpp"
#include "smith/physics/mesh.hpp"
#include "smith/physics/state/finite_element_state.hpp"
#include "smith/physics/state/state_manager.hpp"

namespace {

/// @brief check the BlockInverses class by creating a tridiagonal positive-definite system 
/// computing b = Ax^*
/// solving Ax = b
/// and comparing x to x^*
///
/// @param symmetric whether or not to generate a symmetric matrix
void checkBlockFactorization(bool symmetric)
{
  mfem::Array<int> offsets{0, 2, 5, 6};
  mfem::SparseMatrix local_matrix(offsets.Last());
  for (int b = 0; b + 1 < offsets.Size(); ++b) {
    const int start = offsets[b];
    const int n = offsets[b + 1] - start;
    for (int i = 0; i < n; ++i) {
      local_matrix.Set(start + i, start + i, n + 2.0);
      if (i + 1 < n) {
        local_matrix.Set(start + i, start + i + 1, 0.5);
        // The nonsymmetric blocks require row pivoting.
        local_matrix.Set(start + i + 1, start + i, symmetric ? 0.5 : 2.0 * (n + 2.0));
      }
    }
  }
  local_matrix.Finalize();
  HYPRE_BigInt partition[2]{0, offsets.Last()};
  mfem::HypreParMatrix matrix(MPI_COMM_SELF, offsets.Last(), partition, &local_matrix);
  smith::composable::BlockInverses inverses(offsets, matrix, symmetric);

  for (int pass = 0; pass < 2; ++pass) {
    SCOPED_TRACE(pass);
    if (pass != 0) {
      matrix *= 2.0;
      inverses.computeFactorization(offsets, matrix);
    }
    mfem::SparseMatrix diag;
    matrix.GetDiag(diag);
    const auto& entries = std::as_const(diag);
    for (int b = 0; b + 1 < offsets.Size(); ++b) {
      SCOPED_TRACE(b);
      const int start = offsets[b];
      auto [factorization, n] = inverses.getFactorization(b);
      ASSERT_EQ(n, offsets[b + 1] - start);
      const bool expect_cholesky = symmetric && !mfem::Device::Allows(mfem::Backend::DEVICE_MASK);
      EXPECT_EQ(std::holds_alternative<mfem::CholeskyFactors>(factorization), expect_cholesky);

      // Solve two RHS columns with known solutions using the host factor views.
      mfem::DenseMatrix rhs(n, 2);
      rhs = 0.0;
      for (int j = 0; j < rhs.Width(); ++j) {
        for (int i = 0; i < n; ++i) {
          for (int k = 0; k < n; ++k) {
            rhs(i, j) += entries(start + i, start + k) * (k + 2.0 * j + 1.0);
          }
        }
      }
      std::visit([&](const auto& factor) { factor.Solve(n, rhs.Width(), rhs.HostReadWrite()); }, factorization);
      for (int j = 0; j < rhs.Width(); ++j) {
        for (int i = 0; i < n; ++i) {
          EXPECT_NEAR(rhs(i, j), i + 2.0 * j + 1.0, 1.0e-12);
        }
      }
    }
  }
}

TEST(BlockInverses, VariableSizeLUBlocks) { checkBlockFactorization(false); }

TEST(BlockInverses, SymmetricBlocks) { checkBlockFactorization(true); }

constexpr int dimension = 2;
constexpr double pi = std::numbers::pi;
template <int order>
using ScalarSpace = smith::L2<order>;
template <int order>
using FluxSpace = smith::L2<order, dimension>;
template <int order>
using PrimaryForm =
    smith::FunctionalWeakForm<dimension, ScalarSpace<order>, smith::Parameters<ScalarSpace<order>, FluxSpace<order>>>;
template <int order>
using ConstraintForm =
    smith::FunctionalWeakForm<dimension, FluxSpace<order>, smith::Parameters<ScalarSpace<order>, FluxSpace<order>>>;

// u = sin(pi x) sin(pi y), sigma = grad(u), and -div(sigma) = 2 pi^2 u.
double exactValue(const mfem::Vector& x) { return std::sin(pi * x[0]) * std::sin(pi * x[1]); }

void exactFlux(const mfem::Vector& x, mfem::Vector& flux)
{
  flux[0] = pi * std::cos(pi * x[0]) * std::sin(pi * x[1]);
  flux[1] = pi * std::sin(pi * x[0]) * std::cos(pi * x[1]);
}

/// @brief make a formulation for the DG poisson equation in mixed form:
/// - div(sigma) = f,
/// sigma = grad(u).
///
/// f is chosen to manufacture the solution given in the exactValue function
template <int order>
std::shared_ptr<smith::ComposableWeakForm<1>> makeDiffusionForm(const std::shared_ptr<smith::Mesh>& mesh,
                                                                const smith::FiniteElementState& u,
                                                                const std::shared_ptr<smith::FiniteElementState>& sigma,
                                                                bool use_blocks)
{
  const std::vector<const mfem::ParFiniteElementSpace*> inputs{&u.space(), &sigma->space()};
  auto primary = std::make_shared<PrimaryForm<order>>("dg_diffusion", mesh, u.space(), inputs);
  auto constraint = std::make_shared<ConstraintForm<order>>("dg_gradient", mesh, sigma->space(), inputs);

  // Form penalty term from characteristic size h^{-1}
  double h_min, h_max, kappa_min, kappa_max;
  mesh->mfemParMesh().GetCharacteristics(h_min, h_max, kappa_min, kappa_max);
  const double penalty = 4.0 * order * (order + 1) / h_min;

  // (sigma, grad(v)) - (f, v) - <sigma_hat . n, v> = 0.
  // using LDG with central fluxes (beta=0) for sigma_hat
  primary->addBodyIntegral(smith::DependsOn<1>{}, mesh->entireBodyName(),
                           [](const smith::TimeInfo&, auto X, auto flux) {
                             using std::sin;
                             const auto& x = smith::get<smith::VALUE>(X);
                             const auto f = 2.0 * pi * pi * sin(pi * x[0]) * sin(pi * x[1]);
                             return smith::tuple{-f, smith::get<smith::VALUE>(flux)};
                           });
  primary->addInteriorBoundaryIntegral(mesh->internalBoundaryName(),
                                       [penalty](const smith::TimeInfo&, auto X, auto u_face, auto flux_face) {
                                         auto [u1, u2] = u_face;
                                         auto [flux1, flux2] = flux_face;  // Note: this comes from the sigma variable
                                         auto n = smith::normalize(smith::cross(smith::get<smith::DERIVATIVE>(X)));
                                         // Interior penalty numerical flux
                                         auto normal_flux = smith::dot(0.5 * (flux1 + flux2), n) - penalty * (u1 - u2);
                                         return smith::tuple{-normal_flux, normal_flux};
                                       });
  primary->addBoundaryIntegral(
      mesh->entireBoundaryName(), [penalty](const smith::TimeInfo&, auto X, auto u_boundary, auto flux_boundary) {
        auto n = smith::normalize(smith::cross(smith::get<smith::DERIVATIVE>(X)));
        return -smith::dot(smith::get<smith::VALUE>(flux_boundary), n) + penalty * smith::get<smith::VALUE>(u_boundary);
      });

  // (sigma, tau) + (u, div(tau)) - <u_hat, tau . n> = 0.
  // Choose u_hat = 0.5 * (u_1 + u_2) for the numerical trace
  //
  // Integration by parts gives the volume gradient and the trace corrections below.
  // (sigma - grad(u), tau) + <u - u_hat, tau . n>
  // With n outward from element 1, the correction on the interior faces is 0.5 * (u_1 - u_2).
  // On exterior faces u_hat = 0 leaving u * n.
  constraint->addBodyIntegral(mesh->entireBodyName(), [](const smith::TimeInfo&, auto, auto scalar, auto flux) {
    return smith::tuple{smith::get<smith::VALUE>(flux) - smith::get<smith::DERIVATIVE>(scalar), smith::zero{}};
  });
  constraint->addInteriorBoundaryIntegral(smith::DependsOn<0>{}, mesh->internalBoundaryName(),
                                          [](const smith::TimeInfo&, auto X, auto u_face) {
                                            auto [u1, u2] = u_face;
                                            auto n = smith::normalize(smith::cross(smith::get<smith::DERIVATIVE>(X)));
                                            auto correction = 0.5 * (u1 - u2) * n;
                                            return smith::tuple{correction, correction};
                                          });
  constraint->addBoundaryIntegral(smith::DependsOn<0>{}, mesh->entireBoundaryName(),
                                  [](const smith::TimeInfo&, auto X, auto scalar) {
                                    auto n = smith::normalize(smith::cross(smith::get<smith::DERIVATIVE>(X)));
                                    return smith::get<smith::VALUE>(scalar) * n;
                                  });

  smith::NonlinearSolverOptions nonlinear_options{.nonlin_solver = smith::NonlinearSolver::Newton,
                                                  .relative_tol = 0.0,
                                                  .absolute_tol = 1.0e-12,
                                                  .max_iterations = 3,
                                                  .print_level = 0};
  smith::LinearSolverOptions linear_options{.linear_solver = smith::LinearSolver::SuperLU};
  auto auxiliary_solver = std::make_shared<smith::EquationSolver>(nonlinear_options, linear_options, mesh->getComm());
  smith::composable::auxiliary_equation_properties properties;
  properties.independent_block_diagonal = use_blocks;
  properties.symmetric = true;
  properties.skip_recomputation = use_blocks;
  properties.jacobian_drop_tolerance = 0.0;
  smith::ComposableWeakForm<1>::AuxiliarySolves solves{{{sigma, constraint, auxiliary_solver, properties}}};
  return std::make_shared<smith::ComposableWeakForm<1>>("eliminated_dg_diffusion", primary, std::move(solves));
}

struct Errors {
  double u;
  double sigma;
};

template <int order>
Errors solveDiffusion(int elements_per_side)
{
  auto mesh = std::make_shared<smith::Mesh>(
      mfem::Mesh::MakeCartesian2D(elements_per_side, elements_per_side, mfem::Element::QUADRILATERAL, true, 1.0, 1.0),
      "dg_diffusion_p" + std::to_string(order) + "_n" + std::to_string(elements_per_side));
  smith::FiniteElementState u(mesh->mfemParMesh(), ScalarSpace<order>{}, "u");
  auto sigma = std::make_shared<smith::FiniteElementState>(mesh->mfemParMesh(), FluxSpace<order>{}, "sigma");
  auto shape_displacement = mesh->newShapeDisplacement();
  u = 0.0;
  *sigma = 0.0;
  auto form = makeDiffusionForm<order>(mesh, u, sigma, true);
  const smith::TimeInfo time_info(0.0, 1.0);
  const std::vector<smith::ConstFieldPtr> fields{&u};

  auto rhs = form->residual(time_info, &shape_displacement, fields);
  rhs *= -1.0;
  auto jacobian = form->jacobian(time_info, &shape_displacement, fields, {1.0});
  if (!jacobian) throw std::runtime_error("DG diffusion did not assemble a reduced Jacobian");
  smith::SuperLUSolver linear_solver(0, mesh->getComm());
  linear_solver.SetOperator(*jacobian);
  linear_solver.Mult(rhs, u);

  auto residual = form->residual(time_info, &shape_displacement, fields);
  EXPECT_LT(residual.Norml2(), 1.0e-9);
  mfem::FunctionCoefficient exact_u(exactValue);
  mfem::VectorFunctionCoefficient exact_sigma(dimension, exactFlux);
  return {smith::computeL2Error(u, exact_u), smith::computeL2Error(*sigma, exact_sigma)};
}

template <int order>
void checkConvergence()
{
  constexpr std::array<int, 3> mesh_sizes{4, 8, 16};
  std::array<Errors, mesh_sizes.size()> errors;
  for (std::size_t i = 0; i < mesh_sizes.size(); ++i) errors[i] = solveDiffusion<order>(mesh_sizes[i]);

  std::cout << "DGP" << order << " diffusion L2 errors: elements/side, u, sigma, u rate, sigma rate\n";
  std::cout << mesh_sizes[0] << ", " << errors[0].u << ", " << errors[0].sigma << ", -, -\n";
  for (std::size_t i = 1; i < errors.size(); ++i) {
    const double u_rate = std::log2(errors[i - 1].u / errors[i].u);
    const double sigma_rate = std::log2(errors[i - 1].sigma / errors[i].sigma);
    std::cout << mesh_sizes[i] << ", " << errors[i].u << ", " << errors[i].sigma << ", " << u_rate << ", " << sigma_rate
              << '\n';
    EXPECT_GT(u_rate, order + 0.8) << "u: " << errors[i - 1].u << " -> " << errors[i].u;
    EXPECT_GT(sigma_rate, order - 0.2) << "sigma: " << errors[i - 1].sigma << " -> " << errors[i].sigma;
  }
}

TEST(ComposableWeakForm, Dgp1DiffusionConverges)
{
  if (smith::ordering != mfem::Ordering::byVDIM) GTEST_SKIP() << "Vector DG block layout requires byVDIM";
  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "composable_dg_diffusion_p1");
  checkConvergence<1>();
}

TEST(ComposableWeakForm, Dgp2DiffusionConverges)
{
  if (smith::ordering != mfem::Ordering::byVDIM) GTEST_SKIP() << "Vector DG block layout requires byVDIM";
  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "composable_dg_diffusion_p2");
  checkConvergence<2>();
}

TEST(ComposableWeakForm, Dgp3DiffusionConverges)
{
  if (smith::ordering != mfem::Ordering::byVDIM) GTEST_SKIP() << "Vector DG block layout requires byVDIM";
  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "composable_dg_diffusion_p3");
  checkConvergence<3>();
}

TEST(ComposableWeakForm, BlockAndGeneralSchurJacobiansAgree)
{
  if (smith::ordering != mfem::Ordering::byVDIM) GTEST_SKIP() << "Vector DG block layout requires byVDIM";
  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "composable_dg_schur");
  constexpr int elements_per_side = 2;
  auto mesh = std::make_shared<smith::Mesh>(
      mfem::Mesh::MakeCartesian2D(elements_per_side, elements_per_side, mfem::Element::QUADRILATERAL, true, 1.0, 1.0),
      "dg_schur");
  smith::FiniteElementState u(mesh->mfemParMesh(), ScalarSpace<1>{}, "u");
  auto sigma = std::make_shared<smith::FiniteElementState>(mesh->mfemParMesh(), FluxSpace<1>{}, "sigma");
  auto shape_displacement = mesh->newShapeDisplacement();
  u = 0.0;
  *sigma = 0.0;
  const smith::TimeInfo time_info(0.0, 1.0);
  const std::vector<smith::ConstFieldPtr> fields{&u};
  auto blocked = makeDiffusionForm<1>(mesh, u, sigma, true);
  auto general = makeDiffusionForm<1>(mesh, u, sigma, false);
  auto block_jacobian = blocked->jacobian(time_info, &shape_displacement, fields, {1.0});
  auto general_jacobian = general->jacobian(time_info, &shape_displacement, fields, {1.0});
  ASSERT_NE(block_jacobian, nullptr);
  ASSERT_NE(general_jacobian, nullptr);

  mfem::Vector direction(u.Size()), block_action(u.Size()), general_action(u.Size());
  for (int i = 0; i < direction.Size(); ++i) direction[i] = std::sin(0.37 * (i + 1));
  block_jacobian->Mult(direction, block_action);
  general_jacobian->Mult(direction, general_action);
  block_action -= general_action;
  EXPECT_LT(block_action.Norml2(), 1.0e-9);
}

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  smith::ApplicationManager application_manager(argc, argv);
  return RUN_ALL_TESTS();
}
