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
    EXPECT_EQ(inverses.nblocks(), 3);

    // Vary both the block size and the RHS count, including blocks with no columns.
    mfem::Array<int> rhs_offsets{0};
    for (int b = 0; b < inverses.nblocks(); ++b) {
      const int nrhs = (b + pass) % 3 == 1 ? 0 : b + 1;
      rhs_offsets.Append(rhs_offsets.Last() + (offsets[b + 1] - offsets[b]) * nrhs);
    }
    mfem::Vector rhs_values(rhs_offsets.Last()), expected(rhs_offsets.Last());
    rhs_values = 0.0;
    for (int b = 0; b < inverses.nblocks(); ++b) {
      const int start = offsets[b];
      const int n = offsets[b + 1] - start;
      for (int j = rhs_offsets[b]; j < rhs_offsets[b + 1]; j += n) {
        for (int i = 0; i < n; ++i) {
          expected[j + i] = i + 2.0 * j + 1.0;
          for (int k = 0; k < n; ++k) rhs_values[j + i] += entries(start + i, start + k) * (k + 2.0 * j + 1.0);
        }
      }
    }
    inverses.solve(rhs_offsets, rhs_values);
    rhs_values -= expected;
    EXPECT_LT(rhs_values.Normlinf(), 1.0e-12);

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

TEST(BlockInverses, EmptyRightHandSides)
{
  smith::composable::BlockInverses inverses;
  EXPECT_EQ(inverses.nblocks(), 0);
  mfem::Array<int> rhs_offsets{0};
  mfem::Vector rhs;
  inverses.solve(rhs_offsets, rhs);
}

// A linear two-input form lets the correction tests prescribe sparse patterns exactly.
class MatrixWeakForm : public smith::WeakForm {
 public:
  mutable int jacobian_calls = 0;

  MatrixWeakForm(std::shared_ptr<mfem::HypreParMatrix> du, std::shared_ptr<mfem::HypreParMatrix> dp)
      : WeakForm("matrix_form"), du_(std::move(du)), dp_(std::move(dp))
  {
  }

  mfem::Vector residual(const smith::TimeInfo&, smith::ConstFieldPtr, const std::vector<smith::ConstFieldPtr>& fields,
                        const std::vector<smith::ConstQuadratureFieldPtr>&) const override
  {
    mfem::Vector result(du_->Height()), auxiliary(dp_->Height());
    du_->Mult(*fields[0], result);
    dp_->Mult(*fields[1], auxiliary);
    result += auxiliary;
    return result;
  }

  std::unique_ptr<mfem::HypreParMatrix> jacobian(const smith::TimeInfo&, smith::ConstFieldPtr,
                                                 const std::vector<smith::ConstFieldPtr>&,
                                                 const std::vector<double>& tangents,
                                                 const std::vector<smith::ConstQuadratureFieldPtr>&) const override
  {
    ++jacobian_calls;
    // Preserve the prescribed CSR ordering when only one input is differentiated.
    if (tangents[0] == 0.0 || tangents[1] == 0.0) {
      auto result = std::make_unique<mfem::HypreParMatrix>(tangents[0] == 0.0 ? *dp_ : *du_);
      *result *= tangents[0] == 0.0 ? tangents[1] : tangents[0];
      return result;
    }
    return std::unique_ptr<mfem::HypreParMatrix>(mfem::Add(tangents[0], *du_, tangents[1], *dp_));
  }

  void jvp(const smith::TimeInfo&, smith::ConstFieldPtr, const std::vector<smith::ConstFieldPtr>& fields,
           const std::vector<smith::ConstQuadratureFieldPtr>&, smith::ConstFieldPtr,
           const std::vector<smith::ConstFieldPtr>& directions, const std::vector<smith::ConstQuadratureFieldPtr>&,
           smith::DualFieldPtr action) const override
  {
    if (directions.size() != fields.size()) throw std::invalid_argument("MatrixWeakForm: tangent count mismatch");
    *action = 0.0;
    mfem::Vector contribution(action->Size());
    if (directions[0]) {
      du_->Mult(*directions[0], contribution);
      *action += contribution;
    }
    if (directions[1]) {
      dp_->Mult(*directions[1], contribution);
      *action += contribution;
    }
  }

  void vjp(const smith::TimeInfo&, smith::ConstFieldPtr, const std::vector<smith::ConstFieldPtr>& fields,
           const std::vector<smith::ConstQuadratureFieldPtr>&, smith::ConstFieldPtr direction, smith::DualFieldPtr,
           const std::vector<smith::DualFieldPtr>& sensitivities,
           const std::vector<smith::QuadratureFieldPtr>&) const override
  {
    if (sensitivities.size() != fields.size())
      throw std::invalid_argument("MatrixWeakForm: sensitivity count mismatch");
    if (sensitivities[0]) {
      mfem::Vector contribution(sensitivities[0]->Size());
      du_->MultTranspose(*direction, contribution);
      *sensitivities[0] += contribution;
    }
    if (sensitivities[1]) {
      mfem::Vector contribution(sensitivities[1]->Size());
      dp_->MultTranspose(*direction, contribution);
      *sensitivities[1] += contribution;
    }
  }

 private:
  std::shared_ptr<mfem::HypreParMatrix> du_, dp_;
};

// Add a nonlinear auxiliary term so every derivative depends on the linearization point.
class NonlinearMatrixWeakForm : public MatrixWeakForm {
 public:
  using MatrixWeakForm::MatrixWeakForm;

  mfem::Vector residual(const smith::TimeInfo& time_info, smith::ConstFieldPtr shape_disp,
                        const std::vector<smith::ConstFieldPtr>& fields,
                        const std::vector<smith::ConstQuadratureFieldPtr>& quad_fields) const override
  {
    auto result = MatrixWeakForm::residual(time_info, shape_disp, fields, quad_fields);
    for (int i = 0; i < result.Size(); ++i) {
      result[i] += 0.1 * std::pow((*fields[1])[i], 3);
      if (shape_disp) result[i] += 0.2 * (*shape_disp)[i];
    }
    return result;
  }

  std::unique_ptr<mfem::HypreParMatrix> jacobian(
      const smith::TimeInfo& time_info, smith::ConstFieldPtr shape_disp,
      const std::vector<smith::ConstFieldPtr>& fields, const std::vector<double>& tangents,
      const std::vector<smith::ConstQuadratureFieldPtr>& quad_fields) const override
  {
    auto result = MatrixWeakForm::jacobian(time_info, shape_disp, fields, tangents, quad_fields);
    mfem::SparseMatrix diagonal(fields[1]->Size());
    for (int i = 0; i < fields[1]->Size(); ++i) {
      diagonal.Set(i, i, tangents[1] * 0.3 * std::pow((*fields[1])[i], 2));
    }
    diagonal.Finalize();
    mfem::HypreParMatrix correction(result->GetComm(), result->GetGlobalNumRows(), result->GetRowStarts(), &diagonal);
    return std::unique_ptr<mfem::HypreParMatrix>(mfem::Add(1.0, *result, 1.0, correction));
  }

  void jvp(const smith::TimeInfo& time_info, smith::ConstFieldPtr shape_disp,
           const std::vector<smith::ConstFieldPtr>& fields,
           const std::vector<smith::ConstQuadratureFieldPtr>& quad_fields, smith::ConstFieldPtr v_shape_disp,
           const std::vector<smith::ConstFieldPtr>& directions,
           const std::vector<smith::ConstQuadratureFieldPtr>& v_quad_fields, smith::DualFieldPtr action) const override
  {
    MatrixWeakForm::jvp(time_info, shape_disp, fields, quad_fields, v_shape_disp, directions, v_quad_fields, action);
    if (v_shape_disp) action->Add(0.2, *v_shape_disp);
    if (directions[1]) {
      for (int i = 0; i < action->Size(); ++i) {
        (*action)[i] += 0.3 * std::pow((*fields[1])[i], 2) * (*directions[1])[i];
      }
    }
  }

  void vjp(const smith::TimeInfo& time_info, smith::ConstFieldPtr shape_disp,
           const std::vector<smith::ConstFieldPtr>& fields,
           const std::vector<smith::ConstQuadratureFieldPtr>& quad_fields, smith::ConstFieldPtr direction,
           smith::DualFieldPtr shape_sensitivity, const std::vector<smith::DualFieldPtr>& sensitivities,
           const std::vector<smith::QuadratureFieldPtr>& quad_sensitivities) const override
  {
    MatrixWeakForm::vjp(time_info, shape_disp, fields, quad_fields, direction, shape_sensitivity, sensitivities,
                        quad_sensitivities);
    if (shape_disp) {
      ASSERT_NE(shape_sensitivity, nullptr);
      shape_sensitivity->Add(0.2, *direction);
    }
    if (sensitivities[1]) {
      for (int i = 0; i < direction->Size(); ++i) {
        (*sensitivities[1])[i] += 0.3 * std::pow((*fields[1])[i], 2) * (*direction)[i];
      }
    }
  }
};

// Probe a retained gradient after evaluating a different residual state, then solve normally.
class ResidualProbeNewtonSolver : public mfem::NewtonSolver {
 public:
  explicit ResidualProbeNewtonSolver(MPI_Comm comm_in) : mfem::NewtonSolver(comm_in) {}

  void Mult(const mfem::Vector& b, mfem::Vector& x) const override
  {
    mfem::Vector base(x.Size()), trial(x.Size()), direction(x.Size()), before(x.Size()), after(x.Size());
    base = 0.4;
    trial = 1.2;
    direction = 1.0;
    auto& gradient = oper->GetGradient(base);
    gradient.Mult(direction, before);
    oper->Mult(trial, after);
    gradient.Mult(direction, after);
    after -= before;
    EXPECT_LT(after.Normlinf(), 1.0e-12);

    mfem::NewtonSolver::Mult(b, x);
  }
};

void checkAuxiliarySolves(bool matrix_free)
{
  auto serial = mfem::Mesh::MakeCartesian2D(1, 1, mfem::Element::QUADRILATERAL);
  mfem::ParMesh mesh(MPI_COMM_SELF, serial);
  smith::FiniteElementState u(mesh, smith::L2<1>{}, "u");
  auto p = std::make_shared<smith::FiniteElementState>(u.space(), "p");
  smith::FiniteElementState shape_displacement(u.space());
  shape_displacement = 0.25;
  const int n = u.Size();
  mfem::SparseMatrix local_a(n), local_identity(n), local_d(n);
  mfem::DenseMatrix dense_jacobian(n);
  dense_jacobian = 0.0;
  mfem::Vector expected_p(n);
  for (int i = 0; i < n; ++i) {
    expected_p[i] = 0.1 * (i + 1);
    local_identity.Set(i, i, 1.0);
    local_d.Set(i, i, 2.0);
    for (int j = 0; j < n; ++j) {
      const double value = i == j ? 3.0 + i : (i == j + 1 ? 0.7 : (i + 1 == j ? -0.2 : 0.0));
      local_a.Set(i, j, value);
      dense_jacobian(i, j) = value;
    }
    dense_jacobian(i, i) += 0.3 * expected_p[i] * expected_p[i];
  }
  local_a.Finalize();
  local_identity.Finalize();
  local_d.Finalize();
  auto* starts = u.space().GetTrueDofOffsets();
  auto a = std::make_shared<mfem::HypreParMatrix>(MPI_COMM_SELF, n, starts, &local_a);
  auto identity = std::make_shared<mfem::HypreParMatrix>(MPI_COMM_SELF, n, starts, &local_identity);
  auto d = std::make_shared<mfem::HypreParMatrix>(MPI_COMM_SELF, n, starts, &local_d);
  auto primary = std::make_shared<MatrixWeakForm>(d, identity);
  auto constraint = std::make_shared<NonlinearMatrixWeakForm>(identity, a);

  // Manufacture C(s, u, p) = u + A p + 0.1 p^3 + 0.2 s = 0 with a known auxiliary solution.
  a->Mult(expected_p, u);
  for (int i = 0; i < n; ++i) u[i] = -u[i] - 0.1 * std::pow(expected_p[i], 3) - 0.2 * shape_displacement[i];
  *p = 0.0;
  auto nonlinear_solver = std::make_unique<ResidualProbeNewtonSolver>(MPI_COMM_SELF);
  nonlinear_solver->SetRelTol(0.0);
  nonlinear_solver->SetAbsTol(1.0e-12);
  nonlinear_solver->SetMaxIter(15);
  nonlinear_solver->SetPrintLevel(-1);
  nonlinear_solver->iterative_mode = true;
  auto linear_solver = std::make_unique<mfem::GMRESSolver>(MPI_COMM_SELF);
  linear_solver->SetRelTol(1.0e-13);
  linear_solver->SetAbsTol(1.0e-14);
  linear_solver->SetMaxIter(100);
  linear_solver->SetPrintLevel(-1);
  auto solver = std::make_shared<smith::EquationSolver>(std::move(nonlinear_solver), std::move(linear_solver));
  smith::composable::auxiliary_equation_properties properties;
  properties.matrix_free_solve = matrix_free;
  smith::ComposableWeakForm<1>::AuxiliarySolves solves{{{p, constraint, solver, properties}}};
  smith::ComposableWeakForm<1> form("auxiliary_solves", primary, std::move(solves));
  const smith::TimeInfo time_info(0.0, 1.0);
  const std::vector<smith::ConstFieldPtr> fields{&u};

  auto residual = form.residual(time_info, &shape_displacement, fields);
  for (int i = 0; i < n; ++i) {
    EXPECT_NEAR((*p)[i], expected_p[i], 1.0e-11);
    EXPECT_NEAR(residual[i], 2.0 * u[i] + expected_p[i], 1.0e-11);
  }

  mfem::DenseMatrixInverse inverse(dense_jacobian);
  mfem::DenseMatrix transpose(dense_jacobian);
  transpose.Transpose();
  mfem::DenseMatrixInverse transpose_inverse(transpose);
  smith::FiniteElementState direction(u.space());
  smith::FiniteElementDual action(u.space()), sensitivity(u.space()), shape_sensitivity(u.space());
  mfem::Vector correction(n);
  for (int pass = 0; pass < 2; ++pass) {
    SCOPED_TRACE(pass);
    for (int i = 0; i < n; ++i) direction[i] = std::sin((pass + 1) * (i + 0.3));
    form.jvp(time_info, &shape_displacement, fields, {}, nullptr, {&direction}, {}, &action);
    inverse.Mult(direction, correction);
    for (int i = 0; i < n; ++i) EXPECT_NEAR(action[i], 2.0 * direction[i] - correction[i], 1.0e-10);

    // VJP calls accumulate into caller outputs, but each Krylov application must start with a zero action.
    sensitivity = 0.75;
    shape_sensitivity = -0.5;
    form.vjp(time_info, &shape_displacement, fields, {}, &direction, &shape_sensitivity, {&sensitivity}, {});
    transpose_inverse.Mult(direction, correction);
    for (int i = 0; i < n; ++i) {
      EXPECT_NEAR(sensitivity[i], 0.75 + 2.0 * direction[i] - correction[i], 1.0e-10);
      EXPECT_NEAR(shape_sensitivity[i], -0.5 - 0.2 * correction[i], 1.0e-10);
      EXPECT_NEAR((*p)[i], expected_p[i], 1.0e-11);
    }
  }
  if (matrix_free) {
    EXPECT_EQ(constraint->jacobian_calls, 0);
  } else {
    EXPECT_GT(constraint->jacobian_calls, 0);
  }
}

TEST(ComposableWeakForm, MatrixFreeAuxiliarySolves) { checkAuxiliarySolves(true); }
TEST(ComposableWeakForm, AssembledAuxiliarySolves) { checkAuxiliarySolves(false); }

void checkSparseBlockCorrection(bool symmetric, bool empty_stencil)
{
  int rank, nranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
  constexpr int num_blocks = 3;
  constexpr int block_size = 9;
  constexpr int local_size = num_blocks * block_size;
  constexpr int input_size = num_blocks * 4;
  auto serial = mfem::Mesh::MakeCartesian2D(num_blocks * nranks, 1, mfem::Element::QUADRILATERAL);
  std::vector<int> partition(static_cast<std::size_t>(num_blocks * nranks));
  for (int e = 0; e < num_blocks * nranks; ++e) {
    partition[static_cast<std::size_t>(e)] = e / num_blocks;
  }
  mfem::ParMesh mesh(MPI_COMM_WORLD, serial, partition.data());
  smith::FiniteElementState u(mesh, smith::L2<1>{}, "u");
  auto p = std::make_shared<smith::FiniteElementState>(mesh, smith::L2<2>{}, "p");
  ASSERT_EQ(p->Size(), local_size);
  ASSERT_EQ(u.Size(), input_size);
  u = 0.0;
  *p = 0.0;

  auto block_entry = [symmetric](int i, int j) {
    if (i == j) return 4.0 + i;
    if (i == j + 1) return symmetric ? 0.5 : 12.0;  // force LU pivoting
    if (i + 1 == j) return 0.5;
    return 0.0;
  };
  mfem::SparseMatrix local_a(local_size), local_identity(local_size), local_zero(local_size, input_size);
  for (int i = 0; i < local_size; ++i) {
    local_identity.Set(i, i, 1.0);
    const int start = (i / block_size) * block_size;
    for (int j = 0; j < block_size; ++j) local_a.Set(i, start + j, block_entry(i - start, j));
  }
  local_a.Finalize();
  local_identity.Finalize();
  local_zero.Finalize();
  auto* starts = p->space().GetTrueDofOffsets();
  auto* input_starts = u.space().GetTrueDofOffsets();
  const HYPRE_BigInt global_size = local_size * nranks;
  const HYPRE_BigInt global_input_size = input_size * nranks;
  auto a = std::make_shared<mfem::HypreParMatrix>(MPI_COMM_WORLD, global_size, starts, &local_a);
  auto identity = std::make_shared<mfem::HypreParMatrix>(MPI_COMM_WORLD, global_size, starts, &local_identity);
  auto zero = std::make_shared<mfem::HypreParMatrix>(MPI_COMM_WORLD, global_size, global_input_size, starts,
                                                     input_starts, &local_zero);

  std::vector<int> rows{0};
  std::vector<HYPRE_BigInt> columns;
  std::vector<mfem::real_t> values;
  const HYPRE_BigInt first = rank * input_size;
  const HYPRE_BigInt remote = ((rank + 1) % nranks) * input_size;
  for (int i = 0; i < local_size; ++i) {
    auto add = [&](HYPRE_BigInt column, double value) {
      columns.push_back(column);
      values.push_back(value);
    };
    if (!empty_stencil) {
      if (i < block_size) {
        // Unsorted columns and different row stencils within a block, with an explicit zero.
        add(first + 11, i + 1.0);
        add(first + 7, 0.0);
        if (i % 2 == 0) add(first + 1, -2.0);
        if (nranks > 1) add(remote + 3, 0.25 * (i + 1));
      } else if (i >= 2 * block_size) {
        // This block has only remote columns in a multi-rank run. The middle block is empty.
        add(remote + 5, i + 0.5);
        if (i % 2 == 0) add(remote + 2, -1.0);
      }
    }
    rows.push_back(static_cast<int>(columns.size()));
  }
  auto b = std::make_shared<mfem::HypreParMatrix>(MPI_COMM_WORLD, local_size, global_size, global_input_size,
                                                  rows.data(), columns.data(), values.data(), starts, input_starts);
  auto primary = std::make_shared<MatrixWeakForm>(zero, identity);
  auto constraint = std::make_shared<MatrixWeakForm>(b, a);
  smith::NonlinearSolverOptions nonlinear_options{
      .nonlin_solver = smith::NonlinearSolver::Newton, .absolute_tol = 1.0e-12, .print_level = 0};
  smith::LinearSolverOptions linear_options{.linear_solver = smith::LinearSolver::SuperLU};
  auto solver = std::make_shared<smith::EquationSolver>(nonlinear_options, linear_options, MPI_COMM_WORLD);
  smith::composable::auxiliary_equation_properties properties;
  properties.independent_block_diagonal = true;
  properties.symmetric = symmetric;
  properties.skip_recomputation = true;
  smith::ComposableWeakForm<1>::AuxiliarySolves solves{{{p, constraint, solver, properties}}};
  smith::ComposableWeakForm<1> form("sparse_blocks", primary, std::move(solves));

  mfem::DenseMatrix dense_block(block_size);
  for (int i = 0; i < block_size; ++i) {
    for (int j = 0; j < block_size; ++j) dense_block(i, j) = block_entry(i, j);
  }
  mfem::DenseMatrixInverse reference(dense_block);
  for (double tangent : {1.0, -0.75}) {
    // The second assembly reuses the factors, with a changed RHS scale.
    auto jacobian = form.jacobian(smith::TimeInfo(0.0, 1.0), nullptr, {&u}, {tangent});
    for (HYPRE_BigInt column = 0; column < global_input_size; ++column) {
      SCOPED_TRACE(column);
      mfem::Vector direction(input_size), action(local_size), rhs(local_size);
      direction = 0.0;
      if (column >= first && column < first + input_size) direction[column - first] = 1.0;
      b->Mult(direction, rhs);
      jacobian->Mult(direction, action);
      const auto* rhs_data = rhs.HostRead();
      const auto* action_data = action.HostRead();
      for (int k = 0; k < num_blocks; ++k) {
        mfem::Vector block_rhs(block_size), expected(block_size);
        for (int i = 0; i < block_size; ++i) block_rhs[i] = rhs_data[k * block_size + i];
        reference.Mult(block_rhs, expected);
        for (int i = 0; i < block_size; ++i) {
          EXPECT_NEAR(action_data[k * block_size + i], -tangent * expected[i], 1.0e-11);
        }
      }
    }
  }
}

TEST(ComposableWeakForm, SparseLUBlockCorrection) { checkSparseBlockCorrection(false, false); }
TEST(ComposableWeakForm, SparseSymmetricBlockCorrection) { checkSparseBlockCorrection(true, false); }
TEST(ComposableWeakForm, EmptyBlockCorrection) { checkSparseBlockCorrection(false, true); }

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
  bool use_gpu = false;
  mfem::OptionsParser options(argc, argv);
  options.AddOption(&use_gpu, "-gpu", "--gpu", "-cpu", "--cpu", "Run with the GPU backend.");
  options.ParseCheck();
  smith::ApplicationManager application_manager(argc, argv, MPI_COMM_WORLD, true,
                                                use_gpu ? smith::ExecutionSpace::GPU : smith::ExecutionSpace::CPU);
  MFEM_VERIFY(!use_gpu || mfem::Device::Allows(mfem::Backend::DEVICE_MASK), "GPU backend was not enabled");
  return RUN_ALL_TESTS();
}
