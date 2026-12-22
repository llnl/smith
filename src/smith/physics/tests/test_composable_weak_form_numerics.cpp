// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file test_composable_weak_form_numerics.cpp
 * @brief Matrix-based tests for auxiliary-field solves and Schur corrections.
 */

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"
#include "mfem.hpp"

#include "smith/smith_config.hpp"
#include "smith/infrastructure/application_manager.hpp"
#include "smith/numerics/equation_solver.hpp"
#include "smith/numerics/functional/finite_element.hpp"
#include "smith/physics/composable_weak_form.hpp"
#include "smith/physics/state/finite_element_state.hpp"

namespace {

/// @brief check the BlockInverses class by creating a tridiagonal positive-definite system
/// computing b = Ax^*
/// solving Ax = b
/// and comparing x to x^*
///
/// @param use_cholesky whether to use Cholesky and generate a symmetric positive-definite matrix
void checkBlockFactorization(bool use_cholesky)
{
  if (use_cholesky && mfem::Device::Allows(mfem::Backend::DEVICE_MASK)) {
    GTEST_SKIP() << "Cholesky factorization on the GPU is unsupported.";
  }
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
        local_matrix.Set(start + i + 1, start + i, use_cholesky ? 0.5 : 2.0 * (n + 2.0));
      }
    }
  }
  local_matrix.Finalize();
  HYPRE_BigInt partition[2]{0, offsets.Last()};
  mfem::HypreParMatrix matrix(MPI_COMM_SELF, offsets.Last(), partition, &local_matrix);
  smith::composable::BlockInverses inverses(offsets, matrix, use_cholesky);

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
      EXPECT_EQ(std::holds_alternative<mfem::CholeskyFactors>(factorization), use_cholesky);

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

TEST(BlockInverses, CholeskyBlocks) { checkBlockFactorization(true); }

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
    auto* result_data = result.HostReadWrite();
    const auto* auxiliary_data = fields[1]->HostRead();
    const auto* shape_data = shape_disp ? shape_disp->HostRead() : nullptr;
    for (int i = 0; i < result.Size(); ++i) {
      result_data[i] += 0.1 * std::pow(auxiliary_data[i], 3);
      if (shape_data) result_data[i] += 0.2 * shape_data[i];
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
    const auto* auxiliary_data = fields[1]->HostRead();
    for (int i = 0; i < fields[1]->Size(); ++i) {
      diagonal.Set(i, i, tangents[1] * 0.3 * std::pow(auxiliary_data[i], 2));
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
      auto* action_data = action->HostReadWrite();
      const auto* auxiliary_data = fields[1]->HostRead();
      const auto* direction_data = directions[1]->HostRead();
      for (int i = 0; i < action->Size(); ++i) {
        action_data[i] += 0.3 * std::pow(auxiliary_data[i], 2) * direction_data[i];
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
      auto* sensitivity_data = sensitivities[1]->HostReadWrite();
      const auto* auxiliary_data = fields[1]->HostRead();
      const auto* direction_data = direction->HostRead();
      for (int i = 0; i < direction->Size(); ++i) {
        sensitivity_data[i] += 0.3 * std::pow(auxiliary_data[i], 2) * direction_data[i];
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
  auto* u_data = u.HostReadWrite();
  const auto* shape_data = shape_displacement.HostRead();
  for (int i = 0; i < n; ++i) u_data[i] = -u_data[i] - 0.1 * std::pow(expected_p[i], 3) - 0.2 * shape_data[i];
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
  auto solver = std::make_unique<smith::EquationSolver>(std::move(nonlinear_solver), std::move(linear_solver));
  smith::composable::AuxliliaryEquationProperties properties;
  properties.matrix_free_solve = matrix_free;
  smith::ComposableWeakForm<1>::AuxiliarySolves solves{{{p, constraint, std::move(solver), properties}}};
  smith::ComposableWeakForm<1> form("auxiliary_solves", primary, std::move(solves));
  const smith::TimeInfo time_info(0.0, 1.0);
  const std::vector<smith::ConstFieldPtr> fields{&u};

  auto residual = form.residual(time_info, &shape_displacement, fields);
  const auto* p_data = p->HostRead();
  const auto* residual_data = residual.HostRead();
  const auto* primary_data = u.HostRead();
  for (int i = 0; i < n; ++i) {
    EXPECT_NEAR(p_data[i], expected_p[i], 1.0e-11);
    EXPECT_NEAR(residual_data[i], 2.0 * primary_data[i] + expected_p[i], 1.0e-11);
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
    auto* direction_data = direction.HostWrite();
    for (int i = 0; i < n; ++i) direction_data[i] = std::sin((pass + 1) * (i + 0.3));
    form.jvp(time_info, &shape_displacement, fields, {}, nullptr, {&direction}, {}, &action);
    // The vector overload copies on device, then solves through a raw host pointer.
    // Explicit host access keeps the reference solution's memory flags consistent.
    inverse.Mult(direction.HostRead(), correction.HostWrite());
    const auto* action_data = action.HostRead();
    const auto* correction_data = correction.HostRead();
    const auto* direction_values = direction.HostRead();
    for (int i = 0; i < n; ++i) EXPECT_NEAR(action_data[i], 2.0 * direction_values[i] - correction_data[i], 1.0e-10);

    // VJP calls accumulate into caller outputs, but each Krylov application must start with a zero action.
    sensitivity = 0.75;
    shape_sensitivity = -0.5;
    form.vjp(time_info, &shape_displacement, fields, {}, &direction, &shape_sensitivity, {&sensitivity}, {});
    transpose_inverse.Mult(direction.HostRead(), correction.HostWrite());
    const auto* sensitivity_data = sensitivity.HostRead();
    const auto* shape_sensitivity_data = shape_sensitivity.HostRead();
    correction_data = correction.HostRead();
    direction_values = direction.HostRead();
    p_data = p->HostRead();
    for (int i = 0; i < n; ++i) {
      EXPECT_NEAR(sensitivity_data[i], 0.75 + 2.0 * direction_values[i] - correction_data[i], 1.0e-10);
      EXPECT_NEAR(shape_sensitivity_data[i], -0.5 - 0.2 * correction_data[i], 1.0e-10);
      EXPECT_NEAR(p_data[i], expected_p[i], 1.0e-11);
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

void checkSparseBlockCorrection(bool use_cholesky, bool empty_stencil)
{
  if (use_cholesky && mfem::Device::Allows(mfem::Backend::DEVICE_MASK)) {
    GTEST_SKIP() << "Cholesky factorization on the GPU is unsupported.";
  }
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

  auto block_entry = [use_cholesky](int i, int j) {
    if (i == j) return 4.0 + i;
    if (i == j + 1) return use_cholesky ? 0.5 : 12.0;  // force LU pivoting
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
  auto solver = std::make_unique<smith::EquationSolver>(nonlinear_options, linear_options, MPI_COMM_WORLD);
  smith::composable::AuxliliaryEquationProperties properties;
  properties.independent_block_diagonal = true;
  properties.use_cholesky = use_cholesky;
  properties.skip_recomputation = true;
  smith::ComposableWeakForm<1>::AuxiliarySolves solves{{{p, constraint, std::move(solver), properties}}};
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
      if (column >= first && column < first + input_size) direction[static_cast<int>(column - first)] = 1.0;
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
TEST(ComposableWeakForm, SparseCholeskyBlockCorrection) { checkSparseBlockCorrection(true, false); }
TEST(ComposableWeakForm, EmptyBlockCorrection) { checkSparseBlockCorrection(false, true); }

}  // namespace

int main(int argc, char* argv[])
{
  ::testing::InitGoogleTest(&argc, argv);
  bool use_gpu = false;
  mfem::OptionsParser options(argc, argv);
  options.AddOption(&use_gpu, "-gpu", "--gpu", "-cpu", "--cpu", "Run with the GPU backend.");
  options.ParseCheck();
  smith::ApplicationManager application_manager(argc, argv);
  mfem::Device device(use_gpu ? "gpu" : "cpu");
  MFEM_VERIFY(!use_gpu || mfem::Device::Allows(mfem::Backend::DEVICE_MASK), "GPU backend was not enabled");
  return RUN_ALL_TESTS();
}
