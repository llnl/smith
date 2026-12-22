// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>
#include <mpi.h>

#include "smith/numerics/equation_solver.hpp"
#include "smith/numerics/stdfunction_operator.hpp"
#include "smith/physics/weak_form.hpp"
#include "smith/physics/state/finite_element_dual.hpp"
#include "smith/physics/state/finite_element_state.hpp"
#include "mfem.hpp"
#include "mfem/linalg/kernels.hpp"

namespace smith {

namespace composable {

/// @brief properties of the eliminated auxiliary variables in a ComposableWeakForm
/// that change algorithm selection
struct AuxliliaryEquationProperties {
  /// The jacobian of the auxiliary constraint with respect to the auxiliary variable
  /// has a structure of independent diagonal blocks, that can be separately inverted
  bool independent_block_diagonal = false;

  /// The solve for the auxiliary variable is a matrix free solve
  /// Requires an iterative solver and preconditioner that accept a generic mfem::Operator.
  bool matrix_free_solve = false;

  /// Reuse available auxiliary precomputed data until explicitly reset.
  bool skip_recomputation = false;

  /// Use Cholesky for symmetric positive-definite auxiliary blocks. Unsupported on GPU backends.
  bool use_cholesky = false;

  /// Absolute entry threshold for the general Jacobian correction.
  double jacobian_drop_tolerance = 0.0;
};

/// @brief Factoriations of independent dense blocks of a matrix
/// A block cannot span process boundaries, it must be contained within a rank.
class BlockInverses {
 public:
  /// @brief the offsets for the starting index of each block and a sentinel one past the end
  mfem::Array<int> block_offsets;

 private:
  mfem::Array<int> factor_offsets;
  mfem::Vector factor_data;
  mfem::Array<int> pivot_data;
  bool use_cholesky_ = false;

 public:
  /// @brief a variant of all the supported factorization types
  using Factorization = std::variant<mfem::LUFactors, mfem::CholeskyFactors>;

  /// @brief default constructor: empty
  BlockInverses() = default;

  /// @brief construct the element inverses for a finite element space
  /// of a sparse matrix that has block independent structure
  /// @param offsets the starting index of each block and a sentinel index one past the end
  /// @param mat the matrix to store block inverses of for diagonal blocks following offsets
  /// @param use_cholesky Use Cholesky for symmetric positive-definite blocks; unsupported on GPU backends.
  BlockInverses(const mfem::Array<int>& offsets, const mfem::HypreParMatrix& mat, bool use_cholesky)
      : use_cholesky_{use_cholesky}
  {
    computeFactorization(offsets, mat);
  }

  /// @brief Replace the stored factors, retaining the factorization choice.
  void computeFactorization(const mfem::Array<int>& offsets, const mfem::HypreParMatrix& mat)
  {
    SLIC_ERROR_IF(use_cholesky_ && mfem::Device::Allows(mfem::Backend::DEVICE_MASK),
                  "BlockInverses: Cholesky factorization on the GPU is unsupported.");
    const hypre_ParCSRMatrix* par_mat = mat;
    SLIC_ERROR_IF(hypre_CSRMatrixNumNonzeros(hypre_ParCSRMatrixOffd(par_mat)) != 0,
                  "BlockInverses: blocks must not cross process boundaries.");

    int rank;
    MPI_Comm_rank(mat.GetComm(), &rank);
    const int range_index = HYPRE_AssumedPartitionCheck() ? 0 : rank;
    const auto* row_starts = mat.GetRowStarts();
    const auto* col_starts = mat.GetColStarts();
    SLIC_ERROR_IF(row_starts[range_index] != col_starts[range_index] ||
                      row_starts[range_index + 1] != col_starts[range_index + 1],
                  "BlockInverses: local global row and column ranges must match.");
    SLIC_ERROR_IF(offsets.Size() == 0 || offsets[0] != 0 || offsets.Last() != mat.Height() ||
                      mat.GetGlobalNumRows() != mat.GetGlobalNumCols(),
                  "BlockInverses: offsets must partition a square matrix.");
    // compute the offsets for the factorization data
    block_offsets = offsets;
    factor_offsets.SetSize(offsets.Size());
    auto* host_factor_offsets = factor_offsets.HostWrite();
    host_factor_offsets[0] = 0;
    for (int b = 0; b + 1 < offsets.Size(); ++b) {
      const int n = offsets[b + 1] - offsets[b];
      SLIC_ERROR_IF(n <= 0, "BlockInverses: block sizes must be positive.");
      SLIC_ERROR_IF(std::numeric_limits<int>::max() - host_factor_offsets[b] < n * n,
                    "BlockInverses: factor offset exceeds value representable by int.");
      host_factor_offsets[b + 1] = host_factor_offsets[b] + n * n;
    }
    factor_data.SetSize(factor_offsets.Last());

    pivot_data.SetSize(use_cholesky_ ? 0 : offsets.Last());
    const int num_blocks = block_offsets.Size() - 1;
    if (num_blocks == 0) return;

    // The caller guarantees that local entries stay within their corresponding dense blocks.
    // Read the CSR arrays directly to avoid GetDiag's host-only SparseMatrix view.
    const auto& column_memory = mat.GetDiagMemoryJ();
    const auto& value_memory = mat.GetDiagMemoryData();
    const auto* row_offsets = mfem::Read(mat.GetDiagMemoryI(), mat.Height() + 1);
    const auto* columns = mfem::Read(column_memory, column_memory.Capacity());
    const auto* values = mfem::Read(value_memory, value_memory.Capacity());
    const auto* device_block_offsets = block_offsets.Read();
    const auto* device_factor_offsets = factor_offsets.Read();
    auto* factors = factor_data.Write();
    mfem::forall(num_blocks, [=] MFEM_HOST_DEVICE(int b) {
      const int block_start = device_block_offsets[b];
      const int block_end = device_block_offsets[b + 1];
      const int n = block_end - block_start;
      auto* block = factors + device_factor_offsets[b];
      for (int j = 0; j < n * n; ++j) block[j] = 0.0;

      for (int i = block_start; i < block_end; ++i) {
        for (auto k = row_offsets[i]; k < row_offsets[i + 1]; ++k) {
          block[(i - block_start) + n * (columns[k] - block_start)] = values[k];
        }
      }
    });

    if (use_cholesky_) {
      auto* host_factors = factor_data.HostReadWrite();
      const auto* host_block_offsets = block_offsets.HostRead();
      for (int b = 0; b < num_blocks; ++b) {
        const int n = host_block_offsets[b + 1] - host_block_offsets[b];
        mfem::CholeskyFactors factorization{host_factors + host_factor_offsets[b]};
        const bool success = factorization.Factor(n);
        SLIC_ERROR_IF(not success, "BlockInverses: factorization failed on block " + std::to_string(b));
      }
    } else {
      // Factor each block independently, allowing different block sizes.
      auto* pivots = pivot_data.Write();
      mfem::Array<int> success(num_blocks);
      auto* block_success = success.Write();
      mfem::forall(num_blocks, [=] MFEM_HOST_DEVICE(int b) {
        const int pivot_offset = device_block_offsets[b];
        const int n = device_block_offsets[b + 1] - pivot_offset;
        block_success[b] = mfem::kernels::LUFactor(factors + device_factor_offsets[b], n, pivots + pivot_offset);
      });

      // check factoraization was successful
      const auto* host_success = success.HostRead();
      for (int b = 0; b < num_blocks; ++b) {
        SLIC_ERROR_IF(not host_success[b], "BlockInverses: factorization failed on block " + std::to_string(b));
      }
    }
  }

  /// @brief get the factorization of the given block
  /// @param block_index the index of the block to get a factorization for
  /// @return a non-owning factorization and the size of the block
  [[nodiscard]]
  std::pair<Factorization, int> getFactorization(int block_index)
  {
    SLIC_ERROR_IF(block_index < 0 || block_index + 1 >= block_offsets.Size(), "BlockInverses: invalid block index");
    int factor_offset = factor_offsets.HostRead()[block_index];
    const auto* host_block_offsets = block_offsets.HostRead();
    int block_start = host_block_offsets[block_index];
    int block_end = host_block_offsets[block_index + 1];
    int pivot_offset = block_start;
    int n = block_end - block_start;
    if (use_cholesky_) {
      return {Factorization{mfem::CholeskyFactors{factor_data.HostReadWrite() + factor_offset}}, n};
    } else {
      return {Factorization{mfem::LUFactors{factor_data.HostReadWrite() + factor_offset,
                                            pivot_data.HostReadWrite() + pivot_offset}},
              n};
    }
  }

  /// @brief get the number of blocks
  [[nodiscard]]
  int nblocks() const
  {
    return block_offsets.Size() == 0 ? 0 : block_offsets.Size() - 1;
  }

  /// @brief Solve packed column-major right-hand sides in place, one dense matrix per block.
  /// @param rhs_offsets Offsets into rhs, including a sentinel; each block stores a multiple of its size.
  /// @param rhs flattened array of right-hand sides, with each block in column-major order
  void solve(const mfem::Array<int>& rhs_offsets, mfem::Vector& rhs)
  {
    SLIC_ERROR_IF(rhs_offsets.Size() != nblocks() + 1 || rhs_offsets[0] != 0 || rhs_offsets.Last() != rhs.Size(),
                  "BlockInverses: invalid RHS offsets");
    const auto* host_offsets = rhs_offsets.HostRead();
    const auto* host_blocks = block_offsets.HostRead();
    for (int b = 0; b < nblocks(); ++b) {
      const int size = host_offsets[b + 1] - host_offsets[b];
      SLIC_ERROR_IF(size < 0 || size % (host_blocks[b + 1] - host_blocks[b]) != 0,
                    "BlockInverses: RHS size does not match the block size");
    }
    if (nblocks() == 0 || rhs.Size() == 0) return;

    if (use_cholesky_) {
      auto* values = rhs.HostReadWrite();
      for (int b = 0; b < nblocks(); ++b) {
        const int size = host_offsets[b + 1] - host_offsets[b];
        if (size == 0) continue;
        auto [factorization, n] = getFactorization(b);
        std::get<mfem::CholeskyFactors>(factorization).Solve(n, size / n, values + host_offsets[b]);
      }
    } else {
      const auto* blocks = block_offsets.Read();
      const auto* factors_view = factor_data.Read();
      const auto* factor_starts = factor_offsets.Read();
      const auto* pivots_view = pivot_data.Read();
      const auto* rhs_starts = rhs_offsets.Read();
      auto* rhs_view = rhs.ReadWrite();
      mfem::forall(nblocks(), [=] MFEM_HOST_DEVICE(int b) {
        const int n = blocks[b + 1] - blocks[b];
        for (int j = rhs_starts[b]; j < rhs_starts[b + 1]; j += n) {
          mfem::kernels::LUSolve(factors_view + factor_starts[b], n, pivots_view + blocks[b], rhs_view + j);
        }
      });
    }
  }
};
}  // namespace composable

/// Base for a weak form whose residual depends on solved auxiliary fields.
/// For the three-field solid, the primary form is momentum and the two
/// auxiliary entries can hold the kinematic (e_v) and constitutive (p) forms.
/// Auxiliary constraints are independent; nesting compositions represents dependencies.
template <std::size_t NumAuxiliaryFields>
class ComposableWeakForm : public WeakForm {
 public:
  /// shared pointer for a field (the finite element state)
  using FieldPtr = std::shared_ptr<FiniteElementState>;

  /// The primary weak form takes auxiliary variables that get eliminated internally
  /// Contains:
  /// A field as a mutable unknown and initial guess for auxiliary solve
  /// A weak form for the constraint that enforces the auxiliary variable connection
  /// to primary variables
  /// An exclusively owned solver that can solve the constraint
  /// Properties to inform optimization
  using AuxiliarySolve = std::tuple<FieldPtr, std::shared_ptr<WeakForm>, std::unique_ptr<EquationSolver>,
                                    composable::AuxliliaryEquationProperties>;

  /// Array of all the auxiliary solves
  using AuxiliarySolves = std::array<AuxiliarySolve, NumAuxiliaryFields>;

  /// helper precomputed data that can aid auxiliary solves and gradients
  using AuxiliarySolveHelper = std::variant<std::monostate, composable::BlockInverses>;

 protected:
  /// a unique pointer to a hypre matrix
  using HypreMatPtr = std::unique_ptr<mfem::HypreParMatrix>;

  /// The primary weak form in the form that takes both primary and auxiliary variables
  /// e.g. J(u, v, p) where p gets eliminated by C_p
  std::shared_ptr<WeakForm> primary_weak_form_;

  /// Array of Auxiliary fields: a weak form that is a constraint to eliminate the field,
  /// a solver for the field, and some properties
  AuxiliarySolves auxiliary_solves_;

  /// Precomputed data for each auxiliary field like local inverses
  mutable std::array<AuxiliarySolveHelper, NumAuxiliaryFields> aux_precomputed_data_;

 public:
  /// @brief make a composable weak form
  /// @param name a human-readable name for this weak form
  /// @param primary_weak_form a weak form that takes primary and auxiliary variables.
  ///   The auxiliary variable fields are appended to the @p fields argument of
  ///   @ref smith::WeakForm::residual "WeakForm::residual()".
  /// @param auxiliary_solves tuples of {field, weak form, solver, properties}
  ///   for computing auxiliary variables
  ///   Ownership of each solver is transferred to this weak form.
  ///   Each auxiliary weak form is independent and takes the incoming fields,
  ///   followed by its own trial field for the @p fields argument of
  ///   @ref smith::WeakForm::residual "WeakForm::residual()".
  ComposableWeakForm(std::string name, std::shared_ptr<WeakForm> primary_weak_form, AuxiliarySolves auxiliary_solves)
      : WeakForm(std::move(name)),
        primary_weak_form_(std::move(primary_weak_form)),
        auxiliary_solves_(std::move(auxiliary_solves))
  {
  }

  /// @brief Clear cached auxiliary solve data so it is rebuilt on the next use.
  /// @note Call on all MPI ranks after changes that invalidate cached Jacobians
  /// or auxiliary DOF layouts. Auxiliary nonlinear solves still run normally.
  void resetAuxiliaryPrecomputedSolve() const
  {
    for (auto& precomputed_data : aux_precomputed_data_) {
      precomputed_data = std::monostate{};
    }
  }

  // Include the response of each auxiliary field in every derivative.
  mfem::Vector residual(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
                        const std::vector<ConstQuadratureFieldPtr>& quad_fields = {}) const override
  {
    solveAuxiliaryFields(time_info, shape_disp, fields, quad_fields);
    return primary_weak_form_->residual(time_info, shape_disp, append_all_aux(fields), quad_fields);
  }

  std::unique_ptr<mfem::HypreParMatrix> jacobian(
      const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
      const std::vector<double>& field_argument_tangents,
      const std::vector<ConstQuadratureFieldPtr>& quad_fields = {}) const override
  {
    // For a given auxiliary field p we effectively have the following block matrix
    //
    // | ∂_u J     ∂_p J   |
    // | ∂_u C_p   ∂_p C_p |
    //
    // This results in a Schur correction of
    // ∂_u J - ∂_p J (∂_p C_p)^-1 ∂_u C_p

    if (field_argument_tangents.size() != fields.size()) {
      throw std::invalid_argument("ComposableWeakForm: tangent count must match input field count");
    }

    // solve for auxiliary fields p^*
    solveAuxiliaryFields(time_info, shape_disp, fields, quad_fields);

    auto all_fields = append_all_aux(fields);

    // Compute ∂_u J
    auto primary_tangents = field_argument_tangents;
    primary_tangents.resize(all_fields.size(), 0.0);
    auto dJ_du = primary_weak_form_->jacobian(time_info, shape_disp, all_fields, primary_tangents, quad_fields);

    // if all all tangents are 0, the primary jacobian will give a 0 matrix
    // replicate that behavior
    bool has_tangent = false;
    for (double tangent : field_argument_tangents) has_tangent |= tangent != 0.0;
    if (!has_tangent) return dJ_du;
    SLIC_ERROR_IF(!dJ_du, "ComposableWeakForm: missing primary Jacobian");

    // Get the Schur Complement contribution for each Auxiliary field
    for (std::size_t k = 0; k < NumAuxiliaryFields; ++k) {
      const auto& [aux_field, aux_form, solver, properties] = auxiliary_solves_[k];
      auto auxiliary_inputs = append_aux(fields, aux_field.get());

      mfem::Array<int> block_offsets;
      const bool use_blocks =
          properties.independent_block_diagonal && elementBlockOffsets(aux_field->space(), block_offsets);
      auto& precomputed_data = aux_precomputed_data_[k];
      const bool reuse_factors = use_blocks && properties.skip_recomputation &&
                                 std::holds_alternative<composable::BlockInverses>(precomputed_data);

      // Compute ∂_p C_p when its factorization cannot be reused.
      HypreMatPtr dCp_dp;
      if (!reuse_factors) {
        std::vector<double> tangents(auxiliary_inputs.size(), 0.0);
        tangents.back() = 1.0;
        dCp_dp = aux_form->jacobian(time_info, shape_disp, auxiliary_inputs, tangents, quad_fields);
        SLIC_ERROR_IF(!dCp_dp, "ComposableWeakForm: missing auxiliary self Jacobian");
      }

      // Compute ∂_u C_p
      auto input_tangents = field_argument_tangents;
      input_tangents.push_back(0.0);
      auto dCp_du = aux_form->jacobian(time_info, shape_disp, auxiliary_inputs, input_tangents, quad_fields);
      // Compute ∂_p J
      std::vector<double> auxiliary_tangents(all_fields.size(), 0.0);
      auxiliary_tangents[fields.size() + k] = 1.0;
      auto dJ_dp = primary_weak_form_->jacobian(time_info, shape_disp, all_fields, auxiliary_tangents, quad_fields);

      // error check the remaining jacobian computations returned something
      SLIC_ERROR_IF(!dJ_dp || !dCp_du, "ComposableWeakForm: missing auxiliary Jacobian");

      // form the Shur Complement contribution
      std::unique_ptr<mfem::HypreParMatrix> correction;
      if (use_blocks) {
        // Factor C_p once per element when needed and solve the columns touching it.
        if (!reuse_factors) {
          precomputed_data.template emplace<composable::BlockInverses>(block_offsets, *dCp_dp, properties.use_cholesky);
        }
        auto& dCp_dp_factors = std::get<composable::BlockInverses>(precomputed_data);
        correction = blockCorrection(aux_field->space(), dCp_dp_factors, *dCp_du, *dJ_dp);
      } else {
        // General case: one collective forward solve per global input column.
        correction = generalCorrection(*dCp_dp, *dCp_du, *dJ_dp, *solver, properties.jacobian_drop_tolerance);
      }
      // Elimination can introduce entries outside the sparsity pattern of J_u.
      dJ_du.reset(mfem::Add(1.0, *dJ_du, 1.0, *correction));
    }
    dJ_du->CopyRowStarts();
    dJ_du->CopyColStarts();
    return dJ_du;
  }

  /// @brief Apply the reduced Jacobian, including the response of the solved auxiliary fields.
  ///
  /// Let u collect the primary fields, s the shape displacement, and z the quadrature fields.
  /// The reduced residual is J(s, u, p_1^*, ..., p_n^*, z), where each auxiliary field satisfies
  /// C_k(s, u, p_k^*, z) = 0 independently of the other auxiliary fields. First solve these
  /// constraints at the supplied inputs, then linearize at the resulting auxiliary states.
  /// For each constraint, its jvp computes the change with the auxiliary field held fixed:
  ///
  ///   b_k = (partial_s C_k) delta s + (partial_u C_k) delta u + (partial_z C_k) delta z.
  ///
  /// Staying on the constraint surface to first order requires solving
  ///
  ///   (partial_{p_k} C_k) delta p_k = -b_k.
  ///
  /// A final jvp of the primary weak form applies the chain rule using all the directions:
  ///
  ///   delta J = (partial_s J) delta s + (partial_u J) delta u + (partial_z J) delta z
  ///             + sum_k (partial_{p_k} J) delta p_k.
  ///
  /// Each tangent solve assembles the auxiliary self Jacobian at the converged state and uses
  /// the auxiliary EquationSolver's linearSolver(). Shape and
  /// quadrature derivatives rely on support in the constituent weak forms.
  ///
  /// @param[in] time_info Time and timestep information, held fixed during differentiation.
  /// @param[in] shape_disp Displacement of the mesh nodes at the linearization point.
  /// @param[in] fields Primary fields at the linearization point, in their usual input order.
  /// @param[in] quad_fields Additional fields defined at quadrature points.
  /// @param[in] v_shape_disp Shape direction; nullptr denotes a zero direction.
  /// @param[in] v_fields One direction per primary field, in the same space as that field;
  ///   nullptr entries denote zero directions.
  /// @param[in] v_quad_fields Quadrature-field directions, forwarded to the constituent jvps.
  /// @param[out] jvp_reaction Non-null dual field in the primary residual space; its values are overwritten.
  /// @note Updates the stored auxiliary fields to their solved values, as residual() does.
  ///   Auxiliary directions are stored separately and remain valid through the primary jvp.
  /// @throws std::invalid_argument If the primary direction count is incorrect or the output is null.
  void jvp(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
           const std::vector<ConstQuadratureFieldPtr>& quad_fields, ConstFieldPtr v_shape_disp,
           const std::vector<ConstFieldPtr>& v_fields, const std::vector<ConstQuadratureFieldPtr>& v_quad_fields,
           DualFieldPtr jvp_reaction) const override
  {
    if (v_fields.size() != fields.size()) {
      throw std::invalid_argument("ComposableWeakForm: tangent count must match input field count");
    }
    if (!jvp_reaction) {
      throw std::invalid_argument("ComposableWeakForm: jvp output must not be null");
    }

    // Solve for p_k^* before evaluating any derivatives of the constraints or primary form.
    solveAuxiliaryFields(time_info, shape_disp, fields, quad_fields);

    // Reserve storage so appending directions cannot invalidate pointers used by the primary jvp.
    std::vector<FiniteElementState> auxiliary_directions;
    auxiliary_directions.reserve(NumAuxiliaryFields);
    auto all_directions = v_fields;
    all_directions.reserve(fields.size() + NumAuxiliaryFields);

    for (const auto& [aux_field, aux_form, solver, properties] : auxiliary_solves_) {
      auto auxiliary_inputs = append_aux(fields, aux_field.get());

      // Form b_k with the auxiliary direction set to zero. Include shape and quadrature
      // directions here so their indirect effects through the constraint enter delta p_k.
      auto input_directions = v_fields;
      input_directions.push_back(nullptr);
      FiniteElementDual rhs(aux_field->space());
      aux_form->jvp(time_info, shape_disp, auxiliary_inputs, quad_fields, v_shape_disp, input_directions, v_quad_fields,
                    &rhs);
      rhs *= -1.0;

      // Re-evaluate partial_{p_k} C_k at p_k^*: the nonlinear solver may have last
      // assembled a Jacobian at an earlier iterate or converged without assembling one.
      auto& linear_solver = solver->linearSolver();
      // Solve partial_{p_k} C_k delta p_k = -b_k without overwriting the solved auxiliary field.
      auto& auxiliary_direction = auxiliary_directions.emplace_back(aux_field->space());
      auxiliary_direction = 0.0;
      if (properties.matrix_free_solve) {
        // storage for jvp() : direction -> action
        FiniteElementState direction(aux_field->space());
        FiniteElementDual action(aux_field->space());

        // separate storage for the auxiliary_field state to linearize about
        FiniteElementState linearization_data(*aux_field);
        auto linearization_inputs = fields;
        linearization_inputs.push_back(&linearization_data);

        smith::mfem_ext::StdFunctionOperator jvp_wrap(aux_field->Size(), [&](const mfem::Vector& v, mfem::Vector& y) {
          // copy in the direction (no conversion from const mfem::Vector to ConstFieldPtr)
          direction = v;

          // Differentiate only wrt the aux field
          std::vector<ConstFieldPtr> directions(linearization_inputs.size(), nullptr);
          directions.back() = &direction;

          aux_form->jvp(time_info, shape_disp, linearization_inputs, quad_fields, nullptr, directions, {}, &action);

          y = action;
        });

        linear_solver.SetOperator(jvp_wrap);
        linear_solver.Mult(rhs, auxiliary_direction);
      } else {
        // assembled matrix solve
        // if we assemble a hypre mat keep the lifetime at this scope
        std::vector<double> tangents(auxiliary_inputs.size(), 0.0);
        tangents.back() = 1.0;
        auto dCp_dp_assembled = aux_form->jacobian(time_info, shape_disp, auxiliary_inputs, tangents, quad_fields);
        SLIC_ERROR_IF(!dCp_dp_assembled, "ComposableWeakForm: missing auxiliary self Jacobian");
        linear_solver.SetOperator(*dCp_dp_assembled);
        linear_solver.Mult(rhs, auxiliary_direction);
      }
      if (auto* iterative_solver = dynamic_cast<mfem::IterativeSolver*>(&linear_solver)) {
        SLIC_ERROR_IF(!iterative_solver->GetConverged(),
                      "ComposableWeakForm: auxiliary tangent linear solve did not converge");
      }

      all_directions.push_back(&auxiliary_direction);
    }

    // The primary jvp overwrites the output with the direct and auxiliary contributions.
    primary_weak_form_->jvp(time_info, shape_disp, append_all_aux(fields), quad_fields, v_shape_disp, all_directions,
                            v_quad_fields, jvp_reaction);
  }

  /// @brief Accumulate the reduced Jacobian transpose applied to a residual-space field.
  ///
  /// As in jvp(), let u collect the primary fields, s the shape displacement, and z the
  /// quadrature fields. First solve each independent constraint C_k(s, u, p_k^*, z) = 0.
  /// At these auxiliary states, the primary form's vjp supplies the direct sensitivities
  /// and the auxiliary loads (partial_{p_k} J)^T w, where w is v_field. For each auxiliary
  /// field, solve the linear adjoint equation
  ///
  ///   (partial_{p_k} C_k)^T lambda_k = -(partial_{p_k} J)^T w.
  ///
  /// Applying the constraint's vjp with lambda_k then gives the auxiliary contribution.
  /// For each input x in {s, u, z}, accumulate the total reduced sensitivity:
  ///
  ///   g_x += (partial_x J)^T w + sum_k (partial_x C_k)^T lambda_k.
  ///
  /// Each adjoint solve applies the auxiliary self Jacobian transpose at the converged state,
  /// using a matrix-free vjp or an explicitly transposed assembled matrix according to
  /// matrix_free_solve. SetOperator() and Mult() on the auxiliary EquationSolver's
  /// linearSolver() perform this linear solve, including for nonsymmetric self Jacobians.
  /// Shape and quadrature derivatives rely on support
  /// in the constituent weak forms.
  ///
  /// @param[in] time_info Time and timestep information, held fixed during differentiation.
  /// @param[in] shape_disp Displacement of the mesh nodes at the linearization point.
  /// @param[in] fields Primary fields at the linearization point, in their usual input order.
  /// @param[in] quad_fields Additional fields defined at quadrature points.
  /// @param[in] v_field Non-null field w in the primary residual's test space.
  /// @param[in,out] vjp_shape_disp_sensitivity Non-null dual field in the shape-displacement space;
  ///   add the reduced shape sensitivity to its existing values.
  /// @param[in,out] vjp_sensitivities One dual field per primary field, in the corresponding space;
  ///   add the reduced sensitivities to existing values. nullptr entries omit those outputs.
  /// @param[in,out] vjp_quad_field_sensitivities Quadrature-field sensitivity outputs, forwarded
  ///   to the constituent vjps for accumulation.
  /// @note Updates the stored auxiliary fields to their solved values, as residual() does.
  ///   Adjoint loads and solutions use separate storage. Caller sensitivities retain their initial values
  ///   and receive the additional contributions from this call.
  /// @throws std::invalid_argument If the primary sensitivity count is incorrect, v_field is null,
  ///   or the shape sensitivity output is null.
  void vjp(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
           [[maybe_unused]] const std::vector<ConstQuadratureFieldPtr>& quad_fields, ConstFieldPtr v_field,
           DualFieldPtr vjp_shape_disp_sensitivity, const std::vector<DualFieldPtr>& vjp_sensitivities,
           [[maybe_unused]] const std::vector<QuadratureFieldPtr>& vjp_quad_field_sensitivities) const override
  {
    if (vjp_sensitivities.size() != fields.size()) {
      throw std::invalid_argument("ComposableWeakForm: sensitivity count must match input field count");
    }
    if (!v_field) {
      throw std::invalid_argument("ComposableWeakForm: vjp input must not be null");
    }
    if (!vjp_shape_disp_sensitivity) {
      throw std::invalid_argument("ComposableWeakForm: vjp shape sensitivity output must not be null");
    }

    // Solve for p_k^* before evaluating any derivatives of the constraints or primary form.
    solveAuxiliaryFields(time_info, shape_disp, fields, quad_fields);

    // Reserve storage so pointers to auxiliary loads remain valid through the primary vjp.
    // Its accumulation semantics require zero initial loads, while caller outputs retain their values.
    std::vector<FiniteElementDual> auxiliary_loads;
    auxiliary_loads.reserve(NumAuxiliaryFields);
    auto all_sensitivities = vjp_sensitivities;
    all_sensitivities.reserve(fields.size() + NumAuxiliaryFields);
    for (const auto& [aux_field, aux_form, solver, properties] : auxiliary_solves_) {
      auto& auxiliary_load = auxiliary_loads.emplace_back(aux_field->space());
      auxiliary_load = 0.0;
      all_sensitivities.push_back(&auxiliary_load);
    }

    // Accumulate direct sensitivities and form every (partial_{p_k} J)^T w in one primary vjp.
    primary_weak_form_->vjp(time_info, shape_disp, append_all_aux(fields), quad_fields, v_field,
                            vjp_shape_disp_sensitivity, all_sensitivities, vjp_quad_field_sensitivities);

    for (std::size_t k = 0; k < NumAuxiliaryFields; ++k) {
      const auto& [aux_field, aux_form, solver, properties] = auxiliary_solves_[k];
      auto auxiliary_inputs = append_aux(fields, aux_field.get());

      // Re-evaluate partial_{p_k} C_k at p_k^*, then give the linear solver its transpose.
      // This uses the solver's ordinary forward solve for the adjoint equation.
      auto& linear_solver = solver->linearSolver();

      // Solve (partial_{p_k} C_k)^T lambda_k = -(partial_{p_k} J)^T w.
      auto& rhs = auxiliary_loads[k];
      rhs *= -1.0;
      FiniteElementState auxiliary_adjoint(aux_field->space());
      auxiliary_adjoint = 0.0;
      if (properties.matrix_free_solve) {
        // storage for vjp() : direction -> action
        FiniteElementState direction(aux_field->space());
        FiniteElementDual action(aux_field->space());
        FiniteElementDual shape_action(vjp_shape_disp_sensitivity->space());

        // separate storage for the auxiliary_field state to linearize about
        FiniteElementState linearization_data(*aux_field);
        auto linearization_inputs = fields;
        linearization_inputs.push_back(&linearization_data);

        // storage for quadrature fields for vjp matrix free solve
        // note: if the later contract decides we can pass an empty vector to discard the argument, then this
        // can be removed
        std::vector<QuadratureField> quad_actions(quad_fields.size(), QuadratureField{});
        std::vector<QuadratureFieldPtr> quad_sensitivities;
        quad_sensitivities.reserve(quad_actions.size());
        for (auto& quad_action : quad_actions) {
          quad_sensitivities.push_back(&quad_action);
        }

        smith::mfem_ext::StdFunctionOperator vjp_wrap(aux_field->Size(), [&](const mfem::Vector& v, mfem::Vector& y) {
          // copy in the direction (no conversion from const mfem::Vector to ConstFieldPtr)
          direction = v;

          // Differentiate only wrt the aux field
          std::vector<DualFieldPtr> sensitivities(linearization_inputs.size(), nullptr);
          sensitivities.back() = &action;

          // vjp accumulates: clear the action and keep shape sensitivities separate from caller outputs.
          // shape and quadrature field actions are discarded
          action = 0.0;
          shape_action = 0.0;
          for (auto& quad_action : quad_actions) {
            quad_action = 0.0;
          }
          aux_form->vjp(time_info, shape_disp, linearization_inputs, quad_fields, &direction, &shape_action,
                        sensitivities, quad_sensitivities);

          y = action;
        });

        linear_solver.SetOperator(vjp_wrap);
        linear_solver.Mult(rhs, auxiliary_adjoint);
      } else {
        // assembled matrix solve
        std::vector<double> tangents(auxiliary_inputs.size(), 0.0);
        tangents.back() = 1.0;
        auto dCp_dp = aux_form->jacobian(time_info, shape_disp, auxiliary_inputs, tangents, quad_fields);
        SLIC_ERROR_IF(!dCp_dp, "ComposableWeakForm: missing auxiliary self Jacobian");
        HypreMatPtr dCp_dp_transpose(dCp_dp->Transpose());
        linear_solver.SetOperator(*dCp_dp_transpose);
        linear_solver.Mult(rhs, auxiliary_adjoint);
      }
      if (auto* iterative_solver = dynamic_cast<mfem::IterativeSolver*>(&linear_solver)) {
        SLIC_ERROR_IF(!iterative_solver->GetConverged(),
                      "ComposableWeakForm: auxiliary adjoint linear solve did not converge");
      }

      // Add the indirect primary, shape, and quadrature sensitivities.
      // We want vjp to operate on lambda_k only so we pass nullptrs to ignore the adjoint action
      // on auxiliary inputs.
      // accumulation in vjp_sensitivities still happens because the dual fields are shared_ptrs
      auto input_sensitivities = vjp_sensitivities;
      input_sensitivities.push_back(nullptr);
      aux_form->vjp(time_info, shape_disp, auxiliary_inputs, quad_fields, &auxiliary_adjoint,
                    vjp_shape_disp_sensitivity, input_sensitivities, vjp_quad_field_sensitivities);
    }
  }

 private:
  static HYPRE_BigInt localStart(const mfem::HypreParMatrix& matrix, bool rows)
  {
    int rank;
    MPI_Comm_rank(matrix.GetComm(), &rank);
    const int index = HYPRE_AssumedPartitionCheck() ? 0 : rank;
    return (rows ? matrix.GetRowStarts() : matrix.GetColStarts())[index];
  }

  /// @brief form the Schur correction for a given auxiliary field using
  /// one forward solve per global input column.
  static HypreMatPtr generalCorrection(const mfem::HypreParMatrix& dCp_dp, const mfem::HypreParMatrix& dCp_du,
                                       const mfem::HypreParMatrix& dJ_dp, EquationSolver& solver, double drop_tolerance)
  {
    // check contracts
    SLIC_ERROR_IF(!std::isfinite(drop_tolerance) or drop_tolerance < 0.0,
                  "General Jacobian correction requires a finite, nonnegative drop tolerance.");

    auto& linear_solver = solver.linearSolver();
    linear_solver.SetOperator(dCp_dp);
    const HYPRE_BigInt first_column = localStart(dCp_du, false);
    mfem::Vector du(dCp_du.Width()), rhs(dCp_dp.Height()), aux_variation(dCp_dp.Width());
    mfem::Vector correction_column(dJ_dp.Height());
    std::vector<std::vector<std::pair<HYPRE_BigInt, mfem::real_t>>> correction_rows(
        static_cast<std::size_t>(dJ_dp.Height()));

    // All ranks visit the same columns, including columns owned by other ranks.
    for (HYPRE_BigInt j = 0; j < dCp_du.GetGlobalNumCols(); ++j) {
      // Get a dense RHS from dCp_du by applying it to the jth input basis vector.
      du = 0.0;
      if (j >= first_column && j < first_column + du.Size()) du[static_cast<int>(j - first_column)] = 1.0;
      dCp_du.Mult(du, rhs);

      // delta q = -(dCp_dp)^-1 dCp_du delta u.
      aux_variation = 0.0;
      linear_solver.Mult(rhs, aux_variation);
      if (auto* iterative_solver = dynamic_cast<mfem::IterativeSolver*>(&linear_solver)) {
        SLIC_ERROR_IF(!iterative_solver->GetConverged(),
                      "ComposableWeakForm: auxiliary Jacobian correction linear solve did not converge");
      }
      aux_variation *= -1.0;
      dJ_dp.Mult(aux_variation, correction_column);

      // Apply the threshold to the final correction, after multiplication by dJ_dp.
      const auto* values = correction_column.HostRead();
      for (int i = 0; i < correction_column.Size(); ++i) {
        if (std::abs(values[i]) > drop_tolerance) {
          correction_rows[static_cast<std::size_t>(i)].emplace_back(j, values[i]);
        }
      }
    }

    // Assemble local rows of the correction using global column indices.
    std::vector<int> correction_row_offsets(1, 0);
    std::vector<HYPRE_BigInt> correction_columns;
    std::vector<mfem::real_t> correction_values;
    for (const auto& row : correction_rows) {
      if (row.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) - correction_columns.size()) {
        throw std::overflow_error("ComposableWeakForm: Jacobian correction exceeds local CSR capacity");
      }
      for (const auto& [column, value] : row) {
        correction_columns.push_back(column);
        correction_values.push_back(value);
      }
      correction_row_offsets.push_back(static_cast<int>(correction_columns.size()));
    }

    // The CSR constructor copies the arrays and the residual/input field partitions.
    return std::make_unique<mfem::HypreParMatrix>(dCp_du.GetComm(), dJ_dp.Height(), dJ_dp.GetGlobalNumRows(),
                                                  dCp_du.GetGlobalNumCols(), correction_row_offsets.data(),
                                                  correction_columns.data(), correction_values.data(),
                                                  dJ_dp.GetRowStarts(), dCp_du.GetColStarts());
  }

  // A contiguous, element-local true-DOF layout allows direct block extraction.
  // Shared or interleaved DOFs use the general path on every rank.
  static bool elementBlockOffsets(const mfem::ParFiniteElementSpace& space, mfem::Array<int>& offsets)
  {
    offsets.SetSize(space.GetNE() + 1);
    offsets[0] = 0;

    // for element block, a valid space is conforming, vdim-fastest (or scalar), L2, and VSize == TrueVSize
    int valid = not space.GetParMesh()->Nonconforming() and
                (space.GetOrdering() == mfem::Ordering::byVDIM or space.GetVDim() == 1) and
                dynamic_cast<const mfem::L2_FECollection*>(space.FEColl()) != nullptr and
                space.GetVSize() == space.GetTrueVSize();

    mfem::Array<int> dofs;
    for (int e = 0; e < space.GetNE() && valid; ++e) {
      space.GetElementVDofs(e, dofs);
      for (int& dof : dofs) {
        dof = space.GetLocalTDofNumber(dof < 0 ? -1 - dof : dof);
      }
      dofs.Sort();
      for (int j = 0; j < dofs.Size(); ++j) valid &= dofs[j] == offsets[e] + j;
      offsets[e + 1] = offsets[e] + dofs.Size();
    }
    valid = valid && offsets.Last() == space.GetTrueVSize();
    int all_valid;
    MPI_Allreduce(&valid, &all_valid, 1, MPI_INT, MPI_MIN, space.GetComm());
    return all_valid != 0;
  }

  /// @brief form the Schur correction for a given auxiliary field when
  /// the jacobian of the auxiliary constraint with respect to the auxiliary variable
  /// (∂_p C_p) has independent diagonal blocks.
  static HypreMatPtr blockCorrection(const mfem::ParFiniteElementSpace& aux_pfes,
                                     composable::BlockInverses& dCp_dp_factors, const mfem::HypreParMatrix& dCp_du,
                                     const mfem::HypreParMatrix& dJ_dp)
  {
    // check contracts
    SLIC_ERROR_IF(aux_pfes.GetParMesh()->Nonconforming(),
                  "Element independent auxiliary field requires a conforming mesh.");
    SLIC_ERROR_IF((aux_pfes.GetVDim() != 1 and aux_pfes.GetOrdering() != mfem::Ordering::byVDIM) or
                      dynamic_cast<const mfem::L2_FECollection*>(aux_pfes.FEColl()) == nullptr,
                  "Element independent auxiliary field requires contiguous dofs.");

    const int num_blocks = dCp_dp_factors.nblocks();
    const int num_rows = dCp_du.Height();
    const auto* offsets = dCp_dp_factors.block_offsets.HostRead();
    const auto* diag_rows = mfem::HostRead(dCp_du.GetDiagMemoryI(), num_rows + 1);
    const auto* offd_rows = mfem::HostRead(dCp_du.GetOffdMemoryI(), num_rows + 1);
    HYPRE_BigInt* offd_column_map;
    HYPRE_Int offd_num_columns;
    dCp_du.GetOffdColMap(offd_column_map, offd_num_columns);
    // MFEM's local sparse storage and mapping arrays use int indices.
    SLIC_ERROR_IF(diag_rows[num_rows] > std::numeric_limits<int>::max() ||
                      offd_rows[num_rows] > std::numeric_limits<int>::max() ||
                      offd_num_columns > std::numeric_limits<int>::max(),
                  "ComposableWeakForm: auxiliary Jacobian exceeds local CSR capacity");
    const int num_diag_entries = static_cast<int>(diag_rows[num_rows]);
    const int num_offd_entries = static_cast<int>(offd_rows[num_rows]);
    const auto* diag_columns = mfem::HostRead(dCp_du.GetDiagMemoryJ(), num_diag_entries);
    const auto* offd_columns = mfem::HostRead(dCp_du.GetOffdMemoryJ(), num_offd_entries);

    // Build J_k, the unique columns of partial_u C_p in each block. Keep local and
    // remote column indices separate so the result can reuse dCp_du's offd map.
    mfem::Array<int> diag_block_columns, offd_block_columns;
    mfem::Array<int> diag_block_offsets(num_blocks + 1), offd_block_offsets(num_blocks + 1);
    mfem::Array<int> diag_to_rhs(num_diag_entries), offd_to_rhs(num_offd_entries);
    mfem::Array<int> rhs_offsets(num_blocks + 1);
    mfem::Array<int> aux_diag_rows(num_rows + 1), aux_offd_rows(num_rows + 1);
    // seed the offsets with a 0 for the first index
    diag_block_offsets[0] = offd_block_offsets[0] = rhs_offsets[0] = 0;
    aux_diag_rows[0] = aux_offd_rows[0] = 0;
    // build J_k block by block
    for (int b = 0; b < num_blocks; ++b) {
      const int start = offsets[b];
      const int end = offsets[b + 1];
      // make the list of column indices that form the dense matrix for the given block rows
      // also keeps track of the original CSR column index for gather/scatter operations
      // and return the number of columns for this rectangular matrix
      // @param first the offset into columns for the first entry of the first row
      // @param last the offset into columns sentinel one past the last entry for the last row
      // @param columns the flattened column index array from the matrix
      // @param block_columns J_k
      // @param entry_to_rhs for each offset into columns, store the corresponding rhs offset
      //                     for direct lookup
      // @param rhs_column_offset offset by the number of diagonal entries if off diagonal
      auto make_rhs_mapping = [](int first, int last, const auto* columns, mfem::Array<int>& block_columns,
                                 mfem::Array<int>& entry_to_rhs, int rhs_column_offset) {
        // grab all of the column
        std::vector<std::pair<HYPRE_Int, int>> entries;
        entries.reserve(static_cast<std::size_t>(last - first));
        for (int j = first; j < last; ++j) entries.emplace_back(columns[j], j);
        std::sort(entries.begin(), entries.end());
        const int block_start = block_columns.Size();
        for (const auto& [column, entry] : entries) {
          if (block_columns.Size() == block_start || block_columns.Last() != column)
            block_columns.Append(static_cast<int>(column));
          entry_to_rhs[entry] = rhs_column_offset + block_columns.Size() - block_start - 1;
        }
        return block_columns.Size() - block_start;
      };
      const int ndiag = make_rhs_mapping(static_cast<int>(diag_rows[start]), static_cast<int>(diag_rows[end]),
                                         diag_columns, diag_block_columns, diag_to_rhs, 0);
      const int noffd = make_rhs_mapping(static_cast<int>(offd_rows[start]), static_cast<int>(offd_rows[end]),
                                         offd_columns, offd_block_columns, offd_to_rhs, ndiag);
      diag_block_offsets[b + 1] = diag_block_columns.Size();
      offd_block_offsets[b + 1] = offd_block_columns.Size();
      const auto block_size =
          static_cast<std::size_t>(end - start) * (static_cast<std::size_t>(ndiag) + static_cast<std::size_t>(noffd));
      if (block_size > static_cast<std::size_t>(std::numeric_limits<int>::max() - rhs_offsets[b])) {
        throw std::overflow_error("ComposableWeakForm: auxiliary variation exceeds local CSR capacity");
      }
      rhs_offsets[b + 1] = rhs_offsets[b] + static_cast<int>(block_size);
      for (int i = start; i < end; ++i) {
        aux_diag_rows[i + 1] = aux_diag_rows[i] + ndiag;
        aux_offd_rows[i + 1] = aux_offd_rows[i] + noffd;
      }
    }

    // Allocate the dense block RHS matrices once, then pack their values on the device.
    mfem::Vector rhs(rhs_offsets.Last());
    const auto* blocks = dCp_dp_factors.block_offsets.Read();
    const auto* rhs_starts = rhs_offsets.Read();
    const auto* diag_i = mfem::Read(dCp_du.GetDiagMemoryI(), num_rows + 1);
    const auto* offd_i = mfem::Read(dCp_du.GetOffdMemoryI(), num_rows + 1);
    const auto* diag_values = mfem::Read(dCp_du.GetDiagMemoryData(), diag_to_rhs.Size());
    const auto* offd_values = mfem::Read(dCp_du.GetOffdMemoryData(), offd_to_rhs.Size());
    const auto* diag_mapping = diag_to_rhs.Read();
    const auto* offd_mapping = offd_to_rhs.Read();
    auto* rhs_values = rhs.Write();
    mfem::forall(num_blocks, [=] MFEM_HOST_DEVICE(int b) {
      const int start = blocks[b];
      const int n = blocks[b + 1] - start;
      for (int j = rhs_starts[b]; j < rhs_starts[b + 1]; ++j) rhs_values[j] = 0.0;
      for (int i = start; i < blocks[b + 1]; ++i) {
        for (auto j = diag_i[i]; j < diag_i[i + 1]; ++j) {
          rhs_values[rhs_starts[b] + i - start + n * diag_mapping[j]] += diag_values[j];
        }
        for (auto j = offd_i[i]; j < offd_i[i + 1]; ++j) {
          rhs_values[rhs_starts[b] + i - start + n * offd_mapping[j]] += offd_values[j];
        }
      }
    });

    // invert each block in place into rhs
    dCp_dp_factors.solve(rhs_offsets, rhs);

    auto make_sparse = [num_rows](const mfem::Array<int>& rows, int width) {
      // Use MFEM's configured allocator, including Umpire host memory on GPU builds.
      auto matrix = std::make_unique<mfem::SparseMatrix>(num_rows, width, 0);
      std::copy(rows.HostRead(), rows.HostRead() + num_rows + 1, matrix->HostWriteI());
      matrix->GetMemoryJ().Delete();
      matrix->GetMemoryJ().New(rows.Last());
      matrix->GetMemoryData().Delete();
      matrix->GetMemoryData().New(rows.Last());
      return matrix;
    };
    auto aux_diag = make_sparse(aux_diag_rows, dCp_du.Width());
    auto aux_offd = make_sparse(aux_offd_rows, static_cast<int>(offd_num_columns));
    const auto* diag_starts = diag_block_offsets.Read();
    const auto* offd_starts = offd_block_offsets.Read();
    const auto* diag_cols = diag_block_columns.Read();
    const auto* offd_cols = offd_block_columns.Read();
    const auto* aux_diag_i = aux_diag->ReadI();
    const auto* aux_offd_i = aux_offd->ReadI();
    auto* aux_diag_j = aux_diag->WriteJ();
    auto* aux_offd_j = aux_offd->WriteJ();
    auto* aux_diag_values = aux_diag->WriteData();
    auto* aux_offd_values = aux_offd->WriteData();
    const auto* solutions = rhs.Read();
    // delta p = -(partial_p C_p)^-1 partial_u C_p delta u. Retain the entire
    // I_k x J_k rectangle, including zeros and fill introduced by the solve.
    mfem::forall(num_blocks, [=] MFEM_HOST_DEVICE(int b) {
      const int start = blocks[b];
      const int n = blocks[b + 1] - start;
      const int ndiag = diag_starts[b + 1] - diag_starts[b];
      const int noffd = offd_starts[b + 1] - offd_starts[b];
      for (int i = start; i < blocks[b + 1]; ++i) {
        for (int j = 0; j < ndiag; ++j) {
          aux_diag_j[aux_diag_i[i] + j] = diag_cols[diag_starts[b] + j];
          aux_diag_values[aux_diag_i[i] + j] = -solutions[rhs_starts[b] + i - start + n * j];
        }
        for (int j = 0; j < noffd; ++j) {
          aux_offd_j[aux_offd_i[i] + j] = offd_cols[offd_starts[b] + j];
          aux_offd_values[aux_offd_i[i] + j] = -solutions[rhs_starts[b] + i - start + n * (ndiag + j)];
        }
      }
    });

    // The diag/offd constructor accepts device-resident values; keep its backing
    // matrices and dCp_du's column map alive through the multiplication below.
    auto aux_variation_mat = std::make_unique<mfem::HypreParMatrix>(
        dCp_du.GetComm(), dCp_du.GetGlobalNumRows(), dCp_du.GetGlobalNumCols(), dCp_du.GetRowStarts(),
        dCp_du.GetColStarts(), aux_diag.get(), aux_offd.get(), offd_column_map);

    // Own the product's partitions so it outlives aux_variation_mat.
    return HypreMatPtr(mfem::ParMult(&dJ_dp, aux_variation_mat.get(), true));
  }

  static std::vector<ConstFieldPtr> append_aux(const std::vector<ConstFieldPtr>& fields, ConstFieldPtr auxiliary_field)
  {
    auto inputs = fields;
    inputs.push_back(auxiliary_field);
    return inputs;
  }

  std::vector<ConstFieldPtr> append_all_aux(const std::vector<ConstFieldPtr>& primary_fields) const
  {
    std::vector<ConstFieldPtr> inputs(primary_fields);
    inputs.reserve(primary_fields.size() + NumAuxiliaryFields);
    for (const auto& [auxiliary_field, weak_form, solver, properties] : auxiliary_solves_) {
      inputs.push_back(auxiliary_field.get());
    }
    return inputs;
  }

  /// @brief solve for the auxiliary fields given the primary fields
  /// NOTE: updates the data in stored auxiliary fields
  ///
  /// @param time_info the timestep information for time dependent problems
  /// @param shape_disp the displacement of the mesh nodes
  /// @param fields the primary fields
  /// @param quad_fields additional fields defined at the quadrature points
  void solveAuxiliaryFields(const TimeInfo& time_info, ConstFieldPtr shape_disp,
                            const std::vector<ConstFieldPtr>& fields,
                            const std::vector<ConstQuadratureFieldPtr>& quad_fields) const
  {
    SLIC_ERROR_IF(!primary_weak_form_, "ComposableWeakForm: primary weak form empty/null.");

    for (const auto& [auxiliary_field, weak_form, solver, properties] : auxiliary_solves_) {
      SLIC_ERROR_IF(!weak_form || !solver || !auxiliary_field,
                    "ComposableWeakForm: weak form, solver, or field missing from an auxiliary solve");

      if (properties.matrix_free_solve) {
        const int n = auxiliary_field->Size();

        // storage for jvp() : direction -> action
        FiniteElementState direction(auxiliary_field->space());
        FiniteElementDual action(auxiliary_field->space());

        // separate storage for the auxiliary_field state to linearize about
        FiniteElementState linearization_data(auxiliary_field->space());
        auto linearization_inputs = fields;
        linearization_inputs.push_back(&linearization_data);

        smith::mfem_ext::StdFunctionOperator jvp_wrap(n, [&](const mfem::Vector& v, mfem::Vector& y) {
          // copy in the direction (no conversion from const mfem::Vector to ConstFieldPtr)
          direction = v;

          // Differentiate only wrt the aux field
          std::vector<ConstFieldPtr> directions(linearization_inputs.size(), nullptr);
          directions.back() = &direction;

          weak_form->jvp(time_info, shape_disp, linearization_inputs, quad_fields, nullptr, directions, {}, &action);

          y = action;
        });

        smith::mfem_ext::StdFunctionOperator op(
            n,
            [&](const mfem::Vector& aux_data, mfem::Vector& r) {
              // put together the inputs for the auxiliary weak form
              *auxiliary_field = aux_data;
              std::vector<ConstFieldPtr> inputs(fields);
              inputs.push_back(auxiliary_field.get());
              // get the residual
              // Sundials can make this return a temporary: avoid move assignment
              const mfem::Vector res = weak_form->residual(time_info, shape_disp, inputs, quad_fields);
              r = res;
            },
            [&](const mfem::Vector& linearization_point) -> mfem::Operator& {
              linearization_data = linearization_point;
              return jvp_wrap;
            });

        // Keep the solver iterate separate: evaluating a trial point updates the
        // field used by the weak form, but must not overwrite Newton's iterate.
        mfem::Vector solution(*auxiliary_field);
        solver->setOperator(op);
        solver->solve(solution);
        bool converged = solver->nonlinearSolver().GetConverged();
        SLIC_ERROR_IF(not converged, "ComposableWeakForm: nonlinear solve for auxiliary field did not converge.");
        *auxiliary_field = solution;
      } else {
        // Solve with an assembled Jacobian
        std::unique_ptr<mfem::HypreParMatrix> J;

        // solvers require a invocable that takes the auxiliary field
        // to compute residuals/jacobians
        smith::mfem_ext::StdFunctionOperator op(
            auxiliary_field->Size(),
            // residual
            [&](const mfem::Vector& aux_data, mfem::Vector& r) {
              // put together the inputs for the auxiliary weak form
              *auxiliary_field = aux_data;
              std::vector<ConstFieldPtr> inputs(fields);
              inputs.push_back(auxiliary_field.get());
              // get the residual
              // Sundials can make this return a temporary: avoid move assignment
              const mfem::Vector res = weak_form->residual(time_info, shape_disp, inputs, quad_fields);
              r = res;
            },
            // jacobian
            [&](const mfem::Vector& aux_data) -> mfem::Operator& {
              // put together the inputs for the auxiliary weak form
              *auxiliary_field = aux_data;
              std::vector<ConstFieldPtr> inputs(fields);
              inputs.push_back(auxiliary_field.get());
              // select only the aux variables for getting derivatives wrt
              std::vector<double> tangent_weights(inputs.size(), 0.0);
              tangent_weights.back() = 1.0;
              J = weak_form->jacobian(time_info, shape_disp, inputs, tangent_weights, quad_fields);
              if (!J) throw std::logic_error("ComposableWeakForm: missing auxiliary Jacobian wrt auxiliary variables");
              return *J;
            });

        // Keep the solver iterate separate: evaluating a trial point updates the
        // field used by the weak form, but must not overwrite Newton's iterate.
        mfem::Vector solution(*auxiliary_field);
        solver->setOperator(op);
        solver->solve(solution);
        *auxiliary_field = solution;
      }
    }
  }
};

}  // namespace smith
