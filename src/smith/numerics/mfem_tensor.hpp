// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file mfem_tensor.hpp
 * @brief Extensions to MFEM-native tensor operations.
 */

#pragma once

#include "smith/smith_config.hpp"

#include "mfem.hpp"

// These helpers belong in MFEM; keep them in its namespace for argument-dependent lookup.
namespace mfem::future {

/// @brief Inner product of rank-one tensors.
template <typename S, typename T, int m>
MFEM_HOST_DEVICE auto inner(const tensor<S, m>& A, const tensor<T, m>& B) -> decltype(S{} * T{})
{
  decltype(S{} * T{}) sum{};
  for (int i = 0; i < m; i++) {
    sum += A[i] * B[i];
  }
  return sum;
}

/**
 * @brief Compute det(A + I) - 1 without losing precision when entries of A are small.
 * @param A Input matrix.
 * @return det(A + I) - 1, where I is the identity matrix.
 */
template <typename T>
MFEM_HOST_DEVICE constexpr auto detApIm1(const tensor<T, 2, 2>& A)
{
  // Sum the principal invariants directly: tr(A) + det(A).
  return A(0, 0) - A(0, 1) * A(1, 0) + A(1, 1) + A(0, 0) * A(1, 1);
}

/// @overload
template <typename T>
MFEM_HOST_DEVICE constexpr auto detApIm1(const tensor<T, 3, 3>& A)
{
  // Sum the principal invariants directly: tr(A) + I2(A) + det(A).
  // clang-format off
  return A(0, 0) + A(1, 1) + A(2, 2)
       - A(0, 1) * A(1, 0) * (1 + A(2, 2))
       + A(0, 0) * A(1, 1) * (1 + A(2, 2))
       - A(0, 2) * A(2, 0) * (1 + A(1, 1))
       - A(1, 2) * A(2, 1) * (1 + A(0, 0))
       + A(0, 0) * A(2, 2)
       + A(1, 1) * A(2, 2)
       + A(0, 1) * A(1, 2) * A(2, 0)
       + A(0, 2) * A(1, 0) * A(2, 1);
  // clang-format on
}

}  // namespace mfem::future
