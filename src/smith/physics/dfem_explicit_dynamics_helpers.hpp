// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file dfem_explicit_dynamics_helpers.hpp
 *
 * @brief Enzyme-friendly q-functions for Smith DFEM explicit dynamics examples and tests.
 */

#pragma once

#include "smith/smith_config.hpp"

#ifdef SMITH_USE_ENZYME

#include "mfem.hpp"

#include "smith/infrastructure/accelerator.hpp"

namespace smith {

/// @brief 2D St. Venant-Kirchhoff material with a scalar density parameter.
struct StVenantKirchhoffWithFieldDensityDfem {
  static constexpr int dim = 2;

  template <typename T, int material_dim, typename Density>
  SMITH_HOST_DEVICE auto pkStress(double, const mfem::future::tensor<T, material_dim, material_dim>& du_dX,
                                  const mfem::future::tensor<T, material_dim, material_dim>&, const Density&) const
  {
    static_assert(material_dim == dim, "This material is specialized for 2D DFEM explicit dynamics.");

    const auto f00 = T{1.0} + du_dX(0, 0);
    const auto f01 = du_dX(0, 1);
    const auto f10 = du_dX(1, 0);
    const auto f11 = T{1.0} + du_dX(1, 1);

    const auto e00 = du_dX(0, 0) + T{0.5} * (du_dX(0, 0) * du_dX(0, 0) + du_dX(1, 0) * du_dX(1, 0));
    const auto e01 = T{0.5} * (du_dX(0, 1) + du_dX(1, 0) + du_dX(0, 0) * du_dX(0, 1) + du_dX(1, 0) * du_dX(1, 1));
    const auto e10 = e01;
    const auto e11 = du_dX(1, 1) + T{0.5} * (du_dX(0, 1) * du_dX(0, 1) + du_dX(1, 1) * du_dX(1, 1));

    const auto trace_e = e00 + e11;
    const auto mean_e = T{0.5} * trace_e;
    const auto s00 = K * trace_e + T{2.0} * G * (e00 - mean_e);
    const auto s01 = T{2.0} * G * e01;
    const auto s10 = T{2.0} * G * e10;
    const auto s11 = K * trace_e + T{2.0} * G * (e11 - mean_e);

    mfem::future::tensor<decltype(f00 * s00), dim, dim> pk1{};
    pk1(0, 0) = f00 * s00 + f01 * s10;
    pk1(0, 1) = f00 * s01 + f01 * s11;
    pk1(1, 0) = f10 * s00 + f11 * s10;
    pk1(1, 1) = f10 * s01 + f11 * s11;

    return mfem::future::tuple{pk1};
  }

  template <typename Density>
  SMITH_HOST_DEVICE auto density(const Density& density) const
  {
    return density;
  }

  double K;  ///< Bulk modulus
  double G;  ///< Shear modulus
};

/// @brief Constant gravitational load for 2D explicit dynamics examples.
struct ExplicitDynamicsGravityBodyLoad {
  SMITH_HOST_DEVICE auto operator()(const mfem::future::tensor<mfem::real_t, 2>&,
                                    const mfem::future::tensor<mfem::real_t, 2>&,
                                    const mfem::future::tensor<mfem::real_t, 2>&,
                                    const mfem::future::tensor<mfem::real_t, 2, 2>& dX_dxi, mfem::real_t weight,
                                    double) const
  {
    const auto jacobian_weight = mfem::future::det(dX_dxi) * weight;

    mfem::future::tensor<decltype(gravity * jacobian_weight), 2> body_load{};
    body_load[0] = 0.0;
    body_load[1] = gravity * jacobian_weight;
    return mfem::future::tuple{body_load};
  }

  mfem::real_t gravity = -9.81;
};

}  // namespace smith

#endif
