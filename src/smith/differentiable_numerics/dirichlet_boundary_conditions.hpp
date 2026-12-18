// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file dirichlet_boundary_conditions.hpp
 *
 * @brief Contains DirichletBoundaryConditions class for interaction with the differentiable solve interfaces
 */

#pragma once

#include <optional>

#include "smith/differentiable_numerics/field_state.hpp"
#include "smith/physics/boundary_conditions/boundary_condition_manager.hpp"

namespace smith {

class Mesh;

/// @brief A generic class for setting Dirichlet boundary conditions on arbitrary physics
class DirichletBoundaryConditions {
 public:
  /// @brief Construct from mfem::ParMesh
  DirichletBoundaryConditions(const mfem::ParMesh& mfem_mesh, mfem::ParFiniteElementSpace& space);

  /// @brief Construct from smith::Mesh
  DirichletBoundaryConditions(const Mesh& mesh, mfem::ParFiniteElementSpace& space);

  /// @brief Specify time and space varying Dirichlet boundary conditions over a domain.
  /// @param domain All dofs in this domain have boundary conditions applied to it.
  /// @param components vectors of computents.  The applied_displacement function returns the full vector, this
  /// specifies which subset of those should have dirichlet boundary conditions applied.  direction to apply boundary
  /// condition to if the underlying field is a vector-field.
  /// @param applied_displacement applied_displacement is a functor which takes time, and a
  /// smith::tensor<double,spatial_dim> corresponding to the spatial coordinate.  The functor must return a
  /// smith::Tensor<double,field_dim>, where field_dim is the dimension of the vector space for the field.  For example:
  /// [](double t, smith::tensor<double, dim> X) { return smith::tensor<double,2>{}; }
  template <int spatial_dim, typename AppliedDisplacementFunction>
  void setVectorBCs(const Domain& domain, std::vector<int> components, AppliedDisplacementFunction applied_displacement)
  {
    int field_dim = space_.GetVDim();
    for (auto component : components) {
      SLIC_ERROR_IF(component >= field_dim || component < 0,
                    std::format("Trying to set boundary conditions on a field with dim {}, using component {}",
                                field_dim, component));
      auto mfem_coefficient_function = [applied_displacement, component](const mfem::Vector& X_mfem, double t) {
        auto X = make_tensor<spatial_dim>([&X_mfem](int k) { return X_mfem[k]; });
        return applied_displacement(t, X)[component];
      };

      auto dof_list = domain.dof_list(&space_);
      // scalar ldofs -> vector ldofs
      space_.DofsToVDofs(static_cast<int>(component), dof_list);

      auto component_disp_bdr_coef_ = std::make_shared<mfem::FunctionCoefficient>(mfem_coefficient_function);
      bcs_.addEssential(dof_list, component_disp_bdr_coef_, space_, static_cast<int>(component));
    }
  }

  /// @overload
  template <int spatial_dim, typename AppliedDisplacementFunction>
  void setVectorBCs(const Domain& domain, AppliedDisplacementFunction applied_displacement)
  {
    const int field_dim = space_.GetVDim();
    std::vector<int> components(static_cast<size_t>(field_dim));
    for (int component = 0; component < field_dim; ++component) {
      components[static_cast<size_t>(component)] = component;
    }
    setVectorBCs<spatial_dim>(domain, components, applied_displacement);
  }

  /// @brief Specify time and space varying Dirichlet boundary conditions over a domain.
  /// @param domain All dofs in this domain have boundary conditions applied to it.
  /// @param applied_displacement applied_displacement is a functor which takes time, and a
  /// smith::tensor<double,spatial_dim> corresponding to the spatial coordinate.  The functor must return a double.  For
  /// example: [](double t, smith::tensor<double, dim> X) { return 1.0; }
  template <int spatial_dim, typename AppliedDisplacementFunction>
  void setScalarBCs(const Domain& domain, AppliedDisplacementFunction applied_displacement)
  {
    auto mfem_coefficient_function = [applied_displacement](const mfem::Vector& X_mfem, double t) {
      auto X = make_tensor<spatial_dim>([&X_mfem](int k) { return X_mfem[k]; });
      return applied_displacement(t, X);
    };

    auto dof_list = domain.dof_list(&space_);
    space_.DofsToVDofs(static_cast<int>(0), dof_list);

    auto component_disp_bdr_coef_ = std::make_shared<mfem::FunctionCoefficient>(mfem_coefficient_function);
    bcs_.addEssential(dof_list, component_disp_bdr_coef_, space_, 0);
  }

  /// @brief Specify time and space varying Dirichlet boundary conditions over an explicit list of local scalar dofs.
  template <int spatial_dim, typename AppliedDisplacementFunction>
  void setScalarBCsOnLocalDofs(const mfem::Array<int>& local_dofs, AppliedDisplacementFunction applied_displacement)
  {
    auto mfem_coefficient_function = [applied_displacement](const mfem::Vector& X_mfem, double t) {
      auto X = make_tensor<spatial_dim>([&X_mfem](int k) { return X_mfem[k]; });
      return applied_displacement(t, X);
    };

    auto component_disp_bdr_coef_ = std::make_shared<mfem::FunctionCoefficient>(mfem_coefficient_function);
    bcs_.addEssential(local_dofs, component_disp_bdr_coef_, space_, 0);
  }

  /**
   * @brief Register the finite element field supplying prescribed boundary values
   *
   * The field must have the same finite element space as the constrained field and must be a parameter input to the
   * differentiable solve. During the reverse pass, sensitivity at field-prescribed boundary DOFs is accumulated into
   * this parameter field in addition to any sensitivity from its use in the weak form.
   *
   * @param[in] prescribed_field Full-volume field containing the prescribed values
   */
  void registerPrescribedField(const FieldState& prescribed_field)
  {
    bcs_.registerPrescribedField(*prescribed_field.get(), space_);
  }

  /// @brief Apply values from the registered prescribed field to scalar DOFs over a domain.
  /// @param domain All dofs in this domain have boundary conditions applied to it.
  void setScalarBCsFromPrescribedField(const Domain& domain)
  {
    auto dof_list = domain.dof_list(&space_);
    space_.DofsToVDofs(static_cast<int>(0), dof_list);
    bcs_.addEssential(dof_list, space_, 0);
  }

  /// @brief Apply values from the registered prescribed field to selected vector components over a domain.
  /// @param domain All dofs in this domain have boundary conditions applied to it.
  /// @param components Vector components to constrain.
  void setVectorBCsFromPrescribedField(const Domain& domain, std::vector<int> components)
  {
    const int field_dim = space_.GetVDim();
    for (auto component : components) {
      SLIC_ERROR_IF(component >= field_dim || component < 0,
                    std::format("Trying to set boundary conditions on a field with dim {}, using component {}",
                                field_dim, component));
      auto dof_list = domain.dof_list(&space_);
      // scalar ldofs -> vector ldofs
      space_.DofsToVDofs(static_cast<int>(component), dof_list);
      bcs_.addEssential(dof_list, space_, static_cast<int>(component));
    }
  }

  /// @overload
  void setVectorBCsFromPrescribedField(const Domain& domain)
  {
    const int field_dim = space_.GetVDim();
    std::vector<int> components(static_cast<size_t>(field_dim));
    for (int component = 0; component < field_dim; ++component) {
      components[static_cast<size_t>(component)] = component;
    }
    setVectorBCsFromPrescribedField(domain, components);
  }

  /// @brief Constrain the dofs of a scalar field over a domain
  template <int spatial_dim>
  void setFixedScalarBCs(const Domain& domain)
  {
    setScalarBCs<spatial_dim>(domain, [](auto, auto) { return 0.0; });
  }

  /// @brief Constrain an explicit list of local scalar dofs.
  template <int spatial_dim>
  void setFixedScalarBCsOnLocalDofs(const mfem::Array<int>& local_dofs)
  {
    setScalarBCsOnLocalDofs<spatial_dim>(local_dofs, [](auto, auto) { return 0.0; });
  }

  /// @brief Constrain the vector dofs over a domain corresponding to a subset of the vector components
  template <int spatial_dim, int field_dim>
  void setFixedVectorBCs(const Domain& domain, std::vector<int> components)
  {
    setVectorBCs<spatial_dim>(domain, components, [](auto, auto) { return smith::tensor<double, field_dim>{}; });
  }

  template <int spatial_dim>
  /// @brief Constrain selected vector components over a domain to zero.
  void setFixedVectorBCs(const Domain& domain, std::vector<int> components)
  {
    setFixedVectorBCs<spatial_dim, spatial_dim>(domain, components);
  }

  /// @brief Constrain one vector component over a domain to zero.
  template <int spatial_dim, int field_dim>
  void setFixedVectorBCs(const Domain& domain, int component)
  {
    std::vector<int> components{component};
    setFixedVectorBCs<spatial_dim, field_dim>(domain, components);
  }

  /// @brief Constrain one vector component over a domain to zero.
  template <int spatial_dim>
  void setFixedVectorBCs(const Domain& domain, int component)
  {
    setFixedVectorBCs<spatial_dim, spatial_dim>(domain, component);
  }

  /// @brief Constrain all the vector dofs over a domain
  template <int spatial_dim, int field_dim = spatial_dim>
  void setFixedVectorBCs(const Domain& domain)
  {
    SLIC_ERROR_IF(field_dim != space_.GetVDim(), "Vector boundary condition field_dim does not match the fields vdim");
    std::vector<int> components(static_cast<size_t>(field_dim));
    for (int component = 0; component < field_dim; ++component) {
      components[static_cast<size_t>(component)] = component;
    }
    setFixedVectorBCs<spatial_dim, field_dim>(domain, components);
  }

  /// @brief Return the value-level smith BoundaryConditionManager.
  const smith::BoundaryConditionManager& getBoundaryConditionManager() const { return bcs_; }

  /// @brief Return the BC manager for acceleration and other second-time-derivative fields.
  ///
  /// For a value-level essential boundary condition @c u_b(t), this manager constrains a dependent
  /// second-derivative field to @c u_b''(t), computed by one-sided three-point forward FD with step
  /// @c h = 1e-4 * max(1,|t|). Prescribed finite element fields are treated as time-independent.
  ///
  /// Rebuilt on each call from current value-level essentials, so late additions are reflected.
  const smith::BoundaryConditionManager& getSecondDerivativeManager() const;

 private:
  void rebuildSecondDerivativeManager(BoundaryConditionManager& target) const;

  const mfem::ParMesh& mfem_mesh_;       ///< for constructing derivative-level managers
  smith::BoundaryConditionManager bcs_;  ///< boundary condition manager that does the heavy lifting
  mfem::ParFiniteElementSpace& space_;   ///< save the space for the field which will be constrained

  mutable std::optional<BoundaryConditionManager> second_derivative_manager_;
};

}  // namespace smith
