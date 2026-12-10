// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#include <algorithm>
#include <iterator>

#include "smith/physics/boundary_conditions/boundary_condition_manager.hpp"
#include "smith/infrastructure/logger.hpp"

namespace smith {

namespace {

mfem::Array<int> getTrueDofs(const mfem::Array<int>& local_dofs, mfem::ParFiniteElementSpace& space)
{
  mfem::Array<int> true_dofs;
  for (int j = 0; j < local_dofs.Size(); ++j) {
    int tdof = space.GetLocalTDofNumber(local_dofs[j]);
    if (tdof >= 0) true_dofs.Append(tdof);
  }
  return true_dofs;
}

}  // namespace

void BoundaryConditionManager::addEssential(const std::set<int>& ess_bdr, smith::GeneralCoefficient ess_bdr_coef,
                                            mfem::ParFiniteElementSpace& space, const std::optional<int> component)
{
  std::set<int> filtered_attrs;
  std::set_difference(ess_bdr.begin(), ess_bdr.end(), attrs_in_use_.begin(), attrs_in_use_.end(),
                      std::inserter(filtered_attrs, filtered_attrs.begin()));

  // Check if anything was removed
  if (filtered_attrs.size() < ess_bdr.size()) {
    SLIC_WARNING_ROOT("Multiple definition of essential boundary! Using first definition given.");
  }

  ess_bdr_.emplace_back(ess_bdr_coef, component, space, filtered_attrs);
  attrs_in_use_.insert(ess_bdr.begin(), ess_bdr.end());
  all_dofs_valid_ = false;
}

void BoundaryConditionManager::addEssential(const mfem::Array<int>& local_dofs,
                                            std::shared_ptr<mfem::Coefficient> ess_bdr_coef,
                                            mfem::ParFiniteElementSpace& space, std::optional<int> component)
{
  // translate vector ldofs to tdofs (discarding ldofs that are not owned by this rank)
  auto true_dofs = getTrueDofs(local_dofs, space);
  ess_bdr_.emplace_back(ess_bdr_coef, component, space, true_dofs);
  all_dofs_valid_ = false;
}

void BoundaryConditionManager::addEssential(const mfem::Array<int>& local_dofs, mfem::ParFiniteElementSpace& space,
                                            std::optional<int> component)
{
  auto true_dofs = getTrueDofs(local_dofs, space);
  ess_bdr_.emplace_back(component, space, true_dofs);
  all_dofs_valid_ = false;
}

void BoundaryConditionManager::registerPrescribedField(const FiniteElementState& prescribed_field,
                                                       const mfem::ParFiniteElementSpace& primal_space)
{
  SLIC_ERROR_IF(!sameFiniteElementSpace(prescribed_field.space(), primal_space),
                "Prescribed boundary-condition field and constrained field have incompatible spaces");
  prescribed_field_name_ = prescribed_field.name();
}

void BoundaryConditionManager::addEssentialByTrueDofs(const mfem::Array<int>& true_dofs,
                                                      std::shared_ptr<mfem::VectorCoefficient> ess_bdr_coef,
                                                      mfem::ParFiniteElementSpace& space)
{
  ess_bdr_.emplace_back(ess_bdr_coef, std::nullopt, space, true_dofs);
  all_dofs_valid_ = false;
}

void BoundaryConditionManager::applyBoundaryConditions(double time,
                                                       const std::shared_ptr<FiniteElementState>& prescribed_field,
                                                       mfem::Vector& field) const
{
  for (const auto& bc : ess_bdr_) {
    if (bc.hasCoefficient()) {
      bc.setDofs(field, time);
    }
  }

  for (const auto& bc : ess_bdr_) {
    if (!bc.hasCoefficient()) {
      SLIC_ERROR_IF(!prescribed_field, "A prescribed field is required for boundary conditions without coefficients");
      bc.setDofs(*prescribed_field, field);
    }
  }
}

void BoundaryConditionManager::updateAllDofs() const
{
  all_true_dofs_.DeleteAll();
  all_local_dofs_.DeleteAll();
  prescribed_field_true_dofs_.DeleteAll();
  has_prescribed_field_bcs_ = false;
  for (const auto& bc : ess_bdr_) {
    all_true_dofs_.Append(bc.getTrueDofList());
    all_local_dofs_.Append(bc.getLocalDofList());
    if (!bc.hasCoefficient()) {
      has_prescribed_field_bcs_ = true;
      prescribed_field_true_dofs_.Append(bc.getTrueDofList());
    }
  }
  all_true_dofs_.Sort();
  all_local_dofs_.Sort();
  prescribed_field_true_dofs_.Sort();
  all_true_dofs_.Unique();
  all_local_dofs_.Unique();
  prescribed_field_true_dofs_.Unique();
  all_dofs_valid_ = true;
}

}  // namespace smith
