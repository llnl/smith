// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "smith/physics/state/finite_element_dual.hpp"
#include "smith/physics/state/finite_element_state.hpp"
#include "smith/physics/weak_form.hpp"

namespace smith {

/** @brief A weak form whose downstream residual consumes one explicitly calculated field. */
class ExplicitlyComposedWeakForm final : public WeakForm {
 public:
  /** @brief Callbacks that calculate one derived field and its derivative actions. */
  class DerivedFieldCalculation {
   public:
    using Calculate = std::function<void(const TimeInfo&, ConstFieldPtr, const std::vector<ConstFieldPtr>&,
                                         const std::vector<ConstQuadratureFieldPtr>&, FieldPtr)>;

    using Jacobian = std::function<std::unique_ptr<mfem::HypreParMatrix>(
        const TimeInfo&, ConstFieldPtr, const std::vector<ConstFieldPtr>&, const std::vector<double>&,
        const std::vector<ConstQuadratureFieldPtr>&)>;

    using Jvp = std::function<void(
        const TimeInfo&, ConstFieldPtr, const std::vector<ConstFieldPtr>&, const std::vector<ConstQuadratureFieldPtr>&,
        ConstFieldPtr, const std::vector<ConstFieldPtr>&, const std::vector<ConstQuadratureFieldPtr>&, FieldPtr)>;

    using Vjp = std::function<void(const TimeInfo&, ConstFieldPtr, const std::vector<ConstFieldPtr>&,
                                   const std::vector<ConstQuadratureFieldPtr>&, ConstDualFieldPtr, DualFieldPtr,
                                   const std::vector<DualFieldPtr>&, const std::vector<QuadratureFieldPtr>&)>;

    /**
     * @brief Describe a derived-field calculation owned by an explicitly composed weak form.
     *
     * @param field_template copied into each weak-form evaluation before @p calculate runs
     * @param calculate overwrites the derived field value
     * @param jacobian returns the weighted derivative with respect to the incoming finite-element fields
     * @param jvp overwrites the derived-field tangent
     * @param vjp adds the transpose action to the incoming sensitivities
     */
    DerivedFieldCalculation(FiniteElementState field_template, Calculate calculate, Jacobian jacobian, Jvp jvp,
                            Vjp vjp);

   private:
    friend class ExplicitlyComposedWeakForm;

    FiniteElementState field_template_;
    Calculate calculate_;
    Jacobian jacobian_;
    Jvp jvp_;
    Vjp vjp_;
  };

  /**
   * @brief Compose an explicit derived field with a downstream weak form.
   *
   * The derived field is appended to @p primary_weak_form's finite-element inputs. The incoming fields remain the
   * public inputs of this weak form.
   */
  ExplicitlyComposedWeakForm(std::string name, std::shared_ptr<WeakForm> primary_weak_form,
                             DerivedFieldCalculation derived_field);

  std::unique_ptr<WeakFormEvaluation> evaluate(
      const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
      const std::vector<ConstQuadratureFieldPtr>& quad_fields = {}) const override;

  mfem::Vector residual(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
                        const std::vector<ConstQuadratureFieldPtr>& quad_fields = {}) const override;

  std::unique_ptr<mfem::HypreParMatrix> jacobian(
      const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
      const std::vector<double>& field_argument_tangents,
      const std::vector<ConstQuadratureFieldPtr>& quad_fields = {}) const override;

  void jvp(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
           const std::vector<ConstQuadratureFieldPtr>& quad_fields, ConstFieldPtr shape_tangent,
           const std::vector<ConstFieldPtr>& field_tangents, const std::vector<ConstQuadratureFieldPtr>& quad_tangents,
           DualFieldPtr residual_tangent) const override;

  void vjp(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
           const std::vector<ConstQuadratureFieldPtr>& quad_fields, ConstFieldPtr residual_seed,
           DualFieldPtr shape_sensitivity, const std::vector<DualFieldPtr>& field_sensitivities,
           const std::vector<QuadratureFieldPtr>& quad_sensitivities) const override;

 private:
  class Evaluation;

  std::shared_ptr<WeakForm> primary_weak_form_;
  DerivedFieldCalculation derived_field_;
};

}  // namespace smith
