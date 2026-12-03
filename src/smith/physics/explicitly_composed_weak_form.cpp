// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#include "smith/physics/explicitly_composed_weak_form.hpp"

#include <stdexcept>
#include <utility>

#include "mfem.hpp"

namespace smith {
namespace {

std::vector<ConstFieldPtr> appendField(const std::vector<ConstFieldPtr>& fields, ConstFieldPtr appended_field)
{
  auto appended_fields = fields;
  appended_fields.push_back(appended_field);
  return appended_fields;
}

std::vector<ConstFieldPtr> appendField(const std::vector<ConstFieldPtr>& fields,
                                       const FiniteElementState& appended_field)
{
  return appendField(fields, &appended_field);
}

std::vector<DualFieldPtr> appendField(const std::vector<DualFieldPtr>& fields, DualFieldPtr appended_field)
{
  auto appended_fields = fields;
  appended_fields.push_back(appended_field);
  return appended_fields;
}

}  // namespace

class ExplicitlyComposedWeakForm::Evaluation final : public WeakFormEvaluation {
 public:
  Evaluation(const ExplicitlyComposedWeakForm& weak_form, const TimeInfo& time_info, ConstFieldPtr shape_disp,
             const std::vector<ConstFieldPtr>& fields, const std::vector<ConstQuadratureFieldPtr>& quadrature_fields)
      : weak_form_(weak_form),
        time_info_(time_info),
        shape_disp_(shape_disp),
        fields_(fields),
        quadrature_fields_(quadrature_fields),
        derived_field_(weak_form.derived_field_.field_template_)
  {
    weak_form_.derived_field_.calculate_(time_info_, shape_disp_, fields_, quadrature_fields_, &derived_field_);
    primary_evaluation_ = weak_form_.primary_weak_form_->evaluate(
        time_info_, shape_disp_, appendField(fields_, derived_field_), quadrature_fields_);
  }

  const mfem::Vector& residual() const override { return primary_evaluation_->residual(); }

  std::unique_ptr<mfem::HypreParMatrix> jacobian(const std::vector<double>& field_weights) const override
  {
    if (field_weights.size() != fields_.size()) {
      throw std::invalid_argument("ExplicitlyComposedWeakForm: Jacobian weight count must match input field count");
    }

    auto primary_weights = field_weights;
    primary_weights.push_back(0.0);
    auto direct_jacobian = primary_evaluation_->jacobian(primary_weights);

    auto derived_jacobian =
        weak_form_.derived_field_.jacobian_(time_info_, shape_disp_, fields_, field_weights, quadrature_fields_);
    if (!derived_jacobian) {
      return direct_jacobian;
    }

    std::vector<double> derived_field_weight(primary_weights.size(), 0.0);
    derived_field_weight.back() = 1.0;
    auto residual_derived_jacobian = primary_evaluation_->jacobian(derived_field_weight);
    if (!residual_derived_jacobian) {
      return direct_jacobian;
    }

    auto chain_jacobian = std::unique_ptr<mfem::HypreParMatrix>(
        mfem::ParMult(residual_derived_jacobian.get(), derived_jacobian.get(), true));
    if (!direct_jacobian) {
      return chain_jacobian;
    }

    return std::unique_ptr<mfem::HypreParMatrix>(mfem::Add(1.0, *direct_jacobian, 1.0, *chain_jacobian));
  }

  void jvp(ConstFieldPtr shape_tangent, const std::vector<ConstFieldPtr>& field_tangents,
           const std::vector<ConstQuadratureFieldPtr>& quadrature_tangents,
           DualFieldPtr residual_tangent) const override
  {
    if (field_tangents.size() != fields_.size()) {
      throw std::invalid_argument("ExplicitlyComposedWeakForm: JVP tangent count must match input field count");
    }

    FiniteElementState derived_tangent(derived_field_.space(), derived_field_.name() + "_tangent");
    derived_tangent = 0.0;
    weak_form_.derived_field_.jvp_(time_info_, shape_disp_, fields_, quadrature_fields_, shape_tangent, field_tangents,
                                   quadrature_tangents, &derived_tangent);
    primary_evaluation_->jvp(shape_tangent, appendField(field_tangents, derived_tangent), quadrature_tangents,
                             residual_tangent);
  }

  void vjp(ConstFieldPtr residual_seed, DualFieldPtr shape_sensitivity,
           const std::vector<DualFieldPtr>& field_sensitivities,
           const std::vector<QuadratureFieldPtr>& quadrature_sensitivities) const override
  {
    if (field_sensitivities.size() != fields_.size()) {
      throw std::invalid_argument("ExplicitlyComposedWeakForm: VJP sensitivity count must match input field count");
    }

    FiniteElementDual derived_sensitivity(derived_field_.space(), derived_field_.name() + "_sensitivity");
    derived_sensitivity = 0.0;
    primary_evaluation_->vjp(residual_seed, shape_sensitivity, appendField(field_sensitivities, &derived_sensitivity),
                             quadrature_sensitivities);
    weak_form_.derived_field_.vjp_(time_info_, shape_disp_, fields_, quadrature_fields_, &derived_sensitivity,
                                   shape_sensitivity, field_sensitivities, quadrature_sensitivities);
  }

 private:
  const ExplicitlyComposedWeakForm& weak_form_;
  TimeInfo time_info_;
  ConstFieldPtr shape_disp_;
  std::vector<ConstFieldPtr> fields_;
  std::vector<ConstQuadratureFieldPtr> quadrature_fields_;
  FiniteElementState derived_field_;
  std::unique_ptr<WeakFormEvaluation> primary_evaluation_;
};

ExplicitlyComposedWeakForm::DerivedFieldCalculation::DerivedFieldCalculation(FiniteElementState field_template,
                                                                             Calculate calculate, Jacobian jacobian,
                                                                             Jvp jvp, Vjp vjp)
    : field_template_(std::move(field_template)),
      calculate_(std::move(calculate)),
      jacobian_(std::move(jacobian)),
      jvp_(std::move(jvp)),
      vjp_(std::move(vjp))
{
  if (!calculate_ || !jacobian_ || !jvp_ || !vjp_) {
    throw std::invalid_argument("ExplicitlyComposedWeakForm: all derived-field callbacks are required");
  }
}

ExplicitlyComposedWeakForm::ExplicitlyComposedWeakForm(std::string name, std::shared_ptr<WeakForm> primary_weak_form,
                                                       DerivedFieldCalculation derived_field)
    : WeakForm(std::move(name)),
      primary_weak_form_(std::move(primary_weak_form)),
      derived_field_(std::move(derived_field))
{
  if (!primary_weak_form_) {
    throw std::invalid_argument("ExplicitlyComposedWeakForm: primary weak form is required");
  }
}

std::unique_ptr<WeakFormEvaluation> ExplicitlyComposedWeakForm::evaluate(
    const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
    const std::vector<ConstQuadratureFieldPtr>& quad_fields) const
{
  return std::make_unique<Evaluation>(*this, time_info, shape_disp, fields, quad_fields);
}

mfem::Vector ExplicitlyComposedWeakForm::residual(const TimeInfo& time_info, ConstFieldPtr shape_disp,
                                                  const std::vector<ConstFieldPtr>& fields,
                                                  const std::vector<ConstQuadratureFieldPtr>& quad_fields) const
{
  return evaluate(time_info, shape_disp, fields, quad_fields)->residual();
}

std::unique_ptr<mfem::HypreParMatrix> ExplicitlyComposedWeakForm::jacobian(
    const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
    const std::vector<double>& field_argument_tangents, const std::vector<ConstQuadratureFieldPtr>& quad_fields) const
{
  return evaluate(time_info, shape_disp, fields, quad_fields)->jacobian(field_argument_tangents);
}

void ExplicitlyComposedWeakForm::jvp(const TimeInfo& time_info, ConstFieldPtr shape_disp,
                                     const std::vector<ConstFieldPtr>& fields,
                                     const std::vector<ConstQuadratureFieldPtr>& quad_fields,
                                     ConstFieldPtr shape_tangent, const std::vector<ConstFieldPtr>& field_tangents,
                                     const std::vector<ConstQuadratureFieldPtr>& quad_tangents,
                                     DualFieldPtr residual_tangent) const
{
  evaluate(time_info, shape_disp, fields, quad_fields)
      ->jvp(shape_tangent, field_tangents, quad_tangents, residual_tangent);
}

void ExplicitlyComposedWeakForm::vjp(const TimeInfo& time_info, ConstFieldPtr shape_disp,
                                     const std::vector<ConstFieldPtr>& fields,
                                     const std::vector<ConstQuadratureFieldPtr>& quad_fields,
                                     ConstFieldPtr residual_seed, DualFieldPtr shape_sensitivity,
                                     const std::vector<DualFieldPtr>& field_sensitivities,
                                     const std::vector<QuadratureFieldPtr>& quad_sensitivities) const
{
  evaluate(time_info, shape_disp, fields, quad_fields)
      ->vjp(residual_seed, shape_sensitivity, field_sensitivities, quad_sensitivities);
}

}  // namespace smith
