// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

#include "smith/physics/weak_form.hpp"

#include "mfem.hpp"

namespace smith {
namespace {

class LegacyWeakFormEvaluation final : public WeakFormEvaluation {
 public:
  LegacyWeakFormEvaluation(const WeakForm& weak_form, const TimeInfo& time_info, ConstFieldPtr shape_disp,
                           const std::vector<ConstFieldPtr>& fields,
                           const std::vector<ConstQuadratureFieldPtr>& quadrature_fields)
      : weak_form_(weak_form),
        time_info_(time_info),
        shape_disp_(shape_disp),
        fields_(fields),
        quadrature_fields_(quadrature_fields),
        residual_(weak_form.residual(time_info, shape_disp, fields, quadrature_fields))
  {
  }

  const mfem::Vector& residual() const override { return residual_; }

  std::unique_ptr<mfem::HypreParMatrix> jacobian(const std::vector<double>& field_weights) const override
  {
    return weak_form_.jacobian(time_info_, shape_disp_, fields_, field_weights, quadrature_fields_);
  }

  void jvp(ConstFieldPtr shape_tangent, const std::vector<ConstFieldPtr>& field_tangents,
           const std::vector<ConstQuadratureFieldPtr>& quadrature_tangents,
           DualFieldPtr residual_tangent) const override
  {
    weak_form_.jvp(time_info_, shape_disp_, fields_, quadrature_fields_, shape_tangent, field_tangents,
                   quadrature_tangents, residual_tangent);
  }

  void vjp(ConstFieldPtr residual_seed, DualFieldPtr shape_sensitivity,
           const std::vector<DualFieldPtr>& field_sensitivities,
           const std::vector<QuadratureFieldPtr>& quadrature_sensitivities) const override
  {
    weak_form_.vjp(time_info_, shape_disp_, fields_, quadrature_fields_, residual_seed, shape_sensitivity,
                   field_sensitivities, quadrature_sensitivities);
  }

 private:
  const WeakForm& weak_form_;
  TimeInfo time_info_;
  ConstFieldPtr shape_disp_;
  std::vector<ConstFieldPtr> fields_;
  std::vector<ConstQuadratureFieldPtr> quadrature_fields_;
  mfem::Vector residual_;
};

}  // namespace

std::unique_ptr<WeakFormEvaluation> WeakForm::evaluate(const TimeInfo& time_info, ConstFieldPtr shape_disp,
                                                       const std::vector<ConstFieldPtr>& fields,
                                                       const std::vector<ConstQuadratureFieldPtr>& quad_fields) const
{
  return std::make_unique<LegacyWeakFormEvaluation>(*this, time_info, shape_disp, fields, quad_fields);
}

}  // namespace smith
