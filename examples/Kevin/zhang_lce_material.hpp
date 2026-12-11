/**
 * @file zhang_lce_material.hpp
 * @brief Li and Zhang (2023) LCE energy and first Piola stress, with a temperature-driven adapter.
 */

#pragma once

#include "smith/smith_config.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

#include "smith/numerics/functional/quadrature_data.hpp"
#include "smith/numerics/functional/tensor.hpp"
#include "smith/numerics/functional/tuple.hpp"
#include "smith/physics/common.hpp"

namespace smith::examples::kevin {

struct LiquidCrystalElastomerZhang {
  using State = Empty;
  static constexpr int dim = 3;

  LiquidCrystalElastomerZhang(double rho, double shear_mod, double initial_order_param, double omega_param,
                              double bulk_mod)
      : density(rho),
        shear_mod_(shear_mod),
        initial_order_param_(initial_order_param),
        omega_param_(omega_param),
        bulk_mod_(bulk_mod)
  {
    if (!std::isfinite(density) || density <= 0.0 || !std::isfinite(shear_mod_) || shear_mod_ <= 0.0 ||
        !std::isfinite(omega_param_) || omega_param_ <= 0.0 || !std::isfinite(bulk_mod_) || bulk_mod_ <= 0.0) {
      throw std::invalid_argument(
          "Zhang LCE density, shear modulus, omega, and bulk modulus must be finite and positive.");
    }
    if (!std::isfinite(initial_order_param_) || initial_order_param_ <= 0.0 || initial_order_param_ >= 1.0) {
      throw std::invalid_argument(
          "Zhang LCE initial order parameter must be finite and strictly between zero and one.");
    }
  }

  template <typename GradientType, typename OrderParameterType, typename GammaType, typename EtaType>
  SMITH_HOST_DEVICE auto operator()(State&, const tensor<GradientType, dim, dim>& displacement_gradient,
                                    const OrderParameterType& order_parameter_field, const GammaType& gamma_field,
                                    const EtaType& eta_field) const
  {
    using std::cos;
    using std::log;
    using std::pow;
    using std::sin;

    const auto gamma = get<0>(gamma_field);
    const auto eta = get<0>(eta_field);
    const tensor normal{{cos(gamma) * cos(eta), sin(gamma) * cos(eta), 0.0 * gamma + sin(eta)}};
    const auto order_parameter = get<0>(order_parameter_field);
    const auto isotropic_factor = (1.0 - initial_order_param_) / (1.0 - order_parameter);
    const auto director_factor = 3.0 * initial_order_param_ / (1.0 + 2.0 * order_parameter) - omega_param_;
    const auto coupling_factor =
        3.0 * order_parameter * isotropic_factor / (1.0 + 2.0 * order_parameter) - omega_param_;

    const auto identity = Identity<dim>();
    const auto deformation_gradient = displacement_gradient + identity;
    const auto jacobian = det(deformation_gradient);
    const auto isochoric_scale = pow(jacobian, -2.0 / 3.0);
    const auto isochoric_strain = isochoric_scale * dot(transpose(deformation_gradient), deformation_gradient);
    const auto strain_normal = dot(isochoric_strain, normal);
    const auto director_strain = dot(normal, strain_normal);
    const auto director_tensor = outer(normal, normal);
    const auto energy_gradient = 0.5 * shear_mod_ *
                                 (isotropic_factor * identity + director_factor * director_tensor -
                                  coupling_factor / director_strain *
                                      (outer(normal, strain_normal) + outer(strain_normal, normal) -
                                       dot(strain_normal, strain_normal) / director_strain * director_tensor));

    return 2.0 * isochoric_scale * dot(deformation_gradient, energy_gradient) +
           (bulk_mod_ * log(jacobian) - (2.0 / 3.0) * double_dot(energy_gradient, isochoric_strain)) *
               transpose(inv(deformation_gradient));
  }

  template <typename GradientType, typename OrderParameterType, typename GammaType, typename EtaType>
  SMITH_HOST_DEVICE auto calculateStrainEnergy(const State&,
                                               const tensor<GradientType, dim, dim>& displacement_gradient,
                                               const OrderParameterType& order_parameter_field,
                                               const GammaType& gamma_field, const EtaType& eta_field) const
  {
    using std::cos;
    using std::log;
    using std::pow;
    using std::sin;

    const auto gamma = get<0>(gamma_field);
    const auto eta = get<0>(eta_field);
    const tensor normal{{cos(gamma) * cos(eta), sin(gamma) * cos(eta), 0.0 * gamma + sin(eta)}};
    const auto order_parameter = get<0>(order_parameter_field);
    const auto isotropic_factor = (1.0 - initial_order_param_) / (1.0 - order_parameter);
    const auto director_factor = 3.0 * initial_order_param_ / (1.0 + 2.0 * order_parameter) - omega_param_;
    const auto coupling_factor =
        3.0 * order_parameter * isotropic_factor / (1.0 + 2.0 * order_parameter) - omega_param_;

    const auto deformation_gradient = displacement_gradient + Identity<dim>();
    const auto jacobian = det(deformation_gradient);
    const auto isochoric_strain =
        pow(jacobian, -2.0 / 3.0) * dot(transpose(deformation_gradient), deformation_gradient);
    const auto strain_normal = dot(isochoric_strain, normal);
    const auto director_strain = dot(normal, strain_normal);
    const auto log_jacobian = log(jacobian);

    return 0.5 * shear_mod_ *
               (isotropic_factor * tr(isochoric_strain) + director_factor * director_strain -
                coupling_factor * dot(strain_normal, strain_normal) / director_strain) +
           0.5 * bulk_mod_ * log_jacobian * log_jacobian;
  }

  double density;
  double shear_mod_;
  double initial_order_param_;
  double omega_param_;
  double bulk_mod_;
};

struct ThermomechanicalZhangLCE : LiquidCrystalElastomerZhang {
  template <typename TemperatureType>
  SMITH_HOST_DEVICE static auto orderParameter(const TemperatureType& temperature)
  {
    using std::exp;
    return 0.6 / (1.0 + exp(2.0 * (temperature - 350.0) / 10.0));
  }

  explicit ThermomechanicalZhangLCE(double reference_temperature = 300.0, int director_axis = 2)
      : LiquidCrystalElastomerZhang(1.0, 100.0 / (2.0 * (1.0 + 0.45)), orderParameter(reference_temperature), 0.4,
                                    100.0 / (3.0 * (1.0 - 2.0 * 0.45))),
        gamma_(director_axis == 1 ? std::numbers::pi / 2.0 : 0.0),
        eta_(director_axis == 2 ? std::numbers::pi / 2.0 : 0.0)
  {
    if (!std::isfinite(reference_temperature) || reference_temperature <= 0.0 || director_axis < 0 ||
        director_axis >= dim) {
      throw std::invalid_argument(
          "Zhang LCE requires a finite positive reference temperature and director axis 0, 1, or 2.");
    }
  }

  template <typename GradientType, typename VelocityGradientType, typename TemperatureFieldType>
  SMITH_HOST_DEVICE auto operator()(const TimeInfo&, State& state, const GradientType& displacement_gradient,
                                    const VelocityGradientType&, const TemperatureFieldType& temperature_field) const
  {
    return LiquidCrystalElastomerZhang::operator()(state, displacement_gradient,
                                                   tuple{orderParameter(get<0>(temperature_field)), zero{}},
                                                   tuple{gamma_, zero{}}, tuple{eta_, zero{}});
  }

 private:
  double gamma_;
  double eta_;
};

}  // namespace smith::examples::kevin
