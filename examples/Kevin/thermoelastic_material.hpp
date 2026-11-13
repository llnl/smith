// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file thermoelastic_material.hpp
 * @brief Thermoelastic material shared by the prescribed- and dynamic-temperature examples.
 */

#pragma once

#include <cmath>

#include "smith/smith_config.hpp"

#include "smith/numerics/functional/quadrature_data.hpp"
#include "smith/numerics/functional/tensor.hpp"
#include "smith/numerics/functional/tuple.hpp"
#include "smith/physics/common.hpp"

namespace smith::examples::kevin {

namespace detail {

/**
 * @brief Evaluate the first Piola stress for the thermotropic LCE model.
 *
 * All constitutive parameters are independent template arguments so this implementation can be used both with
 * constant material members and with differentiable finite-element parameter fields.
 */
template <typename GradientType, typename TemperatureType, typename YoungsModulusType, typename PoissonsRatioType,
          typename MaximumOrderType, typename TransitionTemperatureType, typename TransitionWidthType,
          typename CouplingType, typename ReferenceTemperatureType, typename ThermalExpansionType,
          typename ThermalReferenceTemperatureType, typename DirectorType, int dim>
SMITH_HOST_DEVICE auto lceFirstPiolaStress(
    const tensor<GradientType, dim, dim>& grad_u, const TemperatureType& temperature,
    const YoungsModulusType& youngs_modulus, const PoissonsRatioType& poissons_ratio,
    const MaximumOrderType& maximum_order_parameter, const TransitionTemperatureType& transition_temperature,
    const TransitionWidthType& transition_width, const CouplingType& coupling,
    const ReferenceTemperatureType& high_temperature_reference, const ThermalExpansionType& thermal_expansion,
    const ThermalReferenceTemperatureType& thermal_reference_temperature, const tensor<DirectorType, dim>& director)
{
  using std::exp;
  using std::pow;

  const auto order_parameter =
      maximum_order_parameter / (1.0 + exp(2.0 * (temperature - transition_temperature) / transition_width));
  const auto reference_order_parameter =
      maximum_order_parameter /
      (1.0 + exp(2.0 * (high_temperature_reference - transition_temperature) / transition_width));
  const auto anisotropy_ratio = (1.0 + 2.0 * coupling * order_parameter) / (1.0 - coupling * order_parameter);
  const auto reference_anisotropy_ratio =
      (1.0 + 2.0 * coupling * reference_order_parameter) / (1.0 - coupling * reference_order_parameter);
  const auto spontaneous_stretch = pow(anisotropy_ratio / reference_anisotropy_ratio, 1.0 / 3.0);

  constexpr auto I = Identity<dim>();
  const auto director_tensor = outer(director, director);
  const auto spontaneous_deformation =
      spontaneous_stretch * director_tensor + pow(spontaneous_stretch, -0.5) * (I - director_tensor);
  const auto inverse_spontaneous_deformation = inv(spontaneous_deformation);

  const auto bulk_modulus = youngs_modulus / (3.0 * (1.0 - 2.0 * poissons_ratio));
  const auto shear_modulus = youngs_modulus / (2.0 * (1.0 + poissons_ratio));
  const auto deformation_gradient = grad_u + I;
  const auto elastic_deformation_gradient = dot(deformation_gradient, inverse_spontaneous_deformation);
  const auto elastic_strain = 0.5 * (dot(transpose(elastic_deformation_gradient), elastic_deformation_gradient) - I);
  const auto second_piola_stress = 2.0 * shear_modulus * dev(elastic_strain) +
                                   bulk_modulus *
                                       (tr(elastic_strain) - static_cast<double>(dim) * thermal_expansion *
                                                                 (temperature - thermal_reference_temperature)) *
                                       I;
  return dot(dot(elastic_deformation_gradient, second_piola_stress), transpose(inverse_spontaneous_deformation));
}

}  // namespace detail

/**
 * @brief Green-Saint Venant thermoelastic material with Fourier heat conduction.
 *
 * The first call operator makes temperature an externally managed mechanics parameter. The second provides the
 * constitutive tuple required by a coupled thermal-mechanics system.
 */

template <int dim = 2>
struct ThermomechanicalLCE {
  using State = Empty;  ///< This material has no history variables.

  /**
   * @brief Evaluate stress when temperature is supplied as a finite-element parameter field.
   */
  template <typename GradUType, typename GradVType, typename TemperatureFieldType>
  auto operator()(const TimeInfo&, State&, const GradUType& grad_u, const GradVType&,
                  const TemperatureFieldType& temperature_field) const
  {
    return firstPiolaStress(grad_u, get<VALUE>(temperature_field));
  }

  /**
   * @brief Evaluate the stress, heat capacity, heat source, and heat flux for coupled thermo-mechanics.
   */
  template <typename GradUType, typename GradVType, typename TemperatureType, typename TemperatureGradientType>
  auto operator()(const TimeInfo&, State&, const GradUType& grad_u, const GradVType& grad_v,
                  const TemperatureType& temperature, const TemperatureGradientType& grad_temperature) const
  {
    auto stress = firstPiolaStress(grad_u, temperature);
    auto heat_source = 0.0 * tr(grad_v);
    auto heat_flux = -thermal_conductivity * grad_temperature;
    return tuple{stress, heat_capacity, heat_source, heat_flux};
  }

  double density = 1.0;                ///< Reference mass density.
  double youngs_modulus = 100.0;       ///< Young's modulus.
  double poissons_ratio = 0.45;        ///< Poisson's ratio.
  double heat_capacity = 10.0;         ///< Volumetric heat capacity.
  double thermal_expansion = 0.0e-3;   ///< Coefficient of thermal expansion.
  double reference_temperature = 0.0;  ///< Stress-free temperature.
  double thermal_conductivity = 0.25;  ///< Isotropic thermal conductivity.

  double Smax = 0.6;
  double Tni = 350.0;
  double DT = 10.0;
  double alpha = 0.4;
  double T0 = 500.0;  ///< High-temperature reference state.
  tensor<double, dim> normal = make_tensor<dim>([](int i) { return i == 0 ? 1.0 : 0.0; });  ///< LCE director.

 private:
  template <typename T, typename TemperatureType>
  auto firstPiolaStress(const tensor<T, dim, dim>& grad_u, const TemperatureType& temperature) const
  {
    return detail::lceFirstPiolaStress(grad_u, temperature, youngs_modulus, poissons_ratio, Smax, Tni, DT, alpha, T0,
                                       thermal_expansion, reference_temperature, normal);
  }
};

/**
 * @brief Thermotropic LCE with an in-plane director prescribed by an angle field.
 *
 * The director is obtained by rotating the x axis about the z axis through the supplied angle.
 */
template <int dim = 3>
struct RotatingDirectorThermomechanicalLCE {
  static_assert(dim == 3, "The rotating-director material requires three spatial dimensions.");

  using State = Empty;  ///< This material has no history variables.

  /**
   * @brief Evaluate stress using finite-element temperature and director-angle parameter fields.
   */
  template <typename GradUType, typename GradVType, typename TemperatureFieldType, typename DirectorAngleFieldType>
  auto operator()(const TimeInfo&, State&, const GradUType& grad_u, const GradVType&,
                  const TemperatureFieldType& temperature_field,
                  const DirectorAngleFieldType& director_angle_field) const
  {
    using std::cos;
    using std::sin;

    const auto director_angle = get<VALUE>(director_angle_field);
    const auto director = make_tensor<dim>([&](int i) {
      return i == 0 ? cos(director_angle) : (i == 1 ? sin(director_angle) : 0.0 * director_angle);
    });
    return detail::lceFirstPiolaStress(grad_u, get<VALUE>(temperature_field), youngs_modulus, poissons_ratio, Smax,
                                       Tni, DT, alpha, T0, thermal_expansion, reference_temperature, director);
  }

  double density = 1.0;                ///< Reference mass density.
  double youngs_modulus = 100.0;       ///< Young's modulus.
  double poissons_ratio = 0.25;        ///< Poisson's ratio.
  double thermal_expansion = 0.0e-3;   ///< Coefficient of thermal expansion.
  double reference_temperature = 0.0;  ///< Stress-free temperature.
  double Smax = 0.6;                   ///< Maximum nematic order parameter.
  double Tni = 350.0;                  ///< Nematic-isotropic transition temperature.
  double DT = 10.0;                    ///< Transition width.
  double alpha = 0.4;                  ///< Order-to-deformation coupling.
  double T0 = 500.0;                   ///< High-temperature reference state.
};

/**
 * @brief Thermotropic LCE whose seven constitutive parameters are supplied as differentiable fields.
 *
 * The arguments after the displacement gradient are, in order, temperature, Young's modulus, Poisson's ratio,
 * maximum order parameter, transition temperature, transition width, order coupling, and high-temperature reference.
 */
template <int dim = 3>
struct ParameterizedThermomechanicalLCE {
  using State = Empty;  ///< This material has no history variables.

  template <typename GradientType, typename TemperatureFieldType, typename YoungsModulusFieldType,
            typename PoissonsRatioFieldType, typename MaximumOrderFieldType, typename TransitionTemperatureFieldType,
            typename TransitionWidthFieldType, typename CouplingFieldType, typename ReferenceTemperatureFieldType>
  SMITH_HOST_DEVICE auto operator()(State&, const tensor<GradientType, dim, dim>& grad_u,
                                    const TemperatureFieldType& temperature_field,
                                    const YoungsModulusFieldType& youngs_modulus_field,
                                    const PoissonsRatioFieldType& poissons_ratio_field,
                                    const MaximumOrderFieldType& maximum_order_field,
                                    const TransitionTemperatureFieldType& transition_temperature_field,
                                    const TransitionWidthFieldType& transition_width_field,
                                    const CouplingFieldType& coupling_field,
                                    const ReferenceTemperatureFieldType& reference_temperature_field) const
  {
    return detail::lceFirstPiolaStress(
        grad_u, get<VALUE>(temperature_field), get<VALUE>(youngs_modulus_field), get<VALUE>(poissons_ratio_field),
        get<VALUE>(maximum_order_field), get<VALUE>(transition_temperature_field), get<VALUE>(transition_width_field),
        get<VALUE>(coupling_field), get<VALUE>(reference_temperature_field), 0.0, 0.0, director);
  }

  double density = 1.0;  ///< Reference mass density.
  tensor<double, dim> director = make_tensor<dim>([](int i) { return i == 0 ? 1.0 : 0.0; });  ///< LCE director.
};

struct ThermoelasticMaterial {
  using State = Empty;  ///< This material has no history variables.

  /**
   * @brief Evaluate stress when temperature is supplied as a finite-element parameter field.
   */
  template <typename GradUType, typename GradVType, typename TemperatureFieldType>
  auto operator()(const TimeInfo&, State&, const GradUType& grad_u, const GradVType&,
                  const TemperatureFieldType& temperature_field) const
  {
    return firstPiolaStress(grad_u, get<VALUE>(temperature_field));
  }

  /**
   * @brief Evaluate the stress, heat capacity, heat source, and heat flux for coupled thermo-mechanics.
   */
  template <typename GradUType, typename GradVType, typename TemperatureType, typename TemperatureGradientType>
  auto operator()(const TimeInfo&, State&, const GradUType& grad_u, const GradVType& grad_v,
                  const TemperatureType& temperature, const TemperatureGradientType& grad_temperature) const
  {
    auto stress = firstPiolaStress(grad_u, temperature);
    auto heat_source = 0.0 * tr(grad_v);
    auto heat_flux = -thermal_conductivity * grad_temperature;
    return tuple{stress, heat_capacity, heat_source, heat_flux};
  }

  double density = 1.0;                ///< Reference mass density.
  double youngs_modulus = 100.0;       ///< Young's modulus.
  double poissons_ratio = 0.25;        ///< Poisson's ratio.
  double heat_capacity = 10.0;         ///< Volumetric heat capacity.
  double thermal_expansion = 1.0e-3;   ///< Coefficient of thermal expansion.
  double reference_temperature = 0.0;  ///< Stress-free temperature.
  double thermal_conductivity = 0.25;  ///< Isotropic thermal conductivity.

 private:
  template <typename T, typename TemperatureType, int dim>
  auto firstPiolaStress(const tensor<T, dim, dim>& grad_u, const TemperatureType& temperature) const
  {
    const double bulk_modulus = youngs_modulus / (3.0 * (1.0 - 2.0 * poissons_ratio));
    const double shear_modulus = youngs_modulus / (2.0 * (1.0 + poissons_ratio));
    static constexpr auto I = Identity<dim>();

    const auto F = grad_u + I;
    const auto strain = 0.5 * (grad_u + transpose(grad_u) + dot(transpose(grad_u), grad_u));
    const auto second_piola =
        2.0 * shear_modulus * dev(strain) +
        bulk_modulus *
            (tr(strain) - static_cast<double>(dim) * thermal_expansion * (temperature - reference_temperature)) * I;
    return dot(F, second_piola);
  }
};

}  // namespace smith::examples::kevin
