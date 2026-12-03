// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file functional_weak_form.hpp
 *
 * @brief Implements the WeakForm interface using smith::ShapeAwareFunctional.
 * Allows for generic specification of body and boundary integrals
 */

#pragma once

#include "smith/physics/weak_form.hpp"
#include "smith/physics/mesh.hpp"
#include "smith/numerics/functional/shape_aware_functional.hpp"
#include "smith/physics/state/finite_element_state.hpp"
#include "smith/physics/state/finite_element_dual.hpp"

namespace smith {

template <int spatial_dim, typename OutputSpace, typename inputs = Parameters<>,
          typename input_indices = std::make_integer_sequence<int, inputs::n>>
class FunctionalWeakForm;

/**
 * @brief A nonlinear WeakForm class implemented using smith::Functional
 *
 * This uses Functional to compute fairly general residuals and tangent
 * stiffness matrices based on body and boundary weak form integrals.
 *
 */
template <int spatial_dim, typename OutputSpace, typename... InputSpaces, int... input_indices>
class FunctionalWeakForm<spatial_dim, OutputSpace, Parameters<InputSpaces...>,
                         std::integer_sequence<int, input_indices...>> : public WeakForm {
 private:
  class FunctionalWeakFormEvaluation;

 public:
  using SpacesT = std::vector<const mfem::ParFiniteElementSpace*>;  ///< typedef

  using ShapeDispSpace = H1<SHAPE_ORDER, spatial_dim>;  ///< typedef

  /**
   * @brief Construct a new FunctionalWeakForm object
   *
   * @param physics_name A name for the physics module instance
   * @param mesh The Smith mesh
   * @param output_mfem_space Test space
   * @param input_mfem_spaces Vector of finite element spaces which are arguments to the residual
   */
  FunctionalWeakForm(std::string physics_name, std::shared_ptr<Mesh> mesh,
                     const mfem::ParFiniteElementSpace& output_mfem_space, const SpacesT& input_mfem_spaces)
      : WeakForm(physics_name), mesh_(mesh)
  {
    std::array<const mfem::ParFiniteElementSpace*, sizeof...(InputSpaces)> trial_spaces;
    std::array<const mfem::ParFiniteElementSpace*, sizeof...(InputSpaces) + 1> vector_residual_trial_spaces{
        &output_mfem_space};

    SLIC_ERROR_ROOT_IF(
        sizeof...(InputSpaces) != input_mfem_spaces.size(),
        std::format("{} parameter spaces given in the template argument but {} input mfem spaces were supplied.",
                    sizeof...(InputSpaces), input_mfem_spaces.size()));

    // Validate output space
    validateSpace<OutputSpace>(output_mfem_space, "output");

    // Validate input spaces
    if constexpr (sizeof...(InputSpaces) > 0) {
      // Validate each input space using a helper
      validateInputSpaces<0>(input_mfem_spaces);

      for_constexpr<sizeof...(InputSpaces)>([&](auto i) { trial_spaces[i] = input_mfem_spaces[i]; });
      for_constexpr<sizeof...(InputSpaces)>(
          [&](auto i) { vector_residual_trial_spaces[i + 1] = input_mfem_spaces[i]; });
    }

    const auto& shape_disp_space = mesh->shapeDisplacementSpace();

    weak_form_ = std::make_unique<ShapeAwareFunctional<ShapeDispSpace, OutputSpace(InputSpaces...)>>(
        &shape_disp_space, &output_mfem_space, trial_spaces);

    v_dot_weak_form_residual_ =
        std::make_unique<ShapeAwareFunctional<ShapeDispSpace, double(OutputSpace, InputSpaces...)>>(
            &shape_disp_space, vector_residual_trial_spaces);
  }

  /**
   * @brief Add a body integral contribution to the residual
   *
   * @tparam BodyIntegralType The type of the body integral
   * @param body_name The name of the registered domain over which the body integrals are evaluated.
   * @param integrand A function describing the body force applied.  Our convention for the sign of the residual
   * vector is that it is expected to be a 'negative force', so the mass terms show up with a positive sign in the
   * residual.  This also ensures that the Jacobian of the residual is positive definite for most physics.  A body
   * integrand involving 'right hand side' contributions like a body load, should be supplied by the user with a
   * negative sign.
   * @pre integrand must be a object that can be called with the following arguments:
   *    1. `double t` the time
   *    2. `tuple{tensor<T,dim>, isoparametric derivative} X` the spatial coordinates for the quadrature point and the
   * coordinate's isoparametric derivative.
   *    3. `tuple{value, derivative}`, a variadic list of tuples, one for each input field.
   * @note The actual types of these arguments passed will be `double`, `tensor<double, ... >` or tuples thereof
   *    when doing direct evaluation. When differentiating with respect to one of the inputs, its stored
   *    values will change to `dual` numbers rather than `double`. (e.g. `tensor<double,3>` becomes `tensor<dual<...>,
   * 3>`)
   *
   */
  template <typename BodyIntegralType, int... all_params>
  void addBodyIntegralImpl(std::string body_name, BodyIntegralType integrand, std::integer_sequence<int, all_params...>)
  {
    weak_form_->AddDomainIntegral(
        Dimension<spatial_dim>{}, DependsOn<all_params...>{},
        [this, integrand](double /*time*/, auto X, auto... inputs) { return integrand(timeInfo(), X, inputs...); },
        mesh_->domain(body_name));

    v_dot_weak_form_residual_->AddDomainIntegral(
        Dimension<spatial_dim>{}, DependsOn<0, 1 + all_params...>{},
        [this, integrand](double /*time*/, auto X, auto V, auto... inputs) {
          auto orig_tuple = integrand(timeInfo(), X, inputs...);
          return smith::inner(get<VALUE>(V), get<VALUE>(orig_tuple)) +
                 smith::inner(get<DERIVATIVE>(V), get<DERIVATIVE>(orig_tuple));
        },
        mesh_->domain(body_name));
  }

  /// @brief Add a body integral depending only on selected input fields.
  template <int... active_parameters, typename BodyIntegralType>
  void addBodyIntegral(DependsOn<active_parameters...>, std::string body_name, BodyIntegralType integrand)
  {
    addBodyIntegralImpl(body_name, integrand, std::integer_sequence<int, active_parameters...>{});
  }

  /// @brief Add a body integral depending on all input fields to the weak form.
  template <typename BodyIntegralType>
  void addBodyIntegral(std::string body_name, BodyIntegralType integrand)
  {
    addBodyIntegralImpl(body_name, integrand, std::make_integer_sequence<int, sizeof...(InputSpaces)>{});
  }

  /**
   * @brief Add a body source (body load) to the weak form
   *
   * @tparam BodyLoadType The type of the body load function
   * @param body_name The name of the registered domain over which the body loads are applied.
   * @param load_function A function describing the body force applied.
   * @pre load_function must be a object that can be called with the following arguments:
   *    1. `double t` the time
   *    2. `tensor<T,dim> X` the spatial coordinates for the quadrature point.
   *    3. `value`, a variadic list of field values, one for each input field.
   *    The expected return is the value of the source at X.
   * @note The actual types of these arguments passed will be `double`, `tensor<double, ... >` or tuples thereof
   *    when doing direct evaluation. When differentiating with respect to one of the inputs, its stored
   *    values will change to `dual` numbers rather than `double`. (e.g. `tensor<double,3>` becomes `tensor<dual<...>,
   * 3>`)
   *
   */
  template <int... active_parameters, typename BodyLoadType>
  /// @param depends_on Indices of input fields passed to @p load_function.
  void addBodySource(DependsOn<active_parameters...> depends_on, std::string body_name, BodyLoadType load_function)
  {
    addBodyIntegral(depends_on, body_name, [load_function](const TimeInfo& t_info, auto X, auto... inputs) {
      return smith::tuple{-load_function(t_info, get<VALUE>(X), get<VALUE>(inputs)...), smith::zero{}};
    });
  }

  /// @brief Add a body source depending on all input fields.
  template <typename BodyLoadType>
  void addBodySource(std::string body_name, BodyLoadType load_function)
  {
    addBodyIntegral(body_name, [load_function](const TimeInfo& t_info, auto X, auto... inputs) {
      return smith::tuple{-load_function(t_info, get<VALUE>(X), get<VALUE>(inputs)...), smith::zero{}};
    });
  }

  /**
   * @brief Add a boundary integral term to the weak form
   *
   * @tparam BoundaryIntegrandType The type of the boundary integral function.
   * @param boundary_name The name of the registered domain over which the boundary integral is applied.
   * @param integrand A function describing the boundary integral term to include in the weak form.
   * Our convention for the sign of the residual
   * vector is that it is expected to be a 'negative force', so the mass terms show up with a positive sign in the
   * residual.  This also ensures that the Jacobian of the residual is positive definite for most physics.  A body
   * integrand involving 'right hand side' contributions like a body load, should be supplied by the user with a
   * negative sign.  Otherwise, the addBoundaryFlux method can be used.
   * @pre integrand must be a object that can be called with the following arguments:
   *    1. `double t` the time
   *    2. `tuple{tensor<T,dim>, surface isoparametric derivative} X` the spatial coordinates for the quadrature point
   *    3. `tuple{value, surface isoparametric derivative}`, a variadic list of tuples, one for each input field.
   * @note The actual types of these arguments passed will be `double`, `tensor<double, ... >` or tuples thereof
   *    when doing direct evaluation. When differentiating with respect to one of the inputs, its stored
   *    values will change to `dual` numbers rather than `double`. (e.g. `tensor<double,3>` becomes `tensor<dual<...>,
   * 3>`)
   *
   */
  template <typename BoundaryIntegrandType, int... all_params>
  void addBoundaryIntegralImpl(std::string boundary_name, BoundaryIntegrandType integrand,
                               std::integer_sequence<int, all_params...>)
  {
    weak_form_->AddBoundaryIntegral(
        Dimension<spatial_dim - 1>{}, DependsOn<all_params...>{},
        [this, integrand](double /*time*/, auto X, auto... params) { return integrand(timeInfo(), X, params...); },
        mesh_->domain(boundary_name));

    v_dot_weak_form_residual_->AddBoundaryIntegral(
        Dimension<spatial_dim - 1>{}, DependsOn<0, 1 + all_params...>{},
        [this, integrand](double /*time*/, auto X, auto V, auto... params) {
          auto orig_surface_flux = integrand(timeInfo(), X, params...);
          return smith::inner(get<VALUE>(V), orig_surface_flux);
        },
        mesh_->domain(boundary_name));
  }

  /// @brief Add a boundary integral depending only on selected input fields.
  template <int... active_parameters, typename BoundaryIntegrandType>
  void addBoundaryIntegral(DependsOn<active_parameters...>, std::string boundary_name, BoundaryIntegrandType integrand)
  {
    addBoundaryIntegralImpl(boundary_name, integrand, std::integer_sequence<int, active_parameters...>{});
  }

  /// @brief Add a boundary integral depending on all input fields to the weak form.
  template <typename BoundaryIntegrandType>
  void addBoundaryIntegral(std::string boundary_name, const BoundaryIntegrandType& integrand)
  {
    addBoundaryIntegralImpl(boundary_name, integrand, std::make_integer_sequence<int, sizeof...(InputSpaces)>{});
  }

  /**
   * @brief Add a interior boundary integral term to the weak form
   *
   * @tparam InteriorIntegrandType The type of the interior boundary integral function.
   * @param interior_name The name of the registered domain over which the interior boundary integral is applied.
   * @param integrand A function describing the interior boundary integral term to include in the weak form.
   * @pre integrand must be a object that can be called with the following arguments:
   *    1. `double t` the time
   *    2. `tuple{tensor<T,dim>, surface isoparametric derivative} X` the spatial coordinates for the quadrature point
   *    3. `tuple{value, surface isoparametric derivative}`, a variadic list of tuples, one for each input field.
   * @note The actual types of these arguments passed will be `double`, `tensor<double, ... >` or tuples thereof
   *    when doing direct evaluation. When differentiating with respect to one of the inputs, its stored
   *    values will change to `dual` numbers rather than `double`. (e.g. `tensor<double,3>` becomes `tensor<dual<...>,
   * 3>`)
   *
   */
  template <typename InteriorIntegrandType, int... all_params>
  void addInteriorBoundaryIntegralImpl(std::string interior_name, InteriorIntegrandType integrand,
                                       std::integer_sequence<int, all_params...>)
  {
    weak_form_->AddInteriorFaceIntegral(
        Dimension<spatial_dim - 1>{}, DependsOn<all_params...>{},
        [this, integrand](double /*time*/, auto X, auto... params) { return integrand(timeInfo(), X, params...); },
        mesh_->domain(interior_name));

    v_dot_weak_form_residual_->AddInteriorFaceIntegral(
        Dimension<spatial_dim - 1>{}, DependsOn<0, 1 + all_params...>{},
        [this, integrand](double /*time*/, auto X, auto V, auto... params) {
          auto [V1, V2] = V;
          auto orig_surface_flux = integrand(timeInfo(), X, params...);
          auto [flux_pos, flux_neg] = orig_surface_flux;
          return smith::inner(V1, flux_pos) + smith::inner(V2, flux_neg);
        },
        mesh_->domain(interior_name));
  }

  /// @brief Add an interior boundary integral depending only on selected input fields.
  template <int... active_parameters, typename InteriorIntegrandType>
  void addInteriorBoundaryIntegral(DependsOn<active_parameters...>, std::string interior_name,
                                   InteriorIntegrandType integrand)
  {
    addInteriorBoundaryIntegralImpl(interior_name, integrand, std::integer_sequence<int, active_parameters...>{});
  }

  /// @brief Add an interior boundary integral depending on all input fields to the weak form.
  template <typename InteriorIntegrandType>
  void addInteriorBoundaryIntegral(std::string interior_name, const InteriorIntegrandType& integrand)
  {
    addInteriorBoundaryIntegralImpl(interior_name, integrand,
                                    std::make_integer_sequence<int, sizeof...(InputSpaces)>{});
  }

  /**
   * @brief Add a boundary flux term to the weak form
   *
   * @tparam BoundaryFluxType The type of the traction load
   * @param boundary_name The name of the registered domain over which the boundary integral is applied.
   * @param flux_function A function describing the outward normal flux applied.
   * @pre flux_function must be a object that can be called with the following arguments:
   *    1. `double t` the time
   *    1. `tensor<T,dim> X` the spatial coordinates for the quadrature point
   *    3. `tensor<T,dim> n` the outward-facing unit normal for the quadrature point
   *    4. `value`, a variadic list of field values at quadrature points, one for each input field.
   *   The expected return is the value of the boundary flux oriented in the sense of the outward normal.
   * @note The actual types of these arguments passed will be `double`, `tensor<double, ... >` or tuples thereof
   *    when doing direct evaluation. When differentiating with respect to one of the inputs, its stored
   *    values will change to `dual` numbers rather than `double`. (e.g. `tensor<double,3>` becomes `tensor<dual<...>,
   * 3>`)
   *
   */
  template <int... active_parameters, typename BoundaryFluxType>
  /// @param depends_on Indices of input fields passed to @p flux_function.
  void addBoundaryFlux(DependsOn<active_parameters...> depends_on, std::string boundary_name,
                       BoundaryFluxType flux_function)
  {
    addBoundaryIntegral(depends_on, boundary_name, [flux_function](const TimeInfo& t_info, auto X, auto... inputs) {
      auto n = cross(get<DERIVATIVE>(X));
      return -flux_function(t_info, get<VALUE>(X), normalize(n), get<VALUE>(inputs)...);
    });
  }

  /// @brief Add a boundary flux depending on all input fields.
  template <typename BoundaryFluxType>
  void addBoundaryFlux(std::string boundary_name, BoundaryFluxType flux_function)
  {
    addBoundaryIntegral(boundary_name, [flux_function](const TimeInfo& t_info, auto X, auto... inputs) {
      auto n = cross(get<DERIVATIVE>(X));
      return -flux_function(t_info, get<VALUE>(X), normalize(n), get<VALUE>(inputs)...);
    });
  }

  /// @overload
  std::unique_ptr<WeakFormEvaluation> evaluate(
      const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
      const std::vector<ConstQuadratureFieldPtr>& quad_fields = {}) const override
  {
    validateFields(fields, "evaluate");
    return std::make_unique<FunctionalWeakFormEvaluation>(*this, time_info, shape_disp, fields, quad_fields);
  }

  /// @overload
  mfem::Vector residual(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
                        [[maybe_unused]] const std::vector<ConstQuadratureFieldPtr>& quad_fields = {}) const override
  {
    validateFields(fields, "residual");
    return computeResidual(time_info, shape_disp, fields);
  }

  /// @overload
  std::unique_ptr<mfem::HypreParMatrix> jacobian(
      const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
      const std::vector<double>& jacobian_weights,
      [[maybe_unused]] const std::vector<ConstQuadratureFieldPtr>& quad_fields = {}) const override
  {
    validateFields(fields, "jacobian");
    return computeJacobian(time_info, shape_disp, fields, jacobian_weights);
  }

  /// @overload
  void jvp(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
           [[maybe_unused]] const std::vector<ConstQuadratureFieldPtr>& quad_fields, ConstFieldPtr v_shape_disp,
           const std::vector<ConstFieldPtr>& v_fields,
           [[maybe_unused]] const std::vector<ConstQuadratureFieldPtr>& v_quad_fields,
           DualFieldPtr jvp_reaction) const override
  {
    validateFields(fields, "jvp");
    computeJvp(time_info, shape_disp, fields, v_shape_disp, v_fields, jvp_reaction);
  }

  /// @overload
  void vjp(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
           [[maybe_unused]] const std::vector<ConstQuadratureFieldPtr>& quad_fields, ConstFieldPtr v_field,
           DualFieldPtr vjp_shape_disp_sensitivity, const std::vector<DualFieldPtr>& vjp_sensitivities,
           [[maybe_unused]] const std::vector<QuadratureFieldPtr>& vjp_quad_field_sensitivities) const override
  {
    validateFields(fields, "vjp");
    computeVjp(time_info, shape_disp, fields, v_field, vjp_shape_disp_sensitivity, vjp_sensitivities);
  }

 protected:
  template <typename BodyIntegralType, int... all_params>
  /// @brief Forwards body integrand with dependency list covering all input parameters.
  void addBodyIntegralWithAllParams(std::string body_name, BodyIntegralType integrand,
                                    std::integer_sequence<int, all_params...>)
  {
    addBodyIntegralImpl(body_name, integrand, std::integer_sequence<int, all_params...>{});
  }

  template <typename BodyLoadType, int... all_params>
  /// @brief Forwards body source with dependency list covering all input parameters.
  void addBodySourceWithAllParams(std::string body_name, BodyLoadType load_function,
                                  std::integer_sequence<int, all_params...>)
  {
    (void)std::integer_sequence<int, all_params...>{};
    addBodySource(body_name, load_function);
  }

  template <typename BoundaryIntegrandType, int... all_params>
  /// @brief Forwards boundary integrand with dependency list covering all input parameters.
  void addBoundaryIntegralWithAllParams(std::string boundary_name, BoundaryIntegrandType integrand,
                                        std::integer_sequence<int, all_params...>)
  {
    addBoundaryIntegralImpl(boundary_name, integrand, std::integer_sequence<int, all_params...>{});
  }

  template <typename BoundaryFluxType, int... all_params>
  /// @brief Forwards boundary flux with dependency list covering all input parameters.
  void addBoundaryFluxWithAllParams(std::string boundary_name, BoundaryFluxType flux_function,
                                    std::integer_sequence<int, all_params...>)
  {
    (void)std::integer_sequence<int, all_params...>{};
    addBoundaryFlux(boundary_name, flux_function);
  }

  template <typename InteriorIntegrandType, int... all_params>
  /// @brief Forwards interior-boundary integrand with dependency list covering all input parameters.
  void addInteriorBoundaryIntegralWithAllParams(std::string interior_name, InteriorIntegrandType integrand,
                                                std::integer_sequence<int, all_params...>)
  {
    addInteriorBoundaryIntegralImpl(interior_name, integrand, std::integer_sequence<int, all_params...>{});
  }

  /// @brief Helper to validate input spaces recursively (for constructor)
  template <size_t I>
  void validateInputSpaces(const SpacesT& input_mfem_spaces) const
  {
    if constexpr (I < sizeof...(InputSpaces)) {
      using Space = typename std::tuple_element<I, std::tuple<InputSpaces...>>::type;
      validateSpace<Space>(*input_mfem_spaces[I], axom::fmt::format("input[{}]", I));
      validateInputSpaces<I + 1>(input_mfem_spaces);
    }
  }

  /// @brief Helper to validate fields passed to residual/jacobian/vjp/jvp
  template <size_t I>
  void validateFieldsRecursive(const std::vector<ConstFieldPtr>& fields, const std::string& method_name) const
  {
    if constexpr (I < sizeof...(InputSpaces)) {
      using Space = typename std::tuple_element<I, std::tuple<InputSpaces...>>::type;
      validateSpace<Space>(fields[I]->space(),
                           axom::fmt::format("{}(): field[{}] ('{}')", method_name, I, fields[I]->name()));
      validateFieldsRecursive<I + 1>(fields, method_name);
    }
  }

  /// @brief Validate that fields vector matches the templated input spaces
  void validateFields(const std::vector<ConstFieldPtr>& fields, const std::string& method_name) const
  {
    SLIC_ERROR_ROOT_IF(fields.size() != sizeof...(InputSpaces),
                       axom::fmt::format("{}(): fields.size()={} but weak form expects {} InputSpaces", method_name,
                                         fields.size(), sizeof...(InputSpaces)));

    if constexpr (sizeof...(InputSpaces) > 0) {
      validateFieldsRecursive<0>(fields, method_name);
    }
  }

  /// @brief Validate that an mfem space matches the template space parameters
  template <typename Space>
  static void validateSpace(const mfem::ParFiniteElementSpace& mfem_space, const std::string& space_name)
  {
    const auto* fec = mfem_space.FEColl();

    // Note: We check using the name string rather than dynamic_cast because MFEM
    // has multiple FECollection types that represent H1 and L2 spaces
    if constexpr (Space::family == Family::H1) {
      std::string fec_name = fec->Name();
      bool is_h1 =
          (fec_name.find("H1") != std::string::npos || fec_name.find("ND_") != std::string::npos ||  // Nedelec elements
           fec_name.find("Linear") != std::string::npos);
      SLIC_ERROR_ROOT_IF(!is_h1, axom::fmt::format("Space '{}': Template specifies H1 family but mfem space uses '{}'",
                                                   space_name, fec_name));
    } else if constexpr (Space::family == Family::L2) {
      std::string fec_name = fec->Name();
      bool is_l2 = (fec_name.find("L2") != std::string::npos || fec_name.find("DG") != std::string::npos ||
                    fec_name.find("Const") != std::string::npos);
      SLIC_ERROR_ROOT_IF(
          !is_l2, axom::fmt::format("Space '{}': Template specifies L2/DG family but mfem space uses '{}'", space_name,
                                    fec_name));
    }

    // Validate order
    SLIC_ERROR_ROOT_IF(fec->GetOrder() != Space::order,
                       axom::fmt::format("Space '{}': Template specifies order {} but mfem space has order {}",
                                         space_name, Space::order, fec->GetOrder()));

    // Validate vector dimension
    SLIC_ERROR_ROOT_IF(
        mfem_space.GetVDim() != Space::components,
        axom::fmt::format("Space '{}': Template specifies {} components but mfem space has {} components (VDim)",
                          space_name, Space::components, mfem_space.GetVDim()));
  }

  /// @brief Utility to get array of jacobian functions, one for each input field in fs
  template <int... i>
  auto jacobianFunctions(std::integer_sequence<int, i...>, double time, ConstFieldPtr shape_disp,
                         const std::vector<ConstFieldPtr>& fs) const
  {
    using JacFuncType = std::function<decltype((*weak_form_)(DifferentiateWRT<1>{}, time, *shape_disp, *fs[i]...))(
        double, ConstFieldPtr, const std::vector<ConstFieldPtr>&)>;
    return std::array<JacFuncType, sizeof...(i)>{
        [this](double _time, ConstFieldPtr _shape_disp, const std::vector<ConstFieldPtr>& _fs) {
          return (*weak_form_)(DifferentiateWRT<i + 1>{}, _time, *_shape_disp, *_fs[i]...);
        }...};
  }

  /// @brief Utility to get array of jvp functions, one for each input field in fs
  template <int... i>
  auto vectorJacobianFunctions(std::integer_sequence<int, i...>, double time, ConstFieldPtr shape_disp, ConstFieldPtr v,
                               const std::vector<ConstFieldPtr>& fs) const
  {
    using GradFuncType =
        std::function<decltype((*v_dot_weak_form_residual_)(DifferentiateWRT<1>{}, time, *shape_disp, *v, *fs[i]...))(
            double, ConstFieldPtr, ConstFieldPtr, const std::vector<ConstFieldPtr>&)>;
    return std::array<GradFuncType, sizeof...(i)>{
        [this](double _time, ConstFieldPtr _shape_disp, ConstFieldPtr _v, const std::vector<ConstFieldPtr>& _fs) {
          return (*v_dot_weak_form_residual_)(DifferentiateWRT<i + 2>{}, _time, *_shape_disp, *_v, *_fs[i]...);
        }...};
  }

  /// @brief Return active TimeInfo for WeakForm interface evaluations.
  const TimeInfo& timeInfo() const
  {
    SLIC_ERROR_IF(current_time_info_ == nullptr,
                  "FunctionalWeakForm integrands require evaluation through the WeakForm interface.");
    return *current_time_info_;
  }

  /// @brief Scoped setter for active TimeInfo during WeakForm interface evaluations.
  class SetCurrentTimeInfoRAII {
   public:
    /// @brief Set active TimeInfo pointer until this guard is destroyed.
    /// @param[in,out] current_time_info Active TimeInfo pointer to update.
    /// @param[in] time_info TimeInfo to expose through FunctionalWeakForm::timeInfo().
    SetCurrentTimeInfoRAII(const TimeInfo*& current_time_info, const TimeInfo& time_info)
        : current_time_info_(current_time_info)
    {
      current_time_info_ = &time_info;
    }

    /// @brief Clear active TimeInfo pointer.
    ~SetCurrentTimeInfoRAII() { current_time_info_ = nullptr; }

    /// @brief Disable copying.
    SetCurrentTimeInfoRAII(const SetCurrentTimeInfoRAII&) = delete;

    /// @brief Disable copy assignment.
    SetCurrentTimeInfoRAII& operator=(const SetCurrentTimeInfoRAII&) = delete;

   private:
    const TimeInfo*& current_time_info_;
  };

  /// @brief Active time information forwarded to integrands.
  mutable const TimeInfo* current_time_info_ = nullptr;

  /// @brief primary mesh
  std::shared_ptr<Mesh> mesh_;

  /// @brief functional residual evaluator, shape aware
  std::unique_ptr<ShapeAwareFunctional<ShapeDispSpace, OutputSpace(InputSpaces...)>> weak_form_;

  /// @brief functional residual times and arbitrary vector v (same space as residual) evaluator, shape aware
  std::unique_ptr<ShapeAwareFunctional<ShapeDispSpace, double(OutputSpace, InputSpaces...)>> v_dot_weak_form_residual_;

 private:
  class FunctionalWeakFormEvaluation final : public WeakFormEvaluation {
   public:
    FunctionalWeakFormEvaluation(const FunctionalWeakForm& weak_form, const TimeInfo& time_info,
                                 ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
                                 const std::vector<ConstQuadratureFieldPtr>& quadrature_fields)
        : weak_form_(weak_form),
          time_info_(time_info),
          shape_disp_(shape_disp),
          fields_(fields),
          quadrature_fields_(quadrature_fields),
          residual_(weak_form.computeResidual(time_info, shape_disp, fields))
    {
    }

    const mfem::Vector& residual() const override { return residual_; }

    std::unique_ptr<mfem::HypreParMatrix> jacobian(const std::vector<double>& field_weights) const override
    {
      return weak_form_.computeJacobian(time_info_, shape_disp_, fields_, field_weights);
    }

    void jvp(ConstFieldPtr shape_tangent, const std::vector<ConstFieldPtr>& field_tangents,
             [[maybe_unused]] const std::vector<ConstQuadratureFieldPtr>& quadrature_tangents,
             DualFieldPtr residual_tangent) const override
    {
      weak_form_.computeJvp(time_info_, shape_disp_, fields_, shape_tangent, field_tangents, residual_tangent);
    }

    void vjp(ConstFieldPtr residual_seed, DualFieldPtr shape_sensitivity,
             const std::vector<DualFieldPtr>& field_sensitivities,
             [[maybe_unused]] const std::vector<QuadratureFieldPtr>& quadrature_sensitivities) const override
    {
      weak_form_.computeVjp(time_info_, shape_disp_, fields_, residual_seed, shape_sensitivity, field_sensitivities);
    }

   private:
    const FunctionalWeakForm& weak_form_;
    TimeInfo time_info_;
    ConstFieldPtr shape_disp_;
    std::vector<ConstFieldPtr> fields_;
    // The WeakForm interface includes quadrature-field inputs even though FunctionalWeakForm cannot use them yet.
    [[maybe_unused]] std::vector<ConstQuadratureFieldPtr> quadrature_fields_;
    mfem::Vector residual_;
  };

  mfem::Vector computeResidual(const TimeInfo& time_info, ConstFieldPtr shape_disp,
                               const std::vector<ConstFieldPtr>& fields) const
  {
    SetCurrentTimeInfoRAII clear_current_time_info_on_exit(current_time_info_, time_info);
    auto residual = (*weak_form_)(time_info.time(), *shape_disp, *fields[input_indices]...);
    return residual;
  }

  std::unique_ptr<mfem::HypreParMatrix> computeJacobian(const TimeInfo& time_info, ConstFieldPtr shape_disp,
                                                        const std::vector<ConstFieldPtr>& fields,
                                                        const std::vector<double>& jacobian_weights) const
  {
    SetCurrentTimeInfoRAII clear_current_time_info_on_exit(current_time_info_, time_info);

    std::unique_ptr<mfem::HypreParMatrix> jacobian;

    auto addToJacobian = [&jacobian](double factor, std::unique_ptr<mfem::HypreParMatrix> contribution) {
      if (jacobian) {
        SLIC_ERROR_IF(jacobian->N() != contribution->N(),
                      "Multiple nonzero jacobian weights are being used on inconsistently sized input arguments.");
        SLIC_ERROR_IF(jacobian->M() != contribution->M(),
                      "Multiple nonzero jacobian weights are being used on inconsistently sized input arguments.");
        jacobian->Add(factor, *contribution);
      } else {
        jacobian = std::move(contribution);
        if (factor != 1.0) (*jacobian) *= factor;
      }
    };

    auto jacobian_functions = jacobianFunctions(std::make_integer_sequence<int, sizeof...(input_indices)>{},
                                                time_info.time(), shape_disp, fields);

    for (size_t input_col = 0; input_col < jacobian_weights.size(); ++input_col) {
      if (jacobian_weights[input_col] != 0.0) {
        auto derivative = smith::get<DERIVATIVE>(jacobian_functions[input_col](time_info.time(), shape_disp, fields));
        addToJacobian(jacobian_weights[input_col], assemble(derivative));
      }
    }

    return jacobian;
  }

  void computeJvp(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
                  ConstFieldPtr shape_tangent, const std::vector<ConstFieldPtr>& field_tangents,
                  DualFieldPtr residual_tangent) const
  {
    SLIC_ERROR_IF(field_tangents.size() != fields.size(),
                  "Invalid number of field sensitivities relative to the number of fields");

    SetCurrentTimeInfoRAII clear_current_time_info_on_exit(current_time_info_, time_info);

    auto jacobian_functions = jacobianFunctions(std::make_integer_sequence<int, sizeof...(input_indices)>{},
                                                time_info.time(), shape_disp, fields);

    *residual_tangent = 0.0;
    if (shape_tangent != nullptr) {
      // index 0 in DifferentiateWRT corresponds to shape field
      auto shape_derivative = smith::get<DERIVATIVE>(
          (*weak_form_)(DifferentiateWRT<0>{}, time_info.time(), *shape_disp, *fields[input_indices]...));
      shape_derivative.AddMult(*shape_tangent, *residual_tangent);
    }

    for (size_t input_col = 0; input_col < fields.size(); ++input_col) {
      if (field_tangents[input_col] != nullptr) {
        auto derivative = smith::get<DERIVATIVE>(jacobian_functions[input_col](time_info.time(), shape_disp, fields));
        derivative.AddMult(*field_tangents[input_col], *residual_tangent);
      }
    }
  }

  void computeVjp(const TimeInfo& time_info, ConstFieldPtr shape_disp, const std::vector<ConstFieldPtr>& fields,
                  ConstFieldPtr residual_seed, DualFieldPtr shape_sensitivity,
                  const std::vector<DualFieldPtr>& field_sensitivities) const
  {
    SLIC_ERROR_IF(field_sensitivities.size() != fields.size(),
                  "Invalid number of field sensitivities relative to the number of fields");

    SetCurrentTimeInfoRAII clear_current_time_info_on_exit(current_time_info_, time_info);

    auto vector_jacobian_functions =
        vectorJacobianFunctions(std::make_integer_sequence<int, sizeof...(input_indices)>{}, time_info.time(),
                                shape_disp, residual_seed, fields);
    {
      auto shape_vjp = smith::get<DERIVATIVE>((*v_dot_weak_form_residual_)(
          DifferentiateWRT<0>{}, time_info.time(), *shape_disp, *residual_seed, *fields[input_indices]...));
      auto shape_vjp_vector = assemble(shape_vjp);
      *shape_sensitivity += *shape_vjp_vector;
    }

    for (size_t input_col = 0; input_col < fields.size(); ++input_col) {
      if (field_sensitivities[input_col] != nullptr) {
        auto vector_jacobian = smith::get<DERIVATIVE>(
            vector_jacobian_functions[input_col](time_info.time(), shape_disp, residual_seed, fields));
        auto vector_jacobian_mfem_vector = assemble(vector_jacobian);
        *field_sensitivities[input_col] += *vector_jacobian_mfem_vector;
      }
    }
  }
};

/// @brief Helper function to construct vector of spaces from an existing vector of FiniteElementState.
/// @param states vector of FiniteElementState
inline std::vector<const mfem::ParFiniteElementSpace*> getSpaces(const std::vector<smith::FiniteElementState>& states)
{
  std::vector<const mfem::ParFiniteElementSpace*> spaces;
  for (auto& f : states) {
    spaces.push_back(&f.space());
  }
  return spaces;
}

}  // namespace smith
