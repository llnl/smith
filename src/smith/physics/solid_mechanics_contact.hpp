// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file solid_mechanics_contact.hpp
 *
 * @brief An object containing the solver for total Lagrangian finite deformation solid mechanics with contact
 */

#pragma once

#include <charconv>
#include <memory>
#include <optional>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <vector>

#include "smith/physics/solid_mechanics.hpp"
#include "smith/physics/contact/contact_data.hpp"

#ifdef SMITH_USE_TRIBOL
#include "tribol/interface/mfem_tribol.hpp"
#endif

namespace smith {

template <int order, int dim, typename parameters = Parameters<>,
          typename parameter_indices = std::make_integer_sequence<int, parameters::n>>
class SolidMechanicsContact;

/**
 * @brief The nonlinear solid with contact solver class
 *
 * The nonlinear total Lagrangian quasi-static with contact solver object. This uses Functional to compute
 * the tangent stiffness matrices.
 *
 * @tparam order The order of the discretization of the displacement field
 * @tparam dim The spatial dimension of the mesh
 */
template <int order, int dim, typename... parameter_space, int... parameter_indices>
class SolidMechanicsContact<order, dim, Parameters<parameter_space...>,
                            std::integer_sequence<int, parameter_indices...>>
    : public SolidMechanics<order, dim, Parameters<parameter_space...>,
                            std::integer_sequence<int, parameter_indices...>> {
  using SolidMechanicsBase =
      SolidMechanics<order, dim, Parameters<parameter_space...>, std::integer_sequence<int, parameter_indices...>>;

 public:
  /**
   * @brief Construct a new SolidMechanicsContact object
   *
   * @param nonlinear_opts The nonlinear solver options for solving the nonlinear residual equations
   * @param lin_opts The linear solver options for solving the linearized Jacobian equations
   * @param timestepping_opts The timestepping options for the solid mechanics time evolution operator
   * @param physics_name A name for the physics module instance
   * @param smith_mesh Smith mesh for physics
   * @param parameter_names A vector of the names of the requested parameter fields
   * @param cycle The simulation cycle (i.e. timestep iteration) to intialize the physics module to
   * @param time The simulation time to initialize the physics module to
   * @param checkpoint_to_disk Flag to save the transient states on disk instead of memory for transient adjoint solver
   * @param use_warm_start Flag to turn on or off the displacement warm start predictor which helps robustness for
   * large deformation problems
   */
  SolidMechanicsContact(const NonlinearSolverOptions nonlinear_opts, const LinearSolverOptions lin_opts,
                        const smith::TimesteppingOptions timestepping_opts, const std::string& physics_name,
                        std::shared_ptr<smith::Mesh> smith_mesh, std::vector<std::string> parameter_names = {},
                        int cycle = 0, double time = 0.0, bool checkpoint_to_disk = false, bool use_warm_start = true)
      : SolidMechanicsContact(std::make_unique<EquationSolver>(nonlinear_opts, lin_opts, smith_mesh->getComm()),
                              timestepping_opts, physics_name, smith_mesh, parameter_names, cycle, time,
                              checkpoint_to_disk, use_warm_start)
  {
  }

  /**
   * @brief Construct a new SolidMechanicsContact object
   *
   * @param solver The nonlinear equation solver for the implicit solid mechanics equations
   * @param timestepping_opts The timestepping options for the solid mechanics time evolution operator
   * @param physics_name A name for the physics module instance
   * @param smith_mesh Smith mesh for physics
   * @param parameter_names A vector of the names of the requested parameter fields
   * @param cycle The simulation cycle (i.e. timestep iteration) to intialize the physics module to
   * @param time The simulation time to initialize the physics module to
   * @param checkpoint_to_disk Flag to save the transient states on disk instead of memory for transient adjoint solver
   * @param use_warm_start Flag to turn on or off the displacement warm start predictor which helps robustness for
   * large deformation problems
   */
  SolidMechanicsContact(std::unique_ptr<smith::EquationSolver> solver,
                        const smith::TimesteppingOptions timestepping_opts, const std::string& physics_name,
                        std::shared_ptr<smith::Mesh> smith_mesh, std::vector<std::string> parameter_names = {},
                        int cycle = 0, double time = 0.0, bool checkpoint_to_disk = false, bool use_warm_start = true)
      : SolidMechanicsBase(std::move(solver), timestepping_opts, physics_name, smith_mesh, parameter_names, cycle, time,
                           checkpoint_to_disk, use_warm_start),
        contact_(BasePhysics::mfemParMesh())
  {
  }

  /**
   * @brief Construct a new Nonlinear SolidMechanicsContact Solver object
   *
   * @param[in] input_options The solver information parsed from the input file
   * @param[in] physics_name A name for the physics module instance
   * @param smith_mesh Smith mesh for physics
   * @param[in] cycle The simulation cycle (i.e. timestep iteration) to intialize the physics module to
   * @param[in] time The simulation time to initialize the physics module to
   */
  SolidMechanicsContact(const SolidMechanicsInputOptions& input_options, const std::string& physics_name,
                        std::shared_ptr<smith::Mesh> smith_mesh, int cycle = 0, double time = 0.0)
      : SolidMechanicsBase(input_options, physics_name, smith_mesh, cycle, time), contact_(BasePhysics::mfemParMesh())
  {
  }

  /// @overload
  void resetStates(int cycle = 0, double time = 0.0) override
  {
    SolidMechanicsBase::resetStates(cycle, time);
    for (auto& [_, force] : contact_interaction_forces_) {
      if (force) {
        *force = 0.0;
      }
    }
    for (auto& [_, force_adjoint_bc] : contact_interaction_force_adjoint_bcs_) {
      if (force_adjoint_bc) {
        *force_adjoint_bc = 0.0;
      }
    }
    for (auto& [_, pressure] : contact_interaction_pressures_) {
      *pressure = 0.0;
    }
    contact_.reset();
    double dt = 0.0;
    mfem::Vector p(contact_.numPressureDofs());
    p = 0.0;
    contact_.updateForcesAndJacobian(cycle, time, dt, BasePhysics::shapeDisplacement(), displacement_, p);
    updateContactOutputs();
  }

  /// @brief Build the quasi-static operator corresponding to the total Lagrangian formulation
  std::unique_ptr<mfem_ext::StdFunctionOperator> buildQuasistaticOperator() override
  {
    auto residual_fn = [this](const mfem::Vector& u, mfem::Vector& r) {
      const mfem::Vector u_blk(const_cast<mfem::Vector&>(u), 0, displacement_.Size());
      const mfem::Vector res = (*residual_)(time_, BasePhysics::shapeDisplacement(), u_blk, acceleration_,
                                            *parameters_[parameter_indices].state...);

      // NOTE this copy is required as the sundials solvers do not allow move assignments because of their memory
      // tracking strategy
      // See https://github.com/mfem/mfem/issues/3531
      mfem::Vector r_blk(r, 0, displacement_.Size());
      r_blk = res;

      contact_.residualFunction(BasePhysics::shapeDisplacement(), u, r);
      r_blk.SetSubVector(bcs_.allEssentialTrueDofs(), 0.0);
    };
    // This if-block below breaks up building the Jacobian operator depending if there is Lagrange multiplier
    // enforcement or not
    if (contact_.haveLagrangeMultipliers()) {
      // The quasistatic operator has blocks if any of the contact interactions are enforced using Lagrange multipliers.
      // Jacobian operator is an mfem::BlockOperator
      J_offsets_ = mfem::Array<int>({0, displacement_.Size(), displacement_.Size() + contact_.numPressureDofs()});
      return std::make_unique<mfem_ext::StdFunctionOperator>(
          displacement_.space().TrueVSize() + contact_.numPressureDofs(), residual_fn,
          // gradient of residual function
          [this](const mfem::Vector& u) -> mfem::Operator& {
            const mfem::Vector u_blk(const_cast<mfem::Vector&>(u), 0, displacement_.Size());
            auto [r, drdu] = (*residual_)(time_, BasePhysics::shapeDisplacement(), differentiate_wrt(u_blk),
                                          acceleration_, *parameters_[parameter_indices].state...);

            // create block operator holding jacobian contributions
            J_constraint_ = contact_.jacobianFunction(assemble(drdu));

            // take ownership of blocks
            J_constraint_->owns_blocks = false;
            J_ = std::unique_ptr<mfem::HypreParMatrix>(
                static_cast<mfem::HypreParMatrix*>(&J_constraint_->GetBlock(0, 0)));
            J_12_ = std::unique_ptr<mfem::HypreParMatrix>(
                static_cast<mfem::HypreParMatrix*>(&J_constraint_->GetBlock(0, 1)));
            J_21_ = std::unique_ptr<mfem::HypreParMatrix>(
                static_cast<mfem::HypreParMatrix*>(&J_constraint_->GetBlock(1, 0)));
            J_22_ = std::unique_ptr<mfem::HypreParMatrix>(
                static_cast<mfem::HypreParMatrix*>(&J_constraint_->GetBlock(1, 1)));

            // eliminate bcs and compute eliminated blocks
            J_e_ = bcs_.eliminateAllEssentialDofsFromMatrix(*J_);
            J_e_21_ = std::unique_ptr<mfem::HypreParMatrix>(J_21_->EliminateCols(bcs_.allEssentialTrueDofs()));
            J_12_->EliminateRows(bcs_.allEssentialTrueDofs());

            // create block operator for constraints
            J_constraint_e_ = std::make_unique<mfem::BlockOperator>(J_offsets_);
            J_constraint_e_->SetBlock(0, 0, J_e_.get());
            J_constraint_e_->SetBlock(1, 0, J_e_21_.get());

            J_operator_ = J_constraint_.get();
            return *J_constraint_;
          });
    } else {
      // If all of the contact interactions are penalty, then there will be no blocks. Jacobian operator is a single
      // mfem::HypreParMatrix
      return std::make_unique<mfem_ext::StdFunctionOperator>(
          displacement_.space().TrueVSize(), residual_fn, [this](const mfem::Vector& u) -> mfem::Operator& {
            auto [r, drdu] = (*residual_)(time_, BasePhysics::shapeDisplacement(), differentiate_wrt(u), acceleration_,
                                          *parameters_[parameter_indices].state...);

            // get 11-block holding Jacobian contributions
            auto block_J = contact_.jacobianFunction(assemble(drdu));
            block_J->owns_blocks = false;
            J_ = std::unique_ptr<mfem::HypreParMatrix>(static_cast<mfem::HypreParMatrix*>(&block_J->GetBlock(0, 0)));

            J_e_ = bcs_.eliminateAllEssentialDofsFromMatrix(*J_);

            J_operator_ = J_.get();
            return *J_;
          });
    }
  }

  /**
   * @brief Add a mortar contact boundary condition
   *
   * @param interaction_id Unique identifier for the ContactInteraction
   * @param bdry_attr_surf1 MFEM boundary attributes for the first surface
   * @param bdry_attr_surf2 MFEM boundary attributes for the second surface
   * @param contact_opts Defines contact method, enforcement, type, and penalty
   */
  void addContactInteraction(int interaction_id, const std::set<int>& bdry_attr_surf1,
                             const std::set<int>& bdry_attr_surf2, ContactOptions contact_opts)
  {
    SLIC_ERROR_ROOT_IF(!is_quasistatic_, "Contact can only be applied to quasistatic problems.");
    SLIC_ERROR_ROOT_IF(order > 1, "Contact can only be applied to linear (order = 1) meshes.");

    // Disallow duplicates for this physics module. Tribol ids are global, so reusing the same interaction_id is an
    // error even if ContactData rejects it later.
    SLIC_ERROR_ROOT_IF(
        contact_interaction_forces_.find(interaction_id) != contact_interaction_forces_.end(),
        std::format("Contact interaction id {} already exists for physics module '{}'.", interaction_id, name_));

    // Register with Tribol via ContactData (includes global uniqueness check).
    contact_.addContactInteraction(interaction_id, bdry_attr_surf1, bdry_attr_surf2, contact_opts);

    const auto interaction_force_name = detail::addPrefix(name_, std::format("contact_force_{}", interaction_id));
    auto interaction_force_dual =
        std::make_unique<FiniteElementDual>(StateManager::newDual(displacement_.space(), interaction_force_name));
    *interaction_force_dual = 0.0;
    duals_.push_back(interaction_force_dual.get());
    contact_interaction_forces_.emplace(interaction_id, std::move(interaction_force_dual));

    const auto force_adjoint_bcs_name =
        detail::addPrefix(name_, std::format("contact_force_adjoint_bcs_{}", interaction_id));
    auto force_adjoint_bcs = std::make_unique<FiniteElementState>(displacement_.space(), force_adjoint_bcs_name);
    *force_adjoint_bcs = 0.0;
    this->dual_adjoints_.push_back(force_adjoint_bcs.get());
    contact_interaction_force_adjoint_bcs_.emplace(interaction_id, std::move(force_adjoint_bcs));
  }

#if defined(SMITH_USE_TRIBOL) && defined(SMITH_USE_ENZYME)
  /**
   * @brief Expose nodal penalty pressure as a scalar field on the parent mesh.
   *
   * Call after registering a nodal Energy Mortar interaction and before constructing a LiDO SmithStatic operator.
   * Values away from the contact boundary are zero. This field is computed, not a contact unknown.
   *
   * @param interaction_id Identifier of the registered nodal penalty interaction.
   */
  void enableContactPressureOutput(int interaction_id)
  {
    const auto& interaction = contactInteraction(interaction_id);
    SLIC_ERROR_ROOT_IF(interaction.getContactOptions().method != ContactMethod::EnergyMortar ||
                           interaction.getContactOptions().enforcement != ContactEnforcement::Penalty,
                       "Contact pressure output requires penalty Energy Mortar.");
    SLIC_ERROR_ROOT_IF(contact_interaction_pressures_.contains(interaction_id),
                       "Contact pressure output already enabled.");
    auto pressure = std::make_unique<FiniteElementState>(StateManager::newState(
        H1<order>{}, detail::addPrefix(name_, std::format("contact_pressure_{}", interaction_id)), mesh_->tag()));
    *pressure = 0.0;
    states_.push_back(pressure.get());
    contact_interaction_pressures_.emplace(interaction_id, std::move(pressure));
  }
#endif

  /// @overload
  std::vector<std::string> stateNames() const override
  {
    auto names = SolidMechanicsBase::stateNames();
    for (const auto& [interaction_id, _] : contact_interaction_pressures_) {
      names.push_back(std::format("contact_pressure_{}", interaction_id));
    }
    return names;
  }

  /// @overload
  const FiniteElementState& state(const std::string& state_name) const override
  {
    if (auto interaction_id = parseContactPressureId(state_name)) {
      return *contact_interaction_pressures_.at(*interaction_id);
    }
    return SolidMechanicsBase::state(state_name);
  }

  /// @overload
  void setState(const std::string& state_name, const FiniteElementState& value) override
  {
    if (auto interaction_id = parseContactPressureId(state_name)) {
      *contact_interaction_pressures_.at(*interaction_id) = value;
      return;
    }
    SolidMechanicsBase::setState(state_name, value);
  }

  /// @overload
  void setAdjointLoad(std::unordered_map<std::string, const FiniteElementDual&> loads) override
  {
    SolidMechanicsBase::setAdjointLoad(loads);
    contact_pressure_adjoint_loads_.clear();
    for (const auto& [interaction_id, pressure] : contact_interaction_pressures_) {
      auto load = loads.find(std::format("contact_pressure_{}", interaction_id));
      if (load != loads.end()) {
        contact_pressure_adjoint_loads_.emplace(interaction_id, std::make_unique<FiniteElementDual>(load->second));
      }
    }
  }

  /// @overload
  std::vector<std::string> dualNames() const override
  {
    auto dual_names = SolidMechanicsBase::dualNames();
#ifdef SMITH_USE_TRIBOL
    for (const auto& interaction : contact_.getContactInteractions()) {
      dual_names.push_back(std::format("contact_force_{}", interaction.getInteractionId()));
    }
#endif
    return dual_names;
  }

  /// @overload
  const FiniteElementDual& dual(const std::string& dual_name) const override
  {
    const auto interaction_id = parseContactInteractionForceId(dual_name);
    if (interaction_id.has_value()) {
      auto it = contact_interaction_forces_.find(*interaction_id);
      if (it != contact_interaction_forces_.end()) {
        return *it->second;
      }
    }

    return SolidMechanicsBase::dual(dual_name);
  }

  /// @overload
  const FiniteElementState& dualAdjoint(const std::string& dual_name) const override
  {
    const auto interaction_id = parseContactInteractionForceId(dual_name);
    if (interaction_id.has_value()) {
      auto it = contact_interaction_force_adjoint_bcs_.find(*interaction_id);
      if (it != contact_interaction_force_adjoint_bcs_.end()) {
        return *it->second;
      }
    }

    return SolidMechanicsBase::dualAdjoint(dual_name);
  }

  /// @overload
  FiniteElementDual loadCheckpointedDual(const std::string& dual_name, int cycle) override
  {
    if (parseContactInteractionForceId(dual_name).has_value()) {
      SLIC_ERROR_ROOT_IF(contact_.haveLagrangeMultipliers(),
                         "Checkpointed retrieval of contact forces is not supported for Lagrange multiplier contact.");

      const FiniteElementState checkpointed_displacement = this->loadCheckpointedState("displacement", cycle);
      double dt = this->getCheckpointedTimestep(cycle);
      contact_.updateForcesAndJacobian(cycle, time_, dt, BasePhysics::shapeDisplacement(), checkpointed_displacement);
      updateContactOutputs();

      const auto interaction_id = parseContactInteractionForceId(dual_name);
      SLIC_ERROR_ROOT_IF(
          !interaction_id.has_value(),
          std::format("Requested checkpointed dual '{}' does not exist in physics module '{}'.", dual_name, name_));
      auto it = contact_interaction_forces_.find(*interaction_id);
      SLIC_ERROR_ROOT_IF(
          it == contact_interaction_forces_.end(),
          std::format("Requested checkpointed dual '{}' does not exist in physics module '{}'.", dual_name, name_));
      return *it->second;
    }

    return SolidMechanicsBase::loadCheckpointedDual(dual_name, cycle);
  }

  /**
   * @brief create a contactSubspaceTransferOperator for AMGF
   */
  void computeContactSubspaceTransferOperator()
  {
    // compute contact dof --> displacement dof prolongation operator
    // if not previously computed
    if (!contact_dof_prolongation_) {
      contact_dof_prolongation_ = contact_.contactSubspaceTransferOperator();
    }
  }

  /**
   * @brief Complete the initialization and allocation of the data structures.
   *
   * @note This must be called before AdvanceTimestep().
   */
  void completeSetup() override
  {
    double dt = 0.0;
    mfem::HypreParVector p = pressure();
    contact_.updateForcesAndJacobian(cycle_, time_, dt, BasePhysics::shapeDisplacement(), displacement_, p);
    updateContactOutputs();

    SolidMechanicsBase::completeSetup();
  }

  /**
   " @brief Get the contact pressures from all contact interactions, merged into a single HypreParVector
   *
   * @return The merged contact pressures
   */
  mfem::HypreParVector pressure() const { return contact_.mergedPressures(); }

#ifdef SMITH_USE_TRIBOL
  /**
   * @brief Get a contact interaction by its interaction id
   *
   * @param interaction_id The unique identifier for the contact interaction
   * @return Reference to the requested contact interaction
   */
  const ContactInteraction& contactInteraction(int interaction_id) const
  {
    for (const auto& interaction : contact_.getContactInteractions()) {
      if (interaction.getInteractionId() == interaction_id) {
        return interaction;
      }
    }
    SLIC_ERROR_ROOT(std::format("No contact interaction found with interaction_id={}", interaction_id));
    return contact_.getContactInteractions().front();
  }
#endif

 protected:
  /// @overload
  bool trySetDualAdjointBc(const std::string& dual_name, const smith::FiniteElementState& bc) override
  {
    const auto interaction_id = parseContactInteractionForceId(dual_name);
    if (interaction_id.has_value()) {
      auto it = contact_interaction_force_adjoint_bcs_.find(*interaction_id);
      SLIC_ERROR_ROOT_IF(it == contact_interaction_force_adjoint_bcs_.end(),
                         std::format("No contact force adjoint BC registered for interaction_id={}", *interaction_id));
      *it->second = bc;
      return true;
    }

    // No match found for dual_name in SolidMechanicsContact. Try the base class.
    return SolidMechanicsBase::trySetDualAdjointBc(dual_name, bc);
  }

  /// @brief Converts a dual name into an interaction id (if it exists)
  std::optional<int> parseContactInteractionForceId(std::string_view dual_name) const
  {
    constexpr std::string_view prefix = "contact_force_";
    const std::string normalized_name = detail::removePrefix(this->name_, std::string(dual_name));
    const std::string_view normalized_name_view{normalized_name};

    if (normalized_name_view.substr(0, prefix.size()) != prefix) {
      return std::nullopt;
    }

    return parseInteractionId(normalized_name_view.substr(prefix.size()));
  }

  /// @brief Parses the interaction id from the suffix of a contact force dual name
  static std::optional<int> parseInteractionId(std::string_view id_str)
  {
    int interaction_id = -1;
    const auto* begin = id_str.data();
    const auto* end = id_str.data() + id_str.size();
    auto [ptr, ec] = std::from_chars(begin, end, interaction_id);
    if (ec != std::errc{} || ptr != end) {
      return std::nullopt;
    }
    return interaction_id;
  }

  /// @brief Solve the Quasi-static Newton system
  void quasiStaticSolve(double dt) override
  {
    // warm start must be called prior to the time update so that the previous Jacobians can be used consistently
    // throughout. warm start for contact needs to include the previous stiffness terms associated with contact
    // otherwise the system will interpenetrate instantly on warm-starting.
    warmStartDisplacementContact(dt);
    time_ += dt;

    // In general, the solution vector is a stacked (block) vector:
    //  | displacement     |
    //  | contact pressure |
    // Contact pressure is only active when solving a contact problem with Lagrange multipliers.
    mfem::Vector augmented_solution(displacement_.Size() + contact_.numPressureDofs());
    augmented_solution.SetVector(displacement_, 0);
    augmented_solution.SetVector(contact_.mergedPressures(), displacement_.Size());

    // solve the non-linear system resid = 0 and pressure * gap = 0
    nonlin_solver_->solve(augmented_solution);
    displacement_.Set(1.0, mfem::Vector(augmented_solution, 0, displacement_.Size()));
    if (!contact_interaction_pressures_.empty()) {
      // The final trial evaluated by the solver need not be the accepted solution whose pressure we expose.
      contact_.updateForcesAndJacobian(cycle_, time_, dt, BasePhysics::shapeDisplacement(), displacement_);
    }
    updateContactOutputs();
  }

  /**
   * @brief Sets the Dirichlet BCs for the current time and computes an initial guess for parameters and displacement
   *
   * @note
   * We want to solve
   *\f$
   *r(u_{n+1}, p_{n+1}, U_{n+1}, t_{n+1}) = 0
   *\f$
   *for $u_{n+1}$, given new values of parameters, essential b.c.s and time. The problem is that if we use $u_n$ as the
   initial guess for this new solve, most nonlinear solver algorithms will start off by linearizing at (or near) the
   initial guess. But, if the essential boundary conditions change by an amount on the order of the mesh size, then it's
   possible to invert elements and make that linearization point inadmissible (either because it converges slowly or
   that the inverted elements crash the program). *So, we need a better initial guess. This "warm start" generates a
   guess by linear extrapolation from the previous known solution:

   *\f$
   *0 = r(u_{n+1}, p_{n+1}, U_{n+1}, t_{n+1}) \approx {r(u_n, p_n, U_n, t_n)} +  \frac{dr_n}{du} \Delta u +
   \frac{dr_n}{dp} \Delta p + \frac{dr_n}{dU} \Delta U + \frac{dr_n}{dt} \Delta t
   *\f$
   *If we assume that suddenly changing p and t will not lead to inverted elements, we can simplify the approximation to
   *\f$
   *0 = r(u_{n+1}, p_{n+1}, U_{n+1}, t_{n+1}) \approx r(u_n, p_{n+1}, U_n, t_{n+1}) +  \frac{dr_n}{du} \Delta u +
   \frac{dr_n}{dU} \Delta U
   *\f$
   *Move all the known terms to the rhs and solve for \f$\Delta u\f$,
   *\f$
   *\Delta u = - \bigg(  \frac{dr_n}{du} \bigg)^{-1} \bigg( r(u_n, p_{n+1}, U_n, t_{n+1}) + \frac{dr_n}{dU} \Delta U
   \bigg)
   *\f$
   *It is especially important to use the previously solved Jacobian in problems with material instabilities, as good
   nonlinear solvers will ensure positive definiteness at equilibrium. *Once any parameter is changed, it is no longer
   certain to be positive definite, which will cause issues for many types linear solvers.
   */
  void warmStartDisplacementContact(double dt)
  {
    SMITH_MARK_FUNCTION;

    du_ = 0.0;
    for (auto& bc : bcs_.essentials()) {
      // apply the future boundary conditions, but use the most recent Jacobians stiffness.
      bc.setDofs(du_, time_ + dt);
    }

    auto& constrained_dofs = bcs_.allEssentialTrueDofs();
    for (int i = 0; i < constrained_dofs.Size(); i++) {
      int j = constrained_dofs[i];
      du_[j] -= displacement_(j);
    }

    auto amgf_prec = dynamic_cast<mfem::AMGFSolver*>(&nonlin_solver_->preconditioner());
    if (amgf_prec) {
      // compute contact_dof_prolongation
      computeContactSubspaceTransferOperator();
      // set AMGF subspace transfer operator
      amgf_prec->SetFilteredSubspaceTransferOperator(*(contact_dof_prolongation_.get()));
      // set the filteredsubspace solver component of AMGF
      // better solution: retrieve print level from .preconditioner_print_level from linear_solver_options
      int filter_solver_print_level = 0;
      filter_solver_ =
          std::make_unique<StrumpackSolver>(filter_solver_print_level, contact_dof_prolongation_->GetComm());
      amgf_prec->SetFilteredSubspaceSolver(*filter_solver_.get());

      auto& lin_solver = nonlin_solver_->linearSolver();
      auto iterative_solver = dynamic_cast<mfem::IterativeSolver*>(&lin_solver);
      SLIC_WARNING_ROOT_IF(!iterative_solver,
                           "AMGFContact should only be used as a preconditioner for an iterative solver");
    }

    if (use_warm_start_) {
      // Update the system residual
      mfem::Vector augmented_residual(displacement_.Size() + contact_.numPressureDofs());
      augmented_residual = 0.0;
      const mfem::Vector res = (*residual_)(time_ + dt, BasePhysics::shapeDisplacement(), displacement_, acceleration_,
                                            *parameters_[parameter_indices].state...);

      mfem::Vector augmented_solution(displacement_.space().TrueVSize() + contact_.numPressureDofs());
      augmented_solution = 0.0;
      mfem::Vector du(augmented_solution, 0, displacement_.space().TrueVSize());
      du = displacement_;
      mfem::Vector p_blk(augmented_solution, displacement_.Size(), contact_.numPressureDofs());

      // Perform a single update for the warm start evaluation.
      // Note: we use time_ to match the previous Jacobian evaluation point.
      contact_.updateForcesAndJacobian(cycle_, time_, dt, BasePhysics::shapeDisplacement(), displacement_, p_blk);

      mfem::Vector r_blk(augmented_residual, 0, displacement_.space().TrueVSize());
      r_blk = res;
      r_blk += contact_.forces();

      mfem::Vector g_blk(augmented_residual, displacement_.Size(), contact_.numPressureDofs());
      g_blk.Set(1.0, contact_.mergedGaps(true));

      r_blk.SetSubVector(bcs_.allEssentialTrueDofs(), 0.0);

      // use the most recently evaluated Jacobian
      auto [_, drdu] = (*residual_)(time_, BasePhysics::shapeDisplacement(), differentiate_wrt(displacement_),
                                    acceleration_, *parameters_[parameter_indices].previous_state...);

      if (contact_.haveLagrangeMultipliers()) {
        J_offsets_ = mfem::Array<int>({0, displacement_.Size(), displacement_.Size() + contact_.numPressureDofs()});
        J_constraint_ = contact_.jacobianFunction(assemble(drdu));

        // take ownership of blocks
        J_constraint_->owns_blocks = false;
        J_ = std::unique_ptr<mfem::HypreParMatrix>(static_cast<mfem::HypreParMatrix*>(&J_constraint_->GetBlock(0, 0)));
        J_12_ =
            std::unique_ptr<mfem::HypreParMatrix>(static_cast<mfem::HypreParMatrix*>(&J_constraint_->GetBlock(0, 1)));
        J_21_ =
            std::unique_ptr<mfem::HypreParMatrix>(static_cast<mfem::HypreParMatrix*>(&J_constraint_->GetBlock(1, 0)));
        J_22_ =
            std::unique_ptr<mfem::HypreParMatrix>(static_cast<mfem::HypreParMatrix*>(&J_constraint_->GetBlock(1, 1)));

        J_e_ = bcs_.eliminateAllEssentialDofsFromMatrix(*J_);
        J_e_21_ = std::unique_ptr<mfem::HypreParMatrix>(J_21_->EliminateCols(bcs_.allEssentialTrueDofs()));
        J_12_->EliminateRows(bcs_.allEssentialTrueDofs());

        J_operator_ = J_constraint_.get();
      } else {
        // get 11-block holding jacobian contributions
        auto block_J = contact_.jacobianFunction(assemble(drdu));
        block_J->owns_blocks = false;
        J_ = std::unique_ptr<mfem::HypreParMatrix>(static_cast<mfem::HypreParMatrix*>(&block_J->GetBlock(0, 0)));

        J_e_ = bcs_.eliminateAllEssentialDofsFromMatrix(*J_);

        J_operator_ = J_.get();
      }

      augmented_residual *= -1.0;

      du = du_;
      mfem::EliminateBC(*J_, *J_e_, constrained_dofs, du, r_blk);
      for (int i = 0; i < constrained_dofs.Size(); i++) {
        int j = constrained_dofs[i];
        r_blk[j] = du[j];
      }

      auto& lin_solver = nonlin_solver_->linearSolver();
      lin_solver.SetOperator(*J_operator_);
      lin_solver.Mult(augmented_residual, augmented_solution);

      du_ = du;
    }

    displacement_ += du_;
  }

  /// @brief Solve the Quasi-static Newton system
  void quasiStaticAdjointSolve(double dt) override
  {
    SLIC_ERROR_ROOT_IF(contact_.haveLagrangeMultipliers(),
                       "Lagrange multiplier contact does not currently support sensitivities/adjoints.");

    contact_.updateForcesAndJacobian(cycle_, time_, dt, BasePhysics::shapeDisplacement(), displacement_);

    // If a QoI depends on per-interaction contact force duals, their adjoint BCs contribute to the displacement
    // adjoint load:
    //   dJ/du += (df_i/du)^T * dJ/df_i
    // Following SolidMechanics::setAdjointLoad() sign convention, displacement_adjoint_load_ stores the negative of the
    // provided dJ/du, so we subtract these contributions here.
#ifdef SMITH_USE_TRIBOL
    auto contact_force_load = computeContactForceDualAdjointLoad("contact_force_dual_adjoint_load");
    if (contact_force_load) {
      displacement_adjoint_load_.Add(-1.0, *contact_force_load);
      contact_.updateForcesAndJacobian(cycle_, time_, dt, BasePhysics::shapeDisplacement(), displacement_);
    }
    auto contact_pressure_load = computeContactPressureAdjointLoad("contact_pressure_adjoint_load");
    if (contact_pressure_load) {
      displacement_adjoint_load_.Add(-1.0, *contact_pressure_load);
    }
#endif

    auto [_, drdu] = (*residual_)(time_, BasePhysics::shapeDisplacement(), differentiate_wrt(displacement_),
                                  acceleration_, *parameters_[parameter_indices].state...);

    auto block_J = contact_.jacobianFunction(assemble(drdu));
    block_J->owns_blocks = false;
    auto jacobian = std::unique_ptr<mfem::HypreParMatrix>(static_cast<mfem::HypreParMatrix*>(&block_J->GetBlock(0, 0)));
    auto J_T = std::unique_ptr<mfem::HypreParMatrix>(jacobian->Transpose());

    auto J_e_T = bcs_.eliminateAllEssentialDofsFromMatrix(*J_T);
    auto& constrained_dofs = bcs_.allEssentialTrueDofs();

    mfem::EliminateBC(*J_T, *J_e_T, constrained_dofs, reactions_adjoint_bcs_, displacement_adjoint_load_);
    for (int i = 0; i < constrained_dofs.Size(); i++) {
      int j = constrained_dofs[i];
      displacement_adjoint_load_[j] = reactions_adjoint_bcs_[j];
    }

    auto& lin_solver = nonlin_solver_->linearSolver();
    lin_solver.SetOperator(*J_T);
    lin_solver.Mult(displacement_adjoint_load_, adjoint_displacement_);
  }

  /// @overload
  const FiniteElementDual& computeTimestepShapeSensitivity() override
  {
    double dt = this->getCheckpointedTimestep(cycle_);
    contact_.updateForcesAndJacobian(cycle_ + 1, time_end_step_, dt, BasePhysics::shapeDisplacement(), displacement_);

#ifdef SMITH_USE_TRIBOL
    auto contact_force_shape_load = computeContactForceDualAdjointLoad("contact_force_dual_adjoint_shape_load");
    if (contact_force_shape_load) {
      // EnergyMortar's df/dx matrix is transferred out of Tribol when jacobianContribution() is called. Refresh contact
      // forces/Jacobians before assembling dr/dshape below so that path has its own df/dx matrix rather than reusing a
      // consumed one.
      contact_.updateForcesAndJacobian(cycle_ + 1, time_end_step_, dt, BasePhysics::shapeDisplacement(), displacement_);
    }
    auto contact_pressure_shape_load = computeContactPressureAdjointLoad("contact_pressure_adjoint_shape_load");
#endif

    auto drdshape =
        smith::get<DERIVATIVE>((*residual_)(time_end_step_, differentiate_wrt(BasePhysics::shapeDisplacement()),
                                            displacement_, acceleration_, *parameters_[parameter_indices].state...));

    auto block_J = contact_.jacobianFunction(assemble(drdshape));
    block_J->owns_blocks = false;
    auto drdshape_mat =
        std::unique_ptr<mfem::HypreParMatrix>(static_cast<mfem::HypreParMatrix*>(&block_J->GetBlock(0, 0)));

    drdshape_mat->MultTranspose(adjoint_displacement_, shape_displacement_dual_);

#ifdef SMITH_USE_TRIBOL
    if (contact_force_shape_load) {
      shape_displacement_dual_.Add(1.0, *contact_force_shape_load);
    }
    if (contact_pressure_shape_load) {
      shape_displacement_dual_.Add(1.0, *contact_pressure_shape_load);
    }
#endif

    return BasePhysics::shapeDisplacementSensitivity();
  }

  /// @brief Update the cached contact force and pressure outputs from the current Tribol state
  void updateContactOutputs()
  {
#ifdef SMITH_USE_TRIBOL
    for (const auto& interaction : contact_.getContactInteractions()) {
      auto it = contact_interaction_forces_.find(interaction.getInteractionId());
      if (it != contact_interaction_forces_.end()) {
        const auto interaction_forces = interaction.forces();
        *it->second = interaction_forces;
      }
      auto pressure_output = contact_interaction_pressures_.find(interaction.getInteractionId());
      if (pressure_output != contact_interaction_pressures_.end()) {
        auto pressure = interaction.pressure();
        auto& parent_space = const_cast<mfem::ParFiniteElementSpace&>(pressure_output->second->space());
        mfem::ParGridFunction parent_pressure(&parent_space);
        parent_pressure = 0.0;
        mfem::ParSubMesh::Transfer(pressure.gridFunction(), parent_pressure);
        pressure_output->second->setFromGridFunction(parent_pressure);
      }
    }
#endif
  }

  /**
   * @brief Parses the interaction id from a contact pressure state name.
   * @param state_name State name, with or without the physics module prefix.
   * @return Interaction id if the name matches, or no value otherwise.
   */
  std::optional<int> parseContactPressureId(std::string_view state_name) const
  {
    const std::string normalized = detail::removePrefix(name_, std::string(state_name));
    constexpr std::string_view prefix = "contact_pressure_";
    if (!normalized.starts_with(prefix)) {
      return std::nullopt;
    }
    return parseInteractionId(std::string_view(normalized).substr(prefix.size()));
  }

#ifdef SMITH_USE_TRIBOL
  /**
   * @brief Converts contact pressure adjoint loads into a displacement adjoint load.
   * @param name Name for the resulting displacement dual.
   * @return Combined load, or null if no contact pressure adjoint loads are nonzero.
   */
  std::unique_ptr<FiniteElementDual> computeContactPressureAdjointLoad(const std::string& name) const
  {
    std::unique_ptr<FiniteElementDual> load;
    for (const auto& [interaction_id, pressure_adjoint_load] : contact_pressure_adjoint_loads_) {
      // All ranks must follow the same path through the collective surface-space and Jacobian operations.
      int local_nonzero = pressure_adjoint_load->Norml2() != 0.0;
      int global_nonzero = 0;
      MPI_Allreduce(&local_nonzero, &global_nonzero, 1, MPI_INT, MPI_MAX, pressure_adjoint_load->comm());
      if (global_nonzero == 0) {
        continue;
      }
      const auto& interaction = contactInteraction(interaction_id);
      auto jacobian = tribol::getMfemContactPressureJacobian(interaction_id);
      SLIC_ERROR_ROOT_IF(!jacobian, "Nodal penalty pressure Jacobian is unavailable.");
      auto& parent_space = const_cast<mfem::ParFiniteElementSpace&>(pressure_adjoint_load->space());
      auto& surface_space = interaction.pressureSpace();
      mfem::ParGridFunction parent_pressure_adjoint_load(&parent_space), surface_pressure_adjoint_load(&surface_space);
      parent_pressure_adjoint_load.SetFromTrueDofs(*pressure_adjoint_load);
      mfem::ParSubMesh::Transfer(parent_pressure_adjoint_load, surface_pressure_adjoint_load);
      mfem::Vector surface_true_pressure_adjoint_load;
      surface_pressure_adjoint_load.GetTrueDofs(surface_true_pressure_adjoint_load);
      FiniteElementDual contribution(displacement_.space(), name);
      contribution = 0.0;
      jacobian->MultTranspose(surface_true_pressure_adjoint_load, contribution);
      if (!load) {
        load = std::make_unique<FiniteElementDual>(displacement_.space(), name);
        *load = 0.0;
      }
      load->Add(1.0, contribution);
    }
    return load;
  }
#endif

#ifdef SMITH_USE_TRIBOL
  /**
   * @brief Converts contact force adjoint BCs into a displacement adjoint load.
   * @param name Name for the resulting displacement dual.
   * @return Combined load, or null if no contact force adjoint BCs are nonzero.
   */
  std::unique_ptr<FiniteElementDual> computeContactForceDualAdjointLoad(const std::string& name) const
  {
    if (contact_interaction_force_adjoint_bcs_.empty()) {
      return nullptr;
    }

    auto contact_force_load = std::make_unique<FiniteElementDual>(displacement_.space(), name);
    *contact_force_load = 0.0;
    bool has_nonzero_force_adjoint_bc = false;

    for (const auto& [interaction_id, force_adjoint_bc] : contact_interaction_force_adjoint_bcs_) {
      if (!force_adjoint_bc || norm(*force_adjoint_bc) == 0.0) {
        continue;
      }

      has_nonzero_force_adjoint_bc = true;
      const auto interaction_J = contactInteraction(interaction_id).jacobianContribution();
      auto* J00 = dynamic_cast<mfem::HypreParMatrix*>(&interaction_J->GetBlock(0, 0));
      SLIC_ERROR_ROOT_IF(!J00, "Expected HypreParMatrix (0,0) block for contact interaction Jacobian.");

      FiniteElementDual contribution(displacement_.space(), name + "_tmp");
      contribution = 0.0;
      J00->MultTranspose(*force_adjoint_bc, contribution);
      contact_force_load->Add(1.0, contribution);
    }

    if (!has_nonzero_force_adjoint_bc) {
      return nullptr;
    }
    return contact_force_load;
  }
#endif

  using BasePhysics::bcs_;
  using BasePhysics::cycle_;
  using BasePhysics::duals_;
  using BasePhysics::is_quasistatic_;
  using BasePhysics::mesh_;
  using BasePhysics::name_;
  using BasePhysics::parameters_;
  using BasePhysics::states_;
  using BasePhysics::time_;
  using SolidMechanicsBase::acceleration_;
  using SolidMechanicsBase::adjoint_displacement_;
  using SolidMechanicsBase::d_residual_d_;
  using SolidMechanicsBase::DERIVATIVE;
  using SolidMechanicsBase::displacement_;
  using SolidMechanicsBase::displacement_adjoint_load_;
  using SolidMechanicsBase::du_;
  using SolidMechanicsBase::J_;
  using SolidMechanicsBase::J_e_;
  using SolidMechanicsBase::nonlin_solver_;
  using SolidMechanicsBase::reactions_adjoint_bcs_;
  using SolidMechanicsBase::residual_;
  using SolidMechanicsBase::residual_with_bcs_;
  using SolidMechanicsBase::shape_displacement_dual_;
  using SolidMechanicsBase::time_end_step_;
  using SolidMechanicsBase::use_warm_start_;
  using SolidMechanicsBase::warmStartDisplacement;

  /// Pointer to the Jacobian operator (J_ if no Lagrange multiplier contact, J_constraint_ otherwise)
  mfem::Operator* J_operator_;

  /// 21 Jacobian block if using Lagrange multiplier contact (dg/dx)
  std::unique_ptr<mfem::HypreParMatrix> J_21_;

  /// 12 Jacobian block if using Lagrange multiplier contact (df/dp)
  std::unique_ptr<mfem::HypreParMatrix> J_12_;

  /// 22 Jacobian block if using Lagrange multiplier contact (ones on diagonal for inactive t-dofs)
  std::unique_ptr<mfem::HypreParMatrix> J_22_;

  /// Block offsets for the J_constraint_ BlockOperator (must be owned outside J_constraint_)
  mfem::Array<int> J_offsets_;

  /// Assembled sparse matrix for the Jacobian with constraint blocks
  std::unique_ptr<mfem::BlockOperator> J_constraint_;

  /// Columns of J_21_ that have been separated out because they are associated with essential boundary conditions
  std::unique_ptr<mfem::HypreParMatrix> J_e_21_;

  /// rows and columns of J_constraint_ that have been separated out
  /// because are associated with essential boundary conditions
  std::unique_ptr<mfem::BlockOperator> J_constraint_e_;

  /// @brief Class holding contact constraint data
  ContactData contact_;

  /// per-interaction contact forces for output
  std::unordered_map<int, std::unique_ptr<FiniteElementDual>> contact_interaction_forces_;

  /// per-interaction dual-adjoint (BC) fields for contact force duals
  std::unordered_map<int, std::unique_ptr<FiniteElementState>> contact_interaction_force_adjoint_bcs_;

  /// Parent-mesh contact pressure outputs, indexed by interaction id.
  std::unordered_map<int, std::unique_ptr<FiniteElementState>> contact_interaction_pressures_;

  /// Adjoint loads from contact pressure objectives, indexed by interaction id.
  std::unordered_map<int, std::unique_ptr<FiniteElementDual>> contact_pressure_adjoint_loads_;

  /// contactDOFProlongationOperator
  std::unique_ptr<mfem::HypreParMatrix> contact_dof_prolongation_;

  /// filter solver (for use with AMGF preconditioner)
  std::unique_ptr<mfem::Solver> filter_solver_;
};

}  // namespace smith
