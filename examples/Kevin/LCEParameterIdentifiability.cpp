// Copyright (c) Lawrence Livermore National Security, LLC and
// other Smith Project Developers. See the top-level LICENSE file for
// details.
//
// SPDX-License-Identifier: (BSD-3-Clause)

/**
 * @file LCEParameterIdentifiability.cpp
 * @brief Local identifiability of all LCE constitutive parameters from free- and fixed-end temperature ramps.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "axom/sidre.hpp"
#include "mfem.hpp"
#include "mpi.h"

#include "smith/smith_config.hpp"

#include "smith/infrastructure/application_manager.hpp"
#include "smith/infrastructure/logger.hpp"
#include "smith/numerics/functional/differentiate_wrt.hpp"
#include "smith/numerics/functional/finite_element.hpp"
#include "smith/numerics/functional/functional.hpp"
#include "smith/numerics/functional/tensor.hpp"
#include "smith/numerics/solver_config.hpp"
#include "smith/physics/boundary_conditions/components.hpp"
#include "smith/physics/mesh.hpp"
#include "smith/physics/solid_mechanics.hpp"
#include "smith/physics/state/finite_element_dual.hpp"
#include "smith/physics/state/finite_element_state.hpp"
#include "smith/physics/state/state_manager.hpp"
#include "smith/pseudohessian_identifiability/pseudohessian_identifiability.hpp"

#include "thermoelastic_material.hpp"

namespace {

constexpr int DIM = 3;
constexpr int ORDER = 1;
constexpr int NUM_MATERIAL_PARAMETERS = 7;
constexpr int NUM_TEMPERATURE_SAMPLES = 10;
constexpr double INITIAL_TEMPERATURE = 300.0;
constexpr double FINAL_TEMPERATURE = 400.0;
constexpr double BEAM_LENGTH = 1.0;
constexpr double BEAM_WIDTH = 0.1;
constexpr double LOADED_FACE_AREA = BEAM_WIDTH * BEAM_WIDTH;

const std::array<const char*, NUM_MATERIAL_PARAMETERS> PARAMETER_NAMES = {
    "youngs_modulus",   "poissons_ratio", "maximum_order_parameter",   "transition_temperature",
    "transition_width", "order_coupling", "high_temperature_reference"};

// A normalized value of one represents the nominal physical value of each constitutive parameter.
constexpr std::array<double, NUM_MATERIAL_PARAMETERS> PARAMETER_SCALES = {100.0, 0.25, 0.6, 350.0, 10.0, 0.4, 500.0};

using ParameterSpace = smith::L2<0>;
using Solid = smith::SolidMechanics<ORDER, DIM,
                                    smith::Parameters<ParameterSpace, ParameterSpace, ParameterSpace, ParameterSpace,
                                                      ParameterSpace, ParameterSpace, ParameterSpace, ParameterSpace>>;
using DisplacementSpace = smith::H1<ORDER, DIM>;
using DisplacementObjective = smith::Functional<double(DisplacementSpace)>;

enum class ExperimentType
{
  FreeEnd,
  FixedEnds
};

std::vector<std::string> parameterFieldNames()
{
  std::vector<std::string> names = {"temperature"};
  names.insert(names.end(), PARAMETER_NAMES.begin(), PARAMETER_NAMES.end());
  return names;
}

/** @brief One temperature-controlled virtual LCE experiment. */
class LCEExperiment {
 public:
  LCEExperiment(std::string name, ExperimentType type, const std::vector<double>& initial_normalized_parameters,
                double fixed_end_displacement = 0.0)
      : name_(std::move(name)), type_(type)
  {
    mesh_ = std::make_shared<smith::Mesh>(
        mfem::Mesh::MakeCartesian3D(40, 10, 10, mfem::Element::HEXAHEDRON, BEAM_LENGTH, BEAM_WIDTH, BEAM_WIDTH),
        name_ + "_mesh", 0, 0);
    mesh_->addDomainOfBoundaryElements("fixed_face", smith::by_attr<DIM>(5));
    mesh_->addDomainOfBoundaryElements("measurement_face", smith::by_attr<DIM>(3));

    smith::NonlinearSolverOptions nonlinear_options{.nonlin_solver = smith::NonlinearSolver::Newton,
                                                    .relative_tol = 1.0e-11,
                                                    .absolute_tol = 1.0e-12,
                                                    .max_iterations = 30,
                                                    .print_level = 0};
    solid_ = std::make_unique<Solid>(nonlinear_options, smith::solid_mechanics::direct_linear_options,
                                     smith::solid_mechanics::default_quasistatic_options, name_, mesh_,
                                     parameterFieldNames());

    setTemperature(INITIAL_TEMPERATURE);
    setNormalizedMaterialParameters(initial_normalized_parameters);
    solid_->setMaterial(smith::DependsOn<0, 1, 2, 3, 4, 5, 6, 7>{},
                        smith::examples::kevin::ParameterizedThermomechanicalLCE<DIM>{}, mesh_->entireBody());
    solid_->setFixedBCs(mesh_->domain("fixed_face"));

    if (type_ == ExperimentType::FixedEnds) {
      // The clamps are attached after the nominal material equilibrates freely at 300 K. Their separation is then
      // held fixed throughout the ramp and while differentiating the model parameters.
      solid_->setDisplacementBCs(
          [fixed_end_displacement](smith::vec3, double) { return smith::vec3{{fixed_end_displacement, 0.0, 0.0}}; },
          mesh_->domain("measurement_face"), smith::Component::X);
    }

    solid_->completeSetup();

    if (type_ == ExperimentType::FreeEnd) {
      free_end_displacement_ = std::make_unique<DisplacementObjective>(
          std::array<const mfem::ParFiniteElementSpace*, 1>{&solid_->displacement().space()});
      free_end_displacement_->AddSurfaceIntegral(
          smith::DependsOn<0>{},
          [](double, auto, auto displacement_field) {
            return smith::get<smith::VALUE>(displacement_field)[0] / LOADED_FACE_AREA;
          },
          mesh_->domain("measurement_face"));
    }
  }

  /** @brief Solve the forward experiment and return its scalar measurement. */
  double evaluateResponse(double temperature, const std::vector<double>& normalized_parameters)
  {
    setTemperature(temperature);
    setNormalizedMaterialParameters(normalized_parameters);
    solid_->resetStates();
    solid_->advanceTimestep(1.0);

    if (type_ == ExperimentType::FreeEnd) {
      return (*free_end_displacement_)(solid_->time(), solid_->displacement());
    }
    return smith::innerProduct(solid_->dual("reactions"), createReactionDirection());
  }

  /** @brief Evaluate one measurement and its gradient with respect to normalized constitutive parameters. */
  void evaluate(double temperature, const std::vector<double>& normalized_parameters, double& objective,
                mfem::Vector& gradient)
  {
    SLIC_ERROR_ROOT_IF(normalized_parameters.size() != NUM_MATERIAL_PARAMETERS,
                       std::format("Expected {} material parameters, but received {}.", NUM_MATERIAL_PARAMETERS,
                                   normalized_parameters.size()));

    objective = evaluateResponse(temperature, normalized_parameters);

    if (type_ == ExperimentType::FreeEnd) {
      smith::FiniteElementDual displacement_adjoint_load(solid_->displacement().space(), name_ + "_adjoint_load");
      auto objective_derivative = smith::get<1>(
          (*free_end_displacement_)(smith::DifferentiateWRT<0>{}, solid_->time(), solid_->displacement()));
      displacement_adjoint_load = *assemble(objective_derivative);
      solid_->setAdjointLoad({{"displacement", displacement_adjoint_load}});
    } else {
      const auto reaction_direction = createReactionDirection();
      smith::FiniteElementDual displacement_adjoint_load(solid_->displacement().space(), name_ + "_adjoint_load");
      displacement_adjoint_load = 0.0;
      solid_->setAdjointLoad({{"displacement", displacement_adjoint_load}});
      solid_->setDualAdjointBcs({{"reactions", reaction_direction}});
    }

    solid_->reverseAdjointTimestep();

    gradient.SetSize(NUM_MATERIAL_PARAMETERS);
    for (int parameter_index = 0; parameter_index < NUM_MATERIAL_PARAMETERS; ++parameter_index) {
      const auto index = static_cast<std::size_t>(parameter_index);
      const auto field_sensitivity = solid_->computeTimestepSensitivity(index + 1);
      gradient[parameter_index] = PARAMETER_SCALES[index] * globalConstantFieldDerivative(field_sensitivity);
    }
  }

 private:
  void setTemperature(double temperature)
  {
    smith::FiniteElementState temperature_field(solid_->parameter(0));
    mfem::ConstantCoefficient temperature_coefficient(temperature);
    temperature_field.project(temperature_coefficient);
    solid_->setParameter(0, temperature_field);
  }

  void setNormalizedMaterialParameters(const std::vector<double>& normalized_parameters)
  {
    SLIC_ERROR_ROOT_IF(normalized_parameters.size() != NUM_MATERIAL_PARAMETERS,
                       std::format("Expected {} material parameters, but received {}.", NUM_MATERIAL_PARAMETERS,
                                   normalized_parameters.size()));

    for (int parameter_index = 0; parameter_index < NUM_MATERIAL_PARAMETERS; ++parameter_index) {
      const auto index = static_cast<std::size_t>(parameter_index);
      smith::FiniteElementState parameter_field(solid_->parameter(index + 1));
      mfem::ConstantCoefficient parameter_coefficient(PARAMETER_SCALES[index] * normalized_parameters[index]);
      parameter_field.project(parameter_coefficient);
      solid_->setParameter(index + 1, parameter_field);
    }
  }

  smith::FiniteElementState createReactionDirection() const
  {
    smith::FiniteElementState reaction_direction(solid_->dual("reactions").space(), name_ + "_reaction_direction");
    reaction_direction = 0.0;

    mfem::VectorFunctionCoefficient direction(DIM, [](const mfem::Vector&, mfem::Vector& value) {
      value = 0.0;
      value[0] = 1.0 / LOADED_FACE_AREA;
    });
    reaction_direction.project(direction, mesh_->domain("measurement_face"));
    return reaction_direction;
  }

  static double globalConstantFieldDerivative(const smith::FiniteElementDual& field_sensitivity)
  {
    double local_derivative = field_sensitivity.Sum();
    double global_derivative = 0.0;
    MPI_Allreduce(&local_derivative, &global_derivative, 1, MPI_DOUBLE, MPI_SUM, field_sensitivity.comm());
    return global_derivative;
  }

  std::string name_;
  ExperimentType type_;
  std::shared_ptr<smith::Mesh> mesh_;
  std::unique_ptr<Solid> solid_;
  std::unique_ptr<DisplacementObjective> free_end_displacement_;
};

struct Observation {
  std::string experiment;
  double temperature;
  double response = 0.0;
  double response_normalization = 1.0;
  double normalized_response = 0.0;
  mfem::Vector gradient;
  mfem::Vector normalized_gradient;
};

void writeObservationTable(const std::vector<Observation>& observations)
{
  if (!mfem::Mpi::Root()) return;

  std::ofstream output("lce_identifiability_observations.csv");
  SLIC_ERROR_ROOT_IF(!output, "Unable to open lce_identifiability_observations.csv.");
  output.precision(17);
  output << "experiment,temperature,response,response_normalization,normalized_response";
  for (const auto* parameter_name : PARAMETER_NAMES) {
    output << ",d_response_d_normalized_" << parameter_name;
  }
  for (const auto* parameter_name : PARAMETER_NAMES) {
    output << ",d_normalized_response_d_normalized_" << parameter_name;
  }
  output << '\n';

  for (const auto& observation : observations) {
    output << observation.experiment << ',' << observation.temperature << ',' << observation.response << ','
           << observation.response_normalization << ',' << observation.normalized_response;
    for (int parameter_index = 0; parameter_index < observation.gradient.Size(); ++parameter_index) {
      output << ',' << observation.gradient[parameter_index];
    }
    for (int parameter_index = 0; parameter_index < observation.normalized_gradient.Size(); ++parameter_index) {
      output << ',' << observation.normalized_gradient[parameter_index];
    }
    output << '\n';
  }
}

void writeEigensystem(const smith::pseudohessian_identifiability::EigenSystem& eigensystem)
{
  if (!mfem::Mpi::Root()) return;

  const auto& [eigenvalues, eigenvectors] = eigensystem;
  std::ofstream output("lce_identifiability_eigensystem.csv");
  SLIC_ERROR_ROOT_IF(!output, "Unable to open lce_identifiability_eigensystem.csv.");
  output.precision(17);
  output << "mode,eigenvalue";
  for (const auto* parameter_name : PARAMETER_NAMES) {
    output << ',' << parameter_name;
  }
  output << '\n';

  for (int mode = 0; mode < eigenvalues.Size(); ++mode) {
    output << mode << ',' << eigenvalues[mode];
    for (int component = 0; component < eigenvectors[static_cast<std::size_t>(mode)].Size(); ++component) {
      output << ',' << eigenvectors[static_cast<std::size_t>(mode)][component];
    }
    output << '\n';
  }
}

void verifyGradient(const std::string& experiment_name, LCEExperiment& experiment, double temperature,
                    const std::vector<double>& normalized_parameters, const mfem::Vector& adjoint_gradient)
{
  constexpr double perturbation = 1.0e-6;
  constexpr double relative_tolerance = 2.0e-5;
  double maximum_scaled_error = 0.0;

  for (int parameter_index = 0; parameter_index < NUM_MATERIAL_PARAMETERS; ++parameter_index) {
    auto parameters_plus = normalized_parameters;
    auto parameters_minus = normalized_parameters;
    parameters_plus[static_cast<std::size_t>(parameter_index)] += perturbation;
    parameters_minus[static_cast<std::size_t>(parameter_index)] -= perturbation;
    const double response_plus = experiment.evaluateResponse(temperature, parameters_plus);
    const double response_minus = experiment.evaluateResponse(temperature, parameters_minus);
    const double finite_difference = (response_plus - response_minus) / (2.0 * perturbation);
    const double scale = std::max({1.0, std::abs(finite_difference), std::abs(adjoint_gradient[parameter_index])});
    const double scaled_error = std::abs(finite_difference - adjoint_gradient[parameter_index]) / scale;
    maximum_scaled_error = std::max(maximum_scaled_error, scaled_error);
    SLIC_ERROR_ROOT_IF(
        scaled_error > relative_tolerance,
        std::format("{} gradient check failed for {}: adjoint = {}, finite difference = {}, scaled error = {}",
                    experiment_name, PARAMETER_NAMES[static_cast<std::size_t>(parameter_index)],
                    adjoint_gradient[parameter_index], finite_difference, scaled_error));
  }

  SLIC_INFO_ROOT(
      std::format("{} maximum scaled adjoint error at {} K: {}", experiment_name, temperature, maximum_scaled_error));
}

}  // namespace

int main(int argc, char* argv[])
{
  smith::ApplicationManager application_manager(argc, argv);
  axom::sidre::DataStore datastore;
  smith::StateManager::initialize(datastore, "lce_parameter_identifiability_data");

  const std::vector<double> normalized_material_parameters(NUM_MATERIAL_PARAMETERS, 1.0);
  LCEExperiment free_end_experiment("lce_identifiability_free_end", ExperimentType::FreeEnd,
                                    normalized_material_parameters);
  const double nominal_initial_displacement =
      free_end_experiment.evaluateResponse(INITIAL_TEMPERATURE, normalized_material_parameters);
  SLIC_INFO_ROOT(
      std::format("Nominal free-end displacement at {} K: {}", INITIAL_TEMPERATURE, nominal_initial_displacement));
  LCEExperiment fixed_ends_experiment("lce_identifiability_fixed_ends", ExperimentType::FixedEnds,
                                      normalized_material_parameters, nominal_initial_displacement);
  const double displacement_normalization = std::abs(nominal_initial_displacement);
  const double stress_normalization =
      std::abs(fixed_ends_experiment.evaluateResponse(FINAL_TEMPERATURE, normalized_material_parameters));
  SLIC_ERROR_ROOT_IF(displacement_normalization <= 0.0, "The displacement normalization must be positive.");
  SLIC_ERROR_ROOT_IF(stress_normalization <= 0.0, "The stress normalization must be positive.");
  SLIC_INFO_ROOT(std::format("Free-end displacement normalization: {}", displacement_normalization));
  SLIC_INFO_ROOT(std::format("Fixed-end stress normalization: {}", stress_normalization));

  std::vector<Observation> observations;
  observations.reserve(2 * NUM_TEMPERATURE_SAMPLES);
  std::vector<smith::pseudohessian_identifiability::ObjectiveFunction> objectives;
  objectives.reserve(2 * NUM_TEMPERATURE_SAMPLES);

  const auto add_objectives = [&](const std::string& experiment_name, LCEExperiment& experiment,
                                  double response_normalization) {
    for (int sample = 1; sample <= NUM_TEMPERATURE_SAMPLES; ++sample) {
      const double temperature =
          INITIAL_TEMPERATURE + (FINAL_TEMPERATURE - INITIAL_TEMPERATURE) * sample / NUM_TEMPERATURE_SAMPLES;
      const auto observation_index = observations.size();
      observations.push_back(
          Observation{experiment_name, temperature, 0.0, response_normalization, 0.0, mfem::Vector{}, mfem::Vector{}});
      auto* experiment_pointer = &experiment;
      objectives.emplace_back([&, experiment_pointer, observation_index, temperature, response_normalization](
                                  const std::vector<double>& parameters, double& objective, mfem::Vector& gradient) {
        experiment_pointer->evaluate(temperature, parameters, objective, gradient);
        auto& observation = observations[observation_index];
        observation.response = objective;
        observation.gradient = gradient;

        objective /= response_normalization;
        gradient /= response_normalization;
        observation.normalized_response = objective;
        observation.normalized_gradient = gradient;
      });
    }
  };

  add_objectives("free_end_displacement", free_end_experiment, displacement_normalization);
  add_objectives("fixed_end_axial_stress", fixed_ends_experiment, stress_normalization);

  const auto eigensystem =
      smith::pseudohessian_identifiability::calcEigensystem(normalized_material_parameters, objectives);
  constexpr int TRANSITION_SAMPLE_INDEX = 4;
  verifyGradient("free-end experiment", free_end_experiment, observations[TRANSITION_SAMPLE_INDEX].temperature,
                 normalized_material_parameters, observations[TRANSITION_SAMPLE_INDEX].gradient);
  verifyGradient("fixed-end experiment", fixed_ends_experiment,
                 observations[NUM_TEMPERATURE_SAMPLES + TRANSITION_SAMPLE_INDEX].temperature,
                 normalized_material_parameters,
                 observations[NUM_TEMPERATURE_SAMPLES + TRANSITION_SAMPLE_INDEX].gradient);
  writeObservationTable(observations);
  writeEigensystem(eigensystem);

  const auto& [eigenvalues, eigenvectors] = eigensystem;
  for (int mode = 0; mode < eigenvalues.Size(); ++mode) {
    SLIC_INFO_ROOT(std::format("LCE normalized pseudo-Hessian eigenvalue {}: {}", mode, eigenvalues[mode]));
    for (int parameter_index = 0; parameter_index < NUM_MATERIAL_PARAMETERS; ++parameter_index) {
      SLIC_INFO_ROOT(std::format("  {}: {}", PARAMETER_NAMES[static_cast<std::size_t>(parameter_index)],
                                 eigenvectors[static_cast<std::size_t>(mode)][parameter_index]));
    }
  }

  smith::logger::flush();
  return 0;
}
