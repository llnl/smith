/**
 * @file test_zhang_lce_material.cpp
 * @brief Check Zhang LCE energy, stress, automatic differentiation, and temperature coupling.
 */

#include "smith/smith_config.hpp"
#include "../zhang_lce_material.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "smith/infrastructure/application_manager.hpp"
#include "smith/numerics/functional/dual.hpp"

namespace smith::examples::kevin {
namespace {

const tensor<double, 3, 3> displacement_gradient{{{0.12, 0.08, -0.03}, {0.02, -0.04, 0.05}, {0.01, -0.02, 0.07}}};

auto makeMaterial() { return LiquidCrystalElastomerZhang(1.0, 100.0 / 2.9, 0.6, 0.4, 1000.0 / 3.0); }

}  // namespace

TEST(ZhangLCE, MatchesReferenceEnergyAndStress)
{
  const auto material = makeMaterial();
  LiquidCrystalElastomerZhang::State state;
  const tensor<double, 3, 3> reference_gradient{{{0.12, 0.18, -0.07}, {0.04, -0.07, 0.11}, {-0.03, 0.09, 0.06}}};
  const tensor<double, 3, 3> expected_stress{{{34.849281053849, 19.925415890421, -12.228057373308},
                                              {13.312414118128, 19.004824418561, -3.553564307676},
                                              {-9.147366488010, -4.274022024048, 17.136534089773}}};
  const auto stress = material(state, reference_gradient, tuple{0.25}, tuple{0.7}, tuple{-0.4});
  const auto energy = material.calculateStrainEnergy(state, reference_gradient, tuple{0.25}, tuple{0.7}, tuple{-0.4});
  EXPECT_NEAR(norm(stress - expected_stress), 0.0, 2.0e-12);
  EXPECT_NEAR(energy, 49.562369928791707, 1.0e-12);
}

TEST(ZhangLCE, StressIsEnergyGradient)
{
  const auto material = makeMaterial();
  LiquidCrystalElastomerZhang::State state;
  const auto order_parameter = tuple{0.25, zero{}};
  const auto gamma = tuple{0.37, zero{}};
  const auto eta = tuple{-0.28, zero{}};
  const auto stress = material(state, displacement_gradient, order_parameter, gamma, eta);
  const auto energy =
      material.calculateStrainEnergy(state, make_dual(displacement_gradient), order_parameter, gamma, eta);
  const auto energy_gradient = get_gradient(energy);
  constexpr double increment = 1.0e-6;

  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      auto forward = displacement_gradient;
      auto backward = displacement_gradient;
      forward(row, column) += increment;
      backward(row, column) -= increment;
      const double finite_difference = (material.calculateStrainEnergy(state, forward, order_parameter, gamma, eta) -
                                        material.calculateStrainEnergy(state, backward, order_parameter, gamma, eta)) /
                                       (2.0 * increment);
      EXPECT_NEAR(stress(row, column), finite_difference, 1.0e-7);
      EXPECT_NEAR(stress(row, column), energy_gradient(row, column), 1.0e-12);
    }
  }
}

TEST(ZhangLCE, StressTangentMatchesFiniteDifferences)
{
  const auto material = makeMaterial();
  LiquidCrystalElastomerZhang::State state;
  const auto stress = material(state, make_dual(displacement_gradient), tuple{0.25}, tuple{0.37}, tuple{-0.28});
  const auto tangent = get_gradient(stress);
  constexpr double increment = 1.0e-6;
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      auto forward = displacement_gradient;
      auto backward = displacement_gradient;
      forward(row, column) += increment;
      backward(row, column) -= increment;
      const auto finite_difference = (material(state, forward, tuple{0.25}, tuple{0.37}, tuple{-0.28}) -
                                      material(state, backward, tuple{0.25}, tuple{0.37}, tuple{-0.28})) /
                                     (2.0 * increment);
      for (int stress_row = 0; stress_row < 3; ++stress_row) {
        for (int stress_column = 0; stress_column < 3; ++stress_column) {
          EXPECT_NEAR(tangent(stress_row, stress_column, row, column), finite_difference(stress_row, stress_column),
                      2.0e-7);
        }
      }
    }
  }
}

TEST(ZhangLCE, StressAndEnergyAreFrameIndifferent)
{
  const auto material = makeMaterial();
  LiquidCrystalElastomerZhang::State state;
  const double angle = 0.61;
  const tensor<double, 3, 3> rotation{
      {{std::cos(angle), -std::sin(angle), 0.0}, {std::sin(angle), std::cos(angle), 0.0}, {0.0, 0.0, 1.0}}};
  const auto rotated_gradient = dot(rotation, displacement_gradient + Identity<3>()) - Identity<3>();
  const auto stress = material(state, displacement_gradient, tuple{0.25}, tuple{0.37}, tuple{-0.28});
  const auto rotated_stress = material(state, rotated_gradient, tuple{0.25}, tuple{0.37}, tuple{-0.28});
  EXPECT_NEAR(norm(rotated_stress - dot(rotation, stress)), 0.0, 1.0e-12);
  EXPECT_NEAR(material.calculateStrainEnergy(state, displacement_gradient, tuple{0.25}, tuple{0.37}, tuple{-0.28}),
              material.calculateStrainEnergy(state, rotated_gradient, tuple{0.25}, tuple{0.37}, tuple{-0.28}), 1.0e-12);
}

TEST(ZhangLCE, PureDilationHasOnlyVolumetricStress)
{
  const auto material = makeMaterial();
  LiquidCrystalElastomerZhang::State state;
  constexpr double stretch = 1.1;
  const auto dilation_gradient = tensor<double, 3, 3>{} + (stretch - 1.0) * Identity<3>();
  const auto stress =
      material(state, dilation_gradient, tuple{material.initial_order_param_}, tuple{0.37}, tuple{-0.28});
  const auto expected = material.bulk_mod_ * std::log(stretch * stretch * stretch) / stretch * Identity<3>();
  EXPECT_NEAR(norm(stress - expected), 0.0, 1.0e-12);
}

TEST(ZhangLCE, TemperatureAdapterStartsStressFreeAndActuatesAlongEachDirector)
{
  const tensor<double, 3, 3> zero_gradient{};
  const TimeInfo time_info(0.0, 1.0);
  for (int director_axis = 0; director_axis < 3; ++director_axis) {
    for (double initial_temperature : {300.0, 340.0}) {
      const ThermomechanicalZhangLCE material(initial_temperature, director_axis);
      ThermomechanicalZhangLCE::State state;
      const auto initial_stress = material(time_info, state, zero_gradient, zero_gradient, tuple{initial_temperature});
      const auto hot_stress = material(time_info, state, zero_gradient, zero_gradient, tuple{400.0});
      EXPECT_NEAR(norm(initial_stress), 0.0, 1.0e-12);
      EXPECT_GT(hot_stress(director_axis, director_axis), 0.0);
      EXPECT_NEAR(tr(hot_stress), 0.0, 1.0e-12);
      for (int row = 0; row < 3; ++row) {
        if (row != director_axis) EXPECT_LT(hot_stress(row, row), 0.0);
        for (int column = 0; column < 3; ++column) {
          if (row != column) EXPECT_NEAR(hot_stress(row, column), 0.0, 1.0e-12);
        }
      }
    }
  }
}

TEST(ZhangLCE, TemperatureSensitivityMatchesFiniteDifferences)
{
  const ThermomechanicalZhangLCE material;
  ThermomechanicalZhangLCE::State state;
  const TimeInfo time_info(0.0, 1.0);
  constexpr double temperature = 350.0;
  constexpr double increment = 1.0e-4;
  const auto stress =
      material(time_info, state, displacement_gradient, displacement_gradient, tuple{make_dual(temperature)});
  const auto finite_difference =
      (material(time_info, state, displacement_gradient, displacement_gradient, tuple{temperature + increment}) -
       material(time_info, state, displacement_gradient, displacement_gradient, tuple{temperature - increment})) /
      (2.0 * increment);
  EXPECT_NEAR(norm(get_gradient(stress) - finite_difference), 0.0, 1.0e-8);
  EXPECT_DOUBLE_EQ(ThermomechanicalZhangLCE::orderParameter(350.0), 0.3);
}

TEST(ZhangLCE, RejectsInvalidMaterialParameters)
{
  const double not_a_number = std::numeric_limits<double>::quiet_NaN();
  const double infinity = std::numeric_limits<double>::infinity();
  EXPECT_THROW(LiquidCrystalElastomerZhang(0.0, 1.0, 0.6, 0.4, 1.0), std::invalid_argument);
  EXPECT_THROW(LiquidCrystalElastomerZhang(1.0, -1.0, 0.6, 0.4, 1.0), std::invalid_argument);
  EXPECT_THROW(LiquidCrystalElastomerZhang(1.0, 1.0, 1.0, 0.4, 1.0), std::invalid_argument);
  EXPECT_THROW(LiquidCrystalElastomerZhang(1.0, 1.0, 0.0, 0.4, 1.0), std::invalid_argument);
  EXPECT_THROW(LiquidCrystalElastomerZhang(1.0, 1.0, not_a_number, 0.4, 1.0), std::invalid_argument);
  EXPECT_THROW(LiquidCrystalElastomerZhang(1.0, 1.0, 0.6, infinity, 1.0), std::invalid_argument);
  EXPECT_THROW(LiquidCrystalElastomerZhang(1.0, 1.0, 0.6, 0.4, 0.0), std::invalid_argument);
  EXPECT_THROW(ThermomechanicalZhangLCE(300.0, 3), std::invalid_argument);
  EXPECT_THROW(ThermomechanicalZhangLCE(-300.0), std::invalid_argument);
}

}  // namespace smith::examples::kevin

int main(int argc, char* argv[])
{
  testing::InitGoogleTest(&argc, argv);
  smith::ApplicationManager application_manager(argc, argv);
  return RUN_ALL_TESTS();
}
