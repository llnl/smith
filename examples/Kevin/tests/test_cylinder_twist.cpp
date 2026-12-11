/**
 * @file test_cylinder_twist.cpp
 * @brief Test CSV-driven cylinder rotation and smooth angle interpolation.
 */

#include "smith/smith_config.hpp"
#include "../cylinder_twist.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "smith/infrastructure/application_manager.hpp"

namespace smith::examples::kevin {

TEST(CylinderTwist, ParsesReorderedColumnsWithWhitespaceAndCrLf)
{
  std::istringstream csv(
      "label, \t theta , rest_arclength , ignored\r\n"
      "first, 2.5e-1 , 1.0e1 , unused\r\n"
      "middle, 5.0e-1 , 1.5e1 , unused\r\n"
      "last, 1.25e0 , 3.0e1 , unused\r\n");
  const CylinderTwist twist(csv, -4.0, 4.0);

  EXPECT_DOUBLE_EQ(twist.minArcLength(), 10.0);
  EXPECT_DOUBLE_EQ(twist.maxArcLength(), 30.0);
  EXPECT_NEAR(twist.angle(-4.0), 0.25, 1.0e-12);
  EXPECT_NEAR(twist.angle(-2.0), 0.5, 1.0e-12);
  EXPECT_NEAR(twist.angle(4.0), 1.25, 1.0e-12);
}

TEST(CylinderTwist, MapsArcLengthAffinelyAcrossCylinderHeight)
{
  std::istringstream csv("rest_arclength,theta\n7,2\n11,3");
  const CylinderTwist twist(csv, -32.5, 32.5);

  EXPECT_DOUBLE_EQ(twist.minArcLength(), 7.0);
  EXPECT_DOUBLE_EQ(twist.maxArcLength(), 11.0);
  EXPECT_NEAR(twist.angle(-32.5), 2.0, 1.0e-12);
  EXPECT_NEAR(twist.angle(-16.25), 2.25, 1.0e-12);
  EXPECT_NEAR(twist.angle(0.0), 2.5, 1.0e-12);
  EXPECT_NEAR(twist.angle(16.25), 2.75, 1.0e-12);
  EXPECT_NEAR(twist.angle(32.5), 3.0, 1.0e-12);
}

TEST(CylinderTwist, AcceptsStrictlyIncreasingNegativeArcLengths)
{
  std::istringstream csv("rest_arclength,theta\n-7,-0.5\n-5,0\n-3,0.5\n");
  const CylinderTwist twist(csv, 10.0, 18.0);

  EXPECT_DOUBLE_EQ(twist.minArcLength(), -7.0);
  EXPECT_DOUBLE_EQ(twist.maxArcLength(), -3.0);
  EXPECT_NEAR(twist.angle(10.0), -0.5, 1.0e-12);
  EXPECT_NEAR(twist.angle(12.0), -0.25, 1.0e-12);
  EXPECT_NEAR(twist.angle(14.0), 0.0, 1.0e-12);
  EXPECT_NEAR(twist.angle(18.0), 0.5, 1.0e-12);
}

TEST(CylinderTwist, ClampsQueriesOutsideCylinderBounds)
{
  std::istringstream csv("rest_arclength,theta\n5,-0.75\n9,0.25\n");
  const CylinderTwist twist(csv, -2.0, 6.0);

  EXPECT_NEAR(twist.angle(-3.0), -0.75, 1.0e-12);
  EXPECT_NEAR(twist.angle(-1.0e6), -0.75, 1.0e-12);
  EXPECT_NEAR(twist.angle(7.0), 0.25, 1.0e-12);
  EXPECT_NEAR(twist.angle(1.0e6), 0.25, 1.0e-12);
}

TEST(CylinderTwist, RotatesUsingRadiansAndPreservesRadiusAndHeight)
{
  std::istringstream csv("rest_arclength,theta\n0,0\n4,1.5707963267948966\n");
  const CylinderTwist twist(csv, -2.0, 2.0);
  const std::array<smith::vec3, 4> points = {smith::vec3{2.0, -3.0, -2.0}, smith::vec3{2.0, -3.0, 0.0},
                                             smith::vec3{2.0, -3.0, 2.0}, smith::vec3{0.0, 0.0, 1.0}};
  const std::array<smith::vec3, 4> expected = {smith::vec3{2.0, -3.0, -2.0},
                                               smith::vec3{5.0 / std::sqrt(2.0), -1.0 / std::sqrt(2.0), 0.0},
                                               smith::vec3{3.0, 2.0, 2.0}, smith::vec3{0.0, 0.0, 1.0}};

  EXPECT_NEAR(twist.angle(0.0), std::numbers::pi / 4.0, 1.0e-12);
  for (std::size_t point_index = 0; point_index < points.size(); ++point_index) {
    SCOPED_TRACE(point_index);
    const auto& point = points[point_index];
    const auto rotated = twist.rotate(point);
    EXPECT_NEAR(rotated[0], expected[point_index][0], 1.0e-12);
    EXPECT_NEAR(rotated[1], expected[point_index][1], 1.0e-12);
    EXPECT_DOUBLE_EQ(rotated[2], point[2]);
    EXPECT_NEAR(std::hypot(rotated[0], rotated[1]), std::hypot(point[0], point[1]), 1.0e-12);
  }
}

TEST(CylinderTwist, UnwrapsPiBranchCrossingsInBothDirections)
{
  for (const int direction : {-1, 1}) {
    SCOPED_TRACE(direction);
    std::stringstream csv;
    csv << "rest_arclength,theta\n0," << direction * 3.0 << "\n1," << -direction * 3.0 << '\n';
    const CylinderTwist twist(csv, -1.0, 1.0);

    EXPECT_NEAR(twist.angle(-1.0), direction * 3.0, 1.0e-12);
    EXPECT_NEAR(twist.angle(0.0), direction * std::numbers::pi, 1.0e-12);
    EXPECT_NEAR(twist.angle(1.0), direction * (2.0 * std::numbers::pi - 3.0), 1.0e-12);
    EXPECT_LT(std::abs(twist.angle(1.0) - twist.angle(-1.0)), 0.3);

    const auto rotated = twist.rotate(smith::vec3{1.0, 0.0, 0.0});
    EXPECT_NEAR(rotated[0], -1.0, 1.0e-12);
    EXPECT_NEAR(rotated[1], 0.0, 1.0e-12);
  }
}

TEST(CylinderTwist, AccumulatesUnwrappingAcrossMultipleTurns)
{
  std::istringstream csv("rest_arclength,theta\n0,0\n1,2\n2,-2\n3,0\n4,2\n5,-2\n6,0\n");
  const CylinderTwist twist(csv, 0.0, 6.0);

  EXPECT_NEAR(twist.angle(2.0), 2.0 * std::numbers::pi - 2.0, 1.0e-12);
  EXPECT_NEAR(twist.angle(3.0), 2.0 * std::numbers::pi, 1.0e-12);
  EXPECT_NEAR(twist.angle(5.0), 4.0 * std::numbers::pi - 2.0, 1.0e-12);
  EXPECT_NEAR(twist.angle(6.0), 4.0 * std::numbers::pi, 1.0e-12);
}

TEST(CylinderTwist, InterpolatesNonuniformKnotsWithC1Pchip)
{
  std::istringstream csv("rest_arclength,theta\n2,0\n3,1\n5,1.5\n8,1.25\n");
  const CylinderTwist twist(csv, -3.0, 9.0);

  EXPECT_NEAR(twist.angle(-3.0), 0.0, 1.0e-12);
  EXPECT_NEAR(twist.angle(-1.0), 1.0, 1.0e-12);
  EXPECT_NEAR(twist.angle(3.0), 1.5, 1.0e-12);
  EXPECT_NEAR(twist.angle(9.0), 1.25, 1.0e-12);
  EXPECT_NEAR(twist.angle(1.0), 19.0 / 14.0, 1.0e-12);

  const std::array<double, 2> interior_knots = {-1.0, 3.0};
  const std::array<double, 2> expected_slopes = {3.0 / 14.0, 0.0};
  constexpr double step = 1.0e-4;
  for (std::size_t knot_index = 0; knot_index < interior_knots.size(); ++knot_index) {
    const double coordinate = interior_knots[knot_index];
    SCOPED_TRACE(coordinate);
    const double center = twist.angle(coordinate);
    const double left_slope =
        (3.0 * center - 4.0 * twist.angle(coordinate - step) + twist.angle(coordinate - 2.0 * step)) / (2.0 * step);
    const double right_slope =
        (-3.0 * center + 4.0 * twist.angle(coordinate + step) - twist.angle(coordinate + 2.0 * step)) / (2.0 * step);

    EXPECT_NEAR(left_slope, right_slope, 1.0e-7);
    EXPECT_NEAR(left_slope, expected_slopes[knot_index], 1.0e-7);
    EXPECT_NEAR(right_slope, expected_slopes[knot_index], 1.0e-7);
  }
}

TEST(CylinderTwist, DefaultScaleMatchesExplicitUnitScale)
{
  const std::string contents = "rest_arclength,theta\n2,0\n3,1\n5,1.5\n8,1.25\n";
  std::istringstream default_csv(contents);
  std::istringstream unit_scale_csv(contents);
  const CylinderTwist default_twist(default_csv, -3.0, 9.0);
  const CylinderTwist unit_scale_twist(unit_scale_csv, -3.0, 9.0, 1.0);

  for (const double coordinate : {-4.0, -3.0, -1.0, 1.0, 3.0, 9.0, 10.0}) {
    SCOPED_TRACE(coordinate);
    EXPECT_DOUBLE_EQ(default_twist.angle(coordinate), unit_scale_twist.angle(coordinate));
    const smith::vec3 point{2.0, -3.0, coordinate};
    const auto default_rotated = default_twist.rotate(point);
    const auto unit_scale_rotated = unit_scale_twist.rotate(point);
    for (const int component : {0, 1, 2}) {
      EXPECT_DOUBLE_EQ(default_rotated[component], unit_scale_rotated[component]);
    }
  }
}

TEST(CylinderTwist, ZeroScalePreservesPoints)
{
  std::istringstream csv("rest_arclength,theta\n2,-1\n3,0\n5,0.5\n8,0.25\n");
  const CylinderTwist twist(csv, -3.0, 9.0, 0.0);

  for (const double coordinate : {-4.0, -3.0, -1.0, 1.0, 3.0, 9.0, 10.0}) {
    SCOPED_TRACE(coordinate);
    EXPECT_DOUBLE_EQ(twist.angle(coordinate), 0.0);
    const smith::vec3 point{2.0, -3.0, coordinate};
    const auto rotated = twist.rotate(point);
    for (const int component : {0, 1, 2}) {
      EXPECT_DOUBLE_EQ(rotated[component], point[component]);
    }
  }
}

TEST(CylinderTwist, ScalesAnglesAndRotationsAtSamplesInteriorAndClampedCoordinates)
{
  const std::array<double, 7> coordinates = {-4.0, -3.0, -1.0, 1.0, 3.0, 9.0, 10.0};
  const std::array<double, 7> unscaled_angles = {-1.0, -1.0, 0.0, 5.0 / 14.0, 0.5, 0.25, 0.25};

  for (const double theta_scale : {0.5, 2.0, -0.5, -2.0}) {
    SCOPED_TRACE(theta_scale);
    std::istringstream csv("rest_arclength,theta\n2,-1\n3,0\n5,0.5\n8,0.25\n");
    const CylinderTwist twist(csv, -3.0, 9.0, theta_scale);

    for (std::size_t coordinate_index = 0; coordinate_index < coordinates.size(); ++coordinate_index) {
      const double coordinate = coordinates[coordinate_index];
      SCOPED_TRACE(coordinate);
      const double expected_angle = theta_scale * unscaled_angles[coordinate_index];
      EXPECT_NEAR(twist.angle(coordinate), expected_angle, 1.0e-12);
      const smith::vec3 point{2.0, -3.0, coordinate};
      const auto rotated = twist.rotate(point);
      EXPECT_NEAR(rotated[0], std::cos(expected_angle) * point[0] - std::sin(expected_angle) * point[1], 1.0e-12);
      EXPECT_NEAR(rotated[1], std::sin(expected_angle) * point[0] + std::cos(expected_angle) * point[1], 1.0e-12);
      EXPECT_DOUBLE_EQ(rotated[2], point[2]);
    }
  }
}

TEST(CylinderTwist, ScalesAnglesAfterUnwrapping)
{
  for (const int direction : {-1, 1}) {
    SCOPED_TRACE(direction);
    std::stringstream csv;
    csv << "rest_arclength,theta\n0," << direction * 3.0 << "\n1," << -direction * 3.0 << '\n';
    const CylinderTwist twist(csv, -1.0, 1.0, 0.5);

    EXPECT_NEAR(twist.angle(-1.0), direction * 1.5, 1.0e-12);
    EXPECT_NEAR(twist.angle(0.0), direction * std::numbers::pi / 2.0, 1.0e-12);
    EXPECT_NEAR(twist.angle(1.0), direction * (std::numbers::pi - 1.5), 1.0e-12);
    EXPECT_LT(std::abs(twist.angle(1.0) - twist.angle(-1.0)), 0.15);

    const auto rotated = twist.rotate(smith::vec3{1.0, 0.0, 0.0});
    EXPECT_NEAR(rotated[0], 0.0, 1.0e-12);
    EXPECT_NEAR(rotated[1], direction, 1.0e-12);
    EXPECT_DOUBLE_EQ(rotated[2], 0.0);
  }
}

TEST(CylinderTwist, RejectsNonfiniteScales)
{
  constexpr double infinity = std::numeric_limits<double>::infinity();
  constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
  for (const double theta_scale : {infinity, -infinity, not_a_number}) {
    SCOPED_TRACE(theta_scale);
    std::istringstream csv("rest_arclength,theta\n0,0\n1,0\n");
    EXPECT_THROW(CylinderTwist(csv, -1.0, 1.0, theta_scale), std::invalid_argument);
  }
}

TEST(CylinderTwist, RejectsScalesThatOverflowUnwrappedSamples)
{
  constexpr double large_scale = std::numeric_limits<double>::max() / 4.0;
  for (const double theta_scale : {large_scale, -large_scale}) {
    SCOPED_TRACE(theta_scale);
    for (const char* contents : {"rest_arclength,theta\n0,5\n1,5\n", "rest_arclength,theta\n0,0\n1,2\n2,-2\n3,2\n4,0\n",
                                 "rest_arclength,theta\n0,0\n1,-2\n2,2\n3,-2\n4,0\n"}) {
      SCOPED_TRACE(contents);
      std::istringstream csv(contents);
      EXPECT_THROW(CylinderTwist(csv, -1.0, 1.0, theta_scale), std::invalid_argument);
    }
  }
}

TEST(CylinderTwist, AcceptsLargeFiniteScalesWhenSampleAnglesRemainFinite)
{
  constexpr double max_finite = std::numeric_limits<double>::max();
  for (const double theta_scale : {max_finite, -max_finite}) {
    SCOPED_TRACE(theta_scale);
    std::istringstream csv("rest_arclength,theta\n0,0.25\n1,0.5\n");
    const CylinderTwist twist(csv, 0.0, 2.0, theta_scale);

    EXPECT_DOUBLE_EQ(twist.angle(0.0), theta_scale * 0.25);
    EXPECT_DOUBLE_EQ(twist.angle(1.0), theta_scale * 0.375);
    EXPECT_DOUBLE_EQ(twist.angle(2.0), theta_scale * 0.5);
  }
}

TEST(CylinderTwist, RejectsMissingRequiredHeaders)
{
  for (const char* contents : {"", "arclength,theta\n0,0\n1,1\n", "rest_arclength,angle\n0,0\n1,1\n",
                               "rest_arclength\n0\n1\n", "theta\n0\n1\n", ",\n0,0\n1,1\n"}) {
    SCOPED_TRACE(contents);
    std::istringstream csv(contents);
    EXPECT_THROW(CylinderTwist(csv, -1.0, 1.0), std::invalid_argument);
  }
}

TEST(CylinderTwist, RejectsMalformedNumericCells)
{
  for (const std::string value : {"abc", "1oops", "1.2.3", "1e", "++1"}) {
    for (const int column : {0, 1}) {
      SCOPED_TRACE(value);
      SCOPED_TRACE(column);
      std::istringstream csv("rest_arclength,theta\n0,0\n" + (column == 0 ? value + ",1\n" : "1," + value + "\n"));
      EXPECT_THROW(CylinderTwist(csv, -1.0, 1.0), std::invalid_argument);
    }
  }
}

TEST(CylinderTwist, RejectsMissingRequiredCells)
{
  for (const char* contents :
       {"rest_arclength,theta\n0,0\n1\n", "rest_arclength,theta\n0,0\n,1\n", "rest_arclength,theta\n0,0\n1,\n",
        "rest_arclength,theta\n0,0\n1, \t\n", "rest_arclength,theta\n0,0\n \t,1\n",
        "rest_arclength,extra,theta\n0,unused,0\n1,unused\n"}) {
    SCOPED_TRACE(contents);
    std::istringstream csv(contents);
    EXPECT_THROW(CylinderTwist(csv, -1.0, 1.0), std::invalid_argument);
  }
}

TEST(CylinderTwist, RejectsNonfiniteAndOverflowingValues)
{
  for (const std::string value : {"nan", "inf", "-inf", "1e9999", "-1e9999"}) {
    const std::array<std::string, 4> invalid_csvs = {
        "rest_arclength,theta\n" + value + ",0\n1,1\n", "rest_arclength,theta\n0," + value + "\n1,1\n",
        "rest_arclength,theta\n0,0\n" + value + ",1\n", "rest_arclength,theta\n0,0\n1," + value + "\n"};
    for (const auto& contents : invalid_csvs) {
      SCOPED_TRACE(contents);
      std::istringstream csv(contents);
      EXPECT_THROW(CylinderTwist(csv, -1.0, 1.0), std::invalid_argument);
    }
  }
}

TEST(CylinderTwist, RejectsNonmonotoneOrDuplicateArcLengths)
{
  for (const char* contents : {"rest_arclength,theta\n2,0\n1,1\n", "rest_arclength,theta\n0,0\n2,1\n1,2\n",
                               "rest_arclength,theta\n1,0\n1,1\n", "rest_arclength,theta\n0,0\n1,1\n1,2\n"}) {
    SCOPED_TRACE(contents);
    std::istringstream csv(contents);
    EXPECT_THROW(CylinderTwist(csv, -1.0, 1.0), std::invalid_argument);
  }
}

TEST(CylinderTwist, RejectsFewerThanTwoDataRows)
{
  for (const char* contents : {"rest_arclength,theta\n", "rest_arclength,theta\n0,0\n"}) {
    SCOPED_TRACE(contents);
    std::istringstream csv(contents);
    EXPECT_THROW(CylinderTwist(csv, -1.0, 1.0), std::invalid_argument);
  }
}

TEST(CylinderTwist, RejectsInvalidCylinderBounds)
{
  constexpr double infinity = std::numeric_limits<double>::infinity();
  constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
  constexpr double max_finite = std::numeric_limits<double>::max();
  const std::array<std::array<double, 2>, 10> invalid_bounds = {std::array{0.0, 0.0},
                                                                std::array{1.0, -1.0},
                                                                std::array{not_a_number, 1.0},
                                                                std::array{0.0, not_a_number},
                                                                std::array{-infinity, 1.0},
                                                                std::array{infinity, 1.0},
                                                                std::array{0.0, infinity},
                                                                std::array{0.0, -infinity},
                                                                std::array{-infinity, infinity},
                                                                std::array{-max_finite, max_finite}};

  for (const auto& bounds : invalid_bounds) {
    SCOPED_TRACE(testing::Message() << "z_min=" << bounds[0] << ", z_max=" << bounds[1]);
    std::istringstream csv("rest_arclength,theta\n0,0\n1,1\n");
    EXPECT_THROW(CylinderTwist(csv, bounds[0], bounds[1]), std::invalid_argument);
  }
}

}  // namespace smith::examples::kevin

int main(int argc, char* argv[])
{
  testing::InitGoogleTest(&argc, argv);
  smith::ApplicationManager application_manager(argc, argv);
  return RUN_ALL_TESTS();
}
