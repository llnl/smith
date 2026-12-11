/**
 * @file cylinder_twist.hpp
 * @brief Smooth reference-cylinder rotation from tabulated arc length and angle.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <format>
#include <istream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "smith/smith_config.hpp"

#include "smith/numerics/pchip.hpp"

namespace smith::examples::kevin {

class CylinderTwist {
 public:
  CylinderTwist(std::istream& csv, double z_min, double z_max, double theta_scale = 1.0)
      : CylinderTwist(readSamples(csv), z_min, z_max, theta_scale)
  {
  }

  double angle(double z_coordinate) const
  {
    const double fraction = std::clamp((z_coordinate - z_min_) / (z_max_ - z_min_), 0.0, 1.0);
    return theta_scale_ * spline_.view()(std::lerp(arclength_min_, arclength_max_, fraction));
  }

  vec3 rotate(const vec3& point) const
  {
    const double theta = angle(point[2]);
    const double cosine = std::cos(theta);
    const double sine = std::sin(theta);
    return {cosine * point[0] - sine * point[1], sine * point[0] + cosine * point[1], point[2]};
  }

  double minArcLength() const { return arclength_min_; }
  double maxArcLength() const { return arclength_max_; }

 private:
  struct Samples {
    std::vector<double> arclength;
    std::vector<double> theta;
  };

  CylinderTwist(const Samples& samples, double z_min, double z_max, double theta_scale)
      : spline_(samples.arclength, samples.theta),
        arclength_min_(samples.arclength.front()),
        arclength_max_(samples.arclength.back()),
        z_min_(z_min),
        z_max_(z_max),
        theta_scale_(theta_scale)
  {
    if (!std::isfinite(z_min_) || !std::isfinite(z_max_) || !std::isfinite(z_max_ - z_min_) || z_max_ <= z_min_) {
      throw std::invalid_argument("The cylinder must have finite bounds with z_max greater than z_min");
    }
    if (!std::isfinite(theta_scale_)) {
      throw std::invalid_argument("The theta scale must be finite");
    }
    for (const double theta : samples.theta) {
      if (!std::isfinite(theta_scale_ * theta)) {
        throw std::invalid_argument("The scaled theta samples must be finite");
      }
    }
  }

  static std::string trim(const std::string& text)
  {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      return {};
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
  }

  static std::vector<std::string> splitRow(const std::string& line)
  {
    std::istringstream row(line);
    std::vector<std::string> cells;
    std::string cell;
    while (std::getline(row, cell, ',')) {
      cells.push_back(trim(cell));
    }
    if (!line.empty() && line.back() == ',') {
      cells.emplace_back();
    }
    return cells;
  }

  static double readNumber(const std::string& cell, std::size_t line_number, const std::string& column)
  {
    std::size_t parsed_size = 0;
    double value = 0.0;
    try {
      value = std::stod(cell, &parsed_size);
    } catch (const std::exception&) {
      throw std::invalid_argument(std::format("Invalid {} value on CSV line {}", column, line_number));
    }
    if (parsed_size != cell.size() || !std::isfinite(value)) {
      throw std::invalid_argument(std::format("Expected a finite {} value on CSV line {}", column, line_number));
    }
    return value;
  }

  static Samples readSamples(std::istream& csv)
  {
    std::string line;
    if (!std::getline(csv, line)) {
      throw std::invalid_argument("The theta CSV is empty or unreadable");
    }
    if (line.starts_with("\xEF\xBB\xBF")) {
      line.erase(0, 3);
    }
    const auto columns = splitRow(line);
    auto column_index = [&](const std::string& name) {
      if (std::count(columns.begin(), columns.end(), name) != 1) {
        throw std::invalid_argument(std::format("The theta CSV must contain exactly one '{}' column", name));
      }
      return static_cast<std::size_t>(std::find(columns.begin(), columns.end(), name) - columns.begin());
    };
    const auto arclength_column = column_index("rest_arclength");
    const auto theta_column = column_index("theta");

    Samples samples;
    double previous_raw_angle = 0.0;
    std::size_t line_number = 1;
    while (std::getline(csv, line)) {
      ++line_number;
      if (trim(line).empty()) {
        continue;
      }
      const auto cells = splitRow(line);
      if (cells.size() != columns.size()) {
        throw std::invalid_argument(std::format("Unexpected number of columns on CSV line {}", line_number));
      }
      const double arclength = readNumber(cells[arclength_column], line_number, "rest_arclength");
      const double raw_angle = readNumber(cells[theta_column], line_number, "theta");
      double theta = raw_angle;
      if (!samples.arclength.empty()) {
        if (arclength <= samples.arclength.back()) {
          throw std::invalid_argument(std::format("rest_arclength must increase strictly on CSV line {}", line_number));
        }
        theta = samples.theta.back() + std::remainder(raw_angle - previous_raw_angle, 2.0 * std::numbers::pi);
      }
      samples.arclength.push_back(arclength);
      samples.theta.push_back(theta);
      previous_raw_angle = raw_angle;
    }
    if (csv.bad()) {
      throw std::invalid_argument("Failed to read the theta CSV");
    }
    if (samples.arclength.size() < 2) {
      throw std::invalid_argument("The theta CSV requires at least two samples");
    }
    if (!std::isfinite(samples.arclength.back() - samples.arclength.front())) {
      throw std::invalid_argument("The theta CSV arc-length interval must be finite");
    }
    return samples;
  }

  PchipData spline_;
  double arclength_min_;
  double arclength_max_;
  double z_min_;
  double z_max_;
  double theta_scale_;
};

}  // namespace smith::examples::kevin
