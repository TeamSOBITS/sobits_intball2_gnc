#pragma once

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace sobits_intball2_gnc::guidance::common
{

enum class InsidePointPolicy
{
  StrictFail,           // corridor_qp: fail if dist <= infl
  RelaxKeepDegenerate,  // astrobee_qp: relax offset; dist < eps -> (occ, +Z) candidate
  RelaxSkipDegenerate,  // gcopter_minco: relax offset; dist < eps -> ++n_relaxed, skip
};

struct CorridorPlane
{
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
};

struct CorridorSegment
{
  Eigen::Vector3d lo = Eigen::Vector3d::Zero();
  Eigen::Vector3d hi = Eigen::Vector3d::Zero();
  std::vector<CorridorPlane> planes;
};

struct CorridorBuildConfig
{
  double corridor_expand_m = 0.35;
  double influence_m = 0.9;
  double sample_step_m = 0.05;
  int max_planes = 32;
  double plane_spacing_m = 0.15;
  double relax_margin_m = 0.005;
  double degenerate_eps = 1e-9;
  InsidePointPolicy inside_policy = InsidePointPolicy::RelaxSkipDegenerate;
};

struct CorridorBuildResult
{
  bool ok = true;
  std::string error;
  std::vector<CorridorSegment> segments;
  int n_planes = 0;
  int n_relaxed = 0;
};

// Build per-segment axis-aligned bounding boxes and thinned separating half-spaces
// from layered point clouds (e.g. depth points + static wall points).
// Each layer is (points_Nx3, inflation_m).
CorridorBuildResult buildCorridorPlanesFromPoints(
    const Eigen::MatrixXd& waypoints,
    const std::vector<std::pair<Eigen::MatrixXd, double>>& point_sets,
    const CorridorBuildConfig& cfg = CorridorBuildConfig{});

}  // namespace sobits_intball2_gnc::guidance::common
