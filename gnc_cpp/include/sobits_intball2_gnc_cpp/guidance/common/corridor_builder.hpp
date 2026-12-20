#pragma once

#include <Eigen/Dense>
#include <string>
#include <utility>
#include <vector>

namespace sobits_intball2_gnc::guidance::common
{

enum class InsidePointPolicy
{
  StrictFail,           // strict mode: fail if dist <= infl
  RelaxKeepDegenerate,  // relax offset (clamped by safety floor); dist < eps -> structured failure
  RelaxSkipDegenerate,  // gcopter_minco: relax offset (clamped by safety floor); dist < eps -> ++n_degenerate_skipped, skip
};

enum class SfcBackend
{
  kBox,   // Axis-aligned box + normal-aware thinned separating planes (default)
  kEmvp,  // Hardened clean-room EMVP (RILS ellipsoid + greedy tangent separation)
  kFiri,  // Hardened clean-room FIRI (iterative MVIE + greedy tangent separation)
};

SfcBackend parseSfcBackend(const std::string& name);
const char* sfcBackendName(SfcBackend backend);

struct CorridorPlane
{
  Eigen::Vector3d point = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();  // Unit inward normal: normal.dot(x - point) >= 0 is safe
  // Actual clearance offset (m) applied from the generating obstacle point, or -1.0 if unspecified.
  double applied_offset_m = -1.0;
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

  // CB-01: Pluggable SFC backend ("box" | "emvp" | "firi"). Defaults to kBox for backward compatibility.
  SfcBackend sfc_backend = SfcBackend::kBox;
  // Number of core iterations (0 = backend default: 1 for kEmvp, 2 for kFiri).
  int sfc_iterations = 0;
  // Explicit voxel half-resolution margin (m) added to layer inflations in kEmvp/kFiri (5 cm voxel -> 0.025 m).
  double voxel_half_res_m = 0.025;
  // Optional world bounding box clamp for kEmvp/kFiri outer box faces (folded into seg.lo/seg.hi).
  bool use_world_bounds = false;
  Eigen::Vector3d world_lo = Eigen::Vector3d::Constant(-1.0e6);
  Eigen::Vector3d world_hi = Eigen::Vector3d::Constant(1.0e6);
  // Minimum point-to-segment distance (m) below which kEmvp/kFiri returns structured failure instead of unsafe fallback.
  double singular_dist_m = 1.0e-3;

  // CB-02: Hard clearance safety floor (m). Default 0.125 m = 0.100 m Int-Ball2 body radius + 0.025 m voxel half-res.
  // Relaxation cannot push any obstacle plane closer than min(layer_infl, min_safe_clearance_m).
  // Set to 0.0 to disable floor clamping explicitly.
  double min_safe_clearance_m = 0.125;

  // Phase 2A: Hard rejection floor for human/dynamic layer (default 0.0 = disabled).
  // When > 0.0, if relaxation would push human_layer_index below min(layer_infl, human_hard_floor_m),
  // corridor building fails safely instead of silently shrinking human margin.
  double human_hard_floor_m = 0.0;
  int human_layer_index = 0;
  // Optional static layer index (default -1). When >= 0, voxel_half_res_m is NOT added to that layer.
  int static_layer_index = -1;
  // Gap 2 start-escape static clearance floor (m). Default 0.0 = disabled.
  // When > 0.0 and static_layer_index >= 0, applies ONLY to segment 0 static points
  // whose closest point on segment 0 lies within start_escape_max_m of waypoints[0].
  double start_escape_static_floor_m = 0.0;
  double start_escape_max_m = 0.25;
  // Optional per-layer hard floor (m) indexed by point_sets index (0.0 or omitted = disabled).
  std::vector<double> layer_hard_floor_m;

  // CB-M1: Normal-aware plane deduplication thresholds for kBox mode.
  // Candidate planes with dot(n_cand, n_acc) > plane_normal_cos_thresh are deduplicated if their
  // parallel offset along n_acc is <= plane_parallel_offset_m (coplanar or dominated).
  double plane_normal_cos_thresh = 0.95;
  double plane_parallel_offset_m = 0.05;
};

struct CorridorBuildResult
{
  bool ok = true;
  std::string error;
  std::vector<CorridorSegment> segments;
  int n_planes = 0;
  int n_relaxed = 0;
  std::vector<int> n_relaxed_by_layer;
  int n_floor_clamped = 0;
  int n_degenerate_skipped = 0;
};

// Build per-segment axis-aligned bounding boxes and separating half-spaces
// from layered point clouds (e.g. depth points + static wall points).
// Each layer is (points_Nx3, inflation_m).
CorridorBuildResult buildCorridorPlanesFromPoints(
    const Eigen::MatrixXd& waypoints,
    const std::vector<std::pair<Eigen::MatrixXd, double>>& point_sets,
    const CorridorBuildConfig& cfg = CorridorBuildConfig{});

// Exact Chebyshev inscribed-ball radius (m) of a single CorridorSegment (lo/hi + planes).
// Returns 0.0 if empty, unbounded, or infeasible.
double computeSegmentChebyshevRadius(const CorridorSegment& seg);

// Exact Chebyshev inscribed-ball radius (m) of the intersection P_a ∩ P_b of two segments.
// Returns 0.0 if empty, unbounded, or infeasible.
double computeOverlapChebyshevRadius(const CorridorSegment& seg_a, const CorridorSegment& seg_b);

}  // namespace sobits_intball2_gnc::guidance::common
