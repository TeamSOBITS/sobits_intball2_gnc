#pragma once

#include "sobits_intball2_gnc_cpp/guidance/corridor_qp/corridor_qp_solver.hpp"

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace sobits_intball2_gnc::guidance::astrobee_qp
{

using corridor_qp::HalfSpace;
using corridor_qp::SegmentCorridor;

struct AstrobeeQpConfig
{
  Eigen::Vector3d p0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d v0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d a0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_end = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_tail = Eigen::Vector3d::Zero();
  int n_corridor_samples = 9;
  bool fix_var_scale = true;
  double eps = 1e-5;
  int max_iter = 50000;
  double time_limit_s = 0.65;
  bool polish = false;
};

struct AstrobeeQpResult
{
  bool success = false;
  std::string status;
  // Flat knot states shaped (3, n_seg + 1, 4): [p, v, a, j] per knot & axis.
  std::vector<double> knot_vals_flat;
  // Flat degree-7 monomial coefficients shaped (3, n_seg, 8) in normalized tau in [0, 1].
  std::vector<double> coeffs_flat;
};

AstrobeeQpResult solveAstrobeeQp(
    const std::vector<double>& seg_times,
    const std::vector<SegmentCorridor>& corridors,
    const Eigen::MatrixXd& wrench_H_world,
    const Eigen::VectorXd& wrench_h,
    const AstrobeeQpConfig& cfg,
    const std::vector<double>& warm_knot_vals_flat = {});

}  // namespace sobits_intball2_gnc::guidance::astrobee_qp
