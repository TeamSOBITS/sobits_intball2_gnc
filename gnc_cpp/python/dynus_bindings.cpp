#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "array_conversion.hpp"
#include "sobits_intball2_gnc_cpp/guidance/dynus/dynus_solver.hpp"

namespace py = pybind11;

namespace
{

using sobits_intball2_gnc::python_bindings::ArrayIn;
using sobits_intball2_gnc::python_bindings::fromMatrix;
using sobits_intball2_gnc::python_bindings::fromVector;
using sobits_intball2_gnc::python_bindings::toEigenMatrix;
using sobits_intball2_gnc::python_bindings::toEigenVector3d;
using sobits_intball2_gnc::python_bindings::toEigenVectorXd;

namespace dyn = sobits_intball2_gnc::guidance::dynus;

std::vector<dyn::SegmentCorridor> parseCorridors(const py::sequence& corridor_seq)
{
  std::vector<dyn::SegmentCorridor> corridors;
  corridors.reserve(corridor_seq.size());
  for (const py::handle& item_h : corridor_seq)
  {
    py::sequence item = py::reinterpret_borrow<py::sequence>(item_h);
    if (item.size() != 3)
    {
      throw std::invalid_argument("Each corridor entry must be a 3-tuple (lo, hi, planes)");
    }
    dyn::SegmentCorridor sc;
    sc.lo = toEigenVector3d(ArrayIn::ensure(item[0]), "corridor.lo");
    sc.hi = toEigenVector3d(ArrayIn::ensure(item[1]), "corridor.hi");
    py::sequence planes_seq = py::reinterpret_borrow<py::sequence>(item[2]);
    sc.planes.reserve(planes_seq.size());
    for (const py::handle& pl_h : planes_seq)
    {
      py::sequence pl = py::reinterpret_borrow<py::sequence>(pl_h);
      if (pl.size() != 2)
      {
        throw std::invalid_argument("Each corridor plane must be a 2-tuple (point, normal)");
      }
      dyn::HalfSpace hs;
      hs.point = toEigenVector3d(ArrayIn::ensure(pl[0]), "plane.point");
      hs.normal = toEigenVector3d(ArrayIn::ensure(pl[1]), "plane.normal");
      sc.planes.push_back(hs);
    }
    corridors.push_back(std::move(sc));
  }
  return corridors;
}

std::vector<Eigen::Vector3d> parseWaypoints(const ArrayIn& waypoints_arr)
{
  const Eigen::MatrixXd mat = toEigenMatrix<Eigen::MatrixXd>(waypoints_arr, "waypoints", -1, 3);
  std::vector<Eigen::Vector3d> wps;
  wps.reserve(static_cast<std::size_t>(mat.rows()));
  for (Eigen::Index i = 0; i < mat.rows(); ++i)
  {
    wps.emplace_back(mat(i, 0), mat(i, 1), mat(i, 2));
  }
  return wps;
}

Eigen::MatrixXd parseOptionalMatrix3Cols(const std::optional<ArrayIn>& arr_opt, const char* name)
{
  if (!arr_opt.has_value())
  {
    return Eigen::MatrixXd(0, 3);
  }
  const ArrayIn& arr = *arr_opt;
  if (arr.ndim() == 2 && arr.shape(0) == 0 && (arr.shape(1) == 3 || arr.shape(1) == 0))
  {
    return Eigen::MatrixXd(0, 3);
  }
  return toEigenMatrix<Eigen::MatrixXd>(arr, name, -1, 3);
}

Eigen::VectorXd parseOptionalVectorXd(const std::optional<ArrayIn>& arr_opt, const char* name)
{
  if (!arr_opt.has_value())
  {
    return Eigen::VectorXd(0);
  }
  return toEigenVectorXd(*arr_opt, name);
}

Eigen::Vector3d parseOptionalVector3d(const std::optional<ArrayIn>& arr_opt,
                                      const char* name,
                                      const Eigen::Vector3d& fallback)
{
  if (!arr_opt.has_value())
  {
    return fallback;
  }
  return toEigenVector3d(*arr_opt, name);
}

}  // namespace

void registerDynus(py::module_& m)
{
  m.def(
      "dynus_bezier_to_minvo_matrix",
      []() { return fromMatrix(dyn::bezierToMinvoMatrix()); },
      "Return the 4x4 cubic Bezier -> MINVO control-point conversion matrix M_be2mv.");

  m.def(
      "solve_dynus_traj",
      [](const ArrayIn& waypoints_arr,
         const std::vector<double>& base_seg_times,
         const py::sequence& corridor_seq,
         const ArrayIn& v0_arr,
         const ArrayIn& a0_arr,
         const ArrayIn& v_goal_arr,
         double v_max,
         const std::optional<ArrayIn>& a_max_axis_opt,
         double j_max,
         double mass,
         const std::optional<ArrayIn>& wrench_H_opt,
         const std::optional<ArrayIn>& wrench_h_opt,
         const std::vector<double>& time_factors,
         double w_jerk,
         double w_wp,
         double w_goal_pos,
         double w_goal_vel,
         double a0_proj_ratio,
         double a0_decay,
         int max_a0_decays,
         double eps,
         int max_iter,
         double time_limit_s,
         bool polish,
         double feasibility_tol,
         double total_time_budget_s) {
        const auto wps = parseWaypoints(waypoints_arr);
        const auto corridors = parseCorridors(corridor_seq);
        const Eigen::MatrixXd wrench_H_world =
            parseOptionalMatrix3Cols(wrench_H_opt, "wrench_H_world");
        const Eigen::VectorXd wrench_h = parseOptionalVectorXd(wrench_h_opt, "wrench_h");

        dyn::DynusTrajConfig cfg;
        cfg.v0 = toEigenVector3d(v0_arr, "v0");
        cfg.a0 = toEigenVector3d(a0_arr, "a0");
        cfg.v_goal = toEigenVector3d(v_goal_arr, "v_goal");
        cfg.v_max = v_max;
        cfg.a_max_axis = parseOptionalVector3d(
            a_max_axis_opt, "a_max_axis", Eigen::Vector3d(0.056, 0.031, 0.038));
        cfg.j_max = j_max;
        cfg.mass = mass;
        cfg.time_factors = time_factors;
        cfg.w_jerk = w_jerk;
        cfg.w_wp = w_wp;
        cfg.w_goal_pos = w_goal_pos;
        cfg.w_goal_vel = w_goal_vel;
        cfg.a0_proj_ratio = a0_proj_ratio;
        cfg.a0_decay = a0_decay;
        cfg.max_a0_decays = max_a0_decays;
        cfg.eps = eps;
        cfg.max_iter = max_iter;
        cfg.time_limit_s = time_limit_s;
        cfg.total_time_budget_s = total_time_budget_s;
        cfg.polish = polish;
        cfg.feasibility_tol = feasibility_tol;

        dyn::DynusTrajResult res;
        {
          py::gil_scoped_release release;
          res = dyn::solveDynusTraj(wps, base_seg_times, corridors, wrench_H_world, wrench_h, cfg);
        }
        return py::make_tuple(res.success, res.status, res.chosen_factor, res.seg_times,
                              res.bezier_cps_flat, res.minvo_cps_flat, fromVector(res.a0_used),
                              res.a0_decay_steps);
      },
      py::arg("waypoints"),
      py::arg("base_seg_times"),
      py::arg("corridors"),
      py::arg("v0"),
      py::arg("a0"),
      py::arg("v_goal"),
      py::arg("v_max") = 0.24,
      py::arg("a_max_axis") = py::none(),
      py::arg("j_max") = 0.12,
      py::arg("mass") = 3.216,
      py::arg("wrench_H_world") = py::none(),
      py::arg("wrench_h") = py::none(),
      py::arg("time_factors") = std::vector<double>{0.85, 1.0, 1.2, 1.5, 2.0},
      py::arg("w_jerk") = 1.0,
      py::arg("w_wp") = 0.5,
      py::arg("w_goal_pos") = 50.0,
      py::arg("w_goal_vel") = 20.0,
      py::arg("a0_proj_ratio") = 0.95,
      py::arg("a0_decay") = 0.5,
      py::arg("max_a0_decays") = 2,
      py::arg("eps") = 1e-4,
      py::arg("max_iter") = 4000,
      py::arg("time_limit_s") = 0.03,
      py::arg("polish") = false,
      py::arg("feasibility_tol") = 2e-3,
      py::arg("total_time_budget_s") = 0.25);

  m.def(
      "solve_dynus_safe_closed_form",
      [](const ArrayIn& p0_arr,
         const ArrayIn& v0_arr,
         const ArrayIn& a0_arr,
         const std::optional<ArrayIn>& heading_dir_opt,
         const std::optional<ArrayIn>& wrench_H_opt,
         const std::optional<ArrayIn>& wrench_h_opt,
         const std::optional<ArrayIn>& obstacle_points_opt,
         double a_brake,
         double min_stop_dist_m,
         double stop_margin_m,
         double v_max,
         const std::optional<ArrayIn>& a_max_axis_opt,
         double mass,
         double contingency_offset_m,
         double clearance_m,
         bool evaluate_contingency,
         int max_time_stretch_iters,
         double time_stretch_factor,
         double envelope_safety_ratio,
         double max_T_stop_s) {
        const Eigen::Vector3d p0 = toEigenVector3d(p0_arr, "p0");
        const Eigen::Vector3d v0 = toEigenVector3d(v0_arr, "v0");
        const Eigen::Vector3d a0 = toEigenVector3d(a0_arr, "a0");
        const Eigen::Vector3d heading_dir = parseOptionalVector3d(
            heading_dir_opt, "heading_dir", Eigen::Vector3d(1.0, 0.0, 0.0));
        const Eigen::MatrixXd wrench_H_world =
            parseOptionalMatrix3Cols(wrench_H_opt, "wrench_H_world");
        const Eigen::VectorXd wrench_h = parseOptionalVectorXd(wrench_h_opt, "wrench_h");
        const Eigen::MatrixXd obstacle_points =
            parseOptionalMatrix3Cols(obstacle_points_opt, "obstacle_points");

        dyn::DynusSafeConfig cfg;
        cfg.a_brake = a_brake;
        cfg.min_stop_dist_m = min_stop_dist_m;
        cfg.stop_margin_m = stop_margin_m;
        cfg.v_max = v_max;
        cfg.a_max_axis = parseOptionalVector3d(
            a_max_axis_opt, "a_max_axis", Eigen::Vector3d(0.056, 0.031, 0.038));
        cfg.mass = mass;
        cfg.contingency_offset_m = contingency_offset_m;
        cfg.clearance_m = clearance_m;
        cfg.evaluate_contingency = evaluate_contingency;
        cfg.max_time_stretch_iters = max_time_stretch_iters;
        cfg.time_stretch_factor = time_stretch_factor;
        cfg.envelope_safety_ratio = envelope_safety_ratio;
        cfg.max_T_stop_s = max_T_stop_s;

        dyn::DynusSafeResult res;
        {
          py::gil_scoped_release release;
          res = dyn::solveDynusSafeClosedForm(
              p0, v0, a0, heading_dir, wrench_H_world, wrench_h, obstacle_points, cfg);
        }
        return py::make_tuple(res.success, res.collision_free, res.is_contingency,
                              res.candidate_idx, res.min_clearance_m, res.T_stop,
                              fromVector(res.stop_pos), res.seg_times, res.bezier_cps_flat);
      },
      py::arg("p0"),
      py::arg("v0"),
      py::arg("a0"),
      py::arg("heading_dir") = py::none(),
      py::arg("wrench_H_world") = py::none(),
      py::arg("wrench_h") = py::none(),
      py::arg("obstacle_points") = py::none(),
      py::arg("a_brake") = 0.020,
      py::arg("min_stop_dist_m") = 0.20,
      py::arg("stop_margin_m") = 0.15,
      py::arg("v_max") = 0.24,
      py::arg("a_max_axis") = py::none(),
      py::arg("mass") = 3.216,
      py::arg("contingency_offset_m") = 0.25,
      py::arg("clearance_m") = 0.20,
      py::arg("evaluate_contingency") = true,
      py::arg("max_time_stretch_iters") = 25,
      py::arg("time_stretch_factor") = 1.15,
      py::arg("envelope_safety_ratio") = 0.98,
      py::arg("max_T_stop_s") = 30.0);

  m.def(
      "solve_dynus_yaw",
      [](const std::vector<double>& times,
         const ArrayIn& positions_arr,
         const ArrayIn& velocities_arr,
         double psi0,
         const std::optional<ArrayIn>& dynamic_centers_opt,
         const std::string& mode,
         const std::optional<ArrayIn>& look_at_target_opt,
         double cutoff_distance,
         double yaw_max_dev_deg,
         double w_max,
         int num_ctrl_pts,
         int n_yaw_layers,
         int n_yaw_samples,
         double w_dom,
         double w_vis,
         double w_smooth,
         double w_bspline_smooth,
         double speed_threshold,
         double eps,
         int max_iter,
         double time_limit_s,
         bool polish,
         double w0,
         bool enforce_w0) {
        const Eigen::MatrixXd positions =
            toEigenMatrix<Eigen::MatrixXd>(positions_arr, "positions", -1, 3);
        const Eigen::MatrixXd velocities =
            toEigenMatrix<Eigen::MatrixXd>(velocities_arr, "velocities", -1, 3);
        const Eigen::MatrixXd dynamic_centers =
            parseOptionalMatrix3Cols(dynamic_centers_opt, "dynamic_centers");

        dyn::DynusYawConfig cfg;
        cfg.mode = mode;
        cfg.look_at_target = parseOptionalVector3d(
            look_at_target_opt, "look_at_target", Eigen::Vector3d::Zero());
        cfg.cutoff_distance = cutoff_distance;
        cfg.yaw_max_dev_deg = yaw_max_dev_deg;
        cfg.w_max = w_max;
        cfg.num_ctrl_pts = num_ctrl_pts;
        cfg.n_yaw_layers = n_yaw_layers;
        cfg.n_yaw_samples = n_yaw_samples;
        cfg.w_dom = w_dom;
        cfg.w_vis = w_vis;
        cfg.w_smooth = w_smooth;
        cfg.w_bspline_smooth = w_bspline_smooth;
        cfg.speed_threshold = speed_threshold;
        cfg.eps = eps;
        cfg.max_iter = max_iter;
        cfg.time_limit_s = time_limit_s;
        cfg.polish = polish;
        cfg.w0 = w0;
        cfg.enforce_w0 = enforce_w0;

        dyn::DynusYawResult res;
        {
          py::gil_scoped_release release;
          res = dyn::solveDynusYaw(times, positions, velocities, psi0, dynamic_centers, cfg);
        }
        return std::make_tuple(res.success, res.status, res.yaw_samples,
                               res.yaw_rate_samples, res.ctrl_pts, res.astar_yaws);
      },
      py::arg("times"),
      py::arg("positions"),
      py::arg("velocities"),
      py::arg("psi0"),
      py::arg("dynamic_centers") = py::none(),
      py::arg("mode") = "face_travel",
      py::arg("look_at_target") = py::none(),
      py::arg("cutoff_distance") = 3.0,
      py::arg("yaw_max_dev_deg") = 15.0,
      py::arg("w_max") = 0.18,
      py::arg("num_ctrl_pts") = 9,
      py::arg("n_yaw_layers") = 9,
      py::arg("n_yaw_samples") = 15,
      py::arg("w_dom") = 1.0,
      py::arg("w_vis") = 2.0,
      py::arg("w_smooth") = 0.5,
      py::arg("w_bspline_smooth") = 1.0,
      py::arg("speed_threshold") = 0.02,
      py::arg("eps") = 1e-4,
      py::arg("max_iter") = 10000,
      py::arg("time_limit_s") = 0.05,
      py::arg("polish") = false,
      py::arg("w0") = 0.0,
      py::arg("enforce_w0") = false);
}
