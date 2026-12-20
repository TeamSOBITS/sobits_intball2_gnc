#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "array_conversion.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/corridor_builder.hpp"
#include "sobits_intball2_gnc_cpp/guidance/gcopter_minco/gcopter_minco_solver.hpp"

namespace py = pybind11;

using sobits_intball2_gnc::python_bindings::ArrayIn;
using sobits_intball2_gnc::python_bindings::fromMatrix;
using sobits_intball2_gnc::python_bindings::fromVector;
using sobits_intball2_gnc::python_bindings::toEigenMatrix;
using sobits_intball2_gnc::python_bindings::toEigenVector3d;
using sobits_intball2_gnc::python_bindings::toEigenVectorXd;

void registerGcopterMinco(py::module_ &m)
{
  namespace gcom = sobits_intball2_gnc::guidance::common;
  auto run_corridor_build =
      [](const ArrayIn& waypoints,
         const std::vector<std::pair<ArrayIn, double>>& point_sets,
         double corridor_expand_m,
         double influence_m,
         int max_planes,
         double plane_spacing_m,
         const std::string& inside_policy,
         const std::string& sfc_backend,
         double voxel_half_res_m,
         int sfc_iterations,
         const std::optional<ArrayIn>& world_lo,
         const std::optional<ArrayIn>& world_hi,
         double human_hard_floor_m,
         int human_layer_index,
         const std::vector<double>& layer_hard_floor_m,
         double min_safe_clearance_m,
         int static_layer_index,
         double start_escape_static_floor_m,
         double start_escape_max_m) -> std::pair<gcom::CorridorBuildResult, py::list> {
        const Eigen::MatrixXd waypoints_eig =
            toEigenMatrix<Eigen::MatrixXd>(waypoints, "waypoints", -1, 3);
        if (waypoints_eig.rows() < 2)
        {
          throw std::invalid_argument("waypoints must have shape (N >= 2, 3)");
        }
        std::vector<std::pair<Eigen::MatrixXd, double>> point_sets_eig;
        point_sets_eig.reserve(point_sets.size());
        for (const auto& entry : point_sets)
        {
          point_sets_eig.emplace_back(
              toEigenMatrix<Eigen::MatrixXd>(entry.first, "point_sets entry", -1, 3),
              entry.second);
        }

        gcom::CorridorBuildConfig cfg;
        cfg.corridor_expand_m = corridor_expand_m;
        cfg.influence_m = influence_m;
        cfg.max_planes = max_planes;
        cfg.plane_spacing_m = plane_spacing_m;
        cfg.sfc_backend = gcom::parseSfcBackend(sfc_backend);
        cfg.voxel_half_res_m = voxel_half_res_m;
        cfg.sfc_iterations = sfc_iterations;
        cfg.human_hard_floor_m = human_hard_floor_m;
        cfg.human_layer_index = human_layer_index;
        cfg.static_layer_index = static_layer_index;
        cfg.layer_hard_floor_m = layer_hard_floor_m;
        cfg.min_safe_clearance_m = min_safe_clearance_m;
        cfg.start_escape_static_floor_m = start_escape_static_floor_m;
        cfg.start_escape_max_m = start_escape_max_m;
        if (world_lo.has_value() != world_hi.has_value())
        {
          throw std::invalid_argument("world_lo and world_hi must be provided together");
        }
        if (world_lo.has_value())
        {
          cfg.use_world_bounds = true;
          cfg.world_lo = toEigenVector3d(*world_lo, "world_lo");
          cfg.world_hi = toEigenVector3d(*world_hi, "world_hi");
        }
        if (inside_policy == "strict")
          cfg.inside_policy = gcom::InsidePointPolicy::StrictFail;
        else if (inside_policy == "relax_keep")
          cfg.inside_policy = gcom::InsidePointPolicy::RelaxKeepDegenerate;
        else if (inside_policy == "relax_skip" || inside_policy == "relax")
          cfg.inside_policy = gcom::InsidePointPolicy::RelaxSkipDegenerate;
        else
          throw std::invalid_argument("Unknown inside_policy: " + inside_policy);

        gcom::CorridorBuildResult res;
        {
          py::gil_scoped_release release;
          res = gcom::buildCorridorPlanesFromPoints(waypoints_eig, point_sets_eig, cfg);
        }
        py::list segs;
        for (const auto& seg : res.segments)
        {
          py::list pls;
          for (const auto& pl : seg.planes)
          {
            pls.append(py::make_tuple(fromVector(pl.point), fromVector(pl.normal)));
          }
          segs.append(py::make_tuple(fromVector(seg.lo), fromVector(seg.hi), pls));
        }
        return {std::move(res), std::move(segs)};
      };

  m.def(
      "build_corridor_planes",
      [run_corridor_build](
         const ArrayIn& waypoints,
         const std::vector<std::pair<ArrayIn, double>>& point_sets,
         double corridor_expand_m,
         double influence_m,
         int max_planes,
         double plane_spacing_m,
         const std::string& inside_policy,
         const std::string& sfc_backend,
         double voxel_half_res_m,
         int sfc_iterations,
         std::optional<ArrayIn> world_lo,
         std::optional<ArrayIn> world_hi,
         double human_hard_floor_m,
         int human_layer_index,
         std::vector<double> layer_hard_floor_m,
         double min_safe_clearance_m,
         int static_layer_index,
         double start_escape_static_floor_m,
         double start_escape_max_m) -> py::tuple {
        auto [res, segs] = run_corridor_build(
            waypoints, point_sets, corridor_expand_m, influence_m, max_planes, plane_spacing_m,
            inside_policy, sfc_backend, voxel_half_res_m, sfc_iterations, world_lo, world_hi,
            human_hard_floor_m, human_layer_index, layer_hard_floor_m, min_safe_clearance_m,
            static_layer_index, start_escape_static_floor_m, start_escape_max_m);
        return py::make_tuple(res.ok, res.error, segs, res.n_planes, res.n_relaxed);
      },
      py::arg("waypoints"),
      py::arg("point_sets"),
      py::arg("corridor_expand_m") = 0.35,
      py::arg("influence_m") = 0.9,
      py::arg("max_planes") = 32,
      py::arg("plane_spacing_m") = 0.15,
      py::arg("inside_policy") = "relax_skip",
      py::arg("sfc_backend") = "box",
      py::arg("voxel_half_res_m") = 0.025,
      py::arg("sfc_iterations") = 0,
      py::arg("world_lo") = std::nullopt,
      py::arg("world_hi") = std::nullopt,
      py::arg("human_hard_floor_m") = 0.0,
      py::arg("human_layer_index") = 0,
      py::arg("layer_hard_floor_m") = std::vector<double>{},
      py::arg("min_safe_clearance_m") = 0.125,
      py::arg("static_layer_index") = -1,
      py::arg("start_escape_static_floor_m") = 0.0,
      py::arg("start_escape_max_m") = 0.25);

  m.def(
      "build_corridor_planes_detailed",
      [run_corridor_build](
         const ArrayIn& waypoints,
         const std::vector<std::pair<ArrayIn, double>>& point_sets,
         double corridor_expand_m,
         double influence_m,
         int max_planes,
         double plane_spacing_m,
         const std::string& inside_policy,
         const std::string& sfc_backend,
         double voxel_half_res_m,
         int sfc_iterations,
         std::optional<ArrayIn> world_lo,
         std::optional<ArrayIn> world_hi,
         double human_hard_floor_m,
         int human_layer_index,
         std::vector<double> layer_hard_floor_m,
         double min_safe_clearance_m,
         int static_layer_index,
         double start_escape_static_floor_m,
         double start_escape_max_m) -> py::dict {
        auto [res, segs] = run_corridor_build(
            waypoints, point_sets, corridor_expand_m, influence_m, max_planes, plane_spacing_m,
            inside_policy, sfc_backend, voxel_half_res_m, sfc_iterations, world_lo, world_hi,
            human_hard_floor_m, human_layer_index, layer_hard_floor_m, min_safe_clearance_m,
            static_layer_index, start_escape_static_floor_m, start_escape_max_m);
        py::dict d;
        d["ok"] = res.ok;
        d["error"] = res.error;
        d["segments"] = segs;
        d["n_planes"] = res.n_planes;
        d["n_relaxed"] = res.n_relaxed;
        d["n_relaxed_by_layer"] = res.n_relaxed_by_layer;
        d["n_floor_clamped"] = res.n_floor_clamped;
        d["n_degenerate_skipped"] = res.n_degenerate_skipped;
        return d;
      },
      py::arg("waypoints"),
      py::arg("point_sets"),
      py::arg("corridor_expand_m") = 0.35,
      py::arg("influence_m") = 0.9,
      py::arg("max_planes") = 32,
      py::arg("plane_spacing_m") = 0.15,
      py::arg("inside_policy") = "relax_skip",
      py::arg("sfc_backend") = "box",
      py::arg("voxel_half_res_m") = 0.025,
      py::arg("sfc_iterations") = 0,
      py::arg("world_lo") = std::nullopt,
      py::arg("world_hi") = std::nullopt,
      py::arg("human_hard_floor_m") = 0.0,
      py::arg("human_layer_index") = 0,
      py::arg("layer_hard_floor_m") = std::vector<double>{},
      py::arg("min_safe_clearance_m") = 0.125,
      py::arg("static_layer_index") = -1,
      py::arg("start_escape_static_floor_m") = 0.0,
      py::arg("start_escape_max_m") = 0.25);

  namespace gcm = sobits_intball2_gnc::guidance::gcopter_minco;
  m.def(
      "solve_gcopter_minco_stage",
      [](const ArrayIn& head_pva,
         const ArrayIn& tail_pva,
         const ArrayIn& init_inner_pts,
         const ArrayIn& init_seg_times,
         const std::vector<ArrayIn>& corridors,
         const ArrayIn& wrench_H_world,
         const ArrayIn& wrench_h,
         int integral_res,
         int max_iter,
         double lbfgs_delta,
         double lbfgs_g_epsilon,
         double rho_time,
         double w_pos,
         double w_vel,
         double w_acc,
         double w_env,
         double smooth_pos,
         double smooth_vel,
         double smooth_acc,
         bool unify_body_envelope,
         double v_cap,
         const ArrayIn& a_max_axis,
         double weight_scale,
         double t_min,
         double t_max,
         std::optional<ArrayIn> warm_start_x,
         bool use_6dof_wrench,
         double mass,
         double inertia,
         bool use_barycentric,
         const std::string& sfc_backend) -> py::tuple {
        const Eigen::Matrix3d head_pva_eig =
            toEigenMatrix<Eigen::Matrix3d>(head_pva, "head_pva", 3, 3);
        const Eigen::Matrix3d tail_pva_eig =
            toEigenMatrix<Eigen::Matrix3d>(tail_pva, "tail_pva", 3, 3);
        const Eigen::Matrix3Xd init_inner_pts_eig =
            toEigenMatrix<Eigen::Matrix3Xd>(init_inner_pts, "init_inner_pts", 3, -1);
        const Eigen::VectorXd init_seg_times_eig =
            toEigenVectorXd(init_seg_times, "init_seg_times");

        std::vector<gcm::PolyhedronH> corridors_eig;
        corridors_eig.reserve(corridors.size());
        for (const auto& poly : corridors)
        {
          corridors_eig.push_back(
              toEigenMatrix<gcm::PolyhedronH>(poly, "corridors entry", -1, 4));
        }

        const Eigen::MatrixXd wrench_H_eig =
            toEigenMatrix<Eigen::MatrixXd>(wrench_H_world, "wrench_H_world");
        if (wrench_H_eig.rows() > 0)
        {
          if (use_6dof_wrench && wrench_H_eig.cols() != 6)
          {
            throw std::invalid_argument("wrench_H_world must have 6 columns when use_6dof_wrench is True");
          }
          if (!use_6dof_wrench && wrench_H_eig.cols() < 3)
          {
            throw std::invalid_argument("wrench_H_world must have at least 3 columns");
          }
        }
        const Eigen::VectorXd wrench_h_eig = toEigenVectorXd(wrench_h, "wrench_h");

        std::optional<Eigen::VectorXd> warm_start_x_eig;
        if (warm_start_x.has_value())
        {
          warm_start_x_eig = toEigenVectorXd(*warm_start_x, "warm_start_x");
        }

        gcm::GcopterMincoConfig cfg;
        cfg.integral_res = integral_res;
        cfg.max_iter = max_iter;
        cfg.lbfgs_delta = lbfgs_delta;
        cfg.lbfgs_g_epsilon = lbfgs_g_epsilon;
        cfg.rho_time = rho_time;
        cfg.w_pos = w_pos;
        cfg.w_vel = w_vel;
        cfg.w_acc = w_acc;
        cfg.w_env = w_env;
        cfg.smooth_pos = smooth_pos;
        cfg.smooth_vel = smooth_vel;
        cfg.smooth_acc = smooth_acc;
        cfg.unify_body_envelope = unify_body_envelope;
        cfg.v_cap = v_cap;
        cfg.a_max_axis = toEigenVector3d(a_max_axis, "a_max_axis");
        cfg.weight_scale = weight_scale;
        cfg.t_min = t_min;
        cfg.t_max = t_max;
        cfg.use_6dof_wrench = use_6dof_wrench;
        cfg.mass = mass;
        cfg.inertia = inertia;
        cfg.use_barycentric = use_barycentric;
        cfg.sfc_backend = gcom::parseSfcBackend(sfc_backend);

        gcm::GcopterMincoResult res;
        {
          py::gil_scoped_release release;
          res = gcm::solveGcopterMincoStage(
              head_pva_eig, tail_pva_eig, init_inner_pts_eig, init_seg_times_eig,
              corridors_eig, wrench_H_eig, wrench_h_eig, cfg,
              warm_start_x_eig ? &(*warm_start_x_eig) : nullptr);
        }
        return py::make_tuple(res.success, res.status, res.final_cost,
                              fromMatrix(res.opt_inner_pts), fromVector(res.opt_seg_times),
                              fromMatrix(res.coeffs), fromVector(res.opt_x));
      },
      py::arg("head_pva"),
      py::arg("tail_pva"),
      py::arg("init_inner_pts"),
      py::arg("init_seg_times"),
      py::arg("corridors"),
      py::arg("wrench_H_world"),
      py::arg("wrench_h"),
      py::arg("integral_res") = 8,
      py::arg("max_iter") = 15,
      py::arg("lbfgs_delta") = 1e-8,
      py::arg("lbfgs_g_epsilon") = 1e-9,
      py::arg("rho_time") = 1e-3,
      py::arg("w_pos") = 1e4,
      py::arg("w_vel") = 1e2,
      py::arg("w_acc") = 1e2,
      py::arg("w_env") = 1e4,
      py::arg("smooth_pos") = 1e-3,
      py::arg("smooth_vel") = 1e-4,
      py::arg("smooth_acc") = 1e-4,
      py::arg("unify_body_envelope") = true,
      py::arg("v_cap") = 0.24,
      py::arg("a_max_axis") = std::vector<double>{0.056, 0.031, 0.038},
      py::arg("weight_scale") = 10.0,
      py::arg("t_min") = 0.5,
      py::arg("t_max") = 400.0,
      py::arg("warm_start_x") = std::nullopt,
      py::arg("use_6dof_wrench") = false,
      py::arg("mass") = 3.216,
      py::arg("inertia") = 0.0136,
      py::arg("use_barycentric") = true,
      py::arg("sfc_backend") = "box");
}
