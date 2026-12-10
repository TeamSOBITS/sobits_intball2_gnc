#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sobits_intball2_gnc_cpp/guidance/common/corridor_builder.hpp"
#include "sobits_intball2_gnc_cpp/guidance/gcopter_minco/gcopter_minco_solver.hpp"

namespace py = pybind11;

namespace
{

// Avoid pybind11/eigen.h: pybind11 2.9's Eigen casters segfault with NumPy 2.x, and
// build outputs with explicit strides (see fromMatrix).
using ArrayIn = py::array_t<double, py::array::c_style | py::array::forcecast>;

template <typename Mat>
Mat toEigenMatrix(const ArrayIn& arr, const char* name, py::ssize_t expected_rows = -1,
                  py::ssize_t expected_cols = -1)
{
  if (arr.ndim() != 2)
  {
    throw std::invalid_argument(std::string(name) + " must be a 2D array");
  }
  const py::ssize_t rows = arr.shape(0);
  const py::ssize_t cols = arr.shape(1);
  if (expected_rows >= 0 && rows != expected_rows)
  {
    throw std::invalid_argument(std::string(name) + " must have " +
                                std::to_string(expected_rows) + " rows");
  }
  if (expected_cols >= 0 && cols != expected_cols)
  {
    throw std::invalid_argument(std::string(name) + " must have " +
                                std::to_string(expected_cols) + " columns");
  }
  Mat mat(rows, cols);
  if (rows > 0 && cols > 0)
  {
    const double* ptr = arr.data();
    for (py::ssize_t r = 0; r < rows; ++r)
    {
      for (py::ssize_t c = 0; c < cols; ++c)
      {
        mat(r, c) = ptr[r * cols + c];
      }
    }
  }
  return mat;
}

Eigen::VectorXd toEigenVectorXd(const ArrayIn& arr, const char* name,
                                py::ssize_t expected_size = -1)
{
  py::ssize_t n = 0;
  if (arr.ndim() == 1)
  {
    n = arr.shape(0);
  }
  else if (arr.ndim() == 2 && (arr.shape(0) == 1 || arr.shape(1) == 1))
  {
    n = arr.size();
  }
  else
  {
    throw std::invalid_argument(std::string(name) + " must be a 1D vector");
  }
  if (expected_size >= 0 && n != expected_size)
  {
    throw std::invalid_argument(std::string(name) + " must have length " +
                                std::to_string(expected_size));
  }
  Eigen::VectorXd vec(n);
  if (n > 0)
  {
    const double* ptr = arr.data();
    for (py::ssize_t i = 0; i < n; ++i)
    {
      vec(i) = ptr[i];
    }
  }
  return vec;
}

Eigen::Vector3d toEigenVector3d(const ArrayIn& arr, const char* name)
{
  const Eigen::VectorXd v = toEigenVectorXd(arr, name, 3);
  return Eigen::Vector3d(v(0), v(1), v(2));
}

template <typename Derived>
py::array_t<double> fromMatrix(const Eigen::MatrixBase<Derived>& mat)
{
  const py::ssize_t rows = static_cast<py::ssize_t>(mat.rows());
  const py::ssize_t cols = static_cast<py::ssize_t>(mat.cols());
  // Explicit strides: pybind11 2.9 reads a NumPy 2 descr's itemsize as 0.
  py::array_t<double> out({rows, cols}, {static_cast<py::ssize_t>(cols * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))});
  if (rows > 0 && cols > 0)
  {
    auto view = out.mutable_unchecked<2>();
    for (py::ssize_t r = 0; r < rows; ++r)
    {
      for (py::ssize_t c = 0; c < cols; ++c)
      {
        view(r, c) = mat(r, c);
      }
    }
  }
  return out;
}

template <typename Derived>
py::array_t<double> fromVector(const Eigen::MatrixBase<Derived>& vec)
{
  const py::ssize_t n = static_cast<py::ssize_t>(vec.size());
  py::array_t<double> out({n}, {static_cast<py::ssize_t>(sizeof(double))});
  if (n > 0)
  {
    double* dst = out.mutable_data();
    for (py::ssize_t i = 0; i < n; ++i)
    {
      dst[i] = vec(i);
    }
  }
  return out;
}

}  // namespace

void registerGcopterMinco(py::module_ &m)
{
  namespace gcom = sobits_intball2_gnc::guidance::common;
  m.def(
      "build_corridor_planes",
      [](const ArrayIn& waypoints,
         const std::vector<std::pair<ArrayIn, double>>& point_sets,
         double corridor_expand_m,
         double influence_m,
         int max_planes,
         double plane_spacing_m,
         const std::string& inside_policy) -> py::tuple {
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
        return py::make_tuple(res.ok, res.error, segs, res.n_planes, res.n_relaxed);
      },
      py::arg("waypoints"),
      py::arg("point_sets"),
      py::arg("corridor_expand_m") = 0.35,
      py::arg("influence_m") = 0.9,
      py::arg("max_planes") = 32,
      py::arg("plane_spacing_m") = 0.15,
      py::arg("inside_policy") = "relax_skip");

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
         double inertia) -> py::tuple {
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
      py::arg("inertia") = 0.0136);
}
