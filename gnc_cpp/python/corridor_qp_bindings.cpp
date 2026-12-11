#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "array_conversion.hpp"
#include "sobits_intball2_gnc_cpp/guidance/corridor_qp/corridor_qp_solver.hpp"

namespace py = pybind11;

namespace
{

using sobits_intball2_gnc::python_bindings::ArrayIn;
using sobits_intball2_gnc::python_bindings::fromVector;
using sobits_intball2_gnc::python_bindings::toEigenMatrix;
using sobits_intball2_gnc::python_bindings::toEigenVector3d;
using sobits_intball2_gnc::python_bindings::toEigenVectorXd;

namespace cqp = sobits_intball2_gnc::guidance::corridor_qp;

std::vector<cqp::SegmentCorridor> parseCorridors(const py::sequence& corridor_seq)
{
  std::vector<cqp::SegmentCorridor> corridors;
  corridors.reserve(corridor_seq.size());
  for (const py::handle& item_h : corridor_seq)
  {
    py::sequence item = py::reinterpret_borrow<py::sequence>(item_h);
    if (item.size() != 3)
    {
      throw std::invalid_argument("Each corridor entry must be a 3-tuple (lo, hi, planes)");
    }
    cqp::SegmentCorridor sc;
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
      cqp::HalfSpace hs;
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

Eigen::MatrixXd parseWrenchH(const ArrayIn& arr)
{
  if (arr.ndim() == 2 && arr.shape(0) == 0)
  {
    return Eigen::MatrixXd(0, 3);
  }
  return toEigenMatrix<Eigen::MatrixXd>(arr, "wrench_H_world", -1, 3);
}

}  // namespace

void registerCorridorQp(py::module_& m)
{
  m.def(
      "solve_corridor_qp",
      [](const ArrayIn& waypoints_arr,
         const std::vector<double>& seg_times,
         const py::sequence& corridor_seq,
         const ArrayIn& v0_arr,
         const ArrayIn& a0_arr,
         const ArrayIn& v_tail_arr,
         const ArrayIn& a_max_axis_arr,
         double v_cap,
         const ArrayIn& wrench_H_arr,
         const ArrayIn& wrench_h_arr,
         double constraint_dt,
         double wrench_dt,
         int n_samp,
         int n_w,
         double eps,
         double time_limit_s,
         bool polish,
         int max_iter) {
        const auto wps = parseWaypoints(waypoints_arr);
        const auto corridors = parseCorridors(corridor_seq);
        const Eigen::MatrixXd wrench_H_world = parseWrenchH(wrench_H_arr);
        const Eigen::VectorXd wrench_h = toEigenVectorXd(wrench_h_arr, "wrench_h");

        cqp::CorridorQpConfig cfg;
        cfg.v0 = toEigenVector3d(v0_arr, "v0");
        cfg.a0 = toEigenVector3d(a0_arr, "a0");
        cfg.v_tail = toEigenVector3d(v_tail_arr, "v_tail");
        cfg.a_max_axis = toEigenVector3d(a_max_axis_arr, "a_max_axis");
        cfg.v_cap = v_cap;
        cfg.constraint_dt = constraint_dt;
        cfg.wrench_dt = wrench_dt;
        cfg.n_samp = n_samp;
        cfg.n_w = n_w;
        cfg.eps = eps;
        cfg.time_limit_s = time_limit_s;
        cfg.polish = polish;
        cfg.max_iter = max_iter;

        cqp::CorridorQpResult res;
        {
          py::gil_scoped_release release;
          res = cqp::solveCorridorQp(wps, seg_times, corridors, wrench_H_world, wrench_h, cfg);
        }
        return std::make_tuple(res.success, res.status, res.coeffs_flat);
      },
      py::arg("waypoints"),
      py::arg("seg_times"),
      py::arg("corridors"),
      py::arg("v0"),
      py::arg("a0"),
      py::arg("v_tail"),
      py::arg("a_max_axis"),
      py::arg("v_cap"),
      py::arg("wrench_H_world"),
      py::arg("wrench_h"),
      py::arg("constraint_dt") = 0.5,
      py::arg("wrench_dt") = 1.0,
      py::arg("n_samp") = -1,
      py::arg("n_w") = -1,
      py::arg("eps") = 1e-5,
      py::arg("time_limit_s") = 0.30,
      py::arg("polish") = false,
      py::arg("max_iter") = 400000);

  m.def(
      "solve_corridor_qp_with_retry",
      [](const ArrayIn& waypoints_arr,
         const std::vector<double>& seg_times,
         const py::sequence& corridor_seq,
         const ArrayIn& v0_arr,
         const ArrayIn& a0_arr,
         const ArrayIn& v_tail_arr,
         const ArrayIn& a_max_axis_arr,
         double v_cap,
         const ArrayIn& wrench_H_arr,
         const ArrayIn& wrench_h_arr,
         double constraint_dt,
         double wrench_dt,
         int n_samp,
         int n_w,
         double eps,
         double time_limit_s,
         bool polish,
         int max_iter,
         int max_retries,
         double time_stretch,
         bool decay_a0,
         double a0_decay,
         double total_time_budget_s) {
        const auto wps = parseWaypoints(waypoints_arr);
        const auto corridors = parseCorridors(corridor_seq);
        const Eigen::MatrixXd wrench_H_world = parseWrenchH(wrench_H_arr);
        const Eigen::VectorXd wrench_h = toEigenVectorXd(wrench_h_arr, "wrench_h");

        cqp::CorridorQpConfig cfg;
        cfg.v0 = toEigenVector3d(v0_arr, "v0");
        cfg.a0 = toEigenVector3d(a0_arr, "a0");
        cfg.v_tail = toEigenVector3d(v_tail_arr, "v_tail");
        cfg.a_max_axis = toEigenVector3d(a_max_axis_arr, "a_max_axis");
        cfg.v_cap = v_cap;
        cfg.constraint_dt = constraint_dt;
        cfg.wrench_dt = wrench_dt;
        cfg.n_samp = n_samp;
        cfg.n_w = n_w;
        cfg.eps = eps;
        cfg.time_limit_s = time_limit_s;
        cfg.polish = polish;
        cfg.max_iter = max_iter;

        cqp::CorridorQpRetryResult res;
        {
          py::gil_scoped_release release;
          res = cqp::solveCorridorQpWithRetry(
              wps, seg_times, corridors, wrench_H_world, wrench_h, cfg,
              max_retries, time_stretch, decay_a0, a0_decay, total_time_budget_s);
        }
        return py::make_tuple(res.success, res.status, res.coeffs_flat,
                              res.final_seg_times, fromVector(res.final_a0), res.n_retries);
      },
      py::arg("waypoints"),
      py::arg("seg_times"),
      py::arg("corridors"),
      py::arg("v0"),
      py::arg("a0"),
      py::arg("v_tail"),
      py::arg("a_max_axis"),
      py::arg("v_cap"),
      py::arg("wrench_H_world"),
      py::arg("wrench_h"),
      py::arg("constraint_dt") = 0.5,
      py::arg("wrench_dt") = 1.0,
      py::arg("n_samp") = -1,
      py::arg("n_w") = -1,
      py::arg("eps") = 1e-5,
      py::arg("time_limit_s") = 0.30,
      py::arg("polish") = false,
      py::arg("max_iter") = 400000,
      py::arg("max_retries") = 2,
      py::arg("time_stretch") = 1.5,
      py::arg("decay_a0") = true,
      py::arg("a0_decay") = 0.5,
      py::arg("total_time_budget_s") = 0.75);
}
