#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "array_conversion.hpp"
#include "sobits_intball2_gnc_cpp/guidance/astrobee_qp/astrobee_qp_solver.hpp"

namespace py = pybind11;

namespace
{

using sobits_intball2_gnc::python_bindings::ArrayIn;
using sobits_intball2_gnc::python_bindings::toEigenMatrix;
using sobits_intball2_gnc::python_bindings::toEigenVector3d;
using sobits_intball2_gnc::python_bindings::toEigenVectorXd;

namespace aqp = sobits_intball2_gnc::guidance::astrobee_qp;

std::vector<aqp::SegmentCorridor> parseCorridors(const py::sequence& corridor_seq)
{
  std::vector<aqp::SegmentCorridor> corridors;
  corridors.reserve(corridor_seq.size());
  for (const py::handle& item_h : corridor_seq)
  {
    py::sequence item = py::reinterpret_borrow<py::sequence>(item_h);
    if (item.size() != 3)
    {
      throw std::invalid_argument("Each corridor entry must be a 3-tuple (lo, hi, planes)");
    }
    aqp::SegmentCorridor sc;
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
      aqp::HalfSpace hs;
      hs.point = toEigenVector3d(ArrayIn::ensure(pl[0]), "plane.point");
      hs.normal = toEigenVector3d(ArrayIn::ensure(pl[1]), "plane.normal");
      sc.planes.push_back(hs);
    }
    corridors.push_back(std::move(sc));
  }
  return corridors;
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

void registerAstrobeeQp(py::module_& m)
{
  m.def(
      "solve_astrobee_qp",
      [](const std::vector<double>& seg_times,
         const py::sequence& corridor_seq,
         const ArrayIn& p0_arr,
         const ArrayIn& v0_arr,
         const ArrayIn& a0_arr,
         const ArrayIn& p_end_arr,
         const ArrayIn& v_tail_arr,
         const ArrayIn& wrench_H_arr,
         const ArrayIn& wrench_h_arr,
         int n_corridor_samples,
         bool fix_var_scale,
         double eps,
         int max_iter,
         double time_limit_s,
         bool polish,
         const std::vector<double>& warm_knot_vals) {
        const auto corridors = parseCorridors(corridor_seq);
        const Eigen::MatrixXd wrench_H_world = parseWrenchH(wrench_H_arr);
        const Eigen::VectorXd wrench_h = toEigenVectorXd(wrench_h_arr, "wrench_h");

        aqp::AstrobeeQpConfig cfg;
        cfg.p0 = toEigenVector3d(p0_arr, "p0");
        cfg.v0 = toEigenVector3d(v0_arr, "v0");
        cfg.a0 = toEigenVector3d(a0_arr, "a0");
        cfg.p_end = toEigenVector3d(p_end_arr, "p_end");
        cfg.v_tail = toEigenVector3d(v_tail_arr, "v_tail");
        cfg.n_corridor_samples = n_corridor_samples;
        cfg.fix_var_scale = fix_var_scale;
        cfg.eps = eps;
        cfg.max_iter = max_iter;
        cfg.time_limit_s = time_limit_s;
        cfg.polish = polish;

        aqp::AstrobeeQpResult res;
        {
          py::gil_scoped_release release;
          res = aqp::solveAstrobeeQp(
              seg_times, corridors, wrench_H_world, wrench_h, cfg, warm_knot_vals);
        }
        return std::make_tuple(res.success, res.status, res.knot_vals_flat, res.coeffs_flat);
      },
      py::arg("seg_times"),
      py::arg("corridors"),
      py::arg("p0"),
      py::arg("v0"),
      py::arg("a0"),
      py::arg("p_end"),
      py::arg("v_tail"),
      py::arg("wrench_H_world"),
      py::arg("wrench_h"),
      py::arg("n_corridor_samples") = 9,
      py::arg("fix_var_scale") = true,
      py::arg("eps") = 1e-5,
      py::arg("max_iter") = 50000,
      py::arg("time_limit_s") = 0.65,
      py::arg("polish") = false,
      py::arg("warm_knot_vals") = std::vector<double>{});
}
