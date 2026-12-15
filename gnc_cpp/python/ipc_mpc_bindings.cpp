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
#include "sobits_intball2_gnc_cpp/guidance/ipc_mpc/ipc_mpc_solver.hpp"

namespace py = pybind11;

namespace
{

using sobits_intball2_gnc::python_bindings::ArrayIn;
using sobits_intball2_gnc::python_bindings::toEigenVector3d;

bool isValidSequence(const py::object& obj)
{
  return py::isinstance<py::sequence>(obj) && !py::isinstance<py::str>(obj) &&
         !py::isinstance<py::bytes>(obj);
}

Eigen::Vector3d toVec3FromPy(const py::object& obj, const char* name)
{
  const auto arr = ArrayIn::ensure(obj);
  if (!arr)
  {
    throw std::invalid_argument(std::string(name) + " must be a numeric array-like of length 3");
  }
  return toEigenVector3d(arr, name);
}

std::vector<sobits_intball2_gnc::guidance::ipc_mpc::SegmentCorridor> parseCorridors(
    const py::object& corridor_raw)
{
  namespace ipc = sobits_intball2_gnc::guidance::ipc_mpc;
  if (!isValidSequence(corridor_raw))
  {
    throw std::invalid_argument("corridors must be a sequence of (lo, hi, planes) tuples");
  }
  const py::sequence cor_seq = corridor_raw.cast<py::sequence>();
  std::vector<ipc::SegmentCorridor> corridors;
  corridors.reserve(cor_seq.size());

  for (const py::handle item : cor_seq)
  {
    const py::object item_obj = py::reinterpret_borrow<py::object>(item);
    if (!isValidSequence(item_obj))
    {
      throw std::invalid_argument("each corridor entry must be a (lo, hi, planes) sequence");
    }
    const py::sequence entry = item_obj.cast<py::sequence>();
    if (entry.size() != 3)
    {
      throw std::invalid_argument("each corridor entry must have length 3: (lo, hi, planes)");
    }

    ipc::SegmentCorridor sc;
    sc.lo = toVec3FromPy(py::object(entry[0]), "corridor.lo");
    sc.hi = toVec3FromPy(py::object(entry[1]), "corridor.hi");

    const py::object planes_obj = py::object(entry[2]);
    if (!isValidSequence(planes_obj))
    {
      throw std::invalid_argument("corridor.planes must be a sequence of (point, normal) pairs");
    }
    const py::sequence planes_seq = planes_obj.cast<py::sequence>();
    sc.planes.reserve(planes_seq.size());
    for (const py::handle pl_item : planes_seq)
    {
      const py::object pl_obj = py::reinterpret_borrow<py::object>(pl_item);
      if (!isValidSequence(pl_obj))
      {
        throw std::invalid_argument("each plane entry must be a (point, normal) sequence");
      }
      const py::sequence pl_seq = pl_obj.cast<py::sequence>();
      if (pl_seq.size() != 2)
      {
        throw std::invalid_argument("each plane entry must have length 2: (point, normal)");
      }
      ipc::HalfSpace hs;
      hs.point = toVec3FromPy(py::object(pl_seq[0]), "plane.point");
      hs.normal = toVec3FromPy(py::object(pl_seq[1]), "plane.normal");
      sc.planes.push_back(hs);
    }
    corridors.push_back(std::move(sc));
  }
  return corridors;
}

}  // namespace

void registerIpcMpc(py::module_& m)
{
  namespace gcom = sobits_intball2_gnc::guidance::common;
  namespace ipc = sobits_intball2_gnc::guidance::ipc_mpc;
  using sobits_intball2_gnc::python_bindings::ArrayIn;
  using sobits_intball2_gnc::python_bindings::fromMatrix;
  using sobits_intball2_gnc::python_bindings::fromVector;
  using sobits_intball2_gnc::python_bindings::toEigenMatrix;
  using sobits_intball2_gnc::python_bindings::toEigenVector3d;
  using sobits_intball2_gnc::python_bindings::toEigenVectorXd;

  // IP-00: Corridor builder binding for direct_ipc defaulting to SfcBackend::kFiri
  // ("firi" | "box" | "emvp") with explicit voxel half-resolution and safety floor.
  m.def(
      "build_ipc_corridor_planes",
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
         double min_safe_clearance_m,
         double singular_dist_m,
         const std::optional<ArrayIn>& world_lo_opt,
         const std::optional<ArrayIn>& world_hi_opt) -> py::tuple {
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
        cfg.min_safe_clearance_m = min_safe_clearance_m;
        cfg.singular_dist_m = singular_dist_m;

        if (inside_policy == "strict")
          cfg.inside_policy = gcom::InsidePointPolicy::StrictFail;
        else if (inside_policy == "relax_keep")
          cfg.inside_policy = gcom::InsidePointPolicy::RelaxKeepDegenerate;
        else if (inside_policy == "relax_skip" || inside_policy == "relax")
          cfg.inside_policy = gcom::InsidePointPolicy::RelaxSkipDegenerate;
        else
          throw std::invalid_argument("Unknown inside_policy: " + inside_policy);

        if (world_lo_opt.has_value() != world_hi_opt.has_value())
        {
          throw std::invalid_argument("world_lo and world_hi must both be provided or both be None");
        }
        if (world_lo_opt.has_value())
        {
          cfg.use_world_bounds = true;
          cfg.world_lo = toEigenVector3d(*world_lo_opt, "world_lo");
          cfg.world_hi = toEigenVector3d(*world_hi_opt, "world_hi");
        }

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
      py::arg("inside_policy") = "relax_skip",
      py::arg("sfc_backend") = "firi",
      py::arg("voxel_half_res_m") = 0.025,
      py::arg("sfc_iterations") = 0,
      py::arg("min_safe_clearance_m") = 0.125,
      py::arg("singular_dist_m") = 1e-3,
      py::arg("world_lo") = std::nullopt,
      py::arg("world_hi") = std::nullopt,
      "Build per-segment SFC corridors for direct_ipc using configurable sfc_backend "
      "('firi' default, 'box', or 'emvp').");

  m.def(
      "solve_ipc_mpc",
      [](const ArrayIn& p0_in,
         const ArrayIn& v0_in,
         const ArrayIn& a0_in,
         const ArrayIn& p_ref_in,
         const ArrayIn& v_ref_in,
         const py::object& corridor_raw,
         const std::vector<int>& seg_indices,
         const ArrayIn& wrench_H_world_in,
         const ArrayIn& wrench_h_in,
         double dt,
         double mass,
         double v_cap,
         double j_max,
         double w_p,
         double w_v,
         double w_a,
         double w_u,
         double w_du,
         double w_pN,
         double w_vN,
         double w_aN,
         double w_s1,
         double w_s2,
         double eps,
         int max_iter,
         double time_limit_s,
         bool polish,
         const std::optional<ArrayIn>& warm_start_u_opt,
         double max_accept_sfc_slack_m) -> py::dict {
        const Eigen::Vector3d p0 = toEigenVector3d(p0_in, "p0");
        const Eigen::Vector3d v0 = toEigenVector3d(v0_in, "v0");
        const Eigen::Vector3d a0 = toEigenVector3d(a0_in, "a0");
        const Eigen::MatrixXd p_ref = toEigenMatrix<Eigen::MatrixXd>(p_ref_in, "p_ref", -1, 3);
        const Eigen::MatrixXd v_ref = toEigenMatrix<Eigen::MatrixXd>(v_ref_in, "v_ref", -1, 3);
        const std::vector<ipc::SegmentCorridor> corridors = parseCorridors(corridor_raw);
        const Eigen::MatrixXd wrench_H_world =
            toEigenMatrix<Eigen::MatrixXd>(wrench_H_world_in, "wrench_H_world", -1, 3);
        const Eigen::VectorXd wrench_h = toEigenVectorXd(wrench_h_in, "wrench_h");

        Eigen::MatrixXd warm_start_u_mat;
        const Eigen::MatrixXd* warm_start_u_ptr = nullptr;
        if (warm_start_u_opt.has_value())
        {
          warm_start_u_mat =
              toEigenMatrix<Eigen::MatrixXd>(*warm_start_u_opt, "warm_start_u", -1, 3);
          warm_start_u_ptr = &warm_start_u_mat;
        }

        ipc::IpcMpcConfig cfg;
        cfg.dt = dt;
        cfg.mass = mass;
        cfg.v_cap = v_cap;
        cfg.j_max = j_max;
        cfg.w_p = w_p;
        cfg.w_v = w_v;
        cfg.w_a = w_a;
        cfg.w_u = w_u;
        cfg.w_du = w_du;
        cfg.w_pN = w_pN;
        cfg.w_vN = w_vN;
        cfg.w_aN = w_aN;
        cfg.w_s1 = w_s1;
        cfg.w_s2 = w_s2;
        cfg.max_accept_sfc_slack_m = max_accept_sfc_slack_m;
        cfg.eps = eps;
        cfg.max_iter = max_iter;
        cfg.time_limit_s = time_limit_s;
        cfg.polish = polish;

        ipc::IpcMpcResult res;
        {
          py::gil_scoped_release release;
          res = ipc::solveIpcMpc(
              p0, v0, a0, p_ref, v_ref, corridors, seg_indices,
              wrench_H_world, wrench_h, cfg, warm_start_u_ptr);
        }

        py::dict out;
        out["success"] = res.success;
        out["status"] = res.status;
        out["U"] = fromMatrix(res.U);
        out["P"] = fromMatrix(res.P);
        out["V"] = fromMatrix(res.V);
        out["A"] = fromMatrix(res.A);
        out["max_slack"] = res.max_slack;
        out["max_sfc_slack"] = res.max_sfc_slack;
        out["solve_time_ms"] = res.solve_time_ms;
        return out;
      },
      py::arg("p0"),
      py::arg("v0"),
      py::arg("a0"),
      py::arg("p_ref"),
      py::arg("v_ref"),
      py::arg("corridors"),
      py::arg("seg_indices"),
      py::arg("wrench_H_world"),
      py::arg("wrench_h"),
      py::arg("dt") = 0.30,
      py::arg("mass") = 3.216,
      py::arg("v_cap") = 0.24,
      py::arg("j_max") = 0.15,
      py::arg("w_p") = 12.0,
      py::arg("w_v") = 4.0,
      py::arg("w_a") = 1.0,
      py::arg("w_u") = 0.5,
      py::arg("w_du") = 0.2,
      py::arg("w_pN") = 40.0,
      py::arg("w_vN") = 15.0,
      py::arg("w_aN") = 5.0,
      py::arg("w_s1") = 1e3,
      py::arg("w_s2") = 5e3,
      py::arg("eps") = 1e-4,
      py::arg("max_iter") = 4000,
      py::arg("time_limit_s") = 0.05,
      py::arg("polish") = false,
      py::arg("warm_start_u") = std::nullopt,
      py::arg("max_accept_sfc_slack_m") = -1.0,
      "Solve sparse multiple-shooting linear triple-integrator MPC with multi-polytope SFC, "
      "per-step non-negative slack, inscribed 26-hedron velocity limits, and 6-DoF thrust envelope.");
}
