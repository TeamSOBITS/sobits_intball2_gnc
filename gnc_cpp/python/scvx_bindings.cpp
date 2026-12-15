#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>

#include "array_conversion.hpp"
#include "sobits_intball2_gnc_cpp/guidance/scvx/scvx_solver.hpp"

namespace py = pybind11;

void registerScvx(py::module_& m)
{
  namespace scvx = sobits_intball2_gnc::guidance::scvx;
  using sobits_intball2_gnc::python_bindings::ArrayIn;
  using sobits_intball2_gnc::python_bindings::fromMatrix;
  using sobits_intball2_gnc::python_bindings::toEigenMatrix;
  using sobits_intball2_gnc::python_bindings::toEigenVector3d;
  using sobits_intball2_gnc::python_bindings::toEigenVectorXd;

  m.def(
      "solve_scvx",
      [](const ArrayIn& p0,
         const ArrayIn& v0,
         const ArrayIn& p_target,
         const ArrayIn& ref_P,
         const ArrayIn& ref_V,
         const ArrayIn& ref_A,
         double T_init,
         const ArrayIn& wrench_H_world,
         const ArrayIn& wrench_h,
         const ArrayIn& depth_pts,
         const ArrayIn& static_pts,
         double resolution,
         int n_intervals,
         double mass,
         double v_cap,
         bool is_final,
         const ArrayIn& v_tail,
         double t_min,
         double t_max,
         double w_T,
         double w_a,
         double w_da,
         double w_vtail,
         double w_nu,
         double w_s,
         int k_depth,
         int k_static,
         double point_spacing_m,
         double inflation_depth_m,
         double buffer_depth_m,
         double inflation_wall_m,
         double buffer_wall_m,
         double obs_skip_margin_m,
         double rho_p0,
         double rho_p_min,
         double rho_p_max,
         double rho_t_rel0,
         double rho_t_min,
         double rho_t_max,
         double dyn_tol,
         double ctcs_tol,
         double step_tol,
         double tau_tol,
         int max_iter,
         double total_time_budget_s,
         double osqp_eps,
         int osqp_max_iter,
         double osqp_time_limit_s,
         bool osqp_polish,
         double scvx_rho0,
         double scvx_rho1,
         double scvx_rho2) -> py::dict {
        const Eigen::Vector3d p0_eig = toEigenVector3d(p0, "p0");
        const Eigen::Vector3d v0_eig = toEigenVector3d(v0, "v0");
        const Eigen::Vector3d p_target_eig = toEigenVector3d(p_target, "p_target");
        const Eigen::MatrixXd ref_P_eig =
            toEigenMatrix<Eigen::MatrixXd>(ref_P, "ref_P", -1, 3);
        const Eigen::MatrixXd ref_V_eig =
            toEigenMatrix<Eigen::MatrixXd>(ref_V, "ref_V", -1, 3);
        const Eigen::MatrixXd ref_A_eig =
            toEigenMatrix<Eigen::MatrixXd>(ref_A, "ref_A", -1, 3);
        const Eigen::MatrixXd wrench_H_eig =
            toEigenMatrix<Eigen::MatrixXd>(wrench_H_world, "wrench_H_world");
        const Eigen::VectorXd wrench_h_eig = toEigenVectorXd(wrench_h, "wrench_h");
        const Eigen::MatrixXd depth_pts_eig =
            toEigenMatrix<Eigen::MatrixXd>(depth_pts, "depth_pts", -1, 3);
        const Eigen::MatrixXd static_pts_eig =
            toEigenMatrix<Eigen::MatrixXd>(static_pts, "static_pts", -1, 3);

        scvx::ScvxConfig cfg;
        cfg.n_intervals = n_intervals;
        cfg.mass = mass;
        cfg.v_cap = v_cap;
        cfg.is_final = is_final;
        cfg.v_tail = toEigenVector3d(v_tail, "v_tail");
        cfg.t_min = t_min;
        cfg.t_max = t_max;
        cfg.w_T = w_T;
        cfg.w_a = w_a;
        cfg.w_da = w_da;
        cfg.w_vtail = w_vtail;
        cfg.w_nu = w_nu;
        cfg.w_s = w_s;
        cfg.k_depth = k_depth;
        cfg.k_static = k_static;
        cfg.point_spacing_m = point_spacing_m;
        cfg.inflation_depth_m = inflation_depth_m;
        cfg.buffer_depth_m = buffer_depth_m;
        cfg.inflation_wall_m = inflation_wall_m;
        cfg.buffer_wall_m = buffer_wall_m;
        cfg.obs_skip_margin_m = obs_skip_margin_m;
        cfg.rho_p0 = rho_p0;
        cfg.rho_p_min = rho_p_min;
        cfg.rho_p_max = rho_p_max;
        cfg.rho_t_rel0 = rho_t_rel0;
        cfg.rho_t_min = rho_t_min;
        cfg.rho_t_max = rho_t_max;
        cfg.scvx_rho0 = scvx_rho0;
        cfg.scvx_rho1 = scvx_rho1;
        cfg.scvx_rho2 = scvx_rho2;
        cfg.dyn_tol = dyn_tol;
        cfg.ctcs_tol = ctcs_tol;
        cfg.step_tol = step_tol;
        cfg.tau_tol = tau_tol;
        cfg.max_iter = max_iter;
        cfg.total_time_budget_s = total_time_budget_s;
        cfg.osqp_eps = osqp_eps;
        cfg.osqp_max_iter = osqp_max_iter;
        cfg.osqp_time_limit_s = osqp_time_limit_s;
        cfg.osqp_polish = osqp_polish;

        scvx::ScvxResult res;
        {
          py::gil_scoped_release release;
          res = scvx::solveScvx(
              p0_eig, v0_eig, p_target_eig, ref_P_eig, ref_V_eig, ref_A_eig, T_init,
              wrench_H_eig, wrench_h_eig, depth_pts_eig, static_pts_eig, resolution, cfg);
        }

        py::dict out;
        out["success"] = res.success;
        out["converged"] = res.converged;
        out["iters"] = res.iters;
        out["accepted_iters"] = res.accepted_iters;
        out["rejected_iters"] = res.rejected_iters;
        out["status"] = res.status;
        out["P"] = fromMatrix(res.P);
        out["V"] = fromMatrix(res.V);
        out["A"] = fromMatrix(res.A);
        out["T_f"] = res.T_f;
        out["dt"] = res.dt;
        out["dyn_defect"] = res.dyn_defect;
        out["ctcs_violation"] = res.ctcs_violation;
        out["merit"] = res.merit;
        out["solve_time_ms"] = res.solve_time_ms;
        return out;
      },
      py::arg("p0"),
      py::arg("v0"),
      py::arg("p_target"),
      py::arg("ref_P"),
      py::arg("ref_V"),
      py::arg("ref_A"),
      py::arg("T_init"),
      py::arg("wrench_H_world"),
      py::arg("wrench_h"),
      py::arg("depth_pts"),
      py::arg("static_pts"),
      py::arg("resolution") = 0.05,
      py::arg("n_intervals") = 20,
      py::arg("mass") = 3.216,
      py::arg("v_cap") = 0.24,
      py::arg("is_final") = true,
      py::arg("v_tail") = std::vector<double>{0.0, 0.0, 0.0},
      py::arg("t_min") = 2.0,
      py::arg("t_max") = 140.0,
      py::arg("w_T") = 1.0,
      py::arg("w_a") = 0.1,
      py::arg("w_da") = 1.0,
      py::arg("w_vtail") = 2.0,
      py::arg("w_nu") = 200.0,
      py::arg("w_s") = 200.0,
      py::arg("k_depth") = 2,
      py::arg("k_static") = 2,
      py::arg("point_spacing_m") = 0.15,
      py::arg("inflation_depth_m") = 0.20,
      py::arg("buffer_depth_m") = 0.02,
      py::arg("inflation_wall_m") = 0.15,
      py::arg("buffer_wall_m") = 0.01,
      py::arg("obs_skip_margin_m") = 0.50,
      py::arg("rho_p0") = 0.30,
      py::arg("rho_p_min") = 0.01,
      py::arg("rho_p_max") = 1.0,
      py::arg("rho_t_rel0") = 0.25,
      py::arg("rho_t_min") = 0.005,
      py::arg("rho_t_max") = 0.50,
      py::arg("dyn_tol") = 1e-4,
      py::arg("ctcs_tol") = 1e-4,
      py::arg("step_tol") = 0.015,
      py::arg("tau_tol") = 0.01,
      py::arg("max_iter") = 15,
      py::arg("total_time_budget_s") = 0.085,
      py::arg("osqp_eps") = 2.5e-4,
      py::arg("osqp_max_iter") = 4000,
      py::arg("osqp_time_limit_s") = 0.015,
      py::arg("osqp_polish") = false,
      py::arg("scvx_rho0") = 0.0,
      py::arg("scvx_rho1") = 0.25,
      py::arg("scvx_rho2") = 0.70);
}
