#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "array_conversion.hpp"
#include "sobits_intball2_gnc_cpp/guidance/scp_gusto/scp_gusto_solver.hpp"

namespace py = pybind11;

void registerScpGusto(py::module_& m)
{
  namespace scp = sobits_intball2_gnc::guidance::scp_gusto;
  using sobits_intball2_gnc::python_bindings::ArrayIn;
  using sobits_intball2_gnc::python_bindings::fromMatrix;
  using sobits_intball2_gnc::python_bindings::toEigenMatrix;
  using sobits_intball2_gnc::python_bindings::toEigenVector3d;
  using sobits_intball2_gnc::python_bindings::toEigenVectorXd;

  py::class_<scp::ScpSubproblemSolver>(m, "ScpSubproblemSolver")
      .def(py::init([](const ArrayIn& start,
                       const ArrayIn& target,
                       int n_knots,
                       double dt,
                       const ArrayIn& v0,
                       double v_cap,
                       bool is_final,
                       const ArrayIn& a_max_axis,
                       const ArrayIn& H_world,
                       const ArrayIn& h_env,
                       int n_constr,
                       double rate_w,
                       double penalty_w,
                       double eps,
                       int max_iter,
                       double time_limit_s,
                       bool polish) {
             scp::ScpSubproblemConfig cfg;
             cfg.start = toEigenVector3d(start, "start");
             cfg.target = toEigenVector3d(target, "target");
             cfg.v0 = toEigenVector3d(v0, "v0");
             cfg.a_max_axis = toEigenVector3d(a_max_axis, "a_max_axis");
             cfg.n_knots = n_knots;
             cfg.n_constr = n_constr;
             cfg.dt = dt;
             cfg.v_cap = v_cap;
             cfg.is_final = is_final;
             cfg.rate_w = rate_w;
             cfg.penalty_w = penalty_w;
             cfg.eps = eps;
             cfg.max_iter = max_iter;
             cfg.time_limit_s = time_limit_s;
             cfg.polish = polish;
             const Eigen::MatrixXd H_world_eig = toEigenMatrix<Eigen::MatrixXd>(H_world, "H_world");
             const Eigen::VectorXd h_env_eig = toEigenVectorXd(h_env, "h_env");
             return new scp::ScpSubproblemSolver(cfg, H_world_eig, h_env_eig);
           }),
           py::arg("start"),
           py::arg("target"),
           py::arg("n_knots"),
           py::arg("dt"),
           py::arg("v0"),
           py::arg("v_cap"),
           py::arg("is_final"),
           py::arg("a_max_axis"),
           py::arg("H_world"),
           py::arg("h_env"),
           py::arg("n_constr") = 4,
           py::arg("rate_w") = 5.0,
           py::arg("penalty_w") = 1000.0,
           py::arg("eps") = 1e-6,
           py::arg("max_iter") = 20000,
           py::arg("time_limit_s") = 0.25,
           py::arg("polish") = false)
      .def(
          "solve",
          [](scp::ScpSubproblemSolver& self,
             const ArrayIn& ref,
             double rho,
             const ArrayIn& G_all,
             const ArrayIn& H_all,
             double penalty_weight) -> py::tuple {
            const Eigen::MatrixXd ref_eig = toEigenMatrix<Eigen::MatrixXd>(ref, "ref", -1, 3);
            const Eigen::MatrixXd G_all_eig = toEigenMatrix<Eigen::MatrixXd>(G_all, "G_all", -1, 3);
            const Eigen::VectorXd H_all_eig = toEigenVectorXd(H_all, "H_all");
            scp::ScpSubproblemResult res;
            {
              py::gil_scoped_release release;
              res = self.solve(ref_eig, rho, G_all_eig, H_all_eig, penalty_weight);
            }
            if (!res.success)
            {
              return py::make_tuple(res.status, py::none(), py::none(), py::none());
            }
            return py::make_tuple(res.status, fromMatrix(res.X), fromMatrix(res.V), fromMatrix(res.A));
          },
          py::arg("ref"),
          py::arg("rho"),
          py::arg("G_all"),
          py::arg("H_all"),
          py::arg("penalty_weight") = -1.0)
      .def(
          "solve_trajectory",
          [](scp::ScpSubproblemSolver& self,
             const ArrayIn& ref_init,
             const ArrayIn& depth_pts,
             const ArrayIn& static_pts,
             double resolution,
             int k_depth,
             int k_static,
             double point_spacing_m,
             double inflation_depth_m,
             double buffer_depth_m,
             double inflation_wall_m,
             double buffer_wall_m,
             double rho0,
             double rho_min,
             double rho_max,
             double step_tol,
             double viol_tol,
             int max_iter,
             double gusto_rho_good,
             double gusto_rho_accept,
             double omega_grow,
             double omega_max) -> py::tuple {
            const Eigen::MatrixXd ref_init_eig =
                toEigenMatrix<Eigen::MatrixXd>(ref_init, "ref_init", -1, 3);
            const Eigen::MatrixXd depth_pts_eig =
                toEigenMatrix<Eigen::MatrixXd>(depth_pts, "depth_pts", -1, 3);
            const Eigen::MatrixXd static_pts_eig =
                toEigenMatrix<Eigen::MatrixXd>(static_pts, "static_pts", -1, 3);
            scp::ScpOuterLoopConfig lcfg;
            lcfg.k_depth = k_depth;
            lcfg.k_static = k_static;
            lcfg.point_spacing_m = point_spacing_m;
            lcfg.inflation_depth_m = inflation_depth_m;
            lcfg.buffer_depth_m = buffer_depth_m;
            lcfg.inflation_wall_m = inflation_wall_m;
            lcfg.buffer_wall_m = buffer_wall_m;
            lcfg.rho0 = rho0;
            lcfg.rho_min = rho_min;
            lcfg.rho_max = rho_max;
            lcfg.step_tol = step_tol;
            lcfg.viol_tol = viol_tol;
            lcfg.max_iter = max_iter;
            lcfg.gusto_rho_good = gusto_rho_good;
            lcfg.gusto_rho_accept = gusto_rho_accept;
            lcfg.omega_grow = omega_grow;
            lcfg.omega_max = omega_max;
            scp::ScpTrajectoryResult res;
            {
              py::gil_scoped_release release;
              res = self.solveTrajectory(ref_init_eig, depth_pts_eig, static_pts_eig, resolution, lcfg);
            }
            if (!res.success)
            {
              return py::make_tuple(false, res.converged, res.iters, res.status,
                                    res.merit, res.violation, py::none(), py::none(), py::none());
            }
            return py::make_tuple(true, res.converged, res.iters, res.status,
                                  res.merit, res.violation,
                                  fromMatrix(res.X), fromMatrix(res.V), fromMatrix(res.A));
          },
          py::arg("ref_init"),
          py::arg("depth_pts"),
          py::arg("static_pts"),
          py::arg("resolution"),
          py::arg("k_depth") = 2,
          py::arg("k_static") = 2,
          py::arg("point_spacing_m") = 0.15,
          py::arg("inflation_depth_m") = 0.20,
          py::arg("buffer_depth_m") = 0.02,
          py::arg("inflation_wall_m") = 0.15,
          py::arg("buffer_wall_m") = 0.01,
          py::arg("rho0") = 0.25,
          py::arg("rho_min") = 0.008,
          py::arg("rho_max") = 0.6,
          py::arg("step_tol") = 0.015,
          py::arg("viol_tol") = 1e-9,
          py::arg("max_iter") = 15,
          py::arg("gusto_rho_good") = 0.1,
          py::arg("gusto_rho_accept") = 0.9,
          py::arg("omega_grow") = 2.0,
          py::arg("omega_max") = 1e5);
}
