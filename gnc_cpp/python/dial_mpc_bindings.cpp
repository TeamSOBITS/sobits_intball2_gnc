#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "array_conversion.hpp"
#include "sobits_intball2_gnc_cpp/guidance/dial_mpc/dial_mpc_solver.hpp"

namespace py = pybind11;

void registerDialMpc(py::module_& m)
{
  namespace dial = sobits_intball2_gnc::guidance::dial_mpc;
  using sobits_intball2_gnc::python_bindings::ArrayIn;
  using sobits_intball2_gnc::python_bindings::fromMatrix;
  using sobits_intball2_gnc::python_bindings::toEigenMatrix;
  using sobits_intball2_gnc::python_bindings::toEigenVector3d;
  using sobits_intball2_gnc::python_bindings::toEigenVectorXd;
  using FloatArrayIn = py::array_t<float, py::array::c_style | py::array::forcecast>;

  m.def(
      "solve_dial_mpc",
      [](const ArrayIn& p0_in,
         const ArrayIn& v0_in,
         const ArrayIn& a_prev_in,
         const ArrayIn& p_ref_in,
         const ArrayIn& v_ref_in,
         const std::optional<ArrayIn>& u_init_opt,
         const std::optional<ArrayIn>& a_max_axis_opt,
         const std::optional<ArrayIn>& wrench_H_world_opt,
         const std::optional<ArrayIn>& wrench_h_opt,
         const std::optional<ArrayIn>& obs_points_opt,
         const std::optional<FloatArrayIn>& esdf_values_opt,
         const std::optional<ArrayIn>& esdf_origin_opt,
         double esdf_resolution,
         int horizon,
         int h_node,
         double dt,
         double mass,
         double v_max,
         int n_sample,
         int n_diffuse,
         double beta1,
         double beta2,
         double sigma_scale,
         double temp_sample,
         double w_pos,
         double w_vel,
         double w_term_pos,
         double w_term_vel,
         double w_vmax,
         double w_acc,
         double w_da,
         double esdf_safe_dist,
         double esdf_hard_dist,
         double obs_safe_dist,
         double obs_hard_dist,
         double w_obs_soft,
         double w_obs_hard,
         std::uint32_t seed,
         std::uint32_t solve_idx) -> py::dict {
        if (horizon < 1)
        {
          throw std::invalid_argument("horizon must be >= 1");
        }
        if (h_node < 1)
        {
          throw std::invalid_argument("h_node must be >= 1");
        }
        if (!std::isfinite(dt) || dt <= 0.0 || !std::isfinite(mass) || mass <= 0.0 ||
            n_sample < 1 || n_diffuse < 1 || !std::isfinite(temp_sample) || temp_sample <= 0.0)
        {
          throw std::invalid_argument(
              "dt, mass, temp_sample must be finite > 0 and n_sample, n_diffuse must be >= 1");
        }
        if (!std::isfinite(v_max) || !std::isfinite(beta1) || beta1 < 0.0 ||
            !std::isfinite(beta2) || beta2 < 0.0 ||
            !std::isfinite(sigma_scale) || sigma_scale < 0.0 ||
            !std::isfinite(w_pos) || !std::isfinite(w_vel) ||
            !std::isfinite(w_term_pos) || !std::isfinite(w_term_vel) ||
            !std::isfinite(w_vmax) || !std::isfinite(w_acc) || !std::isfinite(w_da) ||
            !std::isfinite(esdf_safe_dist) || !std::isfinite(esdf_hard_dist) ||
            !std::isfinite(obs_safe_dist) || !std::isfinite(obs_hard_dist) ||
            !std::isfinite(w_obs_soft) || !std::isfinite(w_obs_hard))
        {
          throw std::invalid_argument("scalar parameters must be finite (and beta/sigma >= 0)");
        }

        const Eigen::Vector3d p0 = toEigenVector3d(p0_in, "p0");
        const Eigen::Vector3d v0 = toEigenVector3d(v0_in, "v0");
        const Eigen::Vector3d a_prev = toEigenVector3d(a_prev_in, "a_prev");
        if (!p0.allFinite() || !v0.allFinite() || !a_prev.allFinite())
        {
          throw std::invalid_argument("p0, v0, and a_prev must have 3 finite elements");
        }

        Eigen::Vector3d a_max_axis(0.056, 0.031, 0.038);
        if (a_max_axis_opt.has_value())
        {
          a_max_axis = toEigenVector3d(*a_max_axis_opt, "a_max_axis");
          if (!a_max_axis.allFinite() || (a_max_axis.array() <= 0.0).any())
          {
            throw std::invalid_argument("a_max_axis must have 3 positive finite elements");
          }
        }

        Eigen::Vector3d esdf_origin = Eigen::Vector3d::Zero();
        if (esdf_origin_opt.has_value())
        {
          esdf_origin = toEigenVector3d(*esdf_origin_opt, "esdf_origin");
          if (!esdf_origin.allFinite())
          {
            throw std::invalid_argument("esdf_origin must have 3 finite elements");
          }
        }

        const Eigen::MatrixXd p_ref =
            toEigenMatrix<Eigen::MatrixXd>(p_ref_in, "p_ref", horizon + 1, 3);
        const Eigen::MatrixXd v_ref =
            toEigenMatrix<Eigen::MatrixXd>(v_ref_in, "v_ref", horizon + 1, 3);
        if (!p_ref.allFinite() || !v_ref.allFinite())
        {
          throw std::invalid_argument("p_ref and v_ref must be finite");
        }

        Eigen::MatrixXd u_init;
        if (u_init_opt.has_value() && u_init_opt->size() > 0)
        {
          u_init = toEigenMatrix<Eigen::MatrixXd>(*u_init_opt, "u_init", h_node + 1, 3);
          if (!u_init.allFinite())
          {
            throw std::invalid_argument("u_init must be finite");
          }
        }
        else
        {
          u_init = Eigen::MatrixXd::Zero(h_node + 1, 3);
        }

        Eigen::MatrixXd wrench_H_world(0, 3);
        if (wrench_H_world_opt.has_value())
        {
          wrench_H_world =
              toEigenMatrix<Eigen::MatrixXd>(*wrench_H_world_opt, "wrench_H_world", -1, 3);
          if (wrench_H_world.size() > 0 && !wrench_H_world.allFinite())
          {
            throw std::invalid_argument("wrench_H_world must be finite");
          }
        }

        Eigen::VectorXd wrench_h(0);
        if (wrench_h_opt.has_value())
        {
          wrench_h = toEigenVectorXd(*wrench_h_opt, "wrench_h");
          if (wrench_h.size() > 0 && !wrench_h.allFinite())
          {
            throw std::invalid_argument("wrench_h must be finite");
          }
        }

        if (wrench_H_world.rows() != wrench_h.size())
        {
          throw std::invalid_argument(
              "wrench_H_world must have shape (K, 3) matching wrench_h (K,)");
        }

        Eigen::MatrixXd obs_points(0, 3);
        if (obs_points_opt.has_value())
        {
          obs_points = toEigenMatrix<Eigen::MatrixXd>(*obs_points_opt, "obs_points", -1, 3);
          if (obs_points.size() > 0 && !obs_points.allFinite())
          {
            throw std::invalid_argument("obs_points must be finite");
          }
        }

        dial::EsdfView esdf;
        if (esdf_values_opt.has_value() && esdf_values_opt->size() > 0)
        {
          if (esdf_values_opt->ndim() != 3)
          {
            throw std::invalid_argument("esdf_values must be empty or a 3D float32 array");
          }
          if (!std::isfinite(esdf_resolution) || esdf_resolution <= 0.0 ||
              !std::isfinite(1.0 / esdf_resolution))
          {
            throw std::invalid_argument(
                "esdf_resolution must be finite > 0 (with finite reciprocal) when esdf_values is non-empty");
          }
          const float* esdf_ptr = esdf_values_opt->data();
          const py::ssize_t n_vox = esdf_values_opt->size();
          for (py::ssize_t i = 0; i < n_vox; ++i)
          {
            if (!std::isfinite(esdf_ptr[i]))
            {
              throw std::invalid_argument("esdf_values must contain only finite values");
            }
          }
          esdf.data = esdf_ptr;
          esdf.nx = static_cast<int>(esdf_values_opt->shape(0));
          esdf.ny = static_cast<int>(esdf_values_opt->shape(1));
          esdf.nz = static_cast<int>(esdf_values_opt->shape(2));
          esdf.origin = esdf_origin;
          esdf.resolution = esdf_resolution;
        }

        dial::DialMpcConfig cfg;
        cfg.horizon = horizon;
        cfg.h_node = h_node;
        cfg.dt = dt;
        cfg.mass = mass;
        cfg.a_max_axis = a_max_axis;
        cfg.v_max = v_max;
        cfg.n_sample = n_sample;
        cfg.n_diffuse = n_diffuse;
        cfg.beta1 = beta1;
        cfg.beta2 = beta2;
        cfg.sigma_scale = sigma_scale;
        cfg.temp_sample = temp_sample;
        cfg.w_pos = w_pos;
        cfg.w_vel = w_vel;
        cfg.w_term_pos = w_term_pos;
        cfg.w_term_vel = w_term_vel;
        cfg.w_vmax = w_vmax;
        cfg.w_acc = w_acc;
        cfg.w_da = w_da;
        cfg.esdf_safe_dist = esdf_safe_dist;
        cfg.esdf_hard_dist = esdf_hard_dist;
        cfg.obs_safe_dist = obs_safe_dist;
        cfg.obs_hard_dist = obs_hard_dist;
        cfg.w_obs_soft = w_obs_soft;
        cfg.w_obs_hard = w_obs_hard;
        cfg.seed = seed;
        cfg.solve_idx = solve_idx;

        dial::DialMpcResult res;
        {
          py::gil_scoped_release release;
          res = dial::solveDialMpc(p0, v0, a_prev, p_ref, v_ref, u_init, wrench_H_world, wrench_h,
                                   obs_points, esdf, cfg);
        }

        py::dict out;
        out["u_knots"] = fromMatrix(res.u_knots);
        out["a_seq"] = fromMatrix(res.a_seq);
        out["p_seq"] = fromMatrix(res.p_seq);
        out["v_seq"] = fromMatrix(res.v_seq);
        out["cost"] = res.cost;
        out["collided"] = res.collided;
        out["used_best_sample"] = res.used_best_sample;
        out["min_esdf"] = res.min_esdf;
        out["min_obs_dist"] = res.min_obs_dist;
        out["n_colliding_final"] = res.n_colliding_final;
        return out;
      },
      py::arg("p0"),
      py::arg("v0"),
      py::arg("a_prev"),
      py::arg("p_ref"),
      py::arg("v_ref"),
      py::arg("u_init") = std::nullopt,
      py::arg("a_max_axis") = std::nullopt,
      py::arg("wrench_H_world") = std::nullopt,
      py::arg("wrench_h") = std::nullopt,
      py::arg("obs_points") = std::nullopt,
      py::arg("esdf_values") = std::nullopt,
      py::arg("esdf_origin") = std::nullopt,
      py::arg("esdf_resolution") = 0.05,
      py::arg("horizon") = 25,
      py::arg("h_node") = 6,
      py::arg("dt") = 0.30,
      py::arg("mass") = 3.216,
      py::arg("v_max") = 0.15,
      py::arg("n_sample") = 512,
      py::arg("n_diffuse") = 4,
      py::arg("beta1") = 0.5,
      py::arg("beta2") = 0.9,
      py::arg("sigma_scale") = 0.65,
      py::arg("temp_sample") = 0.05,
      py::arg("w_pos") = 12.0,
      py::arg("w_vel") = 6.0,
      py::arg("w_term_pos") = 30.0,
      py::arg("w_term_vel") = 15.0,
      py::arg("w_vmax") = 80.0,
      py::arg("w_acc") = 4.0,
      py::arg("w_da") = 25.0,
      py::arg("esdf_safe_dist") = 0.30,
      py::arg("esdf_hard_dist") = 0.175,
      py::arg("obs_safe_dist") = 0.38,
      py::arg("obs_hard_dist") = 0.22,
      py::arg("w_obs_soft") = 400.0,
      py::arg("w_obs_hard") = 5000.0,
      py::arg("seed") = 42u,
      py::arg("solve_idx") = 0u,
      "Solve one DIAL-MPC diffusion-annealing sampling MPC step with wrench envelope radial "
      "projection and hybrid ESDF + point-cloud obstacle evaluation.");
}
