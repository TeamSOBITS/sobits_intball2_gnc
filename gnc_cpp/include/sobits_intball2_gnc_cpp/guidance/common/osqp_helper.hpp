#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <osqp/osqp.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sobits_intball2_gnc::guidance::common
{

struct OsqpSolveResult
{
  bool success = false;
  std::string status;
  Eigen::VectorXd x;
};

struct OsqpOptions
{
  double eps_abs = 1e-5;
  double eps_rel = 1e-5;
  int max_iter = 400000;
  double time_limit_s = 0.0;  // <= 0 disables time limit
  bool polish = false;
  bool warm_start = true;
};

inline void eigenToOsqpCsc(const Eigen::SparseMatrix<double, Eigen::ColMajor>& mat,
                           std::vector<c_float>& vals,
                           std::vector<c_int>& rows,
                           std::vector<c_int>& col_ptrs)
{
  const int n_cols = static_cast<int>(mat.cols());
  const int nnz = static_cast<int>(mat.nonZeros());
  vals.resize(nnz);
  rows.resize(nnz);
  col_ptrs.resize(n_cols + 1);
  for (int i = 0; i < nnz; ++i)
  {
    vals[i] = static_cast<c_float>(mat.valuePtr()[i]);
    rows[i] = static_cast<c_int>(mat.innerIndexPtr()[i]);
  }
  for (int j = 0; j <= n_cols; ++j)
  {
    col_ptrs[j] = static_cast<c_int>(mat.outerIndexPtr()[j]);
  }
}

// RAII wrapper for persistent OSQP v0.6.3 workspace (warm-started repeated solves).
class OsqpWorkspace
{
public:
  OsqpWorkspace() = default;
  ~OsqpWorkspace() { reset(); }

  OsqpWorkspace(const OsqpWorkspace&) = delete;
  OsqpWorkspace& operator=(const OsqpWorkspace&) = delete;

  void reset()
  {
    if (work_ != nullptr)
    {
      osqp_cleanup(work_);
      work_ = nullptr;
    }
    n_ = 0;
    m_ = 0;
  }

  bool setup(const Eigen::SparseMatrix<double, Eigen::ColMajor>& P_upper,
             const Eigen::VectorXd& q,
             const Eigen::SparseMatrix<double, Eigen::ColMajor>& A,
             const Eigen::VectorXd& l,
             const Eigen::VectorXd& u,
             const OsqpOptions& opts)
  {
    reset();
    n_ = static_cast<c_int>(q.size());
    m_ = static_cast<c_int>(l.size());

    std::vector<c_float> P_x;
    std::vector<c_int> P_i, P_p, A_i, A_p;
    eigenToOsqpCsc(P_upper, P_x, P_i, P_p);
    eigenToOsqpCsc(A, a_x_, A_i, A_p);

    std::vector<c_float> q_v(n_);
    for (c_int i = 0; i < n_; ++i) q_v[i] = static_cast<c_float>(q[i]);
    l_v_.resize(m_);
    u_v_.resize(m_);
    for (c_int i = 0; i < m_; ++i)
    {
      if (std::isnan(l[i]) || std::isnan(u[i]))
      {
        throw std::invalid_argument("OsqpWorkspace::setup: NaN bound");
      }
      l_v_[i] = std::isinf(l[i]) ? (l[i] < 0 ? -OSQP_INFTY : OSQP_INFTY) : static_cast<c_float>(l[i]);
      u_v_[i] = std::isinf(u[i]) ? (u[i] < 0 ? -OSQP_INFTY : OSQP_INFTY) : static_cast<c_float>(u[i]);
    }

    OSQPSettings* settings = static_cast<OSQPSettings*>(c_malloc(sizeof(OSQPSettings)));
    OSQPData* data = static_cast<OSQPData*>(c_malloc(sizeof(OSQPData)));
    if (!settings || !data)
    {
      if (settings) c_free(settings);
      if (data) c_free(data);
      return false;
    }

    osqp_set_default_settings(settings);
    settings->eps_abs = opts.eps_abs;
    settings->eps_rel = opts.eps_rel;
    settings->max_iter = opts.max_iter;
    settings->polish = opts.polish ? 1 : 0;
    settings->warm_start = opts.warm_start ? 1 : 0;
    settings->verbose = 0;
    if (opts.time_limit_s > 0.0)
    {
      settings->time_limit = opts.time_limit_s;
    }

    data->n = n_;
    data->m = m_;
    data->P = csc_matrix(n_, n_, static_cast<c_int>(P_x.size()),
                         P_x.empty() ? nullptr : P_x.data(),
                         P_i.empty() ? nullptr : P_i.data(),
                         P_p.data());
    data->q = q_v.data();
    data->A = csc_matrix(m_, n_, static_cast<c_int>(a_x_.size()),
                         a_x_.empty() ? nullptr : a_x_.data(),
                         A_i.empty() ? nullptr : A_i.data(),
                         A_p.data());
    data->l = l_v_.data();
    data->u = u_v_.data();

    const c_int rc = osqp_setup(&work_, data, settings);
    if (data->P) c_free(data->P);
    if (data->A) c_free(data->A);
    c_free(data);
    c_free(settings);
    if (rc != 0 || work_ == nullptr)
    {
      work_ = nullptr;
      return false;
    }
    return true;
  }

  std::vector<c_float>& mutableAValues() { return a_x_; }
  std::vector<c_float>& mutableLower() { return l_v_; }
  std::vector<c_float>& mutableUpper() { return u_v_; }

  void pushAValues()
  {
    if (work_ && !a_x_.empty())
    {
      osqp_update_A(work_, a_x_.data(), OSQP_NULL, 0);
    }
  }

  void pushBounds()
  {
    if (!work_) return;
    for (c_int i = 0; i < m_; ++i)
    {
      if (std::isnan(l_v_[i]) || std::isnan(u_v_[i]))
      {
        throw std::invalid_argument("OsqpWorkspace::pushBounds: NaN bound");
      }
      if (std::isinf(l_v_[i])) l_v_[i] = (l_v_[i] < 0 ? -OSQP_INFTY : OSQP_INFTY);
      if (std::isinf(u_v_[i])) u_v_[i] = (u_v_[i] < 0 ? -OSQP_INFTY : OSQP_INFTY);
    }
    osqp_update_bounds(work_, l_v_.data(), u_v_.data());
  }

  void warmStartX(const std::vector<double>& x0)
  {
    if (!work_ || static_cast<c_int>(x0.size()) != n_) return;
    std::vector<c_float> xv(n_);
    for (c_int i = 0; i < n_; ++i) xv[i] = static_cast<c_float>(x0[static_cast<std::size_t>(i)]);
    osqp_warm_start_x(work_, xv.data());
  }

  OsqpSolveResult solve()
  {
    OsqpSolveResult res;
    if (!work_)
    {
      res.status = "not_initialized";
      return res;
    }
    osqp_solve(work_);
    res.status = work_->info ? std::string(work_->info->status) : "unknown";
    const c_int st = work_->info ? work_->info->status_val : OSQP_UNSOLVED;
    if ((st == OSQP_SOLVED || st == OSQP_SOLVED_INACCURATE) && work_->solution && work_->solution->x)
    {
      res.success = true;
      res.x.resize(n_);
      for (c_int i = 0; i < n_; ++i)
      {
        res.x[i] = static_cast<double>(work_->solution->x[i]);
      }
    }
    return res;
  }

private:
  OSQPWorkspace* work_ = nullptr;
  c_int n_ = 0;
  c_int m_ = 0;
  std::vector<c_float> a_x_;
  std::vector<c_float> l_v_;
  std::vector<c_float> u_v_;
};

inline OsqpSolveResult solveOsqpOnce(const Eigen::SparseMatrix<double, Eigen::ColMajor>& P_upper,
                                     const Eigen::VectorXd& q,
                                     const Eigen::SparseMatrix<double, Eigen::ColMajor>& A,
                                     const Eigen::VectorXd& l,
                                     const Eigen::VectorXd& u,
                                     const OsqpOptions& opts)
{
  OsqpWorkspace ws;
  if (!ws.setup(P_upper, q, A, l, u, opts))
  {
    OsqpSolveResult res;
    res.status = "setup_failed";
    return res;
  }
  return ws.solve();
}

}  // namespace sobits_intball2_gnc::guidance::common
