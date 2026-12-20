#include "sobits_intball2_gnc_cpp/guidance/common/corridor_builder.hpp"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include "sobits_intball2_gnc_cpp/guidance/common/sdlp.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sobits_intball2_gnc::guidance::common
{
namespace
{

struct CandidatePlane
{
  double dist = 0.0;
  Eigen::Vector3d p_plane = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
  double applied_offset_m = -1.0;
  bool relaxed = false;
  bool floor_clamped = false;
  std::size_t layer_idx = 0;
};

double layerHalfResConvex(const CorridorBuildConfig& cfg, std::size_t layer_idx, double half_res)
{
  if (cfg.static_layer_index >= 0 &&
      layer_idx == static_cast<std::size_t>(cfg.static_layer_index))
  {
    return 0.0;
  }
  return std::max(0.0, half_res);
}

double layerHalfResBox(const CorridorBuildConfig& cfg, std::size_t layer_idx)
{
  return layerHalfResConvex(cfg, layer_idx, cfg.voxel_half_res_m);
}

double layerHardFloor(const CorridorBuildConfig& cfg, std::size_t layer_idx, double half_res = 0.0)
{
  double f = 0.0;
  if (layer_idx < cfg.layer_hard_floor_m.size() && cfg.layer_hard_floor_m[layer_idx] > 0.0)
  {
    f = std::max(f, cfg.layer_hard_floor_m[layer_idx]);
  }
  if (cfg.human_hard_floor_m > 0.0 &&
      cfg.human_layer_index >= 0 &&
      layer_idx == static_cast<std::size_t>(cfg.human_layer_index))
  {
    f = std::max(f, cfg.human_hard_floor_m);
  }
  return (f > 0.0) ? (f + std::max(0.0, half_res)) : 0.0;
}

struct TaggedPlane
{
  Eigen::Vector3d n_out = Eigen::Vector3d::Zero();  // Unit outward normal: n_out.dot(x) + d <= 0 is safe
  double d = 0.0;
  bool is_box = false;
  bool is_repair = false;
  double applied_offset_m = -1.0;
};

// Clean-room 3D ellipsoid { C * u + d : ||u|| <= 1 }, C = R * diag(r).
struct Ellipsoid3d
{
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d r = Eigen::Vector3d::Ones();
  Eigen::Vector3d d = Eigen::Vector3d::Zero();
  Eigen::Matrix3d C = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d C_inv = Eigen::Matrix3d::Identity();

  Ellipsoid3d() = default;

  Ellipsoid3d(const Eigen::Matrix3d& rot, const Eigen::Vector3d& radii, const Eigen::Vector3d& center)
    : R(rot), r(radii), d(center)
  {
    updateTransforms();
  }

  void updateTransforms()
  {
    C = R * r.asDiagonal();
    C_inv = r.cwiseInverse().asDiagonal() * R.transpose();
  }

  Eigen::Vector3d toEllipsoidFrame(const Eigen::Vector3d& p) const
  {
    return C_inv * (p - d);
  }

  Eigen::Matrix3Xd toEllipsoidFrame(const Eigen::Matrix3Xd& pc) const
  {
    if (pc.cols() == 0)
    {
      return Eigen::Matrix3Xd(3, 0);
    }
    return C_inv * (pc.colwise() - d);
  }

  Eigen::MatrixX4d planesToEllipsoidFrame(const Eigen::MatrixX4d& h_poly) const
  {
    Eigen::MatrixX4d out(h_poly.rows(), 4);
    out.leftCols<3>() = h_poly.leftCols<3>() * C;
    out.col(3) = h_poly.col(3) + h_poly.leftCols<3>() * d;
    return out;
  }

  Eigen::RowVector4d toWorldFrame(const Eigen::RowVector4d& plane_e) const
  {
    Eigen::RowVector4d out;
    const Eigen::RowVector3d nw = plane_e.head<3>() * C_inv;
    out.head<3>() = nw;
    out(3) = plane_e(3) - nw.dot(d);
    return out;
  }

  bool pointsInside(const Eigen::Matrix3Xd& pc, Eigen::Matrix3Xd& inside_pts, int& min_idx) const
  {
    const Eigen::Index n = pc.cols();
    if (n == 0)
    {
      inside_pts.resize(3, 0);
      min_idx = -1;
      return false;
    }
    const Eigen::Matrix3Xd u = C_inv * (pc.colwise() - d);
    const Eigen::RowVectorXd sq = u.colwise().squaredNorm();

    std::vector<Eigen::Index> kept;
    kept.reserve(static_cast<std::size_t>(std::min<Eigen::Index>(n, 64)));
    double best_sq = std::numeric_limits<double>::infinity();
    int best_local = -1;
    for (Eigen::Index i = 0; i < n; ++i)
    {
      if (sq(i) < 1.0 - 1.0e-12)
      {
        if (sq(i) < best_sq)
        {
          best_sq = sq(i);
          best_local = static_cast<int>(kept.size());
        }
        kept.push_back(i);
      }
    }
    if (kept.empty())
    {
      inside_pts.resize(3, 0);
      min_idx = -1;
      return false;
    }
    Eigen::Matrix3Xd tmp(3, static_cast<Eigen::Index>(kept.size()));
    for (std::size_t k = 0; k < kept.size(); ++k)
    {
      tmp.col(static_cast<Eigen::Index>(k)) = pc.col(kept[k]);
    }
    inside_pts = std::move(tmp);
    min_idx = best_local;
    return true;
  }
};

Eigen::Matrix<double, 6, 4> makeBoxBounds(const Eigen::Vector3d& lo, const Eigen::Vector3d& hi)
{
  Eigen::Matrix<double, 6, 4> bd;
  // n_out * x + d <= 0
  bd <<  1.0,  0.0,  0.0, -hi.x(),
        -1.0,  0.0,  0.0,  lo.x(),
         0.0,  1.0,  0.0, -hi.y(),
         0.0, -1.0,  0.0,  lo.y(),
         0.0,  0.0,  1.0, -hi.z(),
         0.0,  0.0, -1.0,  lo.z();
  return bd;
}

double pointSegmentDist(const Eigen::Vector3d& p,
                        const Eigen::Vector3d& a,
                        const Eigen::Vector3d& b,
                        Eigen::Vector3d* q_out = nullptr)
{
  const Eigen::Vector3d ab = b - a;
  const double len2 = ab.squaredNorm();
  const double t = (len2 >= 1.0e-24) ? std::clamp((p - a).dot(ab) / len2, 0.0, 1.0) : 0.0;
  const Eigen::Vector3d q = a + t * ab;
  if (q_out != nullptr)
  {
    *q_out = q;
  }
  return (p - q).norm();
}

// Compute exact Chebyshev inscribed ball radius (and optional center) of H-polytope { A x + b <= 0 }.
double chebyshevRadiusFromHPoly(const Eigen::MatrixX4d& h_poly,
                                Eigen::Vector3d* center_out = nullptr)
{
  const Eigen::Index m = h_poly.rows();
  if (m < 4 || !h_poly.allFinite())
  {
    return 0.0;
  }
  Eigen::MatrixX4d A_lp(m, 4);
  Eigen::VectorXd b_lp(m);
  for (Eigen::Index i = 0; i < m; ++i)
  {
    const double nrm = h_poly.block<1, 3>(i, 0).norm();
    if (!std::isfinite(nrm) || nrm < 1.0e-12)
    {
      return 0.0;
    }
    A_lp.block<1, 3>(i, 0) = h_poly.block<1, 3>(i, 0) / nrm;
    A_lp(i, 3) = 1.0;
    b_lp(i) = -h_poly(i, 3) / nrm;
  }
  Eigen::Vector4d c_lp(0.0, 0.0, 0.0, -1.0);
  Eigen::Vector4d x_lp = Eigen::Vector4d::Zero();
  const double neg_r = gnc_sdlp::linprog<4>(c_lp, A_lp, b_lp, x_lp);
  const double radius = -neg_r;
  if (!std::isfinite(radius) || radius <= 0.0)
  {
    return 0.0;
  }
  if (center_out != nullptr)
  {
    *center_out = x_lp.head<3>();
  }
  return radius;
}

Eigen::MatrixX4d segmentToHPoly(const CorridorSegment& seg)
{
  const Eigen::Index n_planes = static_cast<Eigen::Index>(seg.planes.size());
  Eigen::MatrixX4d h_poly(6 + n_planes, 4);
  h_poly.topRows<6>() = makeBoxBounds(seg.lo, seg.hi);
  for (Eigen::Index i = 0; i < n_planes; ++i)
  {
    const auto& pl = seg.planes[static_cast<std::size_t>(i)];
    const double nrm = pl.normal.norm();
    if (nrm < 1.0e-12)
    {
      h_poly.row(6 + i) << 0.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    const Eigen::Vector3d n_in = pl.normal / nrm;
    const Eigen::Vector3d n_out = -n_in;
    const double d = n_in.dot(pl.point);  // -n_out.dot(point)
    h_poly.row(6 + i) << n_out.x(), n_out.y(), n_out.z(), d;
  }
  return h_poly;
}

bool smoothedL1(double mu, double x, double& f, double& df)
{
  if (x < 0.0)
  {
    return false;
  }
  if (x > mu)
  {
    f = x - 0.5 * mu;
    df = 1.0;
    return true;
  }
  const double xdmu = x / mu;
  const double sqr = xdmu * xdmu;
  const double mumxd2 = mu - 0.5 * x;
  f = mumxd2 * sqr * xdmu;
  df = sqr * (-0.5 * xdmu + 3.0 * mumxd2 / mu);
  return true;
}

bool chol3d(const Eigen::Matrix3d& A, Eigen::Matrix3d& L)
{
  if (A(0, 0) <= 0.0) return false;
  L.setZero();
  L(0, 0) = std::sqrt(A(0, 0));
  L(1, 0) = 0.5 * (A(0, 1) + A(1, 0)) / L(0, 0);
  const double d11 = A(1, 1) - L(1, 0) * L(1, 0);
  if (d11 <= 0.0) return false;
  L(1, 1) = std::sqrt(d11);
  L(2, 0) = 0.5 * (A(0, 2) + A(2, 0)) / L(0, 0);
  L(2, 1) = (0.5 * (A(1, 2) + A(2, 1)) - L(2, 0) * L(1, 0)) / L(1, 1);
  const double d22 = A(2, 2) - L(2, 0) * L(2, 0) - L(2, 1) * L(2, 1);
  if (d22 <= 0.0) return false;
  L(2, 2) = std::sqrt(d22);
  return L.allFinite();
}

// Clean-room Maximum Volume Inscribed Ellipsoid (MVIE) using 9-D BFGS with Armijo line search.
bool maxVolInsEllipsoid(const Eigen::MatrixX4d& h_poly, Ellipsoid3d& ell)
{
  Eigen::Vector3d interior = Eigen::Vector3d::Zero();
  const double max_depth = chebyshevRadiusFromHPoly(h_poly, &interior);
  if (max_depth <= 1.0e-6)
  {
    return false;
  }

  const Eigen::Index m = h_poly.rows();
  Eigen::MatrixX3d A(m, 3);
  for (Eigen::Index i = 0; i < m; ++i)
  {
    const Eigen::RowVector3d n_raw = h_poly.block<1, 3>(i, 0);
    const double nrm = n_raw.norm();
    if (nrm < 1.0e-12) return false;
    const Eigen::RowVector3d n_unit = n_raw / nrm;
    const double b_unit = -h_poly(i, 3) / nrm;
    const double slack = b_unit - n_unit.dot(interior);
    if (slack <= 1.0e-12) return false;
    A.row(i) = n_unit / slack;
  }

  // Initialize from current ellipsoid if valid and inside, else from Chebyshev ball.
  Eigen::Matrix3d Q = ell.R * (ell.r.cwiseProduct(ell.r)).asDiagonal() * ell.R.transpose();
  Eigen::Matrix3d L_init;
  if (!chol3d(Q, L_init))
  {
    const double r0 = 0.5 * max_depth;
    L_init = r0 * Eigen::Matrix3d::Identity();
    ell.d = interior;
  }

  using Vec9 = Eigen::Matrix<double, 9, 1>;
  using Mat9 = Eigen::Matrix<double, 9, 9>;

  Vec9 x;
  x.head<3>() = ell.d - interior;
  x(3) = std::sqrt(std::max(L_init(0, 0), 1.0e-8));
  x(4) = std::sqrt(std::max(L_init(1, 1), 1.0e-8));
  x(5) = std::sqrt(std::max(L_init(2, 2), 1.0e-8));
  x(6) = L_init(1, 0);
  x(7) = L_init(2, 1);
  x(8) = L_init(2, 0);

  constexpr double kSmoothEps = 1.0e-2;
  constexpr double kPenaltyWt = 1.0e+3;

  auto evalCostGrad = [&](const Vec9& v, Vec9& grad) -> double {
    grad.setZero();
    const Eigen::Vector3d p = v.head<3>();
    const Eigen::Vector3d rtd = v.segment<3>(3);
    const Eigen::Vector3d cde = v.tail<3>();

    Eigen::Matrix3d L;
    L(0, 0) = rtd(0) * rtd(0) + DBL_EPSILON;
    L(0, 1) = 0.0;
    L(0, 2) = 0.0;
    L(1, 0) = cde(0);
    L(1, 1) = rtd(1) * rtd(1) + DBL_EPSILON;
    L(1, 2) = 0.0;
    L(2, 0) = cde(2);
    L(2, 1) = cde(1);
    L(2, 2) = rtd(2) * rtd(2) + DBL_EPSILON;

    const Eigen::MatrixX3d AL = A * L;
    const Eigen::VectorXd norm_AL = AL.rowwise().norm().cwiseMax(1.0e-15);
    const Eigen::VectorXd viola = (norm_AL + A * p).array() - 1.0;

    Eigen::Vector3d gdp = Eigen::Vector3d::Zero();
    Eigen::Vector3d gdrtd = Eigen::Vector3d::Zero();
    Eigen::Vector3d gdcde = Eigen::Vector3d::Zero();
    double cost = 0.0;

    for (Eigen::Index i = 0; i < m; ++i)
    {
      double c_val = 0.0;
      double dc_val = 0.0;
      if (smoothedL1(kSmoothEps, viola(i), c_val, dc_val))
      {
        cost += c_val;
        const Eigen::Vector3d vec = dc_val * A.row(i).transpose();
        const Eigen::Vector3d adj = AL.row(i).transpose() / norm_AL(i);
        gdp += vec;
        gdrtd += adj.cwiseProduct(vec);
        gdcde(0) += adj(0) * vec(1);
        gdcde(1) += adj(1) * vec(2);
        gdcde(2) += adj(0) * vec(2);
      }
    }

    cost *= kPenaltyWt;
    gdp *= kPenaltyWt;
    gdrtd *= kPenaltyWt;
    gdcde *= kPenaltyWt;

    cost -= std::log(L(0, 0)) + std::log(L(1, 1)) + std::log(L(2, 2));
    gdrtd(0) = (gdrtd(0) - 1.0 / L(0, 0)) * (2.0 * rtd(0));
    gdrtd(1) = (gdrtd(1) - 1.0 / L(1, 1)) * (2.0 * rtd(1));
    gdrtd(2) = (gdrtd(2) - 1.0 / L(2, 2)) * (2.0 * rtd(2));

    grad.head<3>() = gdp;
    grad.segment<3>(3) = gdrtd;
    grad.tail<3>() = gdcde;
    return cost;
  };

  Vec9 g;
  double f = evalCostGrad(x, g);
  if (!std::isfinite(f) || !g.allFinite())
  {
    return false;
  }

  Mat9 H = Mat9::Identity();
  constexpr int kMaxIter = 60;
  constexpr double kC1 = 1.0e-4;
  for (int iter = 0; iter < kMaxIter; ++iter)
  {
    if (g.norm() < 1.0e-6) break;

    Vec9 dir = -H * g;
    double dg = dir.dot(g);
    if (!std::isfinite(dg) || dg >= 0.0)
    {
      H = Mat9::Identity();
      dir = -g;
      dg = dir.dot(g);
      if (dg >= 0.0) break;
    }

    // Backtracking Armijo line search
    double alpha = 1.0;
    Vec9 x_next = x;
    Vec9 g_next = g;
    double f_next = f;
    bool accepted = false;
    for (int ls = 0; ls < 25; ++ls)
    {
      x_next = x + alpha * dir;
      f_next = evalCostGrad(x_next, g_next);
      if (std::isfinite(f_next) && g_next.allFinite() && f_next <= f + kC1 * alpha * dg)
      {
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;

    const Vec9 s = x_next - x;
    const Vec9 y = g_next - g;
    const double sy = s.dot(y);
    const double rel_dec = std::abs(f - f_next) / std::max(1.0, std::abs(f));

    x = x_next;
    f = f_next;
    g = g_next;

    if (s.norm() < 1.0e-9 || rel_dec < 1.0e-7) break;

    if (sy > 1.0e-12 * s.norm() * y.norm())
    {
      const double rho = 1.0 / sy;
      const Mat9 I = Mat9::Identity();
      const Mat9 V = I - rho * (s * y.transpose());
      H = V * H * V.transpose() + rho * (s * s.transpose());
    }
  }

  Eigen::Matrix3d L_out;
  L_out << x(3) * x(3), 0.0, 0.0,
           x(6), x(4) * x(4), 0.0,
           x(8), x(7), x(5) * x(5);
  if (!L_out.allFinite() || !x.head<3>().allFinite())
  {
    return false;
  }

  Eigen::JacobiSVD<Eigen::Matrix3d, Eigen::FullPivHouseholderQRPreconditioner> svd(
      L_out, Eigen::ComputeFullU);
  const Eigen::Matrix3d U = svd.matrixU();
  const Eigen::Vector3d S = svd.singularValues();
  if (!U.allFinite() || !S.allFinite())
  {
    return false;
  }

  Eigen::Matrix3d R_out;
  Eigen::Vector3d r_out;
  if (U.determinant() < 0.0)
  {
    R_out.col(0) = U.col(1);
    R_out.col(1) = U.col(0);
    R_out.col(2) = U.col(2);
    r_out << S(1), S(0), S(2);
  }
  else
  {
    R_out = U;
    r_out = S;
  }
  r_out = r_out.cwiseMax(1.0e-4);
  ell = Ellipsoid3d(R_out, r_out, x.head<3>() + interior);
  return ell.C.allFinite() && ell.C_inv.allFinite();
}

// Clean-room hardened RILS ellipsoid initialization along segment [a, b].
bool hardenedFindEllipsoid(const Eigen::Matrix3Xd& pc,
                           const Eigen::Vector3d& a,
                           const Eigen::Vector3d& b,
                           Ellipsoid3d& out_ell)
{
  constexpr double kMinRadius = 1.0e-3;
  const double len = (b - a).norm();
  const Eigen::Vector3d center = 0.5 * (a + b);
  if (len <= 0.1 || pc.cols() == 0)
  {
    out_ell = Ellipsoid3d(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Ones(), center);
    return true;
  }

  const double f = 0.5 * len;
  Eigen::Vector3d r(f, f, f);
  const Eigen::Matrix3d Ri =
      Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d::UnitX(), (b - a) / len)
          .toRotationMatrix();
  Ellipsoid3d E(Ri, r, center);
  Eigen::Matrix3d Rf = Ri;
  Eigen::Matrix3Xd obs;
  int min_idx = -1;
  if (!E.pointsInside(pc, obs, min_idx))
  {
    out_ell = E;
    return true;
  }

  Eigen::Vector3d pw = obs.col(min_idx);
  Eigen::Matrix3Xd obs_inside = obs;
  for (int iter = 0; iter < 50; ++iter)
  {
    Eigen::Vector3d p_e = Ri.transpose() * (pw - E.d);
    const double roll = std::atan2(p_e(2), p_e(1));
    Rf = Ri * Eigen::Quaterniond(std::cos(0.5 * roll), std::sin(0.5 * roll), 0.0, 0.0)
                  .toRotationMatrix();
    p_e = Rf.transpose() * (pw - E.d);
    if (std::abs(p_e(0)) < r(0) - 1.0e-9)
    {
      const double denom = std::max(1.0e-12, 1.0 - std::pow(p_e(0) / r(0), 2));
      r(1) = std::max(kMinRadius, std::min(r(1), std::abs(p_e(1)) / std::sqrt(denom)));
    }
    else
    {
      break;
    }
    E = Ellipsoid3d(Rf, r, center);
    if (E.pointsInside(obs_inside, obs_inside, min_idx))
    {
      pw = obs_inside.col(min_idx);
    }
    else
    {
      break;
    }
  }

  if (E.pointsInside(obs, obs_inside, min_idx))
  {
    pw = obs_inside.col(min_idx);
    for (int iter = 0; iter < 50; ++iter)
    {
      const Eigen::Vector3d p = Rf.transpose() * (pw - E.d);
      const double dd = 1.0 - std::pow(p(0) / r(0), 2) - std::pow(p(1) / r(1), 2);
      if (dd > 1.0e-10)
      {
        r(2) = std::max(kMinRadius, std::min(r(2), std::abs(p(2)) / std::sqrt(dd)));
      }
      else
      {
        break;
      }
      E = Ellipsoid3d(Rf, r, center);
      if (E.pointsInside(obs_inside, obs_inside, min_idx))
      {
        pw = obs_inside.col(min_idx);
      }
      else
      {
        break;
      }
    }
  }

  out_ell = Ellipsoid3d(Rf, r, center);
  return out_ell.C.allFinite() && out_ell.r.minCoeff() >= 0.5 * kMinRadius;
}

// Single pass of greedy tangent-plane separation in ellipsoid frame.
// Preserves is_box tag for all outer bounding-box planes.
bool greedySeparateInEllipsoidFrame(const Eigen::Matrix<double, 6, 4>& bd,
                                    const Eigen::Matrix3Xd& pc,
                                    const Eigen::Vector3d& a,
                                    const Eigen::Vector3d& b,
                                    const Ellipsoid3d& E,
                                    std::vector<TaggedPlane>& out_planes)
{
  constexpr int kM = 6;
  const int n = static_cast<int>(pc.cols());
  constexpr double kEps = 1.0e-10;

  const Eigen::MatrixX4d bd_e = E.planesToEllipsoidFrame(bd);
  const Eigen::Vector3d fwd_a = E.toEllipsoidFrame(a);
  const Eigen::Vector3d fwd_b = E.toEllipsoidFrame(b);
  const Eigen::VectorXd dist_ds =
      bd_e.col(3).cwiseAbs().cwiseQuotient(bd_e.leftCols<3>().rowwise().norm().cwiseMax(1.0e-12));

  const Eigen::Matrix3Xd pc_e = E.toEllipsoidFrame(pc);
  Eigen::VectorXd dist_rs(n);
  if (n > 0)
  {
    dist_rs = pc_e.colwise().norm();
  }

  Eigen::Matrix<uint8_t, 6, 1> bd_flags = Eigen::Matrix<uint8_t, 6, 1>::Ones();
  Eigen::Matrix<uint8_t, Eigen::Dynamic, 1> pc_flags =
      Eigen::Matrix<uint8_t, Eigen::Dynamic, 1>::Ones(n);

  bool completed = false;
  int bd_min_id = 0;
  int pc_min_id = 0;
  double min_d = dist_ds.minCoeff(&bd_min_id);
  double min_r = (n > 0) ? dist_rs.minCoeff(&pc_min_id) : std::numeric_limits<double>::infinity();

  out_planes.clear();
  out_planes.reserve(32);

  for (int iter = 0; !completed && iter < (kM + n); ++iter)
  {
    Eigen::RowVector4d plane_e = Eigen::RowVector4d::Zero();
    bool is_box = false;

    if (min_d < min_r)
    {
      plane_e = bd_e.row(bd_min_id);
      bd_flags(bd_min_id) = 0;
      is_box = true;
    }
    else
    {
      const Eigen::Vector3d pt_e = pc_e.col(pc_min_id);
      const double r_pt = dist_rs(pc_min_id);
      if (!std::isfinite(r_pt) || r_pt < 1.0e-12)
      {
        return false;
      }
      plane_e.head<3>() = (pt_e / r_pt).transpose();
      plane_e(3) = -r_pt;

      auto tiltForEndpoint = [&](const Eigen::Vector3d& end_e) -> bool {
        if (plane_e.head<3>().dot(end_e) + plane_e(3) > kEps)
        {
          const Eigen::Vector3d delta = pt_e - end_e;
          const double d2 = delta.squaredNorm();
          if (d2 < 1.0e-12) return false;
          const Eigen::Vector3d n_new = end_e - (delta.dot(end_e) / d2) * delta;
          const double nrm = n_new.norm();
          if (!std::isfinite(nrm) || nrm < 1.0e-12) return false;
          dist_rs(pc_min_id) = nrm;
          plane_e.head<3>() = (n_new / nrm).transpose();
          plane_e(3) = -nrm;
        }
        return true;
      };

      if (!tiltForEndpoint(fwd_a) || !tiltForEndpoint(fwd_b))
      {
        return false;
      }
      // If tilting for fwd_b pushed fwd_a outside, construct the plane through (fwd_a, fwd_b, pt_e).
      if (plane_e.head<3>().dot(fwd_a) + plane_e(3) > kEps)
      {
        const Eigen::Vector3d cross_n = (fwd_a - pt_e).cross(fwd_b - pt_e);
        const double cn = cross_n.norm();
        if (!std::isfinite(cn) || cn < 1.0e-12)
        {
          return false;
        }
        plane_e.head<3>() = (cross_n / cn).transpose();
        plane_e(3) = -plane_e.head<3>().dot(fwd_a);
        if (plane_e(3) > 0.0)
        {
          plane_e = -plane_e;
        }
      }
      pc_flags(pc_min_id) = 0;
    }

    completed = true;
    min_d = std::numeric_limits<double>::infinity();
    for (int j = 0; j < kM; ++j)
    {
      if (bd_flags(j))
      {
        completed = false;
        if (dist_ds(j) < min_d)
        {
          min_d = dist_ds(j);
          bd_min_id = j;
        }
      }
    }
    min_r = std::numeric_limits<double>::infinity();
    for (int j = 0; j < n; ++j)
    {
      if (pc_flags(j))
      {
        if (plane_e.head<3>().dot(pc_e.col(j)) + plane_e(3) > -kEps)
        {
          pc_flags(j) = 0;
        }
        else
        {
          completed = false;
          if (dist_rs(j) < min_r)
          {
            min_r = dist_rs(j);
            pc_min_id = j;
          }
        }
      }
    }

    const Eigen::RowVector4d plane_w = E.toWorldFrame(plane_e);
    const double nrm = plane_w.head<3>().norm();
    if (!plane_w.allFinite() || nrm < 1.0e-12)
    {
      return false;
    }
    TaggedPlane tp;
    tp.n_out = (plane_w.head<3>() / nrm).transpose();
    tp.d = plane_w(3) / nrm;
    tp.is_box = is_box;
    out_planes.push_back(tp);
  }

  return out_planes.size() >= 4;
}

Eigen::MatrixX4d taggedPlanesToHPoly(const std::vector<TaggedPlane>& planes)
{
  Eigen::MatrixX4d h_poly(static_cast<Eigen::Index>(planes.size()), 4);
  for (std::size_t i = 0; i < planes.size(); ++i)
  {
    h_poly.row(static_cast<Eigen::Index>(i)) << planes[i].n_out.x(),
        planes[i].n_out.y(), planes[i].n_out.z(), planes[i].d;
  }
  return h_poly;
}

// Run EMVP or FIRI core iterations.
bool runCoreSfc(SfcBackend backend,
                const Eigen::Matrix<double, 6, 4>& bd,
                const Eigen::Matrix3Xd& pc,
                const Eigen::Vector3d& a,
                const Eigen::Vector3d& b,
                int iterations,
                std::vector<TaggedPlane>& out_planes)
{
  const Eigen::Vector4d ah(a.x(), a.y(), a.z(), 1.0);
  const Eigen::Vector4d bh(b.x(), b.y(), b.z(), 1.0);
  if ((bd * ah).maxCoeff() > 1.0e-9 || (bd * bh).maxCoeff() > 1.0e-9)
  {
    return false;
  }

  Ellipsoid3d E;
  if (backend == SfcBackend::kEmvp)
  {
    if (!hardenedFindEllipsoid(pc, a, b, E))
    {
      E = Ellipsoid3d(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Ones(), 0.5 * (a + b));
    }
  }
  else
  {
    E = Ellipsoid3d(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Ones(), 0.5 * (a + b));
  }

  std::vector<TaggedPlane> prev_planes;
  for (int loop = 0; loop < iterations; ++loop)
  {
    if (!greedySeparateInEllipsoidFrame(bd, pc, a, b, E, out_planes))
    {
      if (prev_planes.size() >= 4)
      {
        // Keep the valid polytope from the previous completed iteration instead of failing.
        out_planes = std::move(prev_planes);
        break;
      }
      return false;
    }
    if (loop == iterations - 1)
    {
      break;
    }
    prev_planes = out_planes;
    const Eigen::MatrixX4d h_poly = taggedPlanesToHPoly(out_planes);
    if (!maxVolInsEllipsoid(h_poly, E))
    {
      // Keep the valid polytope from the completed iteration instead of failing.
      break;
    }
  }
  return out_planes.size() >= 4;
}

// Shared Int-Ball2 post-processing for kEmvp and kFiri:
// - Exempt outer box faces (is_box) from obstacle shifts and grazing deletion (EMVP audit #3)
// - Exact 2-layer shift (+ voxel_half_res_m already baked into infls)
// - Dead grazing obstacle tangent-plane cleanup (FIRI audit #2)
// - Residual-plane repair with CB-02 hard clearance floor
// - Repair-preserving max_planes cap (FIRI audit #3)
// - Exact Chebyshev radius interior check via vendored sdlp.hpp
double effectiveSafeFloorForPoint(
    const CorridorBuildConfig& cfg,
    std::size_t layer_idx,
    bool is_start_segment,
    const Eigen::Vector3d& seg_start,
    const Eigen::Vector3d& q_seg)
{
  const double base_floor = std::max(0.0, cfg.min_safe_clearance_m);
  if (is_start_segment &&
      cfg.static_layer_index >= 0 &&
      static_cast<int>(layer_idx) == cfg.static_layer_index &&
      cfg.start_escape_static_floor_m > 0.0 &&
      cfg.start_escape_static_floor_m < base_floor &&
      cfg.start_escape_max_m > 0.0)
  {
    if ((q_seg - seg_start).norm() <= cfg.start_escape_max_m + 1.0e-9)
    {
      return cfg.start_escape_static_floor_m;
    }
  }
  return base_floor;
}

bool postProcess2LayerPoly(std::vector<TaggedPlane>& planes,
                           const std::vector<Eigen::Vector3d>& pts,
                           const std::vector<double>& infls,
                           const std::vector<std::size_t>& pt_layers,
                           const Eigen::Vector3d& a,
                           const Eigen::Vector3d& b,
                           const CorridorBuildConfig& cfg,
                           int& n_relaxed,
                           std::vector<int>& n_relaxed_by_layer,
                           int& n_floor_clamped,
                           bool is_start_segment = false)
{
  const std::size_t k_count = planes.size();
  if (k_count < 4) return false;

  // 1. Compute required shift per obstacle plane (never shift outer box faces).
  std::vector<double> shifts(k_count, 0.0);
  std::vector<std::size_t> shift_layer(k_count, 0);
  for (std::size_t i = 0; i < pts.size(); ++i)
  {
    double best_val = -std::numeric_limits<double>::infinity();
    std::size_t k_best = 0;
    for (std::size_t k = 0; k < k_count; ++k)
    {
      const double v = planes[k].n_out.dot(pts[i]) + planes[k].d;
      if (v > best_val)
      {
        best_val = v;
        k_best = k;
      }
    }
    if (!planes[k_best].is_box)
    {
      const double req = infls[i] - best_val;
      if (req > shifts[k_best])
      {
        shifts[k_best] = req;
        shift_layer[k_best] = pt_layers[i];
      }
    }
  }

  // 2. Clamp shifts and remove dead grazing obstacle planes (exempting outer box planes).
  std::vector<TaggedPlane> box_planes;
  std::vector<TaggedPlane> obs_planes;
  box_planes.reserve(6);
  obs_planes.reserve(k_count);

  for (std::size_t k = 0; k < k_count; ++k)
  {
    TaggedPlane pl = planes[k];
    if (pl.is_box)
    {
      box_planes.push_back(pl);
      continue;
    }

    const double end_max = std::max(pl.n_out.dot(a) + pl.d, pl.n_out.dot(b) + pl.d);
    // FIRI audit #2: drop dead grazing obstacle planes that pinch endpoints without shifting.
    if (end_max > -cfg.relax_margin_m + 1.0e-6 && shifts[k] > 1.0e-6)
    {
      continue;
    }
    const double max_safe_shift = std::max(0.0, -end_max - cfg.relax_margin_m);
    const double applied = std::min(shifts[k], max_safe_shift);
    if (applied < shifts[k] - 1.0e-9)
    {
      n_relaxed += 1;
      if (shift_layer[k] < n_relaxed_by_layer.size())
      {
        n_relaxed_by_layer[shift_layer[k]] += 1;
      }
    }
    pl.d += applied;
    obs_planes.push_back(pl);
  }

  if (box_planes.size() + obs_planes.size() < 4)
  {
    return false;
  }

  // 3. Residual-plane repair for any point left below its target clearance.
  struct UncoveredPt
  {
    std::size_t idx;
    double dist;
    Eigen::Vector3d q_seg;
  };
  std::vector<UncoveredPt> uncovered;
  for (std::size_t i = 0; i < pts.size(); ++i)
  {
    double box_sep = -std::numeric_limits<double>::infinity();
    for (const auto& pl : box_planes)
    {
      box_sep = std::max(box_sep, pl.n_out.dot(pts[i]) + pl.d);
    }
    // Skip points already separated by outer box planes (is_box == true) with full clearance
    // so the repair loop never wastes max_planes budget on points outside the outer box.
    if (box_sep >= infls[i] - 1.0e-4)
    {
      continue;
    }
    double sep = box_sep;
    for (const auto& pl : obs_planes)
    {
      sep = std::max(sep, pl.n_out.dot(pts[i]) + pl.d);
    }
    if (sep < infls[i] - 1.0e-4)
    {
      Eigen::Vector3d q_seg;
      const double dist = pointSegmentDist(pts[i], a, b, &q_seg);
      if (dist <= 1.0e-6)
      {
        return false;
      }
      uncovered.push_back({i, dist, q_seg});
    }
  }

  std::vector<TaggedPlane> extra_planes;
  if (!uncovered.empty())
  {
    std::sort(uncovered.begin(), uncovered.end(),
              [](const UncoveredPt& lhs, const UncoveredPt& rhs) {
                return lhs.dist < rhs.dist;
              });

    for (const auto& u : uncovered)
    {
      const Eigen::Vector3d& p = pts[u.idx];
      const double r_req = infls[u.idx];
      bool covered = false;
      for (const auto& ep : extra_planes)
      {
        if (ep.n_out.dot(p) + ep.d >= r_req - 1.0e-4)
        {
          covered = true;
          break;
        }
      }
      if (covered) continue;

      const std::size_t u_layer = pt_layers[u.idx];
      const Eigen::Vector3d n_out = (p - u.q_seg) / u.dist;
      const double pt_safe_floor = effectiveSafeFloorForPoint(cfg, u_layer, is_start_segment, a, u.q_seg);
      const double eff_floor = std::min(r_req, pt_safe_floor);
      const double raw_offset = std::max(0.0, std::min(r_req, u.dist - cfg.relax_margin_m));
      const double layer_floor = layerHardFloor(cfg, u_layer, layerHalfResConvex(cfg, u_layer, cfg.voxel_half_res_m));
      if (layer_floor > 0.0 && raw_offset < std::min(r_req, layer_floor) - 1.0e-9)
      {
        return false;
      }
      const double offset = std::max(eff_floor, raw_offset);
      if (offset > raw_offset + 1.0e-12)
      {
        n_floor_clamped += 1;
      }
      if (offset < r_req - 1.0e-9)
      {
        n_relaxed += 1;
        if (u_layer < n_relaxed_by_layer.size())
        {
          n_relaxed_by_layer[u_layer] += 1;
        }
      }
      const double d = -n_out.dot(p) + offset;
      TaggedPlane ep;
      ep.n_out = n_out;
      ep.d = d;
      ep.is_box = false;
      ep.is_repair = true;
      ep.applied_offset_m = offset;
      extra_planes.push_back(ep);
    }
  }

  // 4. Repair-preserving Greedy Set-Cover plane cap (FIRI audit #3):
  // Always keep all outer box planes (folded into lo/hi) and prioritize repair planes under max_planes.
  if (cfg.max_planes > 0)
  {
    if (static_cast<int>(extra_planes.size()) > cfg.max_planes)
    {
      extra_planes.resize(static_cast<std::size_t>(cfg.max_planes));
      obs_planes.clear();
    }
    else if (static_cast<int>(obs_planes.size() + extra_planes.size()) > cfg.max_planes)
    {
      const int keep_obs = cfg.max_planes - static_cast<int>(extra_planes.size());
      const Eigen::Vector3d ab_cap = b - a;
      const double ab_cap_len2 = ab_cap.squaredNorm();
      std::vector<double> cap_safe_floors(pts.size(), 0.0);
      for (std::size_t i = 0; i < pts.size(); ++i)
      {
        const double t_i = (ab_cap_len2 >= 1.0e-24)
                               ? std::clamp((pts[i] - a).dot(ab_cap) / ab_cap_len2, 0.0, 1.0)
                               : 0.0;
        const Eigen::Vector3d q_i = a + t_i * ab_cap;
        cap_safe_floors[i] = effectiveSafeFloorForPoint(cfg, pt_layers[i], is_start_segment, a, q_i);
      }

      // Build list of obstacle points not already safely separated by box_planes + extra_planes.
      std::vector<std::size_t> cap_uncovered;
      cap_uncovered.reserve(pts.size());
      for (std::size_t i = 0; i < pts.size(); ++i)
      {
        const double min_req = std::min(infls[i], cap_safe_floors[i]) - 1.0e-4;
        bool covered = false;
        for (const auto& pl : box_planes)
        {
          if (pl.n_out.dot(pts[i]) + pl.d >= min_req)
          {
            covered = true;
            break;
          }
        }
        if (!covered)
        {
          for (const auto& pl : extra_planes)
          {
            if (pl.n_out.dot(pts[i]) + pl.d >= min_req)
            {
              covered = true;
              break;
            }
          }
        }
        if (!covered)
        {
          cap_uncovered.push_back(i);
        }
      }

      // Precompute midpoint distance per obs_plane as deterministic tie-breaker.
      const Eigen::Vector3d mid = 0.5 * (a + b);
      const std::size_t n_obs = obs_planes.size();
      std::vector<double> dist_mid(n_obs, 0.0);
      for (std::size_t p = 0; p < n_obs; ++p)
      {
        dist_mid[p] = -(obs_planes[p].n_out.dot(mid) + obs_planes[p].d);
      }

      std::vector<bool> used(n_obs, false);
      std::vector<TaggedPlane> trimmed_obs;
      trimmed_obs.reserve(static_cast<std::size_t>(keep_obs));

      for (int iter = 0; iter < keep_obs; ++iter)
      {
        if (cap_uncovered.empty())
        {
          break;
        }

        std::size_t best_p = n_obs;
        std::size_t best_count = 0;
        double best_dist_mid = std::numeric_limits<double>::infinity();

        for (std::size_t p = 0; p < n_obs; ++p)
        {
          if (used[p]) continue;
          const TaggedPlane& pl = obs_planes[p];
          std::size_t count = 0;
          for (const std::size_t idx : cap_uncovered)
          {
            const double min_req = std::min(infls[idx], cap_safe_floors[idx]) - 1.0e-4;
            if (pl.n_out.dot(pts[idx]) + pl.d >= min_req)
            {
              ++count;
            }
          }
          if (count > best_count ||
              (count == best_count && count > 0 && dist_mid[p] < best_dist_mid))
          {
            best_count = count;
            best_dist_mid = dist_mid[p];
            best_p = p;
          }
        }

        if (best_count == 0 || best_p == n_obs)
        {
          break;
        }

        used[best_p] = true;
        const TaggedPlane& chosen = obs_planes[best_p];
        trimmed_obs.push_back(chosen);

        // Compact cap_uncovered in-place to shrink subsequent iterations rapidly.
        std::size_t write_idx = 0;
        for (std::size_t r = 0; r < cap_uncovered.size(); ++r)
        {
          const std::size_t idx = cap_uncovered[r];
          const double min_req = std::min(infls[idx], cap_safe_floors[idx]) - 1.0e-4;
          if (chosen.n_out.dot(pts[idx]) + chosen.d < min_req)
          {
            cap_uncovered[write_idx++] = idx;
          }
        }
        cap_uncovered.resize(write_idx);
      }

      obs_planes = std::move(trimmed_obs);
    }
  }

  // 5. Reassemble full H-rep (box + surviving obs + repair) and verify containment + Chebyshev interior.
  planes.clear();
  planes.reserve(box_planes.size() + obs_planes.size() + extra_planes.size());
  planes.insert(planes.end(), box_planes.begin(), box_planes.end());
  planes.insert(planes.end(), obs_planes.begin(), obs_planes.end());
  planes.insert(planes.end(), extra_planes.begin(), extra_planes.end());

  // Post-cap hard-clearance re-verification (CB-01 B2):
  // Ensure max_planes truncation never leaves any local obstacle point below hard floor clearance.
  const Eigen::Vector3d ab_post = b - a;
  const double ab_post_len2 = ab_post.squaredNorm();
  for (std::size_t i = 0; i < pts.size(); ++i)
  {
    const double t_i = (ab_post_len2 >= 1.0e-24)
                           ? std::clamp((pts[i] - a).dot(ab_post) / ab_post_len2, 0.0, 1.0)
                           : 0.0;
    const Eigen::Vector3d q_i = a + t_i * ab_post;
    const double safe_floor_pt = effectiveSafeFloorForPoint(cfg, pt_layers[i], is_start_segment, a, q_i);
    const double layer_floor = layerHardFloor(cfg, pt_layers[i], layerHalfResConvex(cfg, pt_layers[i], cfg.voxel_half_res_m));
    const double min_req = std::min(infls[i], std::max(safe_floor_pt, layer_floor));
    double sep = -std::numeric_limits<double>::infinity();
    for (const auto& pl : planes)
    {
      sep = std::max(sep, pl.n_out.dot(pts[i]) + pl.d);
    }
    if (sep < min_req - 1.0e-4)
    {
      return false;
    }
  }

  const Eigen::MatrixX4d h_poly = taggedPlanesToHPoly(planes);
  if (!h_poly.allFinite()) return false;

  const Eigen::Vector4d ah(a.x(), a.y(), a.z(), 1.0);
  const Eigen::Vector4d bh(b.x(), b.y(), b.z(), 1.0);
  if ((h_poly * ah).maxCoeff() > 1.0e-5 || (h_poly * bh).maxCoeff() > 1.0e-5)
  {
    return false;
  }
  if (chebyshevRadiusFromHPoly(h_poly) <= 1.0e-4)
  {
    return false;
  }

  // Populate applied_offset_m on non-repair obstacle planes for downstream relaxation safety.
  for (auto& pl : planes)
  {
    if (pl.is_box || pl.applied_offset_m >= 0.0) continue;
    double min_obs_dist = std::numeric_limits<double>::infinity();
    for (const auto& p : pts)
    {
      const double sd = pl.n_out.dot(p) + pl.d;
      if (sd >= -1.0e-4 && sd < min_obs_dist)
      {
        min_obs_dist = sd;
      }
    }
    if (std::isfinite(min_obs_dist))
    {
      pl.applied_offset_m = std::max(0.0, min_obs_dist);
    }
  }

  return true;
}

CorridorBuildResult buildBoxCorridor(
    const Eigen::MatrixXd& waypoints,
    const std::vector<std::pair<Eigen::MatrixXd, double>>& point_sets,
    const CorridorBuildConfig& cfg)
{
  CorridorBuildResult out;
  out.n_relaxed_by_layer.assign(point_sets.size(), 0);
  const Eigen::Index n_seg = waypoints.rows() - 1;
  out.segments.reserve(static_cast<std::size_t>(n_seg));
  const double infl_r2 = cfg.influence_m * cfg.influence_m;

  for (Eigen::Index s = 0; s < n_seg; ++s)
  {
    const Eigen::Vector3d a = waypoints.row(s).transpose();
    const Eigen::Vector3d b = waypoints.row(s + 1).transpose();
    const Eigen::Vector3d ab = b - a;
    const double seg_len2 = ab.squaredNorm();

    CorridorSegment seg;
    seg.lo = a.cwiseMin(b).array() - cfg.corridor_expand_m;
    seg.hi = a.cwiseMax(b).array() + cfg.corridor_expand_m;
    if (cfg.use_world_bounds)
    {
      seg.lo = seg.lo.cwiseMax(cfg.world_lo);
      seg.hi = seg.hi.cwiseMin(cfg.world_hi);
    }

    const Eigen::Vector3d box_lo = a.cwiseMin(b).array() - cfg.influence_m;
    const Eigen::Vector3d box_hi = a.cwiseMax(b).array() + cfg.influence_m;

    std::vector<CandidatePlane> cands;
    for (std::size_t layer_idx = 0; layer_idx < point_sets.size(); ++layer_idx)
    {
      const auto& layer = point_sets[layer_idx];
      const Eigen::MatrixXd& pts = layer.first;
      const double layer_hr = layerHalfResBox(cfg, layer_idx);
      const double infl = layer.second + layer_hr;
      if (pts.rows() == 0) continue;
      if (pts.cols() != 3)
      {
        throw std::invalid_argument("point_sets entries must have 3 columns");
      }

      const double layer_floor = layerHardFloor(cfg, layer_idx, layer_hr);

      for (Eigen::Index idx = 0; idx < pts.rows(); ++idx)
      {
        const double px = pts(idx, 0);
        if (px < box_lo.x() || px > box_hi.x()) continue;
        const double py = pts(idx, 1);
        if (py < box_lo.y() || py > box_hi.y()) continue;
        const double pz = pts(idx, 2);
        if (pz < box_lo.z() || pz > box_hi.z()) continue;

        const Eigen::Vector3d occ(px, py, pz);
        double t = 0.0;
        if (seg_len2 >= 1.0e-24)
        {
          t = std::clamp((occ - a).dot(ab) / seg_len2, 0.0, 1.0);
        }
        const Eigen::Vector3d q_seg = a + t * ab;
        const Eigen::Vector3d vec = q_seg - occ;
        const double dist2 = vec.squaredNorm();
        if (dist2 > infl_r2) continue;

        const double dist = std::sqrt(dist2);
        if (cfg.inside_policy == InsidePointPolicy::StrictFail)
        {
          if (dist <= infl)
          {
            out.ok = false;
            out.error = "point inside inflated corridor segment";
            return out;
          }
          const Eigen::Vector3d n = vec / dist;
          cands.push_back(CandidatePlane{dist, occ + infl * n, n, infl, false, false, layer_idx});
        }
        else
        {
          if (dist < cfg.degenerate_eps)
          {
            if (layer_floor > 0.0)
            {
              out.ok = false;
              out.error = "degenerate obstacle point breached layer hard_floor_m";
              return out;
            }
            if (cfg.inside_policy == InsidePointPolicy::RelaxSkipDegenerate)
            {
              out.n_degenerate_skipped += 1;
              continue;
            }
            // CB-02: Never inject a bogus +Z normal on degenerate points; return structured failure.
            out.ok = false;
            out.error = "degenerate obstacle point on corridor segment";
            return out;
          }

          // CB-02: Enforce hard clearance floor so relaxation never erodes plane below eff_floor.
          const double raw_offset = std::max(0.0, std::min(infl, dist - cfg.relax_margin_m));
          if (layer_floor > 0.0 && raw_offset < std::min(infl, layer_floor) - 1.0e-9)
          {
            out.ok = false;
            out.error = "relaxation breached layer hard_floor_m";
            return out;
          }
          const double pt_safe_floor = effectiveSafeFloorForPoint(cfg, layer_idx, (s == 0), a, q_seg);
          const double eff_floor = std::min(infl, pt_safe_floor);
          const double offset = std::max(eff_floor, raw_offset);
          if (dist <= offset + 1.0e-9)
          {
            out.ok = false;
            out.error = "obstacle closer than min_safe_clearance_m to path segment";
            return out;
          }
          const bool floor_clamped = (offset > raw_offset + 1.0e-12);
          const bool relaxed = (offset < infl - 1.0e-12);
          const Eigen::Vector3d n = vec / dist;
          cands.push_back(CandidatePlane{dist, occ + offset * n, n, offset, relaxed, floor_clamped, layer_idx});
        }
      }
    }

    std::stable_sort(cands.begin(), cands.end(),
                     [](const CandidatePlane& lhs, const CandidatePlane& rhs) {
                       return lhs.dist < rhs.dist;
                     });

    // CB-M1: Normal-aware plane deduplication so a single flat wall cannot exhaust max_planes.
    for (const auto& c : cands)
    {
      if (static_cast<int>(seg.planes.size()) >= cfg.max_planes) break;
      bool duplicate = false;
      for (const auto& accepted : seg.planes)
      {
        const double cos_sim = c.normal.dot(accepted.normal);
        if (cos_sim > cfg.plane_normal_cos_thresh)
        {
          // Along inward normal: <= plane_parallel_offset_m means coplanar or looser than accepted.
          const double parallel_offset = accepted.normal.dot(c.p_plane - accepted.point);
          if (parallel_offset <= cfg.plane_parallel_offset_m)
          {
            duplicate = true;
            break;
          }
        }
      }
      if (duplicate) continue;
      seg.planes.push_back(CorridorPlane{c.p_plane, c.normal, c.applied_offset_m});
      if (c.relaxed)
      {
        out.n_relaxed += 1;
        if (c.layer_idx < out.n_relaxed_by_layer.size())
        {
          out.n_relaxed_by_layer[c.layer_idx] += 1;
        }
      }
      if (c.floor_clamped) out.n_floor_clamped += 1;
    }

    out.n_planes += static_cast<int>(seg.planes.size());
    out.segments.push_back(std::move(seg));
  }
  return out;
}

CorridorBuildResult buildConvexSfcCorridor(
    const Eigen::MatrixXd& waypoints,
    const std::vector<std::pair<Eigen::MatrixXd, double>>& point_sets,
    const CorridorBuildConfig& cfg)
{
  CorridorBuildResult out;
  out.n_relaxed_by_layer.assign(point_sets.size(), 0);
  const Eigen::Index n_seg = waypoints.rows() - 1;
  out.segments.reserve(static_cast<std::size_t>(n_seg));

  const int iterations = (cfg.sfc_iterations > 0)
                             ? cfg.sfc_iterations
                             : (cfg.sfc_backend == SfcBackend::kEmvp ? 1 : 2);
  const double half_res = std::max(0.0, cfg.voxel_half_res_m);

  double max_target_infl = 0.0;
  for (const auto& layer : point_sets)
  {
    if (layer.first.rows() > 0 && layer.first.cols() != 3)
    {
      throw std::invalid_argument("point_sets entries must have 3 columns");
    }
    max_target_infl = std::max(max_target_infl, layer.second + half_res);
  }
  const double pt_margin = cfg.influence_m + max_target_infl;

  for (Eigen::Index s = 0; s < n_seg; ++s)
  {
    const Eigen::Vector3d a = waypoints.row(s).transpose();
    const Eigen::Vector3d b = waypoints.row(s + 1).transpose();
    const Eigen::Vector3d mid = 0.5 * (a + b);

    Eigen::Vector3d box_lo = a.cwiseMin(b).array() - cfg.influence_m;
    Eigen::Vector3d box_hi = a.cwiseMax(b).array() + cfg.influence_m;
    Eigen::Vector3d pt_lo = a.cwiseMin(b).array() - pt_margin;
    Eigen::Vector3d pt_hi = a.cwiseMax(b).array() + pt_margin;
    if (cfg.use_world_bounds)
    {
      box_lo = box_lo.cwiseMax(cfg.world_lo);
      box_hi = box_hi.cwiseMin(cfg.world_hi);
      pt_lo = pt_lo.cwiseMax(cfg.world_lo);
      pt_hi = pt_hi.cwiseMin(cfg.world_hi);
    }

    if ((box_hi - box_lo).minCoeff() <= 1.0e-6)
    {
      out.ok = false;
      out.error = "degenerate outer bounding box for SFC segment";
      return out;
    }

    const Eigen::Matrix<double, 6, 4> bounds = makeBoxBounds(box_lo, box_hi);

    std::vector<Eigen::Vector3d> pts;
    std::vector<double> infls;
    std::vector<std::size_t> pt_layers;
    pts.reserve(256);
    infls.reserve(256);
    pt_layers.reserve(256);

    for (std::size_t layer_idx = 0; layer_idx < point_sets.size(); ++layer_idx)
    {
      const auto& layer = point_sets[layer_idx];
      const Eigen::MatrixXd& mat = layer.first;
      const double target_infl = layer.second + layerHalfResConvex(cfg, layer_idx, half_res);
      for (Eigen::Index i = 0; i < mat.rows(); ++i)
      {
        const double px = mat(i, 0);
        if (px < pt_lo.x() || px > pt_hi.x()) continue;
        const double py = mat(i, 1);
        if (py < pt_lo.y() || py > pt_hi.y()) continue;
        const double pz = mat(i, 2);
        if (pz < pt_lo.z() || pz > pt_hi.z()) continue;

        const Eigen::Vector3d p(px, py, pz);
        const double dist = pointSegmentDist(p, a, b);

        // EMVP/FIRI audit: dist < singular_dist_m triggers structured failure (no unsafe fallback).
        if (dist < cfg.singular_dist_m)
        {
          out.ok = false;
          out.error = "obstacle point intersects corridor segment (dist < singular_dist_m)";
          return out;
        }
        if (cfg.inside_policy == InsidePointPolicy::StrictFail && dist <= target_infl)
        {
          out.ok = false;
          out.error = "point inside inflated corridor segment";
          return out;
        }

        pts.push_back(p);
        infls.push_back(target_infl);
        pt_layers.push_back(layer_idx);
      }
    }

    Eigen::Matrix3Xd cloud(3, static_cast<Eigen::Index>(pts.size()));
    for (std::size_t i = 0; i < pts.size(); ++i)
    {
      cloud.col(static_cast<Eigen::Index>(i)) = pts[i];
    }

    std::vector<TaggedPlane> tagged_planes;
    if (!runCoreSfc(cfg.sfc_backend, bounds, cloud, a, b, iterations, tagged_planes))
    {
      out.ok = false;
      out.error = std::string(sfcBackendName(cfg.sfc_backend)) + " core separation failed";
      return out;
    }

    if (!postProcess2LayerPoly(tagged_planes, pts, infls, pt_layers, a, b, cfg,
                               out.n_relaxed, out.n_relaxed_by_layer, out.n_floor_clamped, (s == 0)))
    {
      out.ok = false;
      out.error = std::string(sfcBackendName(cfg.sfc_backend)) +
                  " post-processing failed (infeasible clearance or empty interior)";
      return out;
    }

    // Fold ONLY outer world/bounding box planes into seg.lo/seg.hi; keep all obstacle/repair planes in seg.planes.
    CorridorSegment seg;
    seg.lo = box_lo;
    seg.hi = box_hi;
    for (const auto& tp : tagged_planes)
    {
      if (tp.is_box) continue;
      const Eigen::Vector3d n_in = -tp.n_out;
      // Project segment midpoint onto plane n_in.dot(x) = tp.d for numerical conditioning.
      const Eigen::Vector3d p_on_plane = mid - (n_in.dot(mid) - tp.d) * n_in;
      seg.planes.push_back(CorridorPlane{p_on_plane, n_in, tp.applied_offset_m});
    }

    out.n_planes += static_cast<int>(seg.planes.size());
    out.segments.push_back(std::move(seg));
  }

  return out;
}

}  // namespace

SfcBackend parseSfcBackend(const std::string& name)
{
  if (name == "box") return SfcBackend::kBox;
  if (name == "emvp") return SfcBackend::kEmvp;
  if (name == "firi") return SfcBackend::kFiri;
  throw std::invalid_argument("Unknown sfc_backend: " + name);
}

const char* sfcBackendName(SfcBackend backend)
{
  switch (backend)
  {
    case SfcBackend::kBox:
      return "box";
    case SfcBackend::kEmvp:
      return "emvp";
    case SfcBackend::kFiri:
      return "firi";
  }
  return "box";
}

CorridorBuildResult buildCorridorPlanesFromPoints(
    const Eigen::MatrixXd& waypoints,
    const std::vector<std::pair<Eigen::MatrixXd, double>>& point_sets,
    const CorridorBuildConfig& cfg)
{
  if (waypoints.rows() < 2 || waypoints.cols() != 3)
  {
    throw std::invalid_argument("waypoints must have shape (N >= 2, 3)");
  }
  if (!std::isfinite(cfg.influence_m) || cfg.influence_m <= 0.0 ||
      !std::isfinite(cfg.sample_step_m) || cfg.sample_step_m <= 0.0 ||
      cfg.max_planes < 0 ||
      !std::isfinite(cfg.min_safe_clearance_m) || cfg.min_safe_clearance_m < 0.0 ||
      !std::isfinite(cfg.human_hard_floor_m) || cfg.human_hard_floor_m < 0.0 ||
      !std::isfinite(cfg.start_escape_static_floor_m) || cfg.start_escape_static_floor_m < 0.0 ||
      !std::isfinite(cfg.start_escape_max_m) || cfg.start_escape_max_m < 0.0)
  {
    throw std::invalid_argument("Invalid CorridorBuildConfig");
  }
  for (double lf : cfg.layer_hard_floor_m)
  {
    if (!std::isfinite(lf) || lf < 0.0)
    {
      throw std::invalid_argument("Invalid layer_hard_floor_m in CorridorBuildConfig");
    }
  }

  if (cfg.sfc_backend == SfcBackend::kBox)
  {
    return buildBoxCorridor(waypoints, point_sets, cfg);
  }
  return buildConvexSfcCorridor(waypoints, point_sets, cfg);
}

double computeSegmentChebyshevRadius(const CorridorSegment& seg)
{
  return chebyshevRadiusFromHPoly(segmentToHPoly(seg));
}

double computeOverlapChebyshevRadius(const CorridorSegment& seg_a, const CorridorSegment& seg_b)
{
  const Eigen::MatrixX4d ha = segmentToHPoly(seg_a);
  const Eigen::MatrixX4d hb = segmentToHPoly(seg_b);
  Eigen::MatrixX4d both(ha.rows() + hb.rows(), 4);
  both.topRows(ha.rows()) = ha;
  both.bottomRows(hb.rows()) = hb;
  return chebyshevRadiusFromHPoly(both);
}

}  // namespace sobits_intball2_gnc::guidance::common
