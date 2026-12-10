#include "sobits_intball2_gnc_cpp/guidance/common/corridor_builder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sobits_intball2_gnc::guidance::common
{
namespace
{

struct CandidatePlane
{
  double dist = 0.0;
  Eigen::Vector3d p_plane = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
  bool relaxed = false;
};

}  // namespace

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
      cfg.max_planes < 0)
  {
    throw std::invalid_argument("Invalid CorridorBuildConfig");
  }

  CorridorBuildResult out;
  const Eigen::Index n_seg = waypoints.rows() - 1;
  out.segments.reserve(static_cast<std::size_t>(n_seg));
  const double infl_r2 = cfg.influence_m * cfg.influence_m;
  const double spacing2 = cfg.plane_spacing_m * cfg.plane_spacing_m;

  for (Eigen::Index s = 0; s < n_seg; ++s)
  {
    const Eigen::Vector3d a = waypoints.row(s).transpose();
    const Eigen::Vector3d b = waypoints.row(s + 1).transpose();
    const Eigen::Vector3d ab = b - a;
    const double seg_len2 = ab.squaredNorm();

    CorridorSegment seg;
    seg.lo = a.cwiseMin(b).array() - cfg.corridor_expand_m;
    seg.hi = a.cwiseMax(b).array() + cfg.corridor_expand_m;

    // AABB filter around segment expanded by influence_m
    const Eigen::Vector3d box_lo = a.cwiseMin(b).array() - cfg.influence_m;
    const Eigen::Vector3d box_hi = a.cwiseMax(b).array() + cfg.influence_m;

    std::vector<CandidatePlane> cands;
    for (const auto& layer : point_sets)
    {
      const Eigen::MatrixXd& pts = layer.first;
      const double infl = layer.second;
      if (pts.rows() == 0) continue;
      if (pts.cols() != 3)
      {
        throw std::invalid_argument("point_sets entries must have 3 columns");
      }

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
        if (seg_len2 >= 1e-24)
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
          cands.push_back(CandidatePlane{dist, occ + infl * n, n, false});
        }
        else
        {
          if (dist < cfg.degenerate_eps)
          {
            if (cfg.inside_policy == InsidePointPolicy::RelaxSkipDegenerate)
            {
              out.n_relaxed += 1;
              continue;
            }
            cands.push_back(CandidatePlane{dist, occ, Eigen::Vector3d(0.0, 0.0, 1.0), true});
            continue;
          }
          const double offset = std::max(0.0, std::min(infl, dist - cfg.relax_margin_m));
          const bool relaxed = (offset < infl - 1e-12);
          const Eigen::Vector3d n = vec / dist;
          cands.push_back(CandidatePlane{dist, occ + offset * n, n, relaxed});
        }
      }
    }

    std::stable_sort(cands.begin(), cands.end(),
                     [](const CandidatePlane& lhs, const CandidatePlane& rhs) {
                       return lhs.dist < rhs.dist;
                     });

    for (const auto& c : cands)
    {
      if (static_cast<int>(seg.planes.size()) >= cfg.max_planes) break;
      bool too_close = false;
      for (const auto& accepted : seg.planes)
      {
        if ((c.p_plane - accepted.point).squaredNorm() < spacing2)
        {
          too_close = true;
          break;
        }
      }
      if (too_close) continue;
      seg.planes.push_back(CorridorPlane{c.p_plane, c.normal});
      if (c.relaxed) out.n_relaxed += 1;
    }

    out.n_planes += static_cast<int>(seg.planes.size());
    out.segments.push_back(std::move(seg));
  }
  return out;
}

}  // namespace sobits_intball2_gnc::guidance::common
