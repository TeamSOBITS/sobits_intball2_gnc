#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace sobits_intball2_gnc::mapping
{

// Non-owning view over a 3D C-order float32 ESDF grid (shape nx x ny x nz)
// matching gnc_py/maps/jem_esdf.json conventions:
//   - voxel (ix, iy, iz) center sits at origin + resolution * (ix, iy, iz)
//   - value = Euclidean distance [m] to nearest occupied voxel center (0 on walls)
//   - optional interior_mask (same shape, C-order uint8): non-zero = interior
//     (connected free space + optional interior wall shell), 0 = exterior padding.
struct EsdfView
{
  const float* data = nullptr;
  int nx = 0;
  int ny = 0;
  int nz = 0;
  Eigen::Vector3d origin = Eigen::Vector3d::Zero();
  double resolution = 0.05;
  const std::uint8_t* interior_mask = nullptr;

  bool valid() const noexcept
  {
    return data != nullptr && nx > 0 && ny > 0 && nz > 0 &&
           std::isfinite(resolution) && resolution > 0.0 &&
           std::isfinite(1.0 / resolution) && origin.allFinite();
  }

  bool hasInteriorMask() const noexcept
  {
    return interior_mask != nullptr && valid();
  }

  std::size_t size() const noexcept
  {
    if (nx <= 0 || ny <= 0 || nz <= 0)
    {
      return 0;
    }
    return static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
           static_cast<std::size_t>(nz);
  }

  std::size_t linearIndex(int ix, int iy, int iz) const noexcept
  {
    return (static_cast<std::size_t>(ix) * static_cast<std::size_t>(ny) +
            static_cast<std::size_t>(iy)) *
               static_cast<std::size_t>(nz) +
           static_cast<std::size_t>(iz);
  }

  // True iff p lies within the ESDF voxel-center bounds [origin, origin + resolution * (n - 1)].
  bool inBounds(const Eigen::Vector3d& p) const noexcept
  {
    if (!valid() || !p.allFinite())
    {
      return false;
    }
    const double inv_res = 1.0 / resolution;
    const double gx = (p.x() - origin.x()) * inv_res;
    const double gy = (p.y() - origin.y()) * inv_res;
    const double gz = (p.z() - origin.z()) * inv_res;
    return std::isfinite(gx) && std::isfinite(gy) && std::isfinite(gz) &&
           gx >= 0.0 && gx <= static_cast<double>(nx - 1) &&
           gy >= 0.0 && gy <= static_cast<double>(ny - 1) &&
           gz >= 0.0 && gz <= static_cast<double>(nz - 1);
  }

  // Nearest-voxel interior mask check. Returns false if invalid or out of bounds.
  // When no interior_mask is attached, all in-bounds points are treated as interior.
  bool isInterior(const Eigen::Vector3d& p) const noexcept
  {
    if (!inBounds(p))
    {
      return false;
    }
    if (interior_mask == nullptr)
    {
      return true;
    }
    const double inv_res = 1.0 / resolution;
    const int ix = std::clamp(
        static_cast<int>(std::llround((p.x() - origin.x()) * inv_res)), 0, nx - 1);
    const int iy = std::clamp(
        static_cast<int>(std::llround((p.y() - origin.y()) * inv_res)), 0, ny - 1);
    const int iz = std::clamp(
        static_cast<int>(std::llround((p.z() - origin.z()) * inv_res)), 0, nz - 1);
    return interior_mask[linearIndex(ix, iy, iz)] != 0;
  }

  // Trilinear ESDF interpolation with boundary clamping.
  // Returns +inf if the view is invalid or p has non-finite coordinates.
  double queryTrilinear(const Eigen::Vector3d& p) const noexcept
  {
    if (!valid() || !p.allFinite())
    {
      return std::numeric_limits<double>::infinity();
    }

    const double inv_res = 1.0 / resolution;
    const double max_gx = static_cast<double>(nx - 1);
    const double max_gy = static_cast<double>(ny - 1);
    const double max_gz = static_cast<double>(nz - 1);

    const double gx = std::clamp((p.x() - origin.x()) * inv_res, 0.0, max_gx);
    const double gy = std::clamp((p.y() - origin.y()) * inv_res, 0.0, max_gy);
    const double gz = std::clamp((p.z() - origin.z()) * inv_res, 0.0, max_gz);
    if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz))
    {
      return std::numeric_limits<double>::infinity();
    }

    int ix0 = 0;
    int ix1 = 0;
    double fx = 0.0;
    if (nx > 1)
    {
      ix0 = std::clamp(static_cast<int>(std::floor(gx)), 0, nx - 2);
      ix1 = ix0 + 1;
      fx = std::clamp(gx - static_cast<double>(ix0), 0.0, 1.0);
    }

    int iy0 = 0;
    int iy1 = 0;
    double fy = 0.0;
    if (ny > 1)
    {
      iy0 = std::clamp(static_cast<int>(std::floor(gy)), 0, ny - 2);
      iy1 = iy0 + 1;
      fy = std::clamp(gy - static_cast<double>(iy0), 0.0, 1.0);
    }

    int iz0 = 0;
    int iz1 = 0;
    double fz = 0.0;
    if (nz > 1)
    {
      iz0 = std::clamp(static_cast<int>(std::floor(gz)), 0, nz - 2);
      iz1 = iz0 + 1;
      fz = std::clamp(gz - static_cast<double>(iz0), 0.0, 1.0);
    }

    const double c000 = static_cast<double>(data[linearIndex(ix0, iy0, iz0)]);
    const double c100 = static_cast<double>(data[linearIndex(ix1, iy0, iz0)]);
    const double c010 = static_cast<double>(data[linearIndex(ix0, iy1, iz0)]);
    const double c110 = static_cast<double>(data[linearIndex(ix1, iy1, iz0)]);
    const double c001 = static_cast<double>(data[linearIndex(ix0, iy0, iz1)]);
    const double c101 = static_cast<double>(data[linearIndex(ix1, iy0, iz1)]);
    const double c011 = static_cast<double>(data[linearIndex(ix0, iy1, iz1)]);
    const double c111 = static_cast<double>(data[linearIndex(ix1, iy1, iz1)]);

    const double omx = 1.0 - fx;
    const double omy = 1.0 - fy;
    const double omz = 1.0 - fz;

    return c000 * omx * omy * omz + c100 * fx * omy * omz + c010 * omx * fy * omz +
           c110 * fx * fy * omz + c001 * omx * omy * fz + c101 * fx * omy * fz +
           c011 * omx * fy * fz + c111 * fx * fy * fz;
  }

};

// Owning immutable storage for an ESDF grid + optional interior mask, suitable for
// sharing via std::shared_ptr<const EsdfStorage> across OccupancyGrid snapshots.
struct EsdfStorage
{
  std::vector<float> values;
  std::vector<std::uint8_t> interior_mask;
  EsdfView view;

  EsdfStorage() = default;
  EsdfStorage(const EsdfStorage&) = delete;
  EsdfStorage& operator=(const EsdfStorage&) = delete;

  EsdfStorage(EsdfStorage&& other) noexcept
      : values(std::move(other.values)),
        interior_mask(std::move(other.interior_mask)),
        view(other.view)
  {
    view.data = values.empty() ? nullptr : values.data();
    view.interior_mask = interior_mask.empty() ? nullptr : interior_mask.data();
    other.view = EsdfView{};
  }

  EsdfStorage& operator=(EsdfStorage&& other) noexcept
  {
    if (this != &other)
    {
      values = std::move(other.values);
      interior_mask = std::move(other.interior_mask);
      view = other.view;
      view.data = values.empty() ? nullptr : values.data();
      view.interior_mask = interior_mask.empty() ? nullptr : interior_mask.data();
      other.view = EsdfView{};
    }
    return *this;
  }

  void bindView(int nx, int ny, int nz, const Eigen::Vector3d& origin, double resolution) noexcept
  {
    view.data = values.empty() ? nullptr : values.data();
    view.nx = nx;
    view.ny = ny;
    view.nz = nz;
    view.origin = origin;
    view.resolution = resolution;
    view.interior_mask = interior_mask.empty() ? nullptr : interior_mask.data();
  }
};

inline double queryEsdfTrilinear(const EsdfView& esdf, const Eigen::Vector3d& p) noexcept
{
  return esdf.queryTrilinear(p);
}

// Build an interior connected free-space flood-fill mask (uint8, C-order, nx*ny*nz)
// seeded from an interior world point (e.g., JEM nav_entry [11.0, -4.3, 5.0]).
//
// - 6-connected BFS traverses free voxels (esdf > wall_eps) reachable from seed_world.
// - When clamp_to_occupied_aabb is true (default), traversal is restricted to the tight
//   bounding box of occupied voxels (esdf <= wall_eps), excluding exterior padding
//   (such as the 1.761 m padding in jem_esdf.npy) even when the cabin has open hatches.
// - When wall_shell_voxels > 0 (default 2), the mask is expanded by wall_shell_voxels
//   6-connected steps strictly into occupied wall voxels (esdf <= wall_eps), never into
//   exterior free space. This allows wall-gate checks on depth hits landing directly on
//   interior walls while keeping all exterior padding voxels strictly 0.
inline std::vector<std::uint8_t> buildInteriorMask(
    const EsdfView& esdf,
    const Eigen::Vector3d& seed_world,
    bool clamp_to_occupied_aabb = true,
    int wall_shell_voxels = 2,
    float wall_eps = 1e-6f)
{
  if (!esdf.valid() || !seed_world.allFinite())
  {
    return {};
  }

  const int nx = esdf.nx;
  const int ny = esdf.ny;
  const int nz = esdf.nz;
  const std::size_t total = esdf.size();
  std::vector<std::uint8_t> mask(total, 0);

  int lo_x = 0, lo_y = 0, lo_z = 0;
  int hi_x = nx - 1, hi_y = ny - 1, hi_z = nz - 1;
  if (clamp_to_occupied_aabb)
  {
    bool found_occ = false;
    int min_x = nx, min_y = ny, min_z = nz;
    int max_x = -1, max_y = -1, max_z = -1;
    for (int ix = 0; ix < nx; ++ix)
    {
      for (int iy = 0; iy < ny; ++iy)
      {
        const std::size_t row_base =
            (static_cast<std::size_t>(ix) * static_cast<std::size_t>(ny) +
             static_cast<std::size_t>(iy)) *
            static_cast<std::size_t>(nz);
        for (int iz = 0; iz < nz; ++iz)
        {
          if (esdf.data[row_base + static_cast<std::size_t>(iz)] <= wall_eps)
          {
            found_occ = true;
            if (ix < min_x) min_x = ix;
            if (iy < min_y) min_y = iy;
            if (iz < min_z) min_z = iz;
            if (ix > max_x) max_x = ix;
            if (iy > max_y) max_y = iy;
            if (iz > max_z) max_z = iz;
          }
        }
      }
    }
    if (found_occ)
    {
      lo_x = min_x;
      lo_y = min_y;
      lo_z = min_z;
      hi_x = max_x;
      hi_y = max_y;
      hi_z = max_z;
    }
  }

  const double inv_res = 1.0 / esdf.resolution;
  const long long sx_ll = std::llround((seed_world.x() - esdf.origin.x()) * inv_res);
  const long long sy_ll = std::llround((seed_world.y() - esdf.origin.y()) * inv_res);
  const long long sz_ll = std::llround((seed_world.z() - esdf.origin.z()) * inv_res);
  if (sx_ll < lo_x || sx_ll > hi_x || sy_ll < lo_y || sy_ll > hi_y || sz_ll < lo_z || sz_ll > hi_z)
  {
    return mask;
  }

  const int sx = static_cast<int>(sx_ll);
  const int sy = static_cast<int>(sy_ll);
  const int sz = static_cast<int>(sz_ll);
  const std::size_t seed_idx = esdf.linearIndex(sx, sy, sz);
  if (esdf.data[seed_idx] <= wall_eps)
  {
    return mask;
  }

  constexpr int kDx[6] = {1, -1, 0, 0, 0, 0};
  constexpr int kDy[6] = {0, 0, 1, -1, 0, 0};
  constexpr int kDz[6] = {0, 0, 0, 0, 1, -1};

  std::vector<std::size_t> queue;
  queue.reserve(total / 4 + 64);
  mask[seed_idx] = 1;
  queue.push_back(seed_idx);

  const std::size_t stride_y = static_cast<std::size_t>(nz);
  const std::size_t stride_x = static_cast<std::size_t>(ny) * stride_y;

  std::size_t head = 0;
  while (head < queue.size())
  {
    const std::size_t cur = queue[head++];
    const int ix = static_cast<int>(cur / stride_x);
    const std::size_t rem = cur % stride_x;
    const int iy = static_cast<int>(rem / stride_y);
    const int iz = static_cast<int>(rem % stride_y);

    for (int d = 0; d < 6; ++d)
    {
      const int nx_i = ix + kDx[d];
      const int ny_i = iy + kDy[d];
      const int nz_i = iz + kDz[d];
      if (nx_i < lo_x || nx_i > hi_x || ny_i < lo_y || ny_i > hi_y || nz_i < lo_z || nz_i > hi_z)
      {
        continue;
      }
      const std::size_t nb = esdf.linearIndex(nx_i, ny_i, nz_i);
      if (mask[nb] == 0 && esdf.data[nb] > wall_eps)
      {
        mask[nb] = 1;
        queue.push_back(nb);
      }
    }
  }

  // Optional expansion strictly into occupied wall voxels (esdf <= wall_eps) adjacent
  // to the flood-filled interior free space. Never expands into exterior free space.
  if (wall_shell_voxels > 0)
  {
    std::vector<std::size_t> frontier = queue;
    std::vector<std::size_t> next_frontier;
    for (int step = 0; step < wall_shell_voxels && !frontier.empty(); ++step)
    {
      next_frontier.clear();
      for (const std::size_t cur : frontier)
      {
        const int ix = static_cast<int>(cur / stride_x);
        const std::size_t rem = cur % stride_x;
        const int iy = static_cast<int>(rem / stride_y);
        const int iz = static_cast<int>(rem % stride_y);
        for (int d = 0; d < 6; ++d)
        {
          const int nx_i = ix + kDx[d];
          const int ny_i = iy + kDy[d];
          const int nz_i = iz + kDz[d];
          if (nx_i < lo_x || nx_i > hi_x || ny_i < lo_y || ny_i > hi_y || nz_i < lo_z || nz_i > hi_z)
          {
            continue;
          }
          const std::size_t nb = esdf.linearIndex(nx_i, ny_i, nz_i);
          if (mask[nb] == 0 && esdf.data[nb] <= wall_eps)
          {
            mask[nb] = 1;
            next_frontier.push_back(nb);
          }
        }
      }
      frontier.swap(next_frontier);
    }
  }

  return mask;
}

}  // namespace sobits_intball2_gnc::mapping
