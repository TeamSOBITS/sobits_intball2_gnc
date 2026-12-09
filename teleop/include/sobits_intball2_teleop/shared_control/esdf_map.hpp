#ifndef SOBITS_INTBALL2_TELEOP__SHARED_CONTROL__ESDF_MAP_HPP_
#define SOBITS_INTBALL2_TELEOP__SHARED_CONTROL__ESDF_MAP_HPP_
// ESDF (distance to the nearest occupied voxel) read from <name>.npy + <name>.json, as written by
// gnc_py/tools/make_esdf.py. ROS-free.
//
// Conventions (same as the Python tools):
//   * array axis order = (x, y, z): value[ix, iy, iz], C order, float32.
//   * node (ix, iy, iz) sits at origin + res * (ix, iy, iz), where origin is the world position of the
//     CENTRE of voxel [0, 0, 0].
//   * value = distance [m] between voxel centres to the nearest occupied voxel centre (occupied = 0).
//     The distance to the obstacle SURFACE is about res / 2 smaller.
#include <array>
#include <string>
#include <vector>

#include "sobits_intball2_teleop/core/quat_math.hpp"

namespace sobits_intball2_teleop
{
// What the velocity filter needs from a distance map (a test can supply a simple one).
class DistanceField
{
public:
  virtual ~DistanceField() = default;
  // True if p lies inside the grid (outside, the distance is only a bound).
  virtual bool inside(const Vec3 & p) const = 0;
  virtual double distance(const Vec3 & p) const = 0;
  virtual Vec3 gradient(const Vec3 & p) const = 0;
};

class EsdfMap : public DistanceField
{
public:
  // values: shape[0] * shape[1] * shape[2] entries in C order. Throws std::invalid_argument.
  EsdfMap(std::vector<float> values, const std::array<int, 3> & shape, const Vec3 & origin, double res);

  // Load from the .json path (the .npy next to it has the same stem). Throws std::runtime_error with
  // the reason (missing file, unsupported .npy, shape that does not match the metadata, ...).
  static EsdfMap load(const std::string & json_path);

  bool inside(const Vec3 & p) const override;
  // Trilinear interpolation of the node values. Outside the grid: the value at the nearest grid point
  // plus the distance to it (a lower bound of the true distance).
  double distance(const Vec3 & p) const override;
  // Analytic gradient of the trilinear interpolant inside the grid; outside, the central difference
  // (1 mm) of distance(). Not unit length inside obstacles or on the medial axis.
  Vec3 gradient(const Vec3 & p) const override;

  double value(int ix, int iy, int iz) const;   // node value (no bounds check beyond an assert)
  const std::array<int, 3> & shape() const {return shape_;}
  const Vec3 & origin() const {return origin_;}
  double resolution() const {return res_;}

private:
  struct Cell
  {
    std::array<int, 3> i0;
    Vec3 f;
    std::array<double, 8> c;   // corner values, order (dx, dy, dz) = 000, 001, 010, ..., 111
  };
  Cell cell(const Vec3 & u_clamped) const;
  Vec3 clamp_nodes(const Vec3 & u) const;

  std::vector<float> values_;
  std::array<int, 3> shape_;
  Vec3 origin_;
  double res_;
  Vec3 hi_;   // largest node index per axis
};

// Reads a little-endian float32 C-order .npy (format 1.0 / 2.0 / 3.0). Throws std::runtime_error.
std::vector<float> read_npy_float32(const std::string & path, std::vector<int> & shape);
}  // namespace sobits_intball2_teleop
#endif
