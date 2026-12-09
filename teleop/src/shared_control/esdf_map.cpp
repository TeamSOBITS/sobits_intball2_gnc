#include "sobits_intball2_teleop/shared_control/esdf_map.hpp"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace sobits_intball2_teleop
{
namespace
{
constexpr double kOutsideStep = 1e-3;   // [m] central difference outside the grid
constexpr int kFormatVersion = 1;

// Value of `key` in a numpy header dict, e.g. "'descr': '<f4'," -> "'<f4'".
std::string header_field(const std::string & header, const std::string & key)
{
  const auto at = header.find("'" + key + "'");
  if (at == std::string::npos) {throw std::runtime_error("npy header has no '" + key + "'");}
  auto start = header.find(':', at);
  if (start == std::string::npos) {throw std::runtime_error("npy header: malformed '" + key + "'");}
  ++start;
  while (start < header.size() && header[start] == ' ') {++start;}
  size_t end;
  if (header[start] == '(') {
    end = header.find(')', start);
    if (end == std::string::npos) {throw std::runtime_error("npy header: malformed shape");}
    ++end;
  } else {
    end = header.find_first_of(",}", start);
  }
  return header.substr(start, end - start);
}
}  // namespace

std::vector<float> read_npy_float32(const std::string & path, std::vector<int> & shape)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) {throw std::runtime_error("cannot open " + path);}
  char magic[8];
  if (!in.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
    throw std::runtime_error(path + " is not a .npy file");
  }
  uint32_t header_len = 0;
  if (magic[6] == 1) {
    unsigned char b[2];
    if (!in.read(reinterpret_cast<char *>(b), 2)) {throw std::runtime_error(path + ": truncated header");}
    header_len = b[0] | (b[1] << 8);
  } else if (magic[6] == 2 || magic[6] == 3) {
    unsigned char b[4];
    if (!in.read(reinterpret_cast<char *>(b), 4)) {throw std::runtime_error(path + ": truncated header");}
    header_len = b[0] | (b[1] << 8) | (b[2] << 16) | (static_cast<uint32_t>(b[3]) << 24);
  } else {
    throw std::runtime_error(path + ": unsupported .npy version " + std::to_string(magic[6]));
  }
  if (header_len > (1u << 20)) {throw std::runtime_error(path + ": header too long");}
  std::string header(header_len, '\0');
  if (!in.read(header.data(), header_len)) {throw std::runtime_error(path + ": truncated header");}

  const auto descr = header_field(header, "descr");
  if (descr != "'<f4'") {throw std::runtime_error(path + ": dtype " + descr + " (only little-endian float32)");}
  if (header_field(header, "fortran_order") != "False") {throw std::runtime_error(path + ": Fortran order");}
  const auto tuple = header_field(header, "shape");   // "(74, 213, 78)"
  shape.clear();
  size_t count = 1;
  for (size_t i = 1; i < tuple.size(); ) {
    while (i < tuple.size() && (tuple[i] == ' ' || tuple[i] == ',')) {++i;}
    if (i >= tuple.size() || tuple[i] == ')') {break;}
    size_t used = 0;
    const long n = std::stol(tuple.substr(i), &used);
    if (n <= 0) {throw std::runtime_error(path + ": empty dimension");}
    shape.push_back(static_cast<int>(n));
    count *= static_cast<size_t>(n);
    i += used;
  }
  if (shape.empty()) {throw std::runtime_error(path + ": scalar array");}

  std::vector<float> values(count);
  static_assert(sizeof(float) == 4, "float must be 32 bit");
  if (!in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(count * 4))) {
    throw std::runtime_error(path + ": truncated data");
  }
  if (in.peek() != std::char_traits<char>::eof()) {throw std::runtime_error(path + ": trailing bytes");}
  return values;   // the host is little-endian (x86 / arm64), as the file
}

EsdfMap::EsdfMap(std::vector<float> values, const std::array<int, 3> & shape, const Vec3 & origin, double res)
: values_(std::move(values)), shape_(shape), origin_(origin), res_(res)
{
  if (shape_[0] < 2 || shape_[1] < 2 || shape_[2] < 2) {throw std::invalid_argument("ESDF: each axis needs 2 nodes");}
  if (values_.size() != static_cast<size_t>(shape_[0]) * shape_[1] * shape_[2]) {
    throw std::invalid_argument("ESDF: value count does not match the shape");
  }
  if (!(res_ > 0.0) || !std::isfinite(res_) || !origin_.allFinite()) {
    throw std::invalid_argument("ESDF: resolution and origin must be finite, resolution positive");
  }
  for (float v : values_) {
    if (!std::isfinite(v) || v < 0.0f) {throw std::invalid_argument("ESDF: values must be finite and >= 0");}
  }
  hi_ = Vec3(shape_[0] - 1, shape_[1] - 1, shape_[2] - 1);
}

EsdfMap EsdfMap::load(const std::string & json_path)
{
  QFile file(QString::fromStdString(json_path));
  if (!file.open(QIODevice::ReadOnly)) {throw std::runtime_error("cannot open " + json_path);}
  QJsonParseError error;
  const auto doc = QJsonDocument::fromJson(file.readAll(), &error);
  if (error.error != QJsonParseError::NoError || !doc.isObject()) {
    throw std::runtime_error(json_path + ": not a JSON object");
  }
  const QJsonObject meta = doc.object();
  if (meta["format_version"].toInt(-1) != kFormatVersion) {
    throw std::runtime_error(json_path + ": unsupported format_version");
  }
  const auto origin = meta["origin_voxel0_center_xyz_m"].toArray();
  const auto shape_json = meta["shape_xyz"].toArray();
  if (!meta["resolution_m"].isDouble() || origin.size() != 3 || shape_json.size() != 3) {
    throw std::runtime_error(json_path + ": needs resolution_m, origin_voxel0_center_xyz_m and shape_xyz");
  }
  std::array<int, 3> shape{};
  Vec3 o;
  for (int i = 0; i < 3; ++i) {
    if (!origin[i].isDouble() || !shape_json[i].isDouble()) {throw std::runtime_error(json_path + ": bad numbers");}
    o[i] = origin[i].toDouble();
    shape[i] = shape_json[i].toInt();
  }

  std::string stem = json_path;
  if (stem.size() >= 5 && stem.compare(stem.size() - 5, 5, ".json") == 0) {stem.resize(stem.size() - 5);}
  std::vector<int> npy_shape;
  auto values = read_npy_float32(stem + ".npy", npy_shape);
  if (npy_shape != std::vector<int>(shape.begin(), shape.end())) {
    throw std::runtime_error(stem + ".npy: shape does not match " + json_path);
  }
  try {
    return EsdfMap(std::move(values), shape, o, meta["resolution_m"].toDouble());
  } catch (const std::invalid_argument & e) {
    throw std::runtime_error(stem + ": " + e.what());
  }
}

double EsdfMap::value(int ix, int iy, int iz) const
{
  assert(ix >= 0 && iy >= 0 && iz >= 0 && ix < shape_[0] && iy < shape_[1] && iz < shape_[2]);
  return values_[(static_cast<size_t>(ix) * shape_[1] + iy) * shape_[2] + iz];
}

bool EsdfMap::inside(const Vec3 & p) const
{
  const Vec3 u = (p - origin_) / res_;
  return (u.array() >= 0.0).all() && (u.array() <= hi_.array()).all();
}

Vec3 EsdfMap::clamp_nodes(const Vec3 & u) const {return u.cwiseMax(Vec3::Zero()).cwiseMin(hi_);}

EsdfMap::Cell EsdfMap::cell(const Vec3 & u) const
{
  Cell c;
  for (int a = 0; a < 3; ++a) {
    c.i0[a] = std::max(std::min(static_cast<int>(std::floor(u[a])), shape_[a] - 2), 0);
    c.f[a] = u[a] - c.i0[a];
  }
  int k = 0;
  for (int dx = 0; dx < 2; ++dx) {
    for (int dy = 0; dy < 2; ++dy) {
      for (int dz = 0; dz < 2; ++dz) {
        c.c[k++] = value(c.i0[0] + dx, c.i0[1] + dy, c.i0[2] + dz);
      }
    }
  }
  return c;
}

double EsdfMap::distance(const Vec3 & p) const
{
  const Vec3 u = (p - origin_) / res_;
  const Vec3 uc = clamp_nodes(u);
  const Cell c = cell(uc);
  double d = 0.0;
  int k = 0;
  for (int dx = 0; dx < 2; ++dx) {
    for (int dy = 0; dy < 2; ++dy) {
      for (int dz = 0; dz < 2; ++dz) {
        const double w = (dx ? c.f[0] : 1 - c.f[0]) * (dy ? c.f[1] : 1 - c.f[1]) * (dz ? c.f[2] : 1 - c.f[2]);
        d = d + w * c.c[k++];
      }
    }
  }
  return d + ((u - uc) * res_).norm();
}

Vec3 EsdfMap::gradient(const Vec3 & p) const
{
  const Vec3 u = (p - origin_) / res_;
  if (!inside(p)) {
    Vec3 g;
    for (int a = 0; a < 3; ++a) {
      Vec3 dp = Vec3::Zero();
      dp[a] = kOutsideStep;
      g[a] = (distance(p + dp) - distance(p - dp)) / (2 * kOutsideStep);
    }
    return g;
  }
  const Cell c = cell(clamp_nodes(u));
  const double fx = c.f[0], fy = c.f[1], fz = c.f[2];
  Vec3 g = Vec3::Zero();
  int k = 0;
  for (int dx = 0; dx < 2; ++dx) {
    for (int dy = 0; dy < 2; ++dy) {
      for (int dz = 0; dz < 2; ++dz) {
        const double wx = dx ? fx : 1 - fx;
        const double wy = dy ? fy : 1 - fy;
        const double wz = dz ? fz : 1 - fz;
        g[0] += (dx ? 1 : -1) * wy * wz * c.c[k];
        g[1] += (dy ? 1 : -1) * wx * wz * c.c[k];
        g[2] += (dz ? 1 : -1) * wx * wy * c.c[k];
        ++k;
      }
    }
  }
  return g / res_;
}
}  // namespace sobits_intball2_teleop
