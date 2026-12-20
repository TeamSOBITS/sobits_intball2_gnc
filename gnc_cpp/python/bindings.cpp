#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "sobits_intball2_gnc_cpp/control/jaxa_attitude_controller.hpp"
#include "sobits_intball2_gnc_cpp/control/jaxa_position_controller.hpp"
#include "sobits_intball2_gnc_cpp/control/jaxa_thrust_allocator.hpp"
#include "sobits_intball2_gnc_cpp/guidance/minco/constraint_points.hpp"
#include "sobits_intball2_gnc_cpp/guidance/search/global_a_star.hpp"
#include "sobits_intball2_gnc_cpp/guidance/minco/minco_planner.hpp"
#include "array_conversion.hpp"
#include "sobits_intball2_gnc_cpp/guidance/common/backup_trajectory.hpp"
#include "sobits_intball2_gnc_cpp/mapping/esdf_view.hpp"
#include "sobits_intball2_gnc_cpp/mapping/octomap_io.hpp"
#include "sobits_intball2_gnc_cpp/guidance/rebound/rebound.hpp"
#include "sobits_intball2_gnc_cpp/perception/depth_renderer.hpp"
#include "sobits_intball2_gnc_cpp/perception/mesh_voxels.hpp"

namespace py = pybind11;

void registerGcopterMinco(py::module_ &m);
void registerDialMpc(py::module_ &m);

#ifdef GNC_HAS_OMPL
void registerRrtStarPlanner(py::module_ &m);
#endif

#ifdef GNC_HAS_OSQP
void registerScpGusto(py::module_ &m);
void registerScvx(py::module_ &m);
void registerIpcMpc(py::module_ &m);
#endif

namespace
{

Eigen::Vector3d toVec3(const std::vector<double> &v, const char *name)
{
  if (v.size() != 3)
    throw std::invalid_argument(std::string(name) + " must have 3 elements");
  return Eigen::Vector3d(v[0], v[1], v[2]);
}

// Python side uses [x, y, z, w] like the rest of the code base.
Eigen::Quaterniond toQuat(const std::vector<double> &q, const char *name)
{
  if (q.size() != 4)
    throw std::invalid_argument(std::string(name) + " must be [x, y, z, w]");
  return Eigen::Quaterniond(q[3], q[0], q[1], q[2]);
}

std::vector<double> toList(const Eigen::VectorXd &v)
{
  return std::vector<double>(v.data(), v.data() + v.size());
}

Eigen::MatrixXd fanRows(const std::vector<double> &flat, size_t fans, const char *name)
{
  if (flat.size() != fans * 6)
    throw std::invalid_argument(std::string(name) + " must be fans x 6 (row per fan)");
  Eigen::MatrixXd m(fans, 6);
  for (size_t i = 0; i < fans; ++i)
    for (size_t k = 0; k < 6; ++k)
      m(i, k) = flat[i * 6 + k];
  return m;
}

}  // namespace

std::tuple<bool, int, std::vector<double>, std::vector<double>, double>
plan_minco(const std::vector<double>& waypoints_flat,
           const std::vector<double>& v0,
           const std::vector<double>& w0,
           double via_half_width,
           double wrench_safety_margin,
           std::optional<std::vector<double>> warm_start_qvia,
           std::optional<std::vector<double>> warm_start_T,
           std::optional<std::vector<double>> a0,
           std::optional<std::vector<double>> v_tail,
           std::optional<std::vector<double>> rot_a0,
           std::optional<std::vector<double>> rot_v_tail,
           double max_vel,
           std::optional<std::vector<double>> q0,
           std::optional<std::vector<double>> obstacle_pairs,
           bool obstacle_touch_goal,
           double obstacle_clearance,
           double obstacle_clearance_soft,
           const sobits_intball2_gnc::mapping::OccupancyGrid* grid,
           std::optional<std::vector<double>> corridor_planes,
           double max_accel_norm,
           double max_angular_accel_norm,
           double lbfgs_delta) {
  std::shared_lock<std::shared_mutex> gridLock;
  if (grid) gridLock = grid->readLock();
  const sobits_intball2_gnc::guidance::PlanResult result =
      sobits_intball2_gnc::guidance::planMinco(waypoints_flat, v0, w0, via_half_width, wrench_safety_margin,
                               warm_start_qvia, warm_start_T, a0, v_tail, rot_a0, rot_v_tail,
                               max_vel, q0, obstacle_pairs, obstacle_touch_goal,
                               obstacle_clearance, obstacle_clearance_soft, grid, corridor_planes,
                               max_accel_norm, max_angular_accel_norm, lbfgs_delta);
  return std::make_tuple(result.success, result.error_code, result.segment_times,
                          result.coeffs_flat, result.duration);
}

std::tuple<bool, int, std::vector<double>, std::vector<double>, double>
plan_minco_heuristic_time(const std::vector<double>& waypoints_flat,
                           const std::vector<double>& v0,
                           const std::vector<double>& w0,
                           double target_speed,
                           double max_accel,
                           double via_half_width,
                           double wrench_safety_margin,
                           std::optional<std::vector<double>> q0,
                           double max_accel_norm,
                           double max_angular_accel_norm) {
  const sobits_intball2_gnc::guidance::PlanResult result = sobits_intball2_gnc::guidance::planMincoHeuristicTime(
      waypoints_flat, v0, w0, target_speed, max_accel, via_half_width, wrench_safety_margin, q0,
      max_accel_norm, max_angular_accel_norm);
  return std::make_tuple(result.success, result.error_code, result.segment_times,
                          result.coeffs_flat, result.duration);
}

std::tuple<int, std::vector<double>>
rebound_pairs(const sobits_intball2_gnc::mapping::OccupancyGrid& grid,
              const std::vector<double>& segment_times,
              const std::vector<double>& coeffs_flat,
              double max_vel,
              bool touch_goal,
              const std::vector<double>& obstacle_pairs) {
  const int K = static_cast<int>(segment_times.size());
  if (K < 1 || coeffs_flat.size() != static_cast<size_t>(K) * 36) {
    throw std::invalid_argument("coeffs_flat must hold 36 values per segment");
  }
  Eigen::MatrixX3d coeffsPos(6 * K, 3);
  for (int seg = 0; seg < K; seg++)
    for (int dim = 0; dim < 3; dim++)
      for (int deg = 0; deg < 6; deg++)
        coeffsPos(seg * 6 + deg, dim) = coeffs_flat[(seg * 6 + dim) * 6 + deg];
  const Eigen::VectorXd T = Eigen::Map<const Eigen::VectorXd>(segment_times.data(), K);
  auto pairs = sobits_intball2_gnc::guidance::pairsFromFlat(
      obstacle_pairs, K * sobits_intball2_gnc::guidance::CONSTRAINT_POINTS_PER_PIECE + 1);
  const auto gridLock = grid.readLock();
  const sobits_intball2_gnc::guidance::ReboundResult result = sobits_intball2_gnc::guidance::finelyCheckAndSetConstraintPoints(
      grid, coeffsPos, T, max_vel, touch_goal, pairs);
  return std::make_tuple(static_cast<int>(result), sobits_intball2_gnc::guidance::pairsToFlat(pairs));
}

namespace perception = sobits_intball2_gnc::perception;

Eigen::Matrix3d rowMajor3(const std::vector<double>& m) {
  if (m.size() != 9) throw std::invalid_argument("rotation must hold 9 row-major values");
  Eigen::Matrix3d r;
  r << m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8];
  return r;
}

Eigen::Matrix3d toRotFromQuatOrMat(
    const sobits_intball2_gnc::python_bindings::ArrayIn& arr, const char* name) {
  if (arr.ndim() == 2 && arr.shape(0) == 3 && arr.shape(1) == 3) {
    return sobits_intball2_gnc::python_bindings::toEigenMatrix<Eigen::Matrix3d>(arr, name, 3, 3);
  }
  const Eigen::VectorXd q =
      sobits_intball2_gnc::python_bindings::toEigenVectorXd(arr, name, 4);
  return sobits_intball2_gnc::guidance::common::rotationFromQuatXyzw(
      Eigen::Vector4d(q(0), q(1), q(2), q(3)));
}

Eigen::Vector3d vec3(const std::vector<double>& v) {
  if (v.size() != 3) throw std::invalid_argument("expected 3 values");
  return Eigen::Vector3d(v[0], v[1], v[2]);
}

py::array_t<float> render_depth(const perception::DepthRenderer& renderer,
                                const std::vector<double>& origin, const std::vector<double>& rotation,
                                double fx, double fy, double cx, double cy, int width, int height,
                                const std::vector<std::tuple<int, std::vector<double>, std::vector<double>>>& instances,
                                const std::vector<std::tuple<std::vector<double>, std::vector<double>, std::vector<double>>>& boxes,
                                double max_range, int threads) {
  const perception::PinholeCamera camera{vec3(origin), rowMajor3(rotation), fx, fy, cx, cy, width, height};
  std::vector<perception::ShapeInstance> inst;
  for (const auto& [id, r, t] : instances) inst.push_back({id, rowMajor3(r), vec3(t)});
  std::vector<perception::Box> box;
  for (const auto& [c, h, r] : boxes) box.push_back({vec3(c), vec3(h), rowMajor3(r)});
  std::vector<float> depth;
  {
    py::gil_scoped_release release;
    depth = renderer.render(camera, inst, box, max_range, threads);
  }
  // Explicit strides: pybind11 2.9 reads a NumPy 2 descr's itemsize as 0 and would
  // build zero strides (every element aliasing the first).
  py::array_t<float> out({static_cast<py::ssize_t>(height), static_cast<py::ssize_t>(width)},
                         {static_cast<py::ssize_t>(width * sizeof(float)), static_cast<py::ssize_t>(sizeof(float))});
  std::copy(depth.begin(), depth.end(), out.mutable_data());
  return out;
}

PYBIND11_MODULE(sobits_intball2_gnc_cpp, m) {
  m.doc() = "C++ core of sobits_intball2_gnc (MINCO planner, rebound, occupancy grid)";
  m.attr("CONSTRAINT_POINTS_PER_PIECE") = sobits_intball2_gnc::guidance::CONSTRAINT_POINTS_PER_PIECE;
  namespace mapping = sobits_intball2_gnc::mapping;
  py::class_<mapping::OccupancyGrid>(m, "OccupancyGrid",
      "Occupancy grid with cube inflation: a static layer (add_box/add_points) plus an optional "
      "log-odds layer fed by depth images inside a fixed box (enable_depth_layer/integrate_depth).")
      .def(py::init([](double resolution, double inflation,
                       std::optional<double> static_inflation,
                       std::optional<double> depth_inflation,
                       bool sphere_inflation) {
             if (!static_inflation.has_value() && !depth_inflation.has_value() && !sphere_inflation)
               return std::make_unique<mapping::OccupancyGrid>(resolution, inflation);
             return std::make_unique<mapping::OccupancyGrid>(
                 resolution,
                 static_inflation.value_or(inflation),
                 depth_inflation.value_or(inflation),
                 sphere_inflation);
           }), py::arg("resolution"), py::arg("inflation"),
           py::arg("static_inflation") = py::none(),
           py::arg("depth_inflation") = py::none(),
           py::arg("sphere_inflation") = false)
      .def_property_readonly("static_inflation", &mapping::OccupancyGrid::staticInflation)
      .def_property_readonly("depth_inflation", &mapping::OccupancyGrid::depthInflation)
      .def_property_readonly("static_inflation_cells", &mapping::OccupancyGrid::staticInflationCells)
      .def_property_readonly("depth_inflation_cells", &mapping::OccupancyGrid::depthInflationCells)
      .def_property_readonly("sphere_inflation", &mapping::OccupancyGrid::sphereInflation)
      .def_property_readonly("resolution", &mapping::OccupancyGrid::resolution)
      .def("add_box", [](mapping::OccupancyGrid& g, const std::vector<double>& center,
                         const std::vector<double>& half_extent) {
             const Eigen::Vector3d c(center[0], center[1], center[2]);
             const Eigen::Vector3d h(half_extent[0], half_extent[1], half_extent[2]);
             py::gil_scoped_release release;
             g.addBox(c, h);
           }, py::arg("center"), py::arg("half_extent"))
      .def("add_points", [](mapping::OccupancyGrid& g, const std::vector<double>& points_flat) {
             py::gil_scoped_release release;
             for (size_t k = 0; k + 2 < points_flat.size(); k += 3)
               g.addPoint(Eigen::Vector3d(points_flat[k], points_flat[k + 1], points_flat[k + 2]));
           }, py::arg("points_flat"))
      .def("static_occupied", [](const mapping::OccupancyGrid& g, const std::vector<double>& p) {
             const Eigen::Vector3d pt = vec3(p);
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.staticOccupied(pt);
           }, py::arg("point"), "Static-layer occupancy of the cell containing point (with static inflation).")
      .def("static_raw_occupied", [](const mapping::OccupancyGrid& g, const std::vector<double>& p) {
             const Eigen::Vector3d pt = vec3(p);
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.staticRawOccupied(pt);
           }, py::arg("point"), "Uninflated static-layer occupancy of the cell containing point.")
      .def("inflated_occupied", [](const mapping::OccupancyGrid& g, const std::vector<double>& p) {
             const Eigen::Vector3d pt(p[0], p[1], p[2]);
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.inflatedOccupied(pt);
           }, py::arg("point"))
      .def("enable_depth_layer", [](mapping::OccupancyGrid& g, const std::vector<double>& lower,
                                    const std::vector<double>& upper, double p_hit, double p_miss, double p_min,
                                    double p_max, double p_occ, double min_range, double max_range, int skip_pixel,
                                    bool init_unknown, double depth_ttl_s, double depth_max_range_m,
                                    double near_out_of_fov_keep_radius_m, double near_out_of_fov_max_ttl_s,
                                    double depth_max_lifetime_s) {
             const Eigen::Vector3d lo = vec3(lower);
             const Eigen::Vector3d hi = vec3(upper);
             const mapping::DepthLayerParams params{
                 p_hit, p_miss, p_min, p_max, p_occ, min_range, max_range, skip_pixel,
                 init_unknown, depth_ttl_s, depth_max_range_m,
                 near_out_of_fov_keep_radius_m, near_out_of_fov_max_ttl_s,
                 depth_max_lifetime_s};
             py::gil_scoped_release release;
             g.enableDepthLayer(lo, hi, params);
           }, py::arg("lower"), py::arg("upper"), py::arg("p_hit") = 0.65, py::arg("p_miss") = 0.35,
           py::arg("p_min") = 0.12, py::arg("p_max") = 0.90, py::arg("p_occ") = 0.80,
           py::arg("min_range") = 0.25, py::arg("max_range") = 3.0, py::arg("skip_pixel") = 1,
           py::arg("init_unknown") = false, py::arg("depth_ttl_s") = 0.0, py::arg("depth_max_range_m") = 0.0,
           py::arg("near_out_of_fov_keep_radius_m") = 0.0, py::arg("near_out_of_fov_max_ttl_s") = 0.0,
           py::arg("depth_max_lifetime_s") = 0.0,
           "Allocate the depth layer over the box [lower, upper] (grid frame); cells start at p_min "
           "(or UNKNOWN when init_unknown=True) and are occupied while their probability >= p_occ.")
      .def("clear_depth_layer", &mapping::OccupancyGrid::clearDepthLayer,
           py::call_guard<py::gil_scoped_release>())
      .def("clear_sphere_known_free", [](mapping::OccupancyGrid& g,
                                         const std::vector<double>& center,
                                         double radius_m,
                                         bool preserve_occupied) {
             const Eigen::Vector3d c = vec3(center);
             py::gil_scoped_release release;
             return g.clearSphereKnownFree(c, radius_m, preserve_occupied);
           }, py::arg("center"), py::arg("radius_m"), py::arg("preserve_occupied") = true,
           "Initialize UNKNOWN cells within radius_m of center to KNOWN_FREE (never overwriting static "
           "occupied cells, or depth-occupied cells when preserve_occupied=True). Returns cleared count.")
      .def("hold_depth_ttl", &mapping::OccupancyGrid::holdDepthTtl,
           py::arg("now_s") = -1.0,
           py::call_guard<py::gil_scoped_release>(),
           "Temporarily pause TTL-based expiry of depth-occupied cells (miss rays still clear).")
      .def("resume_depth_ttl", &mapping::OccupancyGrid::resumeDepthTtl,
           py::arg("now_s") = -1.0,
           py::arg("refresh_timestamps") = true,
           py::call_guard<py::gil_scoped_release>(),
           "Resume depth TTL expiry and optionally refresh pre-hold occupied cells' timestamps to now_s "
           "(or the latest integrated depth stamp when now_s < 0), capped by absolute max lifetime.")
      .def_property_readonly("depth_ttl_held", [](const mapping::OccupancyGrid& g) {
             py::gil_scoped_release release;
             return g.depthTtlHeld();
           },
           "True while depth TTL expiry is paused.")
      .def("expire_depth", &mapping::OccupancyGrid::expireDepth,
           py::arg("now_s"),
           py::call_guard<py::gil_scoped_release>(),
           "Expire depth-occupied cells whose TTL has elapsed at now_s, independent of integrate_depth.")
      .def("set_depth_source_profile", &mapping::OccupancyGrid::setDepthSourceProfile,
           py::arg("source_id"), py::arg("profile"),
           py::call_guard<py::gil_scoped_release>(),
           "Configure DepthSourceModel for source_id from a named profile (gt/virtual, stereo, da3).")
      .def("set_depth_source_timeout_ms", &mapping::OccupancyGrid::setDepthSourceTimeoutMs,
           py::arg("source_id"), py::arg("timeout_ms"),
           py::call_guard<py::gil_scoped_release>(),
           "Configure per-source observation freshness timeout (ms) for coarse z-buffer retention.")
      .def("invalidate_depth_source_observation", &mapping::OccupancyGrid::invalidateDepthSourceObservation,
           py::arg("source_id"),
           py::call_guard<py::gil_scoped_release>(),
           "Invalidate and remove the coarse z-buffer observation for source_id.")
      .def("depth_source_model", [](const mapping::OccupancyGrid& g, const std::string& source_id) {
             mapping::DepthSourceModel m;
             {
               py::gil_scoped_release release;
               m = g.depthSourceModel(source_id);
             }
             py::dict d;
             d["p_hit"] = m.p_hit;
             d["p_miss"] = m.p_miss;
             d["spatial_filter"] = m.spatial_filter;
             d["ratio_voting"] = m.ratio_voting;
             d["pre_miss_exempt_m"] = m.pre_miss_exempt_m;
             d["back_thickness_m"] = m.back_thickness_m;
             d["allow_free_clear"] = m.allow_free_clear;
             d["far_clear_m"] = m.far_clear_m;
             d["max_range"] = m.max_range;
             d["target_points_per_axis"] = m.target_points_per_axis;
             d["frontal_close_wall_skip"] = m.frontal_close_wall_skip;
             d["wall_gate_tol_hard"] = m.wall_gate.tol_hard_m;
             d["wall_gate_tol_soft"] = m.wall_gate.tol_soft_m;
             d["wall_gate_keep_cell"] = m.wall_gate.keep_cell_m;
             return d;
           }, py::arg("source_id") = "primary",
           "Inspect the active DepthSourceModel dict for source_id.")
      .def("integrate_depth", [](mapping::OccupancyGrid& g,
                                 py::array_t<float, py::array::c_style | py::array::forcecast> depth,
                                 double fx, double fy, double cx, double cy,
                                 py::array_t<double, py::array::c_style | py::array::forcecast> rotation,
                                 const std::vector<double>& origin,
                                 double stamp_s,
                                 bool allow_free_clear,
                                 double min_range,
                                 double max_range,
                                 int skip_pixel,
                                 const std::string& source_id) {
             if (depth.ndim() != 2) throw std::invalid_argument("depth must be (height, width)");
             const Eigen::Matrix3d r = rowMajor3(std::vector<double>(rotation.data(), rotation.data() + rotation.size()));
             const Eigen::Vector3d t = vec3(origin);
             const int height = static_cast<int>(depth.shape(0)), width = static_cast<int>(depth.shape(1));
             const float* data = depth.data();
             mapping::DepthIntegrationStats stats;
             {
               py::gil_scoped_release release;
               stats = g.integrateDepth(data, width, height, fx, fy, cx, cy, r, t, stamp_s,
                                        allow_free_clear, min_range, max_range, skip_pixel, source_id);
             }
             return std::make_tuple(stats.points, stats.cells_updated, stats.cells_flipped);
           }, py::arg("depth"), py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"),
           py::arg("rotation"), py::arg("origin"), py::arg("stamp_s") = -1.0,
           py::arg("allow_free_clear") = true, py::arg("min_range") = -1.0,
           py::arg("max_range") = -1.0, py::arg("skip_pixel") = 0,
           py::arg("source_id") = "primary",
           "Integrate one (height, width) z-depth image in the optical frame (REP 117: -inf too close, "
           "+inf nothing within max_range, NaN invalid). rotation: optical -> grid frame, row-major; "
           "rotation may also be 3x3; origin: camera position. Returns (points, cells_updated, cells_flipped).")
      .def("snapshot", [](const mapping::OccupancyGrid& g) {
             py::gil_scoped_release release;
             return g.snapshot();
           }, "Consistent copy for a long read (a solve), so depth integration is not blocked meanwhile.")
      .def("last_integration_timing", [](const mapping::OccupancyGrid& g) {
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.lastIntegrationTiming();
           }, "(lock_wait_s, integrate_s) of the last integrate_depth (steady clock).")
      .def("last_integration_prep_s", [](const mapping::OccupancyGrid& g) {
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.lastIntegrationPrepS();
           }, "Lock-free preprocessing time (s) of the last integrate_depth (steady clock).")
      .def("last_integration_stats", [](const mapping::OccupancyGrid& g, const std::string& source_id) {
             mapping::DepthIntegrationStats s;
             {
               py::gil_scoped_release release;
               const auto lock = g.readLock();
               s = g.lastIntegrationStats(source_id);
             }
             py::dict d;
             d["points"] = s.points;
             d["cells_updated"] = s.cells_updated;
             d["cells_flipped"] = s.cells_flipped;
             d["cells_expired"] = s.cells_expired;
             d["lock_wait_s"] = s.lock_wait_s;
             d["integrate_s"] = s.integrate_s;
             d["prep_s"] = s.prep_s;
             d["wall_gate_total_rays"] = s.wall_gate_total_rays;
             d["wall_gate_blocked"] = s.wall_gate_blocked;
             d["wall_gate_anchor_kept"] = s.wall_gate_anchor_kept;
             return d;
           }, py::arg("source_id") = "",
           "DepthIntegrationStats dict for source_id (or most recently integrated source when empty).")
      .def("depth_occupied", [](const mapping::OccupancyGrid& g, const std::vector<double>& p) {
             const Eigen::Vector3d pt = vec3(p);
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.depthOccupied(pt);
           }, py::arg("point"), "Depth-layer occupancy of the cell containing point, without inflation.")
      .def("depth_state", [](const mapping::OccupancyGrid& g, const std::vector<double>& p) {
             const Eigen::Vector3d pt = vec3(p);
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.depthState(pt);
           }, py::arg("point"), "Depth-layer state of the cell containing point: 0=FREE, 1=UNKNOWN, 2=OCCUPIED.")
      .def("visible_free_distance", [](const mapping::OccupancyGrid& g, const std::vector<double>& origin,
                                       const std::vector<double>& direction, double max_range,
                                       bool stop_at_unknown, bool check_inflated,
                                       int unknown_gap_tolerance_cells) {
             const Eigen::Vector3d orig = vec3(origin);
             const Eigen::Vector3d dir = vec3(direction);
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.visibleFreeDistance(orig, dir, max_range,
                                          stop_at_unknown, check_inflated,
                                          unknown_gap_tolerance_cells);
           }, py::arg("origin"), py::arg("direction"), py::arg("max_range") = 2.5,
           py::arg("stop_at_unknown") = true, py::arg("check_inflated") = false,
           py::arg("unknown_gap_tolerance_cells") = 0,
           "Raycast visible KNOWN_FREE distance along direction from origin up to max_range.")
      .def("depth_occupied_cells", [](const mapping::OccupancyGrid& g) {
             std::vector<Eigen::Vector3d> centers;
             {
               py::gil_scoped_release release;
               const auto lock = g.readLock();
               centers = g.depthOccupiedCellCenters();
             }
             // Explicit strides: see render_depth.
             py::array_t<double> out({static_cast<py::ssize_t>(centers.size()), static_cast<py::ssize_t>(3)},
                                     {static_cast<py::ssize_t>(3 * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))});
             auto view = out.mutable_unchecked<2>();
             for (size_t i = 0; i < centers.size(); i++)
               for (int k = 0; k < 3; k++) view(i, k) = centers[i](k);
             return out;
           }, "(N, 3) centers of the depth-occupied cells.")
      .def("depth_occupied_cells_with_source_masks", [](const mapping::OccupancyGrid& g) {
             std::pair<std::vector<Eigen::Vector3d>, std::vector<std::uint8_t>> res;
             {
               py::gil_scoped_release release;
               const auto lock = g.readLock();
               res = g.depthOccupiedCellsWithSourceMasks();
             }
             const auto& centers = res.first;
             const auto& masks = res.second;
             py::array_t<double> out_centers(
                 {static_cast<py::ssize_t>(centers.size()), static_cast<py::ssize_t>(3)},
                 {static_cast<py::ssize_t>(3 * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))});
             py::array_t<std::uint8_t> out_masks(
                 {static_cast<py::ssize_t>(masks.size())},
                 {static_cast<py::ssize_t>(sizeof(std::uint8_t))});
             auto c_view = out_centers.mutable_unchecked<2>();
             auto m_view = out_masks.mutable_unchecked<1>();
             for (size_t i = 0; i < centers.size(); i++) {
               for (int k = 0; k < 3; k++) c_view(i, k) = centers[i](k);
               m_view(i) = masks[i];
             }
             return std::make_pair(out_centers, out_masks);
           }, "Return ((N, 3) centers, (N,) uint8 source_mask) for depth-occupied cells.")
      .def_property_readonly_static("SOURCE_MASK_GT", [](const py::object&) { return mapping::kSourceMaskGt; })
      .def_property_readonly_static("SOURCE_MASK_STEREO", [](const py::object&) { return mapping::kSourceMaskStereo; })
      .def_property_readonly_static("SOURCE_MASK_DA3", [](const py::object&) { return mapping::kSourceMaskDa3; })
      .def("depth_log_odds", [](const mapping::OccupancyGrid& g, const std::vector<double>& p) {
             const Eigen::Vector3d pt = vec3(p);
             py::gil_scoped_release release;
             const auto lock = g.readLock();
             return g.depthLogOdds(pt);
           }, py::arg("point"), "Raw depth log-odds of the cell containing point, or NaN if outside.")
      .def("set_wall_gate_config", [](mapping::OccupancyGrid& g, bool enabled,
                                      double tol_hard_m, double tol_soft_m, double keep_cell_m) {
             mapping::WallGateConfig cfg;
             cfg.enabled = enabled;
             cfg.tol_hard_m = tol_hard_m;
             cfg.tol_soft_m = tol_soft_m;
             cfg.keep_cell_m = keep_cell_m;
             py::gil_scoped_release release;
             g.setWallGateConfig(cfg);
           }, py::arg("enabled") = false, py::arg("tol_hard_m") = 0.12,
           py::arg("tol_soft_m") = 0.20, py::arg("keep_cell_m") = 0.15,
           "Configure the 2-band ESDF wall gate inside integrate_depth (default OFF).")
      .def("wall_gate_config", [](const mapping::OccupancyGrid& g) {
             mapping::WallGateConfig cfg;
             {
               py::gil_scoped_release release;
               cfg = g.wallGateConfig();
             }
             py::dict d;
             d["enabled"] = cfg.enabled;
             d["tol_hard_m"] = cfg.tol_hard_m;
             d["tol_soft_m"] = cfg.tol_soft_m;
             d["keep_cell_m"] = cfg.keep_cell_m;
             return d;
           }, "Current 2-band ESDF wall-gate configuration dict.")
      .def("set_wall_gate_esdf", [](mapping::OccupancyGrid& g,
                                    py::array_t<float, py::array::c_style | py::array::forcecast> values,
                                    const std::vector<double>& origin,
                                    double resolution,
                                    std::optional<py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>> interior_mask) {
             if (values.ndim() != 3) throw std::invalid_argument("values must be a 3D float32 array");
             mapping::EsdfView view;
             view.data = values.data();
             view.nx = static_cast<int>(values.shape(0));
             view.ny = static_cast<int>(values.shape(1));
             view.nz = static_cast<int>(values.shape(2));
             view.origin = vec3(origin);
             view.resolution = resolution;
             if (interior_mask.has_value()) {
               if (interior_mask->ndim() != 3 ||
                   interior_mask->shape(0) != values.shape(0) ||
                   interior_mask->shape(1) != values.shape(1) ||
                   interior_mask->shape(2) != values.shape(2)) {
                 throw std::invalid_argument("interior_mask must match values shape (nx, ny, nz)");
               }
               view.interior_mask = interior_mask->data();
             }
             py::gil_scoped_release release;
             g.setWallGateEsdf(view);
           }, py::arg("values"), py::arg("origin"), py::arg("resolution"),
           py::arg("interior_mask") = py::none(),
           "Attach an immutable copy of the static ESDF and optional interior uint8 mask for wall gating.")
      .def("clear_wall_gate_esdf", &mapping::OccupancyGrid::clearWallGateEsdf,
           py::call_guard<py::gil_scoped_release>())
      .def("wall_gate_stats", [](const mapping::OccupancyGrid& g) {
             mapping::WallGateStats s;
             {
               py::gil_scoped_release release;
               s = g.wallGateStats();
             }
             py::dict d;
             d["total_rays"] = s.total_rays;
             d["blocked_wall_hits"] = s.blocked_wall_hits;
             d["anchor_kept_hits"] = s.anchor_kept_hits;
             d["direct_hits"] = s.direct_hits;
             d["unmasked_hits"] = s.unmasked_hits;
             return d;
           }, "Cumulative wall-gate statistics dict.")
      .def("last_wall_gate_stats", [](const mapping::OccupancyGrid& g) {
             mapping::WallGateStats s;
             {
               py::gil_scoped_release release;
               s = g.lastWallGateStats();
             }
             py::dict d;
             d["total_rays"] = s.total_rays;
             d["blocked_wall_hits"] = s.blocked_wall_hits;
             d["anchor_kept_hits"] = s.anchor_kept_hits;
             d["direct_hits"] = s.direct_hits;
             d["unmasked_hits"] = s.unmasked_hits;
             return d;
           }, "Last-frame wall-gate statistics dict.")
      .def("reset_wall_gate_stats", &mapping::OccupancyGrid::resetWallGateStats,
           py::call_guard<py::gil_scoped_release>());
  m.def("build_interior_mask", [](py::array_t<float, py::array::c_style | py::array::forcecast> values,
                                  const std::vector<double>& origin,
                                  double resolution,
                                  const std::vector<double>& seed,
                                  bool clamp_to_occupied_aabb,
                                  int wall_shell_voxels,
                                  float wall_eps) {
          if (values.ndim() != 3) throw std::invalid_argument("values must be a 3D float32 array");
          mapping::EsdfView view;
          view.data = values.data();
          view.nx = static_cast<int>(values.shape(0));
          view.ny = static_cast<int>(values.shape(1));
          view.nz = static_cast<int>(values.shape(2));
          view.origin = vec3(origin);
          view.resolution = resolution;
          std::vector<std::uint8_t> mask;
          {
            py::gil_scoped_release release;
            mask = mapping::buildInteriorMask(view, vec3(seed), clamp_to_occupied_aabb,
                                              wall_shell_voxels, wall_eps);
          }
          const py::ssize_t nx = values.shape(0), ny = values.shape(1), nz = values.shape(2);
          py::array_t<std::uint8_t> out({nx, ny, nz},
                                        {ny * nz * static_cast<py::ssize_t>(sizeof(std::uint8_t)),
                                         nz * static_cast<py::ssize_t>(sizeof(std::uint8_t)),
                                         static_cast<py::ssize_t>(sizeof(std::uint8_t))});
          if (mask.size() == static_cast<std::size_t>(nx * ny * nz))
            std::copy(mask.begin(), mask.end(), out.mutable_data());
          else
            std::fill(out.mutable_data(), out.mutable_data() + nx * ny * nz, 0);
          return out;
        }, py::arg("values"), py::arg("origin"), py::arg("resolution"), py::arg("seed"),
        py::arg("clamp_to_occupied_aabb") = true, py::arg("wall_shell_voxels") = 2,
        py::arg("wall_eps") = 1e-6f,
        "Build a 3D uint8 interior connected free-space flood-fill mask from an ESDF grid.");
  py::class_<perception::DepthRenderer>(m, "DepthRenderer",
      "Pinhole depth rendering by voxel ray traversal against a static map, voxel shapes and boxes.")
      .def(py::init<>())
      .def("set_static", [](perception::DepthRenderer& r, const std::vector<double>& points_flat, double resolution) {
             r.setStatic(perception::VoxelShape(points_flat, resolution));
           }, py::arg("points_flat"), py::arg("resolution"),
           "Static map from occupied voxel centers [x,y,z,...] (world frame).")
      .def("add_shape", [](perception::DepthRenderer& r, const std::vector<double>& points_flat, double resolution) {
             return r.addShape(perception::VoxelShape(points_flat, resolution));
           }, py::arg("points_flat"), py::arg("resolution"),
           "Register a shape from occupied voxel centers in its own frame; returns its shape_id.")
      .def("render", &render_depth, py::arg("origin"), py::arg("rotation"), py::arg("fx"), py::arg("fy"),
           py::arg("cx"), py::arg("cy"), py::arg("width"), py::arg("height"),
           py::arg("instances") = std::vector<std::tuple<int, std::vector<double>, std::vector<double>>>{},
           py::arg("boxes") = std::vector<std::tuple<std::vector<double>, std::vector<double>, std::vector<double>>>{},
           py::arg("max_range") = 10.0, py::arg("threads") = 1,
           "(height, width) float32 optical-axis depth, NaN where nothing is hit within max_range. "
           "rotation: optical frame -> world, row-major. instances: (shape_id, rotation, translation), "
           "boxes: (center, half_extent, rotation).");
  m.def("load_octomap_points", [](const std::string& path) {
          double resolution = 0.0;
          std::vector<double> points = sobits_intball2_gnc::mapping::octomapOccupiedPoints(path, resolution);
          return std::make_tuple(resolution, points);
        }, py::arg("path"),
        "(resolution, occupied voxel centers flat [x,y,z]...) of an OctoMap .bt, pruned leaves "
        "expanded to the finest resolution.");
  m.def("load_mesh_surface_voxels", [](const std::string& path, double resolution) {
          return perception::surfaceVoxelCenters(perception::loadDaeTriangles(path), resolution);
        }, py::arg("path"), py::arg("resolution"),
        "Voxelize a Collada mesh surface for the offline virtual-depth renderer.");
  m.def("rebound_pairs", &rebound_pairs, py::call_guard<py::gil_scoped_release>(),
        py::arg("grid"), py::arg("segment_times"), py::arg("coeffs_flat"), py::arg("max_vel"),
        py::arg("touch_goal") = false, py::arg("obstacle_pairs") = std::vector<double>{},
        "Fine collision check and rebound pairs (Zhou et al., RA-L 2021) on a plan_minco result "
        "(segment_times, coeffs_flat). Returns (status, obstacle_pairs) with the new pairs "
        "appended to the given ones; status 0 = obstacle free, 1 = pairs set, 2 = error.");
  // Pure C++ solve: releasing the GIL lets guidance keep publishing setpoints from another thread.
  m.def("plan_minco", &plan_minco, py::call_guard<py::gil_scoped_release>(),
        py::arg("waypoints_flat"), py::arg("v0"), py::arg("w0"),
        py::arg("via_half_width") = 0.3,
        py::arg("wrench_safety_margin") = 1.0,
        py::arg("warm_start_qvia") = py::none(),
        py::arg("warm_start_T") = py::none(),
        py::arg("a0") = py::none(),
        py::arg("v_tail") = py::none(),
        py::arg("rot_a0") = py::none(),
        py::arg("rot_v_tail") = py::none(),
        py::arg("max_vel") = -1.0,
        py::arg("q0") = py::none(),
        py::arg("obstacle_pairs") = py::none(),
        py::arg("obstacle_touch_goal") = false,
        py::arg("obstacle_clearance") = 0.1,
        py::arg("obstacle_clearance_soft") = 0.5,
        py::arg("grid") = nullptr,
        py::arg("corridor_planes") = py::none(),
        py::arg("max_accel_norm") = -1.0,
        py::arg("max_angular_accel_norm") = -1.0,
        py::arg("lbfgs_delta") = 1e-8,
        "Plan a MINCO trajectory. lbfgs_delta: L-BFGS relative-decrease stop of the free-time solve "
        "(looser = faster rebound solves, the plan may pass closer to obstacles). max_accel_norm [m/s^2] / max_angular_accel_norm [rad/s^2]: both > 0 replace the fan "
        "wrench envelope by norm limits on the acceleration / angular acceleration (EGO-style; "
        "wrench_safety_margin then has no effect), <= 0 keeps the envelope. via_half_width: position via-point free-variable "
        "box half-width [m] (0.0 pins via points exactly, TOPPRA-style; inf leaves them unboxed). "
        "wrench_safety_margin: shrinks the loaded wrench envelope by this factor "
        "in (0, 1] before penalty evaluation (1.0 = disabled, matches prior "
        "behavior). warm_start_qvia: previous solve's via-point positions "
        "([px,py,pz] x numVia, flat), used as the LBFGS initial guess instead "
        "of the given waypoints (ignored if numVia mismatches or via_half_width "
        "<= 0). warm_start_T: previous solve's segment times (K values), used "
        "as the initial guess instead of a uniform default (ignored if size "
        "mismatches or any value <= 0). a0: head position acceleration, "
        "v_tail: tail position velocity (3 values each, None = zero, matches "
        "prior behavior). rot_a0/rot_v_tail: the same for the "
        "rotation vector (None = zero). max_vel: soft position speed cap "
        "[m/s] (<= 0 disables). q0: [x,y,z,w] reference attitude of the "
        "rotation vectors; if given, the body-frame wrench envelope is checked "
        "against the body-frame force (None keeps the legacy reference-frame "
        "check). obstacle_pairs: rebound pairs as flat "
        "[constraint point id, base xyz, direction xyz] x n, constraint points "
        "being CONSTRAINT_POINTS_PER_PIECE per piece (K*CONSTRAINT_POINTS_PER_PIECE+1, boundaries shared); "
        "costed on the first 2/3 of them (all if obstacle_touch_goal). "
        "obstacle_clearance(_soft): safety distances of the collision cost [m]. "
        "grid: OccupancyGrid; runs the rebound loop (initial check, in-optimization "
        "rebound, fine check restarts) and returns error_code 2 if a collision remains. "
        "Returns (success, error_code, segment_times, coeffs_flat, duration).");
  m.def("plan_minco_heuristic_time", &plan_minco_heuristic_time,
        py::call_guard<py::gil_scoped_release>(),
        py::arg("waypoints_flat"), py::arg("v0"), py::arg("w0"),
        py::arg("target_speed"), py::arg("max_accel"),
        py::arg("via_half_width") = 0.3,
        py::arg("wrench_safety_margin") = 1.0,
        py::arg("q0") = py::none(),
        py::arg("max_accel_norm") = -1.0,
        py::arg("max_angular_accel_norm") = -1.0,
        "Plan a MINCO trajectory with segment times fixed via a heuristic "
        "(arc-length-proportional, v0-aware trapezoidal/triangular profile) "
        "instead of solved as free variables, with an analytic time-stretch "
        "loop (uniform whole-trajectory "
        "stretch, up to 15 iterations) applied "
        "when the heuristic times violate the wrench envelope. target_speed/"
        "max_accel: used only for the heuristic time estimate, both required > 0. "
        "via_half_width/wrench_safety_margin: same meaning as plan_minco. "
        "Returns (success, error_code, segment_times, coeffs_flat, duration).");

  registerGcopterMinco(m);
  m.attr("HAS_DIAL_MPC") = true;
  registerDialMpc(m);

#ifdef GNC_HAS_OMPL
  m.attr("HAS_OMPL") = true;
  registerRrtStarPlanner(m);
#else
  m.attr("HAS_OMPL") = false;
#endif

#ifdef GNC_HAS_OSQP
  m.attr("HAS_OSQP") = true;
  m.attr("HAS_IPC_MPC") = true;
  registerScpGusto(m);
  registerScvx(m);
  registerIpcMpc(m);
#else
  m.attr("HAS_OSQP") = false;
  m.attr("HAS_IPC_MPC") = false;
#endif

  namespace control = sobits_intball2_gnc::control;
  py::class_<control::JaxaPositionController>(m, "JaxaPositionController",
      "JAXA ctl_only PosController port. Body-frame force, not clamped (JAXA saturates in fsm).")
      .def(py::init([](double mass, double kp, double ki, double kd, double fi_max) {
             return control::JaxaPositionController({mass, kp, ki, kd, fi_max});
           }), py::arg("mass"), py::arg("kp"), py::arg("ki"), py::arg("kd"), py::arg("fi_max"))
      .def("force_command", [](control::JaxaPositionController &c, double t,
                               const std::vector<double> &r, const std::vector<double> &v,
                               const std::vector<double> &q, const std::vector<double> &r_ref,
                               const std::vector<double> &v_ref, const std::vector<double> &a_ref) {
             return toList(c.forceCommand(t, toVec3(r, "r"), toVec3(v, "v"), toQuat(q, "q"),
                                          toVec3(r_ref, "r_ref"), toVec3(v_ref, "v_ref"),
                                          toVec3(a_ref, "a_ref")));
           }, py::arg("t"), py::arg("r"), py::arg("v"), py::arg("q"), py::arg("r_ref"),
           py::arg("v_ref"), py::arg("a_ref"),
           "q is the body attitude [x, y, z, w] in the reference frame; returns body-frame force.")
      .def("reset", &control::JaxaPositionController::reset)
      .def("set_freeze_integral", &control::JaxaPositionController::setFreezeIntegral,
           py::arg("freeze"))
      .def_property_readonly("freeze_integral", &control::JaxaPositionController::freezeIntegral)
      .def_property_readonly("integral", [](const control::JaxaPositionController &c) {
             return toList(c.integral());
           });
  py::class_<control::JaxaAttitudeController>(m, "JaxaAttitudeController",
      "JAXA ctl_only AttController port. Body-frame torque.")
      .def(py::init([](const std::vector<double> &inertia, double kp, double kd) {
             if (inertia.size() != 9)
               throw std::invalid_argument("inertia must be 9 elements (row-major 3x3)");
             Eigen::Matrix3d is;
             for (int i = 0; i < 9; ++i)
               is(i / 3, i % 3) = inertia[i];
             return control::JaxaAttitudeController({is, kp, kd});
           }), py::arg("inertia"), py::arg("kp"), py::arg("kd"))
      .def("torque_command", [](const control::JaxaAttitudeController &c,
                                const std::vector<double> &q, const std::vector<double> &w,
                                const std::vector<double> &q_ref, const std::vector<double> &w_ref) {
             return toList(c.torqueCommand(toQuat(q, "q"), toVec3(w, "w"), toQuat(q_ref, "q_ref"),
                                           toVec3(w_ref, "w_ref")));
           }, py::arg("q"), py::arg("w"), py::arg("q_ref"), py::arg("w_ref"),
           "w in the current body frame, w_ref in the target body frame; returns body-frame torque.");
  py::class_<control::JaxaThrustAllocator>(m, "JaxaThrustAllocator",
      "JAXA fsm thrust allocation (Wp/Wm) and PWM saturation port.")
      .def(py::init([](const std::vector<double> &wp, const std::vector<double> &wm,
                       const std::vector<double> &kj, const std::vector<double> &fj0,
                       double pwm_max, int n_saturation) {
             const size_t fans = kj.size();
             if (fj0.size() != fans)
               throw std::invalid_argument("fj0 must have one value per fan");
             control::JaxaThrustAllocatorParams p;
             p.wp = fanRows(wp, fans, "wp");
             p.wm = fanRows(wm, fans, "wm");
             p.kj = Eigen::Map<const Eigen::VectorXd>(kj.data(), fans);
             p.fj0 = Eigen::Map<const Eigen::VectorXd>(fj0.data(), fans);
             p.pwm_max = pwm_max;
             p.n_saturation = n_saturation;
             return control::JaxaThrustAllocator(p);
           }), py::arg("wp"), py::arg("wm"), py::arg("kj"), py::arg("fj0"), py::arg("pwm_max"),
           py::arg("n_saturation"),
           "wp/wm: flat row-major fans x 6 (Fx Fy Fz Tx Ty Tz per fan), as in JAXA ctl.yaml.")
      .def_property_readonly("fan_count", &control::JaxaThrustAllocator::fanCount)
      .def("allocate", [](const control::JaxaThrustAllocator &a, const std::vector<double> &force,
                          const std::vector<double> &torque) {
             return toList(a.allocate(toVec3(force, "force"), toVec3(torque, "torque")));
           }, py::arg("force"), py::arg("torque"), "Per-fan thrust [N] before fj0.")
      .def("duty", [](control::JaxaThrustAllocator &a, const std::vector<double> &force,
                      const std::vector<double> &torque) {
             return toList(a.duty(toVec3(force, "force"), toVec3(torque, "torque")));
           }, py::arg("force"), py::arg("torque"), "Per-fan PWM duty after saturation.")
      .def_property_readonly("last_saturated_count", &control::JaxaThrustAllocator::lastSaturatedCount);
  namespace guidance = sobits_intball2_gnc::guidance;
  py::class_<guidance::GlobalAStar> gridAStar(m, "GlobalAStar",
      "A* over a world box of an OccupancyGrid, for the pre-departure reference route. "
      "Every knob is a constructor argument, so tuning never needs a rebuild. Separate from "
      "the rebound guide's A*, which relocates endpoints that lie in the inflation instead of "
      "reporting them.");
  py::enum_<guidance::GlobalAStar::Result>(gridAStar, "Result")
      .value("Success", guidance::GlobalAStar::Result::Success)
      .value("StartOccupied", guidance::GlobalAStar::Result::StartOccupied)
      .value("GoalOccupied", guidance::GlobalAStar::Result::GoalOccupied)
      .value("OutOfBounds", guidance::GlobalAStar::Result::OutOfBounds)
      .value("NoPath", guidance::GlobalAStar::Result::NoPath)
      .value("ExceededMaxExpansions", guidance::GlobalAStar::Result::ExceededMaxExpansions);
  gridAStar
      .def(py::init([](const mapping::OccupancyGrid &grid, const std::vector<double> &lower,
                       const std::vector<double> &upper, int connectivity,
                       std::int64_t max_expansions, double narrow_margin_m) {
             if (connectivity != 6 && connectivity != 26)
             {
               throw std::invalid_argument("connectivity must be 6 or 26");
             }
             return guidance::GlobalAStar(grid, toVec3(lower, "lower"), toVec3(upper, "upper"),
                                        connectivity, max_expansions, narrow_margin_m);
           }),
           py::arg("grid"), py::arg("lower"), py::arg("upper"), py::arg("connectivity") = 6,
           py::arg("max_expansions") = 0, py::arg("narrow_margin_m") = 0.0,
           py::keep_alive<1, 2>(),
           "max_expansions <= 0 sizes the cap from the box, which the search cannot exceed. "
           "narrow_margin_m > 0 tries the endpoints' box grown by that margin first and widens "
           "to the whole box on failure; 0 (the default) searches the whole box once.")
      .def("search", [](guidance::GlobalAStar &a, const std::vector<double> &start,
                        const std::vector<double> &goal) {
             const Eigen::Vector3d s = toVec3(start, "start");
             const Eigen::Vector3d g = toVec3(goal, "goal");
             std::vector<Eigen::Vector3d> path;
             const auto result = [&]() {
               py::gil_scoped_release release;
               std::shared_lock<std::shared_mutex> grid_lock = a.grid().readLock();
               return a.search(s, g, path);
             }();
             std::vector<std::vector<double>> out;
             out.reserve(path.size());
             for (const Eigen::Vector3d &p : path)
             {
               out.push_back({p.x(), p.y(), p.z()});
             }
             return std::make_pair(result, out);
           }, py::arg("start"), py::arg("goal"),
           "(Result, [[x, y, z], ...]); the path is empty unless the result is Success.")
      .def("set_start_heading_bias", [](guidance::GlobalAStar &a, const std::vector<double> &velocity,
                                        double weight, double radius_m, double min_speed_mps) {
             a.setStartHeadingBias(toVec3(velocity, "velocity"), weight, radius_m, min_speed_mps);
           }, py::arg("velocity"), py::arg("weight") = 1.5,
           py::arg("radius_m") = 0.60, py::arg("min_speed_mps") = 0.03,
           "Apply a soft penalty to reverse-heading expansions near the start cell.")
      .def("clear_start_heading_bias", &guidance::GlobalAStar::clearStartHeadingBias,
           "Disable start-heading reverse expansion penalty.")
      .def("set_clearance_config", [](guidance::GlobalAStar &a, bool enabled,
                                      double static_weight, double static_radius_m,
                                      double dynamic_weight, double dynamic_radius_m,
                                      double power) {
             guidance::GlobalAStarClearanceConfig cfg;
             cfg.enabled = enabled;
             cfg.static_weight = static_weight;
             cfg.static_radius_m = static_radius_m;
             cfg.dynamic_weight = dynamic_weight;
             cfg.dynamic_radius_m = dynamic_radius_m;
             cfg.power = power;
             a.setClearanceConfig(cfg);
           }, py::arg("enabled") = false, py::arg("static_weight") = 1.0,
           py::arg("static_radius_m") = 0.50, py::arg("dynamic_weight") = 4.0,
           py::arg("dynamic_radius_m") = 0.80, py::arg("power") = 2.0,
           "Configure optional clearance-aware soft cost (default OFF).")
      .def("clearance_config", [](const guidance::GlobalAStar &a) {
             const auto &cfg = a.clearanceConfig();
             py::dict d;
             d["enabled"] = cfg.enabled;
             d["static_weight"] = cfg.static_weight;
             d["static_radius_m"] = cfg.static_radius_m;
             d["dynamic_weight"] = cfg.dynamic_weight;
             d["dynamic_radius_m"] = cfg.dynamic_radius_m;
             d["power"] = cfg.power;
             return d;
           }, "Current GlobalAStar clearance configuration dict.")
      .def("set_esdf", [](guidance::GlobalAStar &a,
                          py::array_t<float, py::array::c_style | py::array::forcecast> values,
                          const std::vector<double> &origin,
                          double resolution,
                          std::optional<py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>> interior_mask) {
             if (values.ndim() != 3) throw std::invalid_argument("values must be a 3D float32 array");
             mapping::EsdfView view;
             view.data = values.data();
             view.nx = static_cast<int>(values.shape(0));
             view.ny = static_cast<int>(values.shape(1));
             view.nz = static_cast<int>(values.shape(2));
             view.origin = vec3(origin);
             view.resolution = resolution;
             if (interior_mask.has_value()) {
               if (interior_mask->ndim() != 3 ||
                   interior_mask->shape(0) != values.shape(0) ||
                   interior_mask->shape(1) != values.shape(1) ||
                   interior_mask->shape(2) != values.shape(2)) {
                 throw std::invalid_argument("interior_mask must match values shape (nx, ny, nz)");
               }
               view.interior_mask = interior_mask->data();
             }
             a.setEsdf(view);
           }, py::arg("values"), py::arg("origin"), py::arg("resolution"),
           py::arg("interior_mask") = py::none(),
           "Attach an immutable copy of the static ESDF and optional interior uint8 mask for clearance-aware A*.")
      .def("clear_esdf", &guidance::GlobalAStar::clearEsdf)
      .def("has_esdf", &guidance::GlobalAStar::hasEsdf)
      .def_property_readonly("last_expansions", &guidance::GlobalAStar::lastExpansions)
      .def_property_readonly("last_widened", &guidance::GlobalAStar::lastWidened)
      .def_property_readonly("max_expansions", &guidance::GlobalAStar::maxExpansions);

  py::class_<mapping::EsdfStorage, std::shared_ptr<mapping::EsdfStorage>>(m, "EsdfView",
      "Owning 3D float32 ESDF grid view with optional interior uint8 mask.")
      .def(py::init([](py::array_t<float, py::array::c_style | py::array::forcecast> values,
                       const std::vector<double>& origin,
                       double resolution,
                       std::optional<py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>> interior_mask) {
             if (values.ndim() != 3)
               throw std::invalid_argument("values must be a 3D float32 array");
             const int nx = static_cast<int>(values.shape(0));
             const int ny = static_cast<int>(values.shape(1));
             const int nz = static_cast<int>(values.shape(2));
             const std::size_t n =
                 static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) * static_cast<std::size_t>(nz);
             auto storage = std::make_shared<mapping::EsdfStorage>();
             storage->values.assign(values.data(), values.data() + n);
             if (interior_mask.has_value()) {
               if (interior_mask->ndim() != 3 ||
                   interior_mask->shape(0) != values.shape(0) ||
                   interior_mask->shape(1) != values.shape(1) ||
                   interior_mask->shape(2) != values.shape(2)) {
                 throw std::invalid_argument("interior_mask must match values shape (nx, ny, nz)");
               }
               storage->interior_mask.assign(interior_mask->data(), interior_mask->data() + n);
             }
             storage->bindView(nx, ny, nz, vec3(origin), resolution);
             if (!storage->view.valid())
               throw std::invalid_argument("Invalid ESDF parameters");
             return storage;
           }),
           py::arg("values"), py::arg("origin"), py::arg("resolution"),
           py::arg("interior_mask") = py::none())
      .def("valid", [](const mapping::EsdfStorage& s) { return s.view.valid(); })
      .def("has_interior_mask", [](const mapping::EsdfStorage& s) { return s.view.hasInteriorMask(); })
      .def("in_bounds", [](const mapping::EsdfStorage& s, const std::vector<double>& p) {
             return s.view.inBounds(vec3(p));
           }, py::arg("point"))
      .def("is_interior", [](const mapping::EsdfStorage& s, const std::vector<double>& p) {
             return s.view.isInterior(vec3(p));
           }, py::arg("point"))
      .def("query_trilinear", [](const mapping::EsdfStorage& s, const std::vector<double>& p) {
             return s.view.queryTrilinear(vec3(p));
           }, py::arg("point"))
      .def("distance", [](const mapping::EsdfStorage& s, const std::vector<double>& p) {
             return s.view.queryTrilinear(vec3(p));
           }, py::arg("point"))
      .def_property_readonly("nx", [](const mapping::EsdfStorage& s) { return s.view.nx; })
      .def_property_readonly("ny", [](const mapping::EsdfStorage& s) { return s.view.ny; })
      .def_property_readonly("nz", [](const mapping::EsdfStorage& s) { return s.view.nz; })
      .def_property_readonly("resolution", [](const mapping::EsdfStorage& s) { return s.view.resolution; })
      .def_property_readonly("origin", [](const mapping::EsdfStorage& s) {
             return sobits_intball2_gnc::python_bindings::fromVector(s.view.origin);
           });

  namespace gcom = sobits_intball2_gnc::guidance::common;
  namespace pb = sobits_intball2_gnc::python_bindings;

  py::class_<gcom::BackupTrajectoryConfig>(m, "BackupTrajectoryConfig",
      "Configuration for closed-form 5th-order Hermite backup trajectories (pi_stop).")
      .def(py::init([](double t_min_s, double t_max_s, int num_duration_candidates,
                       double sample_dt_s, int min_samples, double static_clearance_m,
                       double human_clearance_m, bool require_known_free,
                       double brake_vel_coeff, double brake_acc_coeff,
                       bool allow_shorter_brake, int binary_refine_iters,
                       double voxel_half_res_m, bool check_inflated_occupancy,
                       int unknown_gap_tolerance_cells, bool allow_unknown_fallback) {
             gcom::BackupTrajectoryConfig cfg;
             cfg.t_min_s = t_min_s;
             cfg.t_max_s = t_max_s;
             cfg.num_duration_candidates = num_duration_candidates;
             cfg.sample_dt_s = sample_dt_s;
             cfg.min_samples = min_samples;
             cfg.static_clearance_m = static_clearance_m;
             cfg.human_clearance_m = human_clearance_m;
             cfg.require_known_free = require_known_free;
             cfg.brake_vel_coeff = brake_vel_coeff;
             cfg.brake_acc_coeff = brake_acc_coeff;
             cfg.allow_shorter_brake = allow_shorter_brake;
             cfg.binary_refine_iters = binary_refine_iters;
             cfg.voxel_half_res_m = voxel_half_res_m;
             cfg.check_inflated_occupancy = check_inflated_occupancy;
             cfg.unknown_gap_tolerance_cells = unknown_gap_tolerance_cells;
             cfg.allow_unknown_fallback = allow_unknown_fallback;
             return cfg;
           }),
           py::arg("t_min_s") = 0.3,
           py::arg("t_max_s") = 12.0,
           py::arg("num_duration_candidates") = 40,
           py::arg("sample_dt_s") = 0.02,
           py::arg("min_samples") = 20,
           py::arg("static_clearance_m") = 0.15,
           py::arg("human_clearance_m") = 0.22,
           py::arg("require_known_free") = true,
           py::arg("brake_vel_coeff") = 0.4,
           py::arg("brake_acc_coeff") = 0.05,
           py::arg("allow_shorter_brake") = true,
           py::arg("binary_refine_iters") = 4,
           py::arg("voxel_half_res_m") = 0.0,
           py::arg("check_inflated_occupancy") = true,
           py::arg("unknown_gap_tolerance_cells") = 0,
           py::arg("allow_unknown_fallback") = false)
      .def_readwrite("t_min_s", &gcom::BackupTrajectoryConfig::t_min_s)
      .def_readwrite("t_max_s", &gcom::BackupTrajectoryConfig::t_max_s)
      .def_readwrite("num_duration_candidates", &gcom::BackupTrajectoryConfig::num_duration_candidates)
      .def_readwrite("sample_dt_s", &gcom::BackupTrajectoryConfig::sample_dt_s)
      .def_readwrite("min_samples", &gcom::BackupTrajectoryConfig::min_samples)
      .def_readwrite("static_clearance_m", &gcom::BackupTrajectoryConfig::static_clearance_m)
      .def_readwrite("human_clearance_m", &gcom::BackupTrajectoryConfig::human_clearance_m)
      .def_readwrite("require_known_free", &gcom::BackupTrajectoryConfig::require_known_free)
      .def_readwrite("brake_vel_coeff", &gcom::BackupTrajectoryConfig::brake_vel_coeff)
      .def_readwrite("brake_acc_coeff", &gcom::BackupTrajectoryConfig::brake_acc_coeff)
      .def_readwrite("allow_shorter_brake", &gcom::BackupTrajectoryConfig::allow_shorter_brake)
      .def_readwrite("binary_refine_iters", &gcom::BackupTrajectoryConfig::binary_refine_iters)
      .def_readwrite("voxel_half_res_m", &gcom::BackupTrajectoryConfig::voxel_half_res_m)
      .def_readwrite("check_inflated_occupancy", &gcom::BackupTrajectoryConfig::check_inflated_occupancy)
      .def_readwrite("unknown_gap_tolerance_cells", &gcom::BackupTrajectoryConfig::unknown_gap_tolerance_cells)
      .def_readwrite("allow_unknown_fallback", &gcom::BackupTrajectoryConfig::allow_unknown_fallback);

  py::class_<gcom::BackupTrajectoryResult>(m, "BackupTrajectoryResult",
      "Result of a closed-form 5th-order Hermite backup trajectory (pi_stop).")
      .def_readonly("ok", &gcom::BackupTrajectoryResult::ok)
      .def_readonly("mode", &gcom::BackupTrajectoryResult::mode)
      .def_readonly("duration", &gcom::BackupTrajectoryResult::duration)
      .def_property_readonly("p0", [](const gcom::BackupTrajectoryResult& r) { return pb::fromVector(r.p0); })
      .def_property_readonly("v0", [](const gcom::BackupTrajectoryResult& r) { return pb::fromVector(r.v0); })
      .def_property_readonly("a0", [](const gcom::BackupTrajectoryResult& r) { return pb::fromVector(r.a0); })
      .def_property_readonly("pf", [](const gcom::BackupTrajectoryResult& r) { return pb::fromVector(r.pf); })
      .def_property_readonly("coeffs", [](const gcom::BackupTrajectoryResult& r) { return pb::fromMatrix(r.coeffs); })
      .def_readonly("min_static_clearance_m", &gcom::BackupTrajectoryResult::min_static_clearance_m)
      .def_readonly("min_dynamic_clearance_m", &gcom::BackupTrajectoryResult::min_dynamic_clearance_m)
      .def_readonly("max_wrench_usage", &gcom::BackupTrajectoryResult::max_wrench_usage)
      .def_readonly("reason", &gcom::BackupTrajectoryResult::reason)
      .def("evaluate", [](const gcom::BackupTrajectoryResult& r, double t) {
             const auto st = r.evaluate(t);
             return py::make_tuple(pb::fromVector(st.pos), pb::fromVector(st.vel),
                                   pb::fromVector(st.acc), pb::fromVector(st.jerk));
           }, py::arg("t"),
           "Evaluate (pos, vel, acc, jerk) at time t [s], clamping to (pf, 0, 0, 0) for t >= duration.");

  m.def("generate_stop_trajectory",
        [](const pb::ArrayIn& p0,
           const pb::ArrayIn& v0,
           const pb::ArrayIn& a0,
           const pb::ArrayIn& quat_xyzw,
           double mass,
           const pb::ArrayIn& wrench_H,
           const pb::ArrayIn& wrench_g,
           double rho_stop,
           const mapping::OccupancyGrid* grid,
           const mapping::EsdfStorage* esdf,
           const std::optional<gcom::BackupTrajectoryConfig>& config) {
          const Eigen::Vector3d p0_e = pb::toEigenVector3d(p0, "p0");
          const Eigen::Vector3d v0_e = pb::toEigenVector3d(v0, "v0");
          const Eigen::Vector3d a0_e = pb::toEigenVector3d(a0, "a0");
          const Eigen::Matrix3d R_e = toRotFromQuatOrMat(quat_xyzw, "quat_xyzw");
          const Eigen::MatrixXd H_e = pb::toEigenMatrix<Eigen::MatrixXd>(wrench_H, "wrench_H");
          const Eigen::VectorXd g_e = pb::toEigenVectorXd(wrench_g, "wrench_g");
          const gcom::BackupTrajectoryConfig cfg = config.value_or(gcom::BackupTrajectoryConfig{});
          const mapping::EsdfView* esdf_view = (esdf != nullptr && esdf->view.valid()) ? &esdf->view : nullptr;
          py::gil_scoped_release release;
          std::shared_lock<std::shared_mutex> grid_lock;
          if (grid != nullptr) grid_lock = grid->readLock();
          return gcom::generateStopTrajectory(
              p0_e, v0_e, a0_e, R_e, mass, H_e, g_e, rho_stop, grid, esdf_view, cfg);
        },
        py::arg("p0"), py::arg("v0"), py::arg("a0"), py::arg("quat_xyzw"),
        py::arg("mass"), py::arg("wrench_H"), py::arg("wrench_g"),
        py::arg("rho_stop") = 0.88,
        py::arg("grid") = nullptr,
        py::arg("esdf") = nullptr,
        py::arg("config") = std::nullopt,
        "Generate shortest-duration feasible 5th-order Hermite stop trajectory (pi_stop). "
        "quat_xyzw accepts [x, y, z, w] or a 3x3 body-to-world rotation matrix.");
}
