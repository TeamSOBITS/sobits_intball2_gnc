#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sobits_intball2_gnc_cpp/guidance/rrt_star/local_planner.hpp"
#include "sobits_intball2_gnc_cpp/guidance/rrt_star/ompl_planner.hpp"

namespace py = pybind11;
namespace rrt_star = sobits_intball2_gnc::guidance::rrt_star;
using Grid = sobits_intball2_gnc::mapping::OccupancyGrid;

namespace
{
Eigen::Vector3d point(const std::vector<double> &p)
{
    if (p.size() != 3) throw std::invalid_argument("point must have three coordinates");
    return {p[0], p[1], p[2]};
}
rrt_star::Path path(const std::vector<std::vector<double>> &rows)
{
    rrt_star::Path result;
    result.reserve(rows.size());
    for (const auto &row : rows) result.push_back(point(row));
    return result;
}
std::vector<std::vector<double>> rows(const rrt_star::Path &path)
{
    std::vector<std::vector<double>> result;
    result.reserve(path.size());
    for (const auto &p : path) result.push_back({p[0], p[1], p[2]});
    return result;
}
}  // namespace

void registerRrtStarPlanner(py::module_ &m)
{
    py::register_exception<rrt_star::PlanError>(m, "RrtStarPlanError", PyExc_RuntimeError);
    py::class_<rrt_star::PlannerConfig>(m, "RrtStarPlannerConfig")
        .def(py::init<>())
        .def_readwrite("planner", &rrt_star::PlannerConfig::planner)
        .def_readwrite("ompl_solve_time_s", &rrt_star::PlannerConfig::ompl_solve_time_s)
        .def_readwrite("rrt_step_m", &rrt_star::PlannerConfig::rrt_step_m)
        .def_readwrite("rrt_radius_m", &rrt_star::PlannerConfig::rrt_radius_m)
        .def_readwrite("rrt_iterations", &rrt_star::PlannerConfig::rrt_iterations)
        .def_readwrite("rrt_goal_bias", &rrt_star::PlannerConfig::rrt_goal_bias)
        .def_readwrite("rrt_goal_tolerance_m", &rrt_star::PlannerConfig::rrt_goal_tolerance_m)
        .def_readwrite("waypoint_spacing_m", &rrt_star::PlannerConfig::waypoint_spacing_m)
        .def_readwrite("max_attempts", &rrt_star::PlannerConfig::max_attempts);
    // The guarded functions use only native values; Python conversions happen with the GIL held.
    m.def("rrt_star_plan_local_path", [](const Grid &grid, const std::vector<double> &start,
                                         const std::vector<double> &goal, const std::vector<double> &lo,
                                         const std::vector<double> &hi, std::uint32_t seed, rrt_star::PlannerConfig c) {
        const auto result = rrt_star::planLocalPath(grid, point(start), point(goal), point(lo), point(hi), seed, c);
        return std::make_pair(rows(result.path), result.attempts);
    }, py::call_guard<py::gil_scoped_release>(), py::arg("grid"), py::arg("start"), py::arg("goal"),
       py::arg("lower"), py::arg("upper"), py::arg("seed"), py::arg("config"));
    m.def("rrt_star_path", [](const Grid &grid, const std::vector<double> &start,
                              const std::vector<double> &goal, const std::vector<double> &lo,
                              const std::vector<double> &hi, std::uint32_t seed, rrt_star::PlannerConfig c) {
        return rows(rrt_star::rrtPath(grid, point(start), point(goal), point(lo), point(hi), seed, c));
    }, py::call_guard<py::gil_scoped_release>(), py::arg("grid"), py::arg("start"), py::arg("goal"),
       py::arg("lower"), py::arg("upper"), py::arg("seed"), py::arg("config"));
    m.def("rrt_star_bspline_waypoints", [](const std::vector<std::vector<double>> &points, double spacing) {
        return rows(rrt_star::bsplineWaypoints(path(points), spacing));
    }, py::call_guard<py::gil_scoped_release>(), py::arg("points"), py::arg("spacing") = 0.5);
    m.def("rrt_star_path_is_free", [](const std::vector<std::vector<double>> &points, const Grid &grid,
                                      const std::vector<double> &lo, const std::vector<double> &hi) {
        return rrt_star::pathIsFree(path(points), grid, point(lo), point(hi));
    }, py::call_guard<py::gil_scoped_release>(), py::arg("path"), py::arg("grid"),
       py::arg("lower"), py::arg("upper"));
    m.def("rrt_star_tracking_point", [](const std::vector<std::vector<double>> &points,
                                        const std::vector<double> &position, double lookahead) {
        const auto result = rrt_star::trackingPoint(path(points), point(position), lookahead);
        return std::make_pair(std::vector<double>{result.first[0], result.first[1], result.first[2]}, result.second);
    }, py::call_guard<py::gil_scoped_release>(), py::arg("path"), py::arg("position"), py::arg("lookahead"));
    m.def("rrt_star_ompl_plan", [](const Grid &grid, const std::vector<double> &start,
                                   const std::vector<double> &goal, const std::vector<double> &lo,
                                   const std::vector<double> &hi, double solve_time_s, const std::string &simplify) {
        const auto r = rrt_star::omplPlan(grid, point(start), point(goal), point(lo), point(hi),
                                          rrt_star::OmplConfig{solve_time_s, simplify});
        return std::make_tuple(rows(r.raw), rows(r.path), r.solve_s, r.simplify_s);
    }, py::call_guard<py::gil_scoped_release>(), py::arg("grid"), py::arg("start"), py::arg("goal"),
       py::arg("lower"), py::arg("upper"), py::arg("solve_time_s") = 1.0,
       py::arg("simplify") = "reduce_then_bspline");
    m.def("rrt_star_ompl_simplify", [](const Grid &grid, const std::vector<std::vector<double>> &points,
                                       const std::vector<double> &lo, const std::vector<double> &hi,
                                       const std::string &simplify) {
        return rows(rrt_star::omplSimplify(grid, path(points), point(lo), point(hi), simplify));
    }, py::call_guard<py::gil_scoped_release>(), py::arg("grid"), py::arg("path"), py::arg("lower"),
       py::arg("upper"), py::arg("simplify") = "reduce_then_bspline");
}
