cmake_minimum_required(VERSION 3.8)
project(sobits_intball2_gnc_cpp)

# 3.8既定のpolicyではgnc_cpp_coreのINTERPROCEDURAL_OPTIMIZATIONがGCCで無視される
cmake_policy(SET CMP0069 NEW)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# colcon/ament_cmakeはCMAKE_BUILD_TYPEを明示しない限り空文字列のまま（最適化フラグ
# 一切なし・Eigenのassert有効）でビルドしてしまい、この最適化依存の重いL-BFGS求解
# コードでは実測で約65倍遅くなる（docs/
# 2026-08-30_minco_replanning_blocking_latency_incident.md参照、3.7s -> 0.055s）。
# 未指定時のみReleaseをデフォルトにする（`colcon build --cmake-args
# -DCMAKE_BUILD_TYPE=...`で明示的に上書きされた場合はそちらを優先）。
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(GNC_ENABLE_OSQP "AUTO" CACHE STRING "Enable OSQP-based guidance solvers (AUTO|ON|OFF)")

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenMP REQUIRED)
find_package(octomap REQUIRED)
find_package(ompl QUIET)

# OSQP detection (third_party/osqp/install first, then system < 1.0)
set(GNC_OSQP_INSTALL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/osqp/install")
set(GNC_HAS_OSQP OFF)
set(GNC_OSQP_TARGET "")
set(GNC_OSQP_INCLUDE_DIR "")
if(NOT GNC_ENABLE_OSQP STREQUAL "OFF")
  find_package(osqp CONFIG QUIET
    PATHS
      "${GNC_OSQP_INSTALL_DIR}/lib/cmake/osqp"
      "${GNC_OSQP_INSTALL_DIR}/lib64/cmake/osqp"
      "${GNC_OSQP_INSTALL_DIR}"
    NO_DEFAULT_PATH
  )
  if(osqp_FOUND AND TARGET osqp::osqpstatic)
    set(GNC_OSQP_TARGET osqp::osqpstatic)
    set(GNC_HAS_OSQP ON)
    if(EXISTS "${GNC_OSQP_INSTALL_DIR}/include/osqp/osqp.h")
      set(GNC_OSQP_INCLUDE_DIR "${GNC_OSQP_INSTALL_DIR}/include")
    endif()
  endif()
  if(NOT GNC_HAS_OSQP)
    find_package(osqp QUIET)
    if(osqp_FOUND AND osqp_VERSION VERSION_LESS "1.0.0")
      if(TARGET osqp::osqpstatic)
        set(GNC_OSQP_TARGET osqp::osqpstatic)
        set(GNC_HAS_OSQP ON)
      elseif(TARGET osqp::osqp)
        set(GNC_OSQP_TARGET osqp::osqp)
        set(GNC_HAS_OSQP ON)
      endif()
    elseif(osqp_FOUND)
      message(STATUS "System OSQP ${osqp_VERSION} ignored (>= 1.0.0 unsupported; v0.6.x required)")
    endif()
  endif()
  if(GNC_HAS_OSQP AND NOT GNC_OSQP_INCLUDE_DIR)
    get_target_property(_OSQP_IFACE_INCS ${GNC_OSQP_TARGET} INTERFACE_INCLUDE_DIRECTORIES)
    if(_OSQP_IFACE_INCS)
      foreach(_inc IN LISTS _OSQP_IFACE_INCS)
        get_filename_component(_inc_name "${_inc}" NAME)
        if(_inc_name STREQUAL "osqp")
          get_filename_component(_inc_parent "${_inc}" DIRECTORY)
          list(APPEND GNC_OSQP_INCLUDE_DIR "${_inc_parent}")
        endif()
      endforeach()
    endif()
  endif()
endif()
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(gazebo_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(tinyxml2_vendor REQUIRED)
find_package(TinyXML2 REQUIRED)

set(GCOPTER_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/gcopter/gcopter/include")

# wrench envelope CSVのインストール先絶対パスをビルド時に固定する（Phase 1簡略化、
# cmake/config.hpp.in参照）
set(MINCO_WRENCH_ENVELOPE_INSTALL_PATH
  "${CMAKE_INSTALL_PREFIX}/share/${PROJECT_NAME}/config/wrench_envelope.csv")
configure_file(
  cmake/config.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/generated/sobits_intball2_gnc_cpp/config.hpp
  @ONLY
)

set(GNC_CPP_CORE_SOURCES
  src/control/jaxa_attitude_controller.cpp
  src/control/jaxa_position_controller.cpp
  src/control/jaxa_thrust_allocator.cpp
  src/guidance/common/backup_trajectory.cpp
  src/guidance/common/corridor_builder.cpp
  src/guidance/dial_mpc/dial_mpc_solver.cpp
  src/guidance/gcopter_minco/gcopter_minco_solver.cpp
  src/guidance/minco/constraint_points.cpp
  src/guidance/minco/minco_planner.cpp
  src/guidance/minco/objective.cpp
  src/guidance/minco/penalties.cpp
  src/guidance/minco/time_allocation.cpp
  src/guidance/minco/wrench_envelope.cpp
  src/guidance/rebound/rebound.cpp
  src/guidance/search/local_a_star.cpp
  src/guidance/search/global_a_star.cpp
  src/mapping/occupancy_grid.cpp
  src/mapping/octomap_io.cpp
  src/perception/depth_renderer.cpp
  src/perception/mesh_voxels.cpp
)
set(GNC_PYBIND_SOURCES
  python/bindings.cpp
  python/gcopter_minco_bindings.cpp
  python/dial_mpc_bindings.cpp
)

if(ompl_FOUND)
  message(STATUS "OMPL found: enabling replan_rrt_star (OMPL RRT*) C++ bindings")
  list(APPEND GNC_CPP_CORE_SOURCES
    src/guidance/rrt_star/local_planner.cpp
    src/guidance/rrt_star/ompl_planner.cpp
  )
  list(APPEND GNC_PYBIND_SOURCES
    python/rrt_star_planner_bindings.cpp
  )
else()
  message(STATUS "OMPL not found: building without replan_rrt_star (run install_scripts/ompl_rrt.sh to enable)")
endif()

if(GNC_HAS_OSQP)
  message(STATUS "OSQP found: enabling scp_gusto, scvx, and ipc_mpc C++ bindings (${GNC_OSQP_TARGET})")
  list(APPEND GNC_CPP_CORE_SOURCES
    src/guidance/scp_gusto/scp_gusto_solver.cpp
    src/guidance/scvx/scvx_solver.cpp
    src/guidance/ipc_mpc/ipc_mpc_solver.cpp
  )
  list(APPEND GNC_PYBIND_SOURCES
    python/scp_gusto_bindings.cpp
    python/scvx_bindings.cpp
    python/ipc_mpc_bindings.cpp
  )
elseif(NOT GNC_ENABLE_OSQP STREQUAL "OFF")
  if(GNC_ENABLE_OSQP STREQUAL "ON")
    message(FATAL_ERROR "OSQP 0.6.x not found. Run: bash install_scripts/osqp.sh")
  else()
    message(STATUS "OSQP not found: building without OSQP-backed solvers (run install_scripts/osqp.sh to enable)")
  endif()
endif()

add_library(gnc_cpp_core STATIC ${GNC_CPP_CORE_SOURCES})
# pybind11モジュール（共有ライブラリ）にリンクするためPICが必要。LTOはpybind11_add_module
# と揃える（分割前は全TUがモジュール内でLTOされていた）
set_target_properties(gnc_cpp_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  INTERPROCEDURAL_OPTIMIZATION ON
)
target_include_directories(gnc_cpp_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIR}
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GCOPTER_INCLUDE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}/generated
    ${OCTOMAP_INCLUDE_DIRS}
)
target_link_libraries(gnc_cpp_core PRIVATE OpenMP::OpenMP_CXX ${OCTOMAP_LIBRARIES} tinyxml2::tinyxml2)
if(ompl_FOUND)
  target_include_directories(gnc_cpp_core PRIVATE ${OMPL_INCLUDE_DIRS})
  target_link_libraries(gnc_cpp_core PRIVATE ${OMPL_LIBRARIES})
endif()
if(GNC_HAS_OSQP)
  target_compile_definitions(gnc_cpp_core PRIVATE GNC_HAS_OSQP)
  if(GNC_OSQP_INCLUDE_DIR)
    target_include_directories(gnc_cpp_core PUBLIC ${GNC_OSQP_INCLUDE_DIR})
  endif()
  target_link_libraries(gnc_cpp_core PUBLIC ${GNC_OSQP_TARGET} ${CMAKE_DL_LIBS} m)
endif()

pybind11_add_module(sobits_intball2_gnc_cpp ${GNC_PYBIND_SOURCES})
target_include_directories(sobits_intball2_gnc_cpp PRIVATE ${GCOPTER_INCLUDE_DIR})
target_link_libraries(sobits_intball2_gnc_cpp PRIVATE gnc_cpp_core)
if(ompl_FOUND)
  target_compile_definitions(sobits_intball2_gnc_cpp PRIVATE GNC_HAS_OMPL)
endif()
if(GNC_HAS_OSQP)
  target_compile_definitions(sobits_intball2_gnc_cpp PRIVATE GNC_HAS_OSQP)
  target_link_libraries(sobits_intball2_gnc_cpp PRIVATE ${GNC_OSQP_TARGET})
endif()

ament_get_python_install_dir(PYTHON_INSTALL_DIR)
# ament_python_install_package()相当のPYTHONPATH環境フックを、コンパイル済み
# 拡張モジュール（.so）向けに手動登録する（同マクロはPythonパッケージ専用のため）
_ament_cmake_python_register_environment_hook()
install(TARGETS sobits_intball2_gnc_cpp
  DESTINATION ${PYTHON_INSTALL_DIR}
)

add_executable(virtual_camera_node src/perception/virtual_camera_node.cpp)
target_link_libraries(virtual_camera_node gnc_cpp_core)
ament_target_dependencies(virtual_camera_node
  rclcpp sensor_msgs gazebo_msgs geometry_msgs visualization_msgs tf2_ros ament_index_cpp)
install(TARGETS virtual_camera_node DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  file(GLOB_RECURSE _tp "${CMAKE_CURRENT_SOURCE_DIR}/third_party/*")
  set(AMENT_LINT_AUTO_FILE_EXCLUDE ${_tp})
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_rebound_penalties test/test_rebound_penalties.cpp)
  target_include_directories(test_rebound_penalties PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src ${GCOPTER_INCLUDE_DIR})
  target_link_libraries(test_rebound_penalties gnc_cpp_core)
  ament_add_gtest(test_jaxa_controller test/test_jaxa_controller.cpp)
  target_link_libraries(test_jaxa_controller gnc_cpp_core)
  ament_add_gtest(test_dial_mpc test/test_dial_mpc.cpp)
  target_link_libraries(test_dial_mpc gnc_cpp_core)
  ament_add_gtest(test_corridor_builder test/test_corridor_builder.cpp)
  target_link_libraries(test_corridor_builder gnc_cpp_core)
  ament_add_gtest(test_occupancy_grid_wall_gate test/test_occupancy_grid_wall_gate.cpp)
  target_link_libraries(test_occupancy_grid_wall_gate gnc_cpp_core)
  ament_add_gtest(test_occupancy_grid_multidepth test/test_occupancy_grid_multidepth.cpp)
  target_link_libraries(test_occupancy_grid_multidepth gnc_cpp_core)
  ament_add_gtest(test_backup_trajectory test/test_backup_trajectory.cpp)
  target_link_libraries(test_backup_trajectory gnc_cpp_core)
  if(GNC_HAS_OSQP)
    ament_add_gtest(test_ipc_mpc test/test_ipc_mpc.cpp)
    target_link_libraries(test_ipc_mpc gnc_cpp_core)
  endif()
endif()

ament_package()
