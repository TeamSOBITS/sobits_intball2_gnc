#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <Eigen/Dense>

#include <stdexcept>
#include <string>

namespace sobits_intball2_gnc::python_bindings
{

// Avoid pybind11/eigen.h: pybind11 2.9's Eigen casters segfault with NumPy 2.x, and
// build outputs with explicit strides (see fromMatrix).
using ArrayIn = pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast>;

template <typename Mat>
Mat toEigenMatrix(const ArrayIn& arr, const char* name, pybind11::ssize_t expected_rows = -1,
                  pybind11::ssize_t expected_cols = -1)
{
  if (arr.ndim() != 2)
  {
    throw std::invalid_argument(std::string(name) + " must be a 2D array");
  }
  const pybind11::ssize_t rows = arr.shape(0);
  const pybind11::ssize_t cols = arr.shape(1);
  if (expected_rows >= 0 && rows != expected_rows)
  {
    throw std::invalid_argument(std::string(name) + " must have " +
                                std::to_string(expected_rows) + " rows");
  }
  if (expected_cols >= 0 && cols != expected_cols)
  {
    throw std::invalid_argument(std::string(name) + " must have " +
                                std::to_string(expected_cols) + " columns");
  }
  Mat mat(rows, cols);
  if (rows > 0 && cols > 0)
  {
    const double* ptr = arr.data();
    for (pybind11::ssize_t r = 0; r < rows; ++r)
    {
      for (pybind11::ssize_t c = 0; c < cols; ++c)
      {
        mat(r, c) = ptr[r * cols + c];
      }
    }
  }
  return mat;
}

inline Eigen::VectorXd toEigenVectorXd(const ArrayIn& arr, const char* name,
                                       pybind11::ssize_t expected_size = -1)
{
  pybind11::ssize_t n = 0;
  if (arr.ndim() == 1)
  {
    n = arr.shape(0);
  }
  else if (arr.ndim() == 2 && (arr.shape(0) == 1 || arr.shape(1) == 1))
  {
    n = arr.size();
  }
  else
  {
    throw std::invalid_argument(std::string(name) + " must be a 1D vector");
  }
  if (expected_size >= 0 && n != expected_size)
  {
    throw std::invalid_argument(std::string(name) + " must have length " +
                                std::to_string(expected_size));
  }
  Eigen::VectorXd vec(n);
  if (n > 0)
  {
    const double* ptr = arr.data();
    for (pybind11::ssize_t i = 0; i < n; ++i)
    {
      vec(i) = ptr[i];
    }
  }
  return vec;
}

inline Eigen::Vector3d toEigenVector3d(const ArrayIn& arr, const char* name)
{
  const Eigen::VectorXd v = toEigenVectorXd(arr, name, 3);
  return Eigen::Vector3d(v(0), v(1), v(2));
}

template <typename Derived>
pybind11::array_t<double> fromMatrix(const Eigen::MatrixBase<Derived>& mat)
{
  const pybind11::ssize_t rows = static_cast<pybind11::ssize_t>(mat.rows());
  const pybind11::ssize_t cols = static_cast<pybind11::ssize_t>(mat.cols());
  // Explicit strides: pybind11 2.9 reads a NumPy 2 descr's itemsize as 0.
  pybind11::array_t<double> out(
      {rows, cols},
      {static_cast<pybind11::ssize_t>(cols * sizeof(double)),
       static_cast<pybind11::ssize_t>(sizeof(double))});
  if (rows > 0 && cols > 0)
  {
    auto view = out.mutable_unchecked<2>();
    for (pybind11::ssize_t r = 0; r < rows; ++r)
    {
      for (pybind11::ssize_t c = 0; c < cols; ++c)
      {
        view(r, c) = mat(r, c);
      }
    }
  }
  return out;
}

template <typename Derived>
pybind11::array_t<double> fromVector(const Eigen::MatrixBase<Derived>& vec)
{
  const pybind11::ssize_t n = static_cast<pybind11::ssize_t>(vec.size());
  pybind11::array_t<double> out({n}, {static_cast<pybind11::ssize_t>(sizeof(double))});
  if (n > 0)
  {
    double* dst = out.mutable_data();
    for (pybind11::ssize_t i = 0; i < n; ++i)
    {
      dst[i] = vec(i);
    }
  }
  return out;
}

}  // namespace sobits_intball2_gnc::python_bindings
