#pragma once

// A stand-in for SPECFEM++'s layout::View in TensorOperations tests. Its
// to_cute() returns the export the CuTe backend reads. The tests never
// include SPECFEM++ headers; this follows the contract's leaf types instead.

#include <cute/tensor.hpp>

#include <cstdint>
#include <utility>

namespace stand_in {

template <typename Tensor, typename Interval>
struct Export {
  Tensor   tensor{};
  Interval begin{};
  Interval end{};
};

using Box4 = cute::tuple<int, int, int, int>;

// Points at T storage through a CuTe layout. The box is [begin, end) in every
// top-level mode, in first-leaf-fastest coordinates.
template <typename T, typename Layout>
struct Source {
  T*     data = nullptr;
  Layout layout{};
  Box4   begin{};
  Box4   end{};

  auto to_cute() const {
    const auto tensor = cute::make_tensor(cute::make_gmem_ptr(data), layout);
    return Export<std::remove_cv_t<decltype(tensor)>, Box4>{tensor, begin, end};
  }
};

template <typename Layout>
Box4 full_end(const Layout& l) {
  return {
      static_cast<int>(cute::size<0>(l)), static_cast<int>(cute::size<1>(l)),
      static_cast<int>(cute::size<2>(l)), static_cast<int>(cute::size<3>(l))};
}

template <typename T, typename Layout>
Source<T, Layout> make_source(T* data, const Layout& l) {
  return {data, l, Box4{0, 0, 0, 0}, full_end(l)};
}

using _1   = cute::_1;
using _4   = cute::_4;
using _5   = cute::_5;
using _20  = cute::Int<20>;
using _25  = cute::Int<25>;
using _100 = cute::Int<100>;
using _125 = cute::Int<125>;
using _500 = cute::Int<500>;

// Layout ((_4, n), _5, _5, _5) : ((_1, _500), _100, _20, _4) stores elements in
// tiles of four, with i fastest after e within a tile. Element (e, k, j, i)
// sits at e % 4 + (e / 4) * 500 + k * 100 + j * 20 + i * 4.
inline auto nested_layout(int n) {
  return cute::make_layout(
      cute::make_shape(cute::make_shape(_4{}, n), _5{}, _5{}, _5{}),
      cute::make_stride(cute::make_stride(_1{}, _500{}), _100{}, _20{}, _4{}));
}
using NestedLayout = decltype(nested_layout(0));

inline int nested_offset(int e, int k, int j, int i) {
  return e % 4 + (e / 4) * 500 + k * 100 + j * 20 + i * 4;
}

// (n, _5, _5, _5) : (_125, _25, _5, _1), the layout of a LayoutRight view.
inline auto right_layout(int n) {
  return cute::make_layout(cute::make_shape(n, _5{}, _5{}, _5{}),
                           cute::make_stride(_125{}, _25{}, cute::_5{}, _1{}));
}
using RightLayout = decltype(right_layout(0));

// The same with a runtime int64_t element stride, as a producer exports a
// stride it does not know at compile time.
inline auto right_layout_runtime_stride(int n) {
  return cute::make_layout(
      cute::make_shape(n, _5{}, _5{}, _5{}),
      cute::make_stride(std::int64_t{125}, _25{}, cute::_5{}, _1{}));
}
using RightRuntimeStrideLayout = decltype(right_layout_runtime_stride(0));

// (n, _3, _5, _7) : (_105, _35, _7, _1), a LayoutRight layout whose modes all
// have different extents.
inline auto distinct_layout(int n) {
  return cute::make_layout(
      cute::make_shape(n, cute::_3{}, _5{}, cute::_7{}),
      cute::make_stride(cute::Int<105>{}, cute::Int<35>{}, cute::_7{}, _1{}));
}

}  // namespace stand_in
