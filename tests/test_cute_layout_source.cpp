#include "cute_stand_in_source.hpp"

#include <TensorOperations/LevelGraph.hpp>
#include <TensorOperations/NodeHandle.hpp>

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

using namespace TensorOperations;

// A static stride past INT_MAX is a 64-bit cute::C. The function is only
// declared, because the type is what is tested. Outside the unnamed namespace
// so the declaration is not an unused internal function.
using BigStride = cute::C<std::int64_t{3'000'000'000}>;
using BigLayout =
    cute::Layout<cute::Shape<int, cute::_5, cute::_5, cute::_5>,
                 cute::Stride<BigStride, cute::Int<25>, cute::_5, cute::_1>>;
struct BigStrideSource {
  stand_in::Export<
      decltype(cute::make_tensor(cute::make_gmem_ptr(std::declval<float*>()),
                                 std::declval<BigLayout>())),
      stand_in::Box4>
  to_cute() const;
};

namespace {

using ES = Kokkos::Cuda;

using NestedSrc = stand_in::Source<float, stand_in::NestedLayout>;
static_assert(CuteSource<NestedSrc>);
static_assert(CuteSource<stand_in::Source<int, stand_in::RightLayout>>);
static_assert(!CuteSource<Kokkos::View<float****, ES>>);
static_assert(!CuteSource<float*>);

static_assert(BigStride::value > INT_MAX);
static_assert(CuteSource<BigStrideSource>);

using KJI = std::integer_sequence<int32_t, 'e', 'k', 'j', 'i'>;
using NestedSrcNode =
    decltype(make_source_node<'e', 'k', 'j', 'i'>(std::declval<NestedSrc>()));
static_assert(
    std::is_same_v<NestedSrcNode, NodeHandle<SourceTag, NestedSrc, KJI>>);
static_assert(NestedSrcNode::Rank == 4);
static_assert(std::is_same_v<NestedSrcNode::value_type, float>);
static_assert(std::is_same_v<NestedSrcNode::modes_seq, KJI>);
static_assert(
    std::is_same_v<NestedSrcNode::exec_space, Kokkos::DefaultExecutionSpace>);
using ConstIntSrc = stand_in::Source<const int, stand_in::RightLayout>;
static_assert(std::is_same_v<decltype(make_source_node<'e', 'k', 'j', 'i'>(
                                 std::declval<ConstIntSrc>()))::value_type,
                             int>);
static_assert(decltype(make_source_node<'e', 'k', 'j', 'i'>(
                  std::declval<BigStrideSource>()))::Rank == 4);

constexpr int N = 5;

template <int TE>
using Map = LabelTiles<LabelTile<'e', TE>, LabelWhole<'k', N>,
                       LabelWhole<'j', N>, LabelWhole<'i', N>>;

using ViewR  = Kokkos::View<float****, Kokkos::LayoutRight, ES>;
using HostV4 = Kokkos::View<float****, Kokkos::LayoutRight, Kokkos::HostSpace>;
using Buffer = Kokkos::View<float*, ES>;

// One thread per (i, j, k) point, TE values per thread along e.
template <int TE>
using PointTV = cute::Layout<
    cute::Shape<cute::Shape<cute::_5, cute::_5, cute::_5>, cute::Int<TE>>,
    cute::Stride<
        cute::Stride<cute::Int<25 * TE>, cute::Int<5 * TE>, cute::Int<TE>>,
        cute::_1>>;

// Distinct and exact in float for the extents used here.
float value_at(int e, int k, int j, int i) {
  return 1000.0f * e + 100.0f * k + 10.0f * j + i + 0.25f;
}

// A device buffer holding value_at(e, k, j, i) at offset(e, k, j, i).
template <typename Offset>
Buffer fill_buffer(int size, int nspec, Offset offset) {
  Buffer b("buffer", size);
  auto   h = Kokkos::create_mirror_view(b);
  for (int x = 0; x < size; ++x) h(x) = -1.0f;
  for (int e = 0; e < nspec; ++e)
    for (int k = 0; k < N; ++k)
      for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i)
          h(offset(e, k, j, i)) = value_at(e, k, j, i);
  Kokkos::deep_copy(b, h);
  return b;
}

ViewR right_view(int nspec) {
  ViewR v("right", nspec, N, N, N);
  auto  h = Kokkos::create_mirror_view(v);
  for (int e = 0; e < nspec; ++e)
    for (int k = 0; k < N; ++k)
      for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) h(e, k, j, i) = value_at(e, k, j, i);
  Kokkos::deep_copy(v, h);
  return v;
}

template <typename Input, typename TV>
auto stage(const Input& input, TV tv) {
  if constexpr (std::is_same_v<TV, DefaultTV>)
    return make_stage_node(input);
  else
    return make_stage_node(input, tv);
}

// A one-level graph that stages the input and writes it out.
template <int TE, typename TV, typename Input>
ViewR copy_through_graph(const Input& input, int nspec, int* league = nullptr) {
  ViewR out("out", nspec, N, N, N);
  Kokkos::deep_copy(out, -7.0f);
  auto g0      = make_level_graph<float, ES>(Map<TE>{});
  auto [g1, s] = g0.add(stage(input, TV{}));
  const int l  = g1.outputs(s).execute(CutePolicyTag<>{}, out);
  Kokkos::fence();
  if (league) *league = l;
  return out;
}

template <int TE, typename TV, typename Src>
ViewR source_graph(const Src& src, int nspec) {
  return copy_through_graph<TE, TV>(make_source_node<'e', 'k', 'j', 'i'>(src),
                                    nspec);
}

template <int TE, typename TV>
ViewR right_graph(int nspec) {
  return copy_through_graph<TE, TV>(
      make_input_node(make_handle<'e', 'k', 'j', 'i'>(right_view(nspec))),
      nspec);
}

int mismatches(const ViewR& a, const ViewR& b) {
  auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
  auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, b);
  int  n  = 0;
  for (std::size_t x = 0; x < ha.span(); ++x)
    if (ha.data()[x] != hb.data()[x]) ++n;
  return n;
}

int wrong_values(const ViewR& a) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a);
  int  n = 0;
  for (int e = 0; e < static_cast<int>(h.extent(0)); ++e)
    for (int k = 0; k < N; ++k)
      for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i)
          if (h(e, k, j, i) != value_at(e, k, j, i)) ++n;
  return n;
}

template <int TE, typename TV>
void expect_nested_matches_layout_right() {
  constexpr int n     = 6;
  constexpr int nspec = 4 * n;
  const Buffer  b     = fill_buffer(500 * n, nspec, stand_in::nested_offset);
  const auto  src = stand_in::make_source(b.data(), stand_in::nested_layout(n));
  const ViewR got = source_graph<TE, TV>(src, nspec);
  const ViewR want = right_graph<TE, TV>(nspec);
  EXPECT_EQ(wrong_values(got), 0);
  EXPECT_EQ(mismatches(got, want), 0);
}

// The offset each thread of a DefaultTV stage reads first, in the first tile
// of a nested source. The thread layout the graph builds for the stage is
// applied to a host tensor whose elements are their own offsets.
template <int TE>
std::vector<long long> default_tv_first_offsets() {
  constexpr int n = 2;
  using Src       = stand_in::Source<float, stand_in::NestedLayout>;
  using Raw       = decltype(make_stage_node(
      make_source_node<'e', 'k', 'j', 'i'>(std::declval<Src>())));
  using Tiled     = typename Impl::lg_resolve_member<Map<TE>, Raw>::type;
  using Resolved  = typename Impl::lg_cute_resolve_member<Tiled>::type;
  using Stage     = Impl::lg_cute_stage<Resolved, 128>;
  std::vector<long long> offset(500 * n);
  for (std::size_t x = 0; x < offset.size(); ++x)
    offset[x] = static_cast<long long>(x);
  const auto t = cute::make_tensor(offset.data(), stand_in::nested_layout(n));
  const auto tile = cute::local_tile(t, typename Stage::tile_shape{},
                                     cute::make_coord(0, 0, 0, 0));
  using Thr       = typename Stage::thr_layout;
  std::vector<long long> first;
  for (int thr = 0; thr < static_cast<int>(cute::size(Thr{})); ++thr)
    first.push_back(cute::local_partition(tile, Thr{}, thr)(0));
  return first;
}

struct Mul {
  template <typename T>
  KOKKOS_FUNCTION T operator()(int, int, int, int, T a, T b) const {
    return a * b;
  }
};

constexpr int kNGlob = 211;

int iglob_at(int e, int k, int j, int i) {
  return (e * 125 + k * 25 + j * 5 + i) * 7 % kNGlob;
}

// An index node and a register node built from sources feed a gather, a
// combine and a scatter-add through the index slot.
template <typename T>
void expect_register_index_gather_scatter() {
  constexpr int TE    = 4;
  constexpr int n     = 2;
  constexpr int nspec = 4 * n;
  using Global        = Kokkos::View<T*, ES>;

  Kokkos::View<int*, ES> idx("idx", 500 * n);
  Kokkos::View<T*, ES>   metric("metric", 500 * n);
  Global                 u("u", kNGlob), acc("acc", kNGlob);
  auto                   hi = Kokkos::create_mirror_view(idx);
  auto                   hm = Kokkos::create_mirror_view(metric);
  auto                   hu = Kokkos::create_mirror_view(u);
  for (int e = 0; e < nspec; ++e)
    for (int k = 0; k < N; ++k)
      for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
          const int o = stand_in::nested_offset(e, k, j, i);
          hi(o)       = iglob_at(e, k, j, i);
          hm(o)       = T(0.5) + T(0.001) * (e * 125 + k * 25 + j * 5 + i);
        }
  for (int g = 0; g < kNGlob; ++g) hu(g) = T(1) + T(0.01) * g;
  Kokkos::deep_copy(idx, hi);
  Kokkos::deep_copy(metric, hm);
  Kokkos::deep_copy(u, hu);

  const auto idx_src =
      stand_in::make_source(idx.data(), stand_in::nested_layout(n));
  const auto metric_src =
      stand_in::make_source(metric.data(), stand_in::nested_layout(n));

  auto g0 = make_level_graph<T, ES>(Map<TE>{});
  auto [g1, ig, rm] =
      g0.add(make_index_node<'e', 'k', 'j', 'i'>(idx_src, PointTV<TE>{}),
             make_register_node<'e', 'k', 'j', 'i'>(metric_src, PointTV<TE>{}));
  auto [g2, gu] = g1.add(make_gather_node<'e', 'k', 'j', 'i'>(ig, u));
  auto [g3, p]  = g2.add(make_combine_node<'e', 'k', 'j', 'i'>(gu, rm, Mul{}));
  using Levels =
      std::remove_cvref_t<decltype(Impl::lg_cute_resolve_sources(g3.levels))>;
  using Plan = Impl::lg_cute_combine_plan<Levels, 2, 0,
                                          Impl::lg_cute_num_threads_v<Levels>>;
  static_assert(
      Plan::template in_register<0>() && Plan::template in_register<1>(),
      "the gather and the register node reach the combine in "
      "registers");
  auto g4 = g3.add(make_scatter_add_node<'e', 'k', 'j', 'i'>(ig, acc, p));
  EXPECT_EQ(g4.outputs().execute(CutePolicyTag<>{}), nspec / TE);
  Kokkos::fence();

  std::vector<double> want(kNGlob, 0.0);
  for (int e = 0; e < nspec; ++e)
    for (int k = 0; k < N; ++k)
      for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
          const int o = stand_in::nested_offset(e, k, j, i);
          want[iglob_at(e, k, j, i)] +=
              static_cast<double>(hu(hi(o))) * static_cast<double>(hm(o));
        }
  auto got = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, acc);
  const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
  for (int g = 0; g < kNGlob; ++g)
    EXPECT_NEAR(static_cast<double>(got(g)), want[g], tol * std::abs(want[g]))
        << "global point " << g;
}

}  // namespace

TEST(LayoutSource, NestedMatchesLayoutRightTE4) {
  expect_nested_matches_layout_right<4, PointTV<4>>();
}

TEST(LayoutSource, NestedMatchesLayoutRightTE2) {
  expect_nested_matches_layout_right<2, PointTV<2>>();
}

TEST(LayoutSource, NestedMatchesLayoutRightTE8) {
  expect_nested_matches_layout_right<8, PointTV<8>>();
}

// A layout-right shaped source with an odd element count. The last tile is
// clipped, as for a LayoutRight view.
TEST(LayoutSource, FlatClippedTile) {
  constexpr int nspec = 7;
  const Buffer  b     = fill_buffer(
      125 * nspec, nspec,
      [](int e, int k, int j, int i) { return 125 * e + 25 * k + 5 * j + i; });
  const auto src =
      stand_in::make_source(b.data(), stand_in::right_layout(nspec));
  int        league = 0;
  const auto got    = copy_through_graph<2, DefaultTV>(
      make_source_node<'e', 'k', 'j', 'i'>(src), nspec, &league);
  EXPECT_EQ(league, 4);
  EXPECT_EQ(wrong_values(got), 0);
  EXPECT_EQ(mismatches(got, right_graph<2, DefaultTV>(nspec)), 0);
}

// A static element extent that TE does not divide also takes the clipped
// path.
TEST(LayoutSource, FlatStaticExtentClippedTile) {
  constexpr int nspec = 7;
  const Buffer  b     = fill_buffer(
      125 * nspec, nspec,
      [](int e, int k, int j, int i) { return 125 * e + 25 * k + 5 * j + i; });
  const auto layout = cute::make_layout(
      cute::make_shape(cute::_7{}, cute::_5{}, cute::_5{}, cute::_5{}),
      cute::make_stride(cute::Int<125>{}, cute::Int<25>{}, cute::_5{},
                        cute::_1{}));
  int        league = 0;
  const auto got    = copy_through_graph<2, DefaultTV>(
      make_source_node<'e', 'k', 'j', 'i'>(
          stand_in::make_source(b.data(), layout)),
      nspec, &league);
  EXPECT_EQ(league, 4);
  EXPECT_EQ(wrong_values(got), 0);
}

// DefaultTV orders a source's modes by first-leaf stride: e, i, j, k for the
// nested layout. At TE 4 consecutive threads read consecutive offsets.
TEST(LayoutSource, DefaultTVOrder) {
  static_assert(
      std::is_same_v<Impl::lg_cute_source_order_t<
                         decltype(std::declval<NestedSrc>().to_cute().tensor)>,
                     std::integer_sequence<int, 0, 3, 2, 1>>);
  const auto te4 = default_tv_first_offsets<4>();
  ASSERT_EQ(te4.size(), 100u);
  for (int t = 0; t < 100; ++t) EXPECT_EQ(te4[t], t) << "thread " << t;

  const auto te2 = default_tv_first_offsets<2>();
  ASSERT_EQ(te2.size(), 50u);
  const long long want2[] = {0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21};
  for (int t = 0; t < 12; ++t) EXPECT_EQ(te2[t], want2[t]) << "thread " << t;

  expect_nested_matches_layout_right<4, DefaultTV>();
  expect_nested_matches_layout_right<2, DefaultTV>();
}

// A runtime int64_t element stride, read through an explicit layout.
TEST(LayoutSource, RuntimeInt64Stride) {
  constexpr int nspec = 6;
  const Buffer  b     = fill_buffer(
      125 * nspec, nspec,
      [](int e, int k, int j, int i) { return 125 * e + 25 * k + 5 * j + i; });
  const auto src = stand_in::make_source(
      b.data(), stand_in::right_layout_runtime_stride(nspec));
  static_assert(std::is_same_v<std::remove_cvref_t<decltype(cute::get<0>(
                                   src.to_cute().tensor.layout().stride()))>,
                               std::int64_t>);
  const auto got = source_graph<2, PointTV<2>>(src, nspec);
  EXPECT_EQ(wrong_values(got), 0);
  EXPECT_EQ(mismatches(got, right_graph<2, PointTV<2>>(nspec)), 0);
}

// An empty export: null pointer, zero runtime leaves, [0, 0) in every mode.
TEST(LayoutSource, EmptyReturnsZero) {
  const stand_in::Source<float, stand_in::NestedLayout> empty{
      nullptr, stand_in::nested_layout(0), stand_in::Box4{0, 0, 0, 0},
      stand_in::Box4{0, 0, 0, 0}};
  ViewR out("out", 4, N, N, N);
  Kokkos::deep_copy(out, -7.0f);
  auto g0      = make_level_graph<float, ES>(Map<4>{});
  auto [g1, s] = g0.add(make_stage_node(
      make_source_node<'e', 'k', 'j', 'i'>(empty), PointTV<4>{}));
  EXPECT_EQ(g1.outputs(s).execute(CutePolicyTag<>{}, out), 0);
  Kokkos::fence();
  auto h       = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
  int  touched = 0;
  for (std::size_t x = 0; x < h.span(); ++x)
    if (h.data()[x] != -7.0f) ++touched;
  EXPECT_EQ(touched, 0);
}

TEST(LayoutSource, RegisterIndexGatherScatterFloat) {
  expect_register_index_gather_scatter<float>();
}

TEST(LayoutSource, RegisterIndexGatherScatterDouble) {
  expect_register_index_gather_scatter<double>();
}

TEST(LayoutSource, NodeShapeIsTheTopLevelModeSizes) {
  const auto nested =
      make_source_node<'e', 'k', 'j', 'i'>(stand_in::make_source(
          static_cast<float*>(nullptr), stand_in::nested_layout(3)));
  const auto ns = nested.shape();
  EXPECT_EQ(ns[0], 12);
  EXPECT_EQ(ns[1], 5);
  EXPECT_EQ(ns[2], 5);
  EXPECT_EQ(ns[3], 5);
  EXPECT_EQ(nested.source().data, nullptr);

  const auto distinct =
      make_source_node<'e', 'k', 'j', 'i'>(stand_in::make_source(
          static_cast<float*>(nullptr), stand_in::distinct_layout(2)));
  const auto ds = distinct.shape();
  EXPECT_EQ(ds[0], 2);
  EXPECT_EQ(ds[1], 3);
  EXPECT_EQ(ds[2], 5);
  EXPECT_EQ(ds[3], 7);
}

// Modes of different extents keep their order from source to output.
TEST(LayoutSource, DistinctExtentsMatchLayoutRight) {
  constexpr int nspec = 5;
  using DMap          = LabelTiles<LabelTile<'e', 2>, LabelWhole<'k', 3>,
                                   LabelWhole<'j', 5>, LabelWhole<'i', 7>>;
  using V             = Kokkos::View<float****, Kokkos::LayoutRight, ES>;
  Buffer b("buffer", 105 * nspec);
  V      view("view", nspec, 3, 5, 7);
  auto   hb = Kokkos::create_mirror_view(b);
  auto   hv = Kokkos::create_mirror_view(view);
  for (int e = 0; e < nspec; ++e)
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 5; ++j)
        for (int i = 0; i < 7; ++i) {
          hv(e, k, j, i)                   = value_at(e, k, j, i);
          hb(105 * e + 35 * k + 7 * j + i) = value_at(e, k, j, i);
        }
  Kokkos::deep_copy(b, hb);
  Kokkos::deep_copy(view, hv);

  auto run = [&](const auto& input) {
    V    out("out", nspec, 3, 5, 7);
    auto g0      = make_level_graph<float, ES>(DMap{});
    auto [g1, s] = g0.add(make_stage_node(input));
    g1.outputs(s).execute(CutePolicyTag<>{}, out);
    Kokkos::fence();
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, out);
  };
  const auto got  = run(make_source_node<'e', 'k', 'j', 'i'>(
      stand_in::make_source(b.data(), stand_in::distinct_layout(nspec))));
  const auto want = run(make_input_node(make_handle<'e', 'k', 'j', 'i'>(view)));
  int        wrong = 0, differ = 0;
  for (int e = 0; e < nspec; ++e)
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 5; ++j)
        for (int i = 0; i < 7; ++i) {
          if (got(e, k, j, i) != value_at(e, k, j, i)) ++wrong;
          if (got(e, k, j, i) != want(e, k, j, i)) ++differ;
        }
  EXPECT_EQ(wrong, 0);
  EXPECT_EQ(differ, 0);
}

int main(int argc, char* argv[]) {
  ::testing::InitGoogleTest(&argc, argv);
  Kokkos::initialize(argc, argv);
  int result = RUN_ALL_TESTS();
  Kokkos::finalize();
  return result;
}
