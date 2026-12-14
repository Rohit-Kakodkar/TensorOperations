#include "../cute_stand_in_source.hpp"

#include <TensorOperations/LabelTiles.hpp>
#include <TensorOperations/LevelGraph.hpp>
#include <TensorOperations/NodeHandle.hpp>

#include <Kokkos_Core.hpp>

#include <cstdint>

using namespace TensorOperations;
using ES = Kokkos::DefaultExecutionSpace;

#ifndef CUTE_SOURCE_NEG_CASE
#error "define CUTE_SOURCE_NEG_CASE"
#endif

namespace {

template <int TE>
using Map = LabelTiles<LabelTile<'e', TE>, LabelWhole<'k', 5>,
                       LabelWhole<'j', 5>, LabelWhole<'i', 5>>;
using Out = Kokkos::View<float****, Kokkos::LayoutRight, ES>;

template <int TE, typename Src, typename Policy = CutePolicyTag<>>
void stage_and_execute(const Src& src, Policy policy = {}) {
  auto g0 = make_level_graph<float, ES>(Map<TE>{});
  auto [g1, s] =
      g0.add(make_stage_node(make_source_node<'e', 'k', 'j', 'i'>(src)));
  g1.outputs(s).execute(policy, Out{});
}

using cute::_1;
using cute::_4;
using cute::_5;
using cute::_6;
template <int V>
using I = cute::Int<V>;

struct Twice {
  KOKKOS_FUNCTION float operator()(int, int, int, int, float v) const {
    return 2.0f * v;
  }
};

}  // namespace

int main() {
  float* p = nullptr;
#if CUTE_SOURCE_NEG_CASE == 0
  stage_and_execute<4>(stand_in::make_source(p, stand_in::nested_layout(2)));
#elif CUTE_SOURCE_NEG_CASE == 1
  (void)make_source_node<'e', 'k', 'j'>(
      stand_in::make_source(p, stand_in::nested_layout(2)));
#elif CUTE_SOURCE_NEG_CASE == 2
  // Static extent 6 along the LabelWhole label 'i', whose tile is 5.
  stage_and_execute<2>(stand_in::make_source(
      p, cute::make_layout(cute::make_shape(4, _5{}, _5{}, _6{}),
                           cute::make_stride(I<150>{}, I<30>{}, _6{}, _1{}))));
#elif CUTE_SOURCE_NEG_CASE == 3
  // TE 8 on a storage tile of 6.
  stage_and_execute<8>(stand_in::make_source(
      p, cute::make_layout(
             cute::make_shape(cute::make_shape(_6{}, 4), _5{}, _5{}, _5{}),
             cute::make_stride(cute::make_stride(_1{}, I<750>{}), I<150>{},
                               I<30>{}, _6{}))));
#elif CUTE_SOURCE_NEG_CASE == 4
  // A runtime storage tile.
  stage_and_execute<4>(stand_in::make_source(
      p, cute::make_layout(
             cute::make_shape(cute::make_shape(4, 2), _5{}, _5{}, _5{}),
             cute::make_stride(cute::make_stride(_1{}, I<500>{}), I<100>{},
                               I<20>{}, _4{}))));
#elif CUTE_SOURCE_NEG_CASE == 5
  // A tiled mode nested three levels deep.
  stage_and_execute<4>(stand_in::make_source(
      p,
      cute::make_layout(
          cute::make_shape(
              cute::make_shape(_4{}, cute::make_shape(cute::_2{}, 2)), _5{},
              _5{}, _5{}),
          cute::make_stride(
              cute::make_stride(_1{}, cute::make_stride(I<500>{}, I<1000>{})),
              I<100>{}, I<20>{}, _4{}))));
#elif CUTE_SOURCE_NEG_CASE == 6
  const auto src = stand_in::make_source(p, stand_in::nested_layout(2));
  (void)make_contraction_node<'e', 'k', 'j', 'x', 'y', 'q'>(
      make_source_node<'e', 'k', 'j', 'p'>(src),
      make_source_node<'p', 'x', 'y', 'q'>(src));
#elif CUTE_SOURCE_NEG_CASE == 7
  (void)make_combine_node<'e', 'k', 'j', 'i'>(
      make_source_node<'e', 'k', 'j', 'i'>(
          stand_in::make_source(p, stand_in::nested_layout(2))),
      Twice{});
#elif CUTE_SOURCE_NEG_CASE == 8
  // DefaultTV with a runtime element stride.
  stage_and_execute<2>(
      stand_in::make_source(p, stand_in::right_layout_runtime_stride(4)));
#elif CUTE_SOURCE_NEG_CASE == 9
  stage_and_execute<4>(stand_in::make_source(p, stand_in::nested_layout(2)),
                       TeamPolicyTag<ES>{});
#else
#error "CUTE_SOURCE_NEG_CASE out of range"
#endif
  return 0;
}
