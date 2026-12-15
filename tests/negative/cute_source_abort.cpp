#include "../cute_stand_in_source.hpp"

#include <TensorOperations/LevelGraph.hpp>
#include <TensorOperations/NodeHandle.hpp>

#include <Kokkos_Core.hpp>

#include <cstdio>
#include <cstdlib>

#include <sys/wait.h>
#include <unistd.h>

using namespace TensorOperations;

#ifndef CUTE_SOURCE_ABORT_CASE
#error "define CUTE_SOURCE_ABORT_CASE"
#endif

namespace {

using ES  = Kokkos::Cuda;
using Out = Kokkos::View<float****, Kokkos::LayoutRight, ES>;
template <int TE>
using Map = LabelTiles<LabelTile<'e', TE>, LabelWhole<'k', 5>,
                       LabelWhole<'j', 5>, LabelWhole<'i', 5>>;

template <int TE, typename Src>
void run_graph(const Src& src, int nspec) {
  Kokkos::View<float*, ES> buffer("buffer", 4096);
  auto                     s = src;
  s.data                     = buffer.data();
  Out  out("out", nspec, 5, 5, 5);
  auto g0 = make_level_graph<float, ES>(Map<TE>{});
  auto [g1, st] =
      g0.add(make_stage_node(make_source_node<'e', 'k', 'j', 'i'>(s)));
  g1.outputs(st).execute(CutePolicyTag<>{}, out);
  Kokkos::fence();
  std::printf("executed without aborting\n");
}

void run() {
#if CUTE_SOURCE_ABORT_CASE == 8
  // The LabelWhole label 'i' has tile 5, and this source has 6 along it.
  const auto layout =
      cute::make_layout(cute::make_shape(4, cute::_5{}, cute::_5{}, 6),
                        cute::make_stride(cute::Int<150>{}, cute::Int<30>{},
                                          cute::Int<6>{}, cute::_1{}));
  run_graph<2>(stand_in::make_source(static_cast<float*>(nullptr), layout), 4);
#elif CUTE_SOURCE_ABORT_CASE == 9
  // A valid box [1, 8) along e. A partial box needs masking.
  auto src                = stand_in::make_source(static_cast<float*>(nullptr),
                                                  stand_in::nested_layout(2));
  cute::get<0>(src.begin) = 1;
  run_graph<4>(src, 8);
#elif CUTE_SOURCE_ABORT_CASE == 10
  // TE 8 spans two storage tiles of 4, and there are 3 storage tiles.
  run_graph<8>(stand_in::make_source(static_cast<float*>(nullptr),
                                     stand_in::nested_layout(3)),
               12);
#else
#error "CUTE_SOURCE_ABORT_CASE must be 8, 9 or 10"
#endif
}

}  // namespace

int main(int argc, char** argv) {
  const pid_t pid = fork();
  if (pid == 0) {
    Kokkos::initialize(argc, argv);
    run();
    Kokkos::finalize();
    std::fflush(stdout);
    std::_Exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  std::printf(WIFSIGNALED(status) ? "child aborted\n" : "child exited\n");
  return 0;
}
