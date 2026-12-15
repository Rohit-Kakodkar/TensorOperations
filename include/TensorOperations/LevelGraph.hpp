#pragma once
#include <TensorOperations/LevelGraph/Team.hpp>
#if defined(TENSOR_OPS_ENABLE_CUTE)
#include <TensorOperations/LevelGraph/Cute.hpp>
#endif

#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace TensorOperations {

namespace Impl {

template <typename LT, typename Member>
constexpr bool lg_contracted_labels_whole() {
  if constexpr (!has_node_tag_v<ContractionTag, Member>) {
    return true;
  } else {
    constexpr auto a = seq_to_array(typename Member::node_a_type::modes_seq{});
    constexpr auto c = seq_to_array(typename Member::modes_seq{});
    for (std::size_t i = 0; i < a.size(); ++i)
      if (!arr_contains(c, a[i]) && label_gridded_of<LT>(a[i])) return false;
    return true;
  }
}

}  // namespace Impl

/**
 * @brief A graph plus the slots chosen as outputs, ready to launch.
 *
 * Get one from LevelGraph::outputs(). `execute` runs the graph on the Team
 * policy; see the how-to guide `howto/contract-with-a-level-graph` for a
 * complete program.
 */
template <typename Graph, std::size_t... Roots>
struct LevelOutputs {
  Graph graph;
  int   team = -1;

  /**
   * @brief Fixes the number of threads per team.
   *
   * Without this call, or with `n <= 0`, the launch passes `Kokkos::AUTO`.
   * @return A new `LevelOutputs`; this one is unchanged, so chain the call
   * before `execute`.
   */
  LevelOutputs team_size(int n) const { return {graph, n}; }

  using roots_seq = std::index_sequence<Roots...>;

  // Pooled (what the launch requests) against un-pooled. The ratio of the two
  // is what liveness bought, and both are printable before anything runs.
  std::size_t scratch_bytes() const {
    return graph.template scratch_bytes<roots_seq>();
  }
  std::size_t slot_bytes() const { return graph.slot_bytes(); }

  int scratch_level() const {
    return Impl::team_scratch_level<typename Graph::exec_space>(
        scratch_bytes());
  }

  static constexpr std::size_t num_pools =
      Impl::lg_pool_count_v<typename Graph::levels_type, roots_seq>;

  /**
   * @brief Runs the graph on the Team policy and writes each output slot into
   * its view.
   *
   * @param[in] tag `TeamPolicyTag<ES>{}`; `ES` must be the execution space the
   * graph was made with.
   * @param[out] views One view per output slot, in the order the slots were
   * passed to `outputs`. A view's axes follow the labels that were passed to
   * `make_contraction_node` (or the stage's own labels), in that order, with
   * the extents of the full tensor. All views must have the same type.
   * @return The league size: the number of teams launched, one per tile of the
   * blocked labels.
   * @pre Every extent of a `LabelTile` label is a multiple of its tile, and
   * every `LabelWhole` extent equals its tile. The Team path has no remainder
   * path, so a partial tile gives wrong values. Only a `LabelWhole` axis longer
   * than its tile is always caught (the launch aborts); other violations are
   * caught at most by a Debug-build assertion.
   * @pre The inputs and the output views are accessible from `ES` and stay
   * alive until the kernel has finished. The graph and the launch hold view
   * handles, not copies of the elements.
   * @par Constraints
   * `static_assert` rejects a view count different from the output count,
   * output views of different types, a tag for a different execution space,
   * and a map with no `LabelTile` label that a node carries.
   * @note One team runs every level for its own tile; teams are not
   * synchronized between levels. See `explanation/level-graphs`.
   * @warning The launch is asynchronous. Call `Kokkos::fence()` before the host
   * reads a view or releases storage the kernel uses.
   * @see LevelGraph::add(), make_level_graph()
   */
  template <typename ES, TensorLike... Ts>
  int execute(const TeamPolicyTag<ES>& tag, const Ts&... views) const {
    return graph.template launch<Roots...>(tag, team, views...);
  }

#if defined(TENSOR_OPS_ENABLE_CUTE)
  static constexpr int cute_num_threads() { return Graph::cute_num_threads(); }

  std::size_t cute_smem_bytes() const { return graph.cute_smem_bytes(); }
  std::size_t cute_unpooled_smem_bytes() const {
    return graph.cute_unpooled_smem_bytes();
  }

  template <typename ES, TensorLike... Ts>
  int execute(const CutePolicyTag<ES>& tag, const Ts&... views) const {
    return graph.template launch<Roots...>(tag, team, views...);
  }
#endif
};

template <typename ValueType, typename ExecSpace, typename LabelTilesT,
          typename LevelsT>
struct LevelGraph {
  using exec_space                        = ExecSpace;
  using label_tiles_type                  = LabelTilesT;
  using levels_type                       = LevelsT;
  static constexpr std::size_t num_levels = tuple_size_v<LevelsT>;

  LevelsT levels;

  /**
   * @brief Appends one level of nodes and returns the new graph with a handle
   * for each value the nodes produce.
   *
   * The graph is immutable: `add` leaves `*this` unchanged, so keep the
   * returned graph and name each step.
   * @code{.cpp}
   * auto [g1, a_tile] = g0.add(make_stage_node(make_input_node(a_handle)));
   * @endcode
   * The result is `std::tuple<LevelGraph, Handle...>`, one handle per output
   * of every member in the order given. A level whose members are all sinks
   * (scatter, or a combine whose function returns `void`) produces no handles
   * and `add` returns the graph alone.
   *
   * A level is the set of nodes that run together. The rule for choosing: put
   * nodes in one `add` only when they do not read each other, and put a node
   * in a later `add` than every node whose handle it uses. A handle exists
   * only after the `add` that produced it returns, so a node cannot read a
   * sibling by construction.
   *
   * @tparam Members Nodes from the `make_*_node` factories.
   * @param[in] members The nodes of this level: all stages, or all
   * contractions, or all combines, with one iteration space (stages with the
   * same tile shape). A staged input needs its own level before any node can
   * read it.
   * @return The new graph and the handles of the values the members produce.
   * @par Constraints
   * `static_assert` rejects a contracted label that the tile map declares
   * `LabelTile` (`a contracted label must be LabelWhole`) and a label missing
   * from the map.
   * @warning `add` does not check the level rules above. Stages of different
   * tile shapes in one level compile and compute wrong values, and mixed kinds
   * fail with an unrelated error from the Team code. Including
   * `LevelPlan.hpp` and instantiating `LevelPlan` on the finished graph's
   * `levels_type` applies the rules:
   * @code{.cpp}
   * static_assert(sizeof(LevelPlan<decltype(g)::levels_type>) > 0);
   * @endcode
   * @see make_level_graph(), LevelOutputs::execute()
   */
  template <typename... Members>
  auto add(const Members&... members) const {
    // A staged member arrives with its tile unresolved -- make_stage_node
    // cannot know it -- so this is where the map fills it in. Every other
    // member kind passes through untouched.
    static_assert(
        (Impl::lg_contracted_labels_whole<LabelTilesT, Members>() && ...),
        "level graph: a contracted label must be LabelWhole -- gridding it "
        "would split the sum across blocks, and nothing combines the partial "
        "sums");
    auto level =
        DeviceTuple<Impl::lg_resolve_member_t<LabelTilesT, Members>...>{
            Impl::lg_resolve_member<LabelTilesT, Members>::get(members)...};
    return add_impl(level, std::make_index_sequence<sizeof...(Members)>{});
  }

  /**
   * @brief Chooses which slots become output views at launch.
   *
   * Pass the handles returned by `add`, in the order you will pass the views to
   * `LevelOutputs::execute`. Pass none for a graph that only writes through
   * sinks. A chosen slot is kept for the whole launch, so it never shares
   * scratch with other slots.
   * @return A `LevelOutputs` to configure and launch.
   */
  template <typename... Handles>
  auto outputs(const Handles&...) const {
    return LevelOutputs<LevelGraph, Handles::SlotIdx...>{*this};
  }

  // Root-dependent, and has to be: a designated output is read after every
  // level has run, so it outlives the whole graph and cannot share a pool with
  // anything. Which slots are roots therefore changes the plan.
  template <typename RootsSeq>
  std::size_t scratch_bytes() const {
    return Impl::lg_scratch_bytes<ValueType, ExecSpace, LevelsT, RootsSeq>(
        std::make_index_sequence<Impl::lg_num_slots_v<LevelsT>>{});
  }

  // One buffer per slot: what the store would cost with no liveness plan.
  std::size_t slot_bytes() const {
    return Impl::lg_unpooled_scratch_bytes<ValueType, ExecSpace, LevelsT>(
        std::make_index_sequence<Impl::lg_num_slots_v<LevelsT>>{});
  }

#if defined(TENSOR_OPS_ENABLE_CUTE)
  static constexpr int cute_num_threads() {
    return Impl::lg_cute_num_threads_v<LevelsT>;
  }

  std::size_t cute_smem_bytes() const {
    return Impl::lg_cute_smem_bytes<ValueType, ExecSpace, LevelsT>();
  }

  std::size_t cute_unpooled_smem_bytes() const {
    return Impl::lg_cute_unpooled_smem_bytes<ValueType, ExecSpace, LevelsT>();
  }
#endif

  bool index_consistent() const {
    return index_consistent_impl(
        std::make_index_sequence<Impl::lg_total_members_v<LevelsT>>{});
  }

  template <std::size_t... Roots, typename ES, typename... ViewTs>
  int launch(const TeamPolicyTag<ES>&, int team_size,
             const ViewTs&... views) const {
    static_assert(!Impl::lg_has_source_v<LevelsT>,
                  "level graph: a source node (from make_source_node, or "
                  "make_register_node / make_index_node given a source) needs "
                  "the CuTe backend; execute with CutePolicyTag");
    if constexpr (Impl::lg_has_source_v<LevelsT>) {
      return 0;
    } else {
      check_launch<ES, sizeof...(Roots), sizeof...(ViewTs)>();
      return Impl::lg_execute<ValueType, ExecSpace, LabelTilesT, LevelsT>(
          levels, scratch_bytes<std::index_sequence<Roots...>>(), team_size,
          std::index_sequence<Roots...>{}, views...);
    }
  }

#if defined(TENSOR_OPS_ENABLE_CUTE)
  template <std::size_t... Roots, typename ES, typename... ViewTs>
  int launch(const CutePolicyTag<ES>& tag, int team_size,
             const ViewTs&... views) const {
    if (team_size > 0)
      Kokkos::abort(
          "LevelGraph::execute: with the CuTe backend the block size comes "
          "from the graph's contraction MMAs; team_size must be unset");
    if constexpr (Impl::lg_has_source_v<LevelsT>) {
      // The resolved graph runs check_launch, so its index-consistency assert
      // comes after the source checks have named any bad extent.
      return launch_resolved<Roots...>(
          tag, Impl::lg_cute_resolve_sources(levels), views...);
    } else {
      check_launch<ES, sizeof...(Roots), sizeof...(ViewTs)>();
      return Impl::lg_execute_cute<ValueType, ExecSpace, LabelTilesT, LevelsT>(
          levels, std::index_sequence<Roots...>{}, views...);
    }
  }
#endif

 private:
#if defined(TENSOR_OPS_ENABLE_CUTE)
  template <std::size_t... Roots, typename ES, typename Resolved,
            typename... ViewTs>
  int launch_resolved(const CutePolicyTag<ES>& tag, const Resolved& resolved,
                      const ViewTs&... views) const {
    // A failed check has already reported itself with a static_assert that
    // names its values; stopping here keeps CuTe's own errors out of the log.
    if constexpr (!Impl::lg_cute_source_types_ok_v<LabelTilesT, Resolved>) {
      return 0;
    } else {
      if (Impl::lg_cute_any_empty_source(resolved)) return 0;
      Impl::lg_cute_check_sources<LabelTilesT>(resolved);
      return LevelGraph<ValueType, ExecSpace, LabelTilesT, Resolved>{resolved}
          .template launch<Roots...>(tag, 0, views...);
    }
  }
#endif

  template <typename ES, std::size_t NumRoots, std::size_t NumViews>
  void check_launch() const {
    static_assert(NumRoots == NumViews,
                  "LevelGraph::execute needs one view per designated output");
    static_assert(std::is_same_v<ES, ExecSpace>,
                  "LevelGraph::execute policy tag must match the graph's "
                  "execution space");
    static_assert(
        Impl::lg_grid_modes_t<LabelTilesT, LevelsT>::size() > 0,
        "level graph: at least one label must be blocked (LabelTile) -- "
        "with every label declared LabelWhole the whole problem is one "
        "team, which is a tile map that forgot to block an axis");
    assert(index_consistent() &&
           "LevelGraph: a mode is tiled inconsistently with the grid, so its "
           "tile index cannot be gathered. Every blocked label must be tiled "
           "identically wherever it appears, and every label outside the grid "
           "must have exactly one tile.");
  }

  template <typename Level, std::size_t... Ms>
  auto add_impl(const Level& level, std::index_sequence<Ms...>) const {
    using NewLevels = decltype(tuple_append(levels, level));
    constexpr std::size_t                                    L = num_levels;
    LevelGraph<ValueType, ExecSpace, LabelTilesT, NewLevels> g{
        tuple_append(levels, level)};
    // A level of all sinks contributes zero handles; return the bare graph so
    // the caller writes `auto g = g0.add(...)` instead of destructuring a
    // 1-tuple. A mixed level still returns graph + its non-sink handles.
    constexpr std::size_t NH =
        (0 + ... + Impl::output_arity<tuple_element_t<Ms, Level>>::value);
    if constexpr (NH == 0)
      return g;
    else
      return std::tuple_cat(
          std::make_tuple(g),
          member_handles<NewLevels, L, Ms>(level.template get<Ms>())...);
  }

  template <typename NewLevels, std::size_t L, std::size_t M, typename Member>
  auto member_handles(const Member& m) const {
    return member_handles_impl<NewLevels, L, M>(
        m, std::make_index_sequence<static_cast<std::size_t>(
               Impl::output_arity<Member>::value)>{});
  }

  template <typename NewLevels, std::size_t L, std::size_t M, typename Member,
            std::size_t... Os>
  auto member_handles_impl(const Member& m, std::index_sequence<Os...>) const {
    constexpr std::size_t Base = Impl::lg_member_base_v<NewLevels, L, M>;
    using Tile = typename Impl::lg_member_decl_tile<Member>::type;
    return std::make_tuple(
        make_slot_node_seq<Base + Os,
                           typename Impl::lg_member_decl_modes<Member>::type>(
            SlotView<Impl::lg_member_elem_t<Member, ValueType>, ExecSpace,
                     Tile>{},
            Impl::lg_member_decl_shape<Member>::get(m))...);
  }

  template <std::size_t F>
  bool member_index_consistent() const {
    using Member = Impl::lg_flat_member_t<LevelsT, F>;
    using Gather =
        Impl::gather_seq_t<typename Member::modes_seq,
                           Impl::lg_grid_modes_t<LabelTilesT, LevelsT>>;
    constexpr auto        g = Impl::seq_to_array(Gather{});
    constexpr std::size_t L = Impl::lg_flat_level_of<LevelsT>(F);
    constexpr std::size_t M = Impl::lg_flat_member_of<LevelsT>(F);
    return Impl::lg_index_ok<Member::Rank>(
        member_out_tile_t<Member>{},
        levels.template get<L>().template get<M>().shape(),
        Impl::lg_grid_tile_t<LabelTilesT, LevelsT>{},
        Impl::lg_grid_shape<LabelTilesT>(
            levels, std::make_index_sequence<num_levels>{}),
        g);
  }

  template <std::size_t... Fs>
  bool index_consistent_impl(std::index_sequence<Fs...>) const {
    return (member_index_consistent<Fs>() && ...);
  }
};

/**
 * @brief Starts an empty graph for a given tile map.
 *
 * The tile map names every label your nodes use and gives each an extent: a
 * `LabelTile` label is cut into tiles and each tile is one team, a `LabelWhole`
 * label stays whole inside every team. See `howto/choose-a-tile-map` for how to
 * choose. The map is the only place tile extents are written.
 *
 * @tparam ValueType Scalar type of the graph's scratch slots, for example
 * `float`.
 * @tparam ExecSpace Execution space the graph launches on; it must equal the
 * `ES` of the `TeamPolicyTag` you pass to `execute`.
 * @tparam LabelTilesT A `LabelTiles<...>` type, deduced from the argument.
 * @return An empty graph. Grow it with `LevelGraph::add()`.
 */
template <typename ValueType,
          typename ExecSpace = Kokkos::DefaultExecutionSpace,
          typename LabelTilesT>
auto make_level_graph(LabelTilesT) {
  // The map is an argument, not a template parameter, so it is deduced and
  // ExecSpace keeps its default. LabelTiles is stateless: only its type is
  // used.
  return LevelGraph<ValueType, ExecSpace, LabelTilesT, DeviceTuple<>>{{}};
}

}  // namespace TensorOperations
