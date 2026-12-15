#pragma once
#include <TensorOperations/GeneralContraction.hpp>
#include <TensorOperations/LabelTiles.hpp>
#include <TensorOperations/Liveness.hpp>
#include <TensorOperations/LevelPlan.hpp>
#include <TensorOperations/ScratchTile.hpp>

#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <Kokkos_Core.hpp>

namespace TensorOperations {
namespace Impl {

template <typename LevelsT>
constexpr std::size_t lg_flat_level_of(std::size_t f) {
  const auto  c   = lg_level_member_counts<LevelsT>();
  std::size_t acc = 0;
  for (std::size_t l = 0; l < c.size(); ++l) {
    if (f < acc + c[l]) return l;
    acc += c[l];
  }
  return c.size();
}
template <typename LevelsT>
constexpr std::size_t lg_flat_member_of(std::size_t f) {
  const auto  c   = lg_level_member_counts<LevelsT>();
  std::size_t acc = 0;
  for (std::size_t l = 0; l < c.size(); ++l) {
    if (f < acc + c[l]) return f - acc;
    acc += c[l];
  }
  return 0;
}

template <typename LevelsT, std::size_t F>
struct lg_flat_member {
  static constexpr std::size_t L = lg_flat_level_of<LevelsT>(F);
  static constexpr std::size_t M = lg_flat_member_of<LevelsT>(F);
  using type = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
};
template <typename LevelsT, std::size_t F>
using lg_flat_member_t = typename lg_flat_member<LevelsT, F>::type;

template <typename LevelsT, std::size_t GS>
struct lg_slot_member_node {
  static constexpr std::size_t L = lg_slot_level_v<LevelsT, GS>;
  static constexpr std::size_t M = lg_slot_member_v<LevelsT, GS>;
  using type = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
};
template <typename LevelsT, std::size_t GS>
using lg_slot_tile_t =
    member_out_tile_t<typename lg_slot_member_node<LevelsT, GS>::type>;
template <typename LevelsT, std::size_t GS, typename V>
using lg_slot_elem_t =
    lg_member_elem_t<typename lg_slot_member_node<LevelsT, GS>::type, V>;

// Does a staged member read a source node? Only the CuTe backend executes such
// a member.
template <typename Member>
constexpr bool lg_staged_source() {
  if constexpr (has_node_tag_v<StagedTag, Member>)
    return has_node_tag_v<SourceTag, typename Member::operand_type>;
  else
    return false;
}

template <typename LevelT, std::size_t... Ms>
constexpr bool lg_level_has_source(std::index_sequence<Ms...>) {
  return (lg_staged_source<tuple_element_t<Ms, LevelT>>() || ...);
}

template <typename LevelsT, std::size_t... Ls>
constexpr bool lg_has_source(std::index_sequence<Ls...>) {
  return (lg_level_has_source<tuple_element_t<Ls, LevelsT>>(
              std::make_index_sequence<
                  tuple_size_v<tuple_element_t<Ls, LevelsT>>>{}) ||
          ...);
}

template <typename LevelsT>
inline constexpr bool lg_has_source_v =
    lg_has_source<LevelsT>(std::make_index_sequence<tuple_size_v<LevelsT>>{});

// A staged member with its tile resolved from the graph's label map; every
// other member kind passes through untouched.
//
// This is where a stage node stops being half-built. make_stage_node cannot
// know the tile -- it is a property of the graph, not the tensor -- so the node
// arrives with tile_type = void and the graph completes it.
template <typename LT, typename Member,
          typename Tag = typename Member::node_tag>
struct lg_resolve_member {
  using type = Member;
  static const Member& get(const Member& m) { return m; }
};
template <typename LT, typename Member>
struct lg_resolve_member<LT, Member, StagedTag> {
  using type = NodeHandle<StagedTag, typename Member::operand_type,
                          typename Member::modes_seq,
                          tile_from_labels_t<LT, typename Member::modes_seq>,
                          typename Member::tv_param>;
  static type get(const Member& m) { return type{m.operand_, m.tv_}; }
};
// A general-contraction member: its output tile is the map's tile over its
// output labels, its summed extents the map's tiles. The term expansion runs
// here, where the map is known, and its errors surface as static_asserts at
// add().
//
// Node-space labels of leaf K of a general-contraction member, in the leaf's
// axis order.
template <typename Node, std::size_t K>
using lg_gc_leaf_labels_t =
    gc_list_at_t<K, gc_leaf_labels_t<typename Node::structure_type>>;

template <typename LT, typename OutSeq, typename LeafLabels>
struct lg_gc_uncarried_gridded;
template <typename LT, typename OutSeq, typename... Ls>
struct lg_gc_uncarried_gridded<LT, OutSeq, GcList<Ls...>> {
  static constexpr bool value = [] {
    constexpr auto out = seq_to_array(OutSeq{});
    for (std::size_t i = 0; i < out.size(); ++i) {
      bool carried = false;
      ((carried = carried || arr_contains(seq_to_array(Ls{}), out[i])), ...);
      if (!carried && label_gridded_of<LT>(out[i])) return true;
    }
    return false;
  }();
};

template <typename LT, typename Member, typename LeavesTuple>
struct lg_resolve_general;
template <typename LT, typename Member, typename... Leaves>
struct lg_resolve_general<LT, Member, DeviceTuple<Leaves...>> {
  static_assert((gc_leaf_ok_v<Leaves> && ...),
                "make_contraction_node: in a level graph every dense operand "
                "(including those inside make_outer_product_node / "
                "make_stack_node) must be a graph slot or a functional "
                "input -- stage an input node first");
  using S = typename Member::structure_type;
  static constexpr int err =
      gc_first_error<S, LT>(std::make_index_sequence<Member::NumTerms>{});
  static_assert(err != gc_err_overflow,
                "make_contraction_node: the term expansion exceeds a fixed "
                "capacity (labels, checks or loops per term); raise the "
                "gc_max_* constants in GeneralContraction.hpp");
  static_assert(err != gc_err_sum_not_in_map,
                "make_contraction_node: a summed label is not in the graph's "
                "label map, so its extent is unknown");
  static_assert(err != gc_err_sum_gridded,
                "make_contraction_node: a summed label is gridded "
                "(LabelTile) -- a sum cannot be split across teams; declare "
                "it LabelWhole");
  static_assert(err != gc_err_extent,
                "make_contraction_node: labels joined by a delta (or summed "
                "together) have different extents in the label map");
  static_assert(err != gc_err_gridded_merged,
                "make_contraction_node: a gridded (LabelTile) label must be "
                "an output label that no delta, idx or stack touches -- "
                "anything else would index a partial tile");
  static_assert(err != gc_err_stack_extent,
                "make_contraction_node: a make_stack_node<r, l...> stacking "
                "label's extent in the label map must equal the stack's "
                "number of branches");
  static_assert(err != gc_err_const_range,
                "make_contraction_node: a constant index "
                "(make_delta_node<r>(idx<t>)) lies outside its label's "
                "extent in the label map");
  static_assert(!lg_gc_uncarried_gridded<LT, typename Member::modes_seq,
                                         gc_leaf_labels_t<S>>::value,
                "make_contraction_node: an output label that no dense "
                "operand carries must be LabelWhole -- its extent can only "
                "come from its tile");
  using type = NodeHandle<GeneralContractionTag, typename Member::value_type,
                          typename Member::exec_space,
                          typename Member::modes_seq, S, LT, Leaves...>;
  static type get(const Member& m) {
    constexpr auto out   = seq_to_array(typename Member::modes_seq{});
    auto           shape = m.shape_;
    for (std::size_t i = 0; i < out.size(); ++i)
      if (shape[i] < 0) shape[i] = label_tile_of<LT>(out[i]);
    return type{m.operands, shape};
  }
};
template <typename LT, typename Member>
struct lg_resolve_member<LT, Member, GeneralContractionTag>
    : lg_resolve_general<LT, Member, typename Member::ops_tuple_t> {};

template <typename LT, typename Member>
using lg_resolve_member_t = typename lg_resolve_member<LT, Member>::type;

// A REGISTER slot on team: the output of a register node. Team levels are
// separate team loops with no fixed thread-to-coordinate map, so nothing can
// be carried in registers between them. Instead the slot is never written;
// every combine that reads it calls the node's source at the combine's own
// global coordinate (RegisterBoundFn below), and the slot keeps a one-element
// tile only so slot numbering stays shared with the CuTe planner.
template <typename LevelsT, std::size_t S>
inline constexpr bool lg_slot_is_register_v =
    lg_is_register_member_v<typename lg_slot_member_node<LevelsT, S>::type>;

template <typename Tile>
struct lg_unit_tile {
  static_assert(sizeof(Tile) == 0,
                "register node: its slot tile must be a StaticTile");
};
template <int... E>
struct lg_unit_tile<StaticTile<E...>> {
  using type = StaticTile<(E * 0 + 1)...>;
};

template <typename LevelsT, std::size_t S,
          bool = lg_slot_is_register_v<LevelsT, S>>
struct lg_team_slot_tile {
  using type = lg_slot_tile_t<LevelsT, S>;
};
template <typename LevelsT, std::size_t S>
struct lg_team_slot_tile<LevelsT, S, true> {
  using type = typename lg_unit_tile<lg_slot_tile_t<LevelsT, S>>::type;
};
template <typename LevelsT, std::size_t S>
using lg_team_slot_tile_t = typename lg_team_slot_tile<LevelsT, S>::type;

// The members of stage level L that are actually copied: every one but the
// register nodes, as an index_sequence (empty when the whole level is them).
template <typename LevelsT, std::size_t L, std::size_t... Ms>
constexpr std::size_t lg_num_copied(std::index_sequence<Ms...>) {
  using LevelT = tuple_element_t<L, LevelsT>;
  return ((lg_is_register_member_v<tuple_element_t<Ms, LevelT>> ? 0 : 1) + ... +
          0);
}
template <typename LevelsT, std::size_t L, std::size_t N, std::size_t... Ms>
constexpr std::array<std::size_t, N> lg_copied_array(
    std::index_sequence<Ms...>) {
  using LevelT = tuple_element_t<L, LevelsT>;
  std::array<std::size_t, N> out{};
  std::size_t                n = 0;
  ((lg_is_register_member_v<tuple_element_t<Ms, LevelT>> ? void()
                                                         : void(out[n++] = Ms)),
   ...);
  return out;
}
template <typename LevelsT, std::size_t L>
using lg_copied_members_t = array_to_seq_t<lg_copied_array<
    LevelsT, L,
    lg_num_copied<LevelsT, L>(
        std::make_index_sequence<tuple_size_v<tuple_element_t<L, LevelsT>>>{})>(
    std::make_index_sequence<tuple_size_v<tuple_element_t<L, LevelsT>>>{})>;

template <typename Node, typename OpModes,
          typename Tag = typename Node::node_tag>
struct lg_canon_modes_of {
  using type = OpModes;
};
template <typename Node, typename OpModes>
struct lg_canon_modes_of<Node, OpModes, ContractionTag> {
  using type = gather_modes_seq_t<OpModes, typename Node::permC_seq>;
};

// Every slot is a level member's output, so a slot's canonical labels are just
// its producer's. There used to be a second branch here for stage slots, whose
// labels were the operand's as given; staging being a level removed it.
template <typename LevelsT, std::size_t S, typename OpModes>
struct lg_slot_canon_modes {
  using type =
      typename lg_canon_modes_of<typename lg_slot_member_node<LevelsT, S>::type,
                                 OpModes>::type;
};

template <typename Member, typename Tag = typename Member::node_tag>
struct lg_member_decl_modes {
  using type = typename Member::modes_seq;
};
template <typename Member>
struct lg_member_decl_modes<Member, ContractionTag> {
  using type =
      gather_modes_seq_t<typename Member::modes_seq,
                         inverse_perm_seq_t<typename Member::permC_seq>>;
};

template <typename Member, typename Tag = typename Member::node_tag>
struct lg_member_decl_tile {
  using type = member_out_tile_t<Member>;
};
template <typename Member>
struct lg_member_decl_tile<Member, ContractionTag> {
  using canon_layout = decltype(make_tile_layout(
      std::declval<member_out_tile_t<Member>>(), LayoutRight{}));
  using type = TileFromPerm<canon_layout,
                            inverse_perm_seq_t<typename Member::permC_seq>>;
};

template <typename Member, typename Tag = typename Member::node_tag>
struct lg_member_decl_shape {
  static auto get(const Member& m) {
    // A source's shape() is host-only, and a stage's shape() is
    // host-and-device, so a staged source is read through its operand.
    if constexpr (lg_staged_source<Member>())
      return m.operand_.shape();
    else
      return m.shape();
  }
};
template <typename Member>
struct lg_member_decl_shape<Member, ContractionTag> {
  static auto get(const Member& m) {
    return scatter_index(m.shape(), typename Member::permC_seq{});
  }
};

template <typename LevelsT, std::size_t S, typename OpModes,
          typename TargetModes, typename Store, typename Team>
KOKKOS_FUNCTION auto lg_read_slot(const Store& store, const Team& team) {
  using Canon = typename lg_slot_canon_modes<LevelsT, S, OpModes>::type;
  static_assert(same_label_set_v<Canon, TargetModes>,
                "level graph: an operand's labels must be a permutation of the "
                "labels it is read as. The read permutation is DERIVED from "
                "labels, so a mismatched label set has no well-defined order");
  using Perm = label_perm_seq_t<TargetModes, Canon>;
  if constexpr (is_identity_v<Perm>)
    return make_value_evaluator(make_interm_node(store.template get<S>()),
                                team);
  else
    return make_value_evaluator(
        make_interm_node(reorder_view(store.template get<S>(), Perm{})), team);
}

// The pool assignment, as the SlotPools type the store wants: one entry per
// slot, in slot order. Named here rather than inline at the two call sites so
// sizing and carving cannot be handed different plans.
template <typename LevelsT, typename RootsSeq, typename SlotsSeq>
struct lg_pools_of;
template <typename LevelsT, typename RootsSeq, std::size_t... Ss>
struct lg_pools_of<LevelsT, RootsSeq, std::index_sequence<Ss...>> {
  using type = SlotPools<lg_slot_pool_v<LevelsT, RootsSeq, Ss>...>;
};
template <typename LevelsT, typename RootsSeq>
using lg_pools_t = typename lg_pools_of<
    LevelsT, RootsSeq, std::make_index_sequence<lg_num_slots_v<LevelsT>>>::type;

template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          int Level, typename Team, std::size_t... Ls>
KOKKOS_FUNCTION auto lg_carve(const Team& team, std::index_sequence<Ls...>) {
  return carve_pooled_arena_slot_store<
      V, ES, lg_pools_t<LevelsT, RootsSeq>,
      SlotElems<lg_slot_elem_t<LevelsT, Ls, V>...>>(
      team.team_scratch(Level), lg_team_slot_tile_t<LevelsT, Ls>{}...);
}

template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          std::size_t... Ls>
std::size_t lg_scratch_bytes(std::index_sequence<Ls...>) {
  return pooled_arena_slot_store_bytes<
      V, ES, lg_pools_t<LevelsT, RootsSeq>,
      SlotElems<lg_slot_elem_t<LevelsT, Ls, V>...>>(
      lg_team_slot_tile_t<LevelsT, Ls>{}...);
}

// The same store WITHOUT pooling: one buffer per slot. Not what the launch
// requests -- it is the honest denominator for "what did pooling buy", and both
// are answerable on the host before anything runs, because scratch is the
// number that decides whether a tile size is viable at all.
template <typename V, typename ES, typename LevelsT, std::size_t... Ls>
std::size_t lg_unpooled_scratch_bytes(std::index_sequence<Ls...>) {
  return pooled_arena_slot_store_bytes<
      V, ES, SlotPools<Ls...>, SlotElems<lg_slot_elem_t<LevelsT, Ls, V>...>>(
      lg_team_slot_tile_t<LevelsT, Ls>{}...);
}

template <typename V, typename ES, typename LevelsT, std::size_t L,
          std::size_t M, typename Store, typename Team>
KOKKOS_FUNCTION auto lg_make_contraction_member(const LevelsT& levels,
                                                const Store&   store,
                                                const Team&    team) {
  using LevelT                = tuple_element_t<L, LevelsT>;
  using Node                  = tuple_element_t<M, LevelT>;
  constexpr std::size_t SlotA = Node::node_a_type::SlotIdx;
  constexpr std::size_t SlotB = Node::node_b_type::SlotIdx;
  constexpr std::size_t SlotC = lg_member_base_v<LevelsT, L, M>;
  static_assert(!lg_slot_is_register_v<LevelsT, SlotA> &&
                    !lg_slot_is_register_v<LevelsT, SlotB>,
                "register node: on the team backend only a combine may read it "
                "(its values are recomputed at the combine's coordinate); a "
                "contraction needs the tile in memory, so use make_stage_node");

  using AModes = typename Node::node_a_type::modes_seq;
  using BModes = typename Node::node_b_type::modes_seq;

  auto a = lg_read_slot<LevelsT, SlotA, AModes, AModes>(store, team);
  auto b = lg_read_slot<LevelsT, SlotB, BModes, BModes>(store, team);
  return contract_into(levels.template get<L>().template get<M>(), a, b,
                       make_interm_node(store.template get<SlotC>()), team);
}

// Every member's LOADS, then every member's STORE -- not member-by-member.
//
// A contraction level's members all read the SAME operator slot at the same row
// index, so fusing load-compute-store per member puts a shared store between
// consecutive members' loads and nvcc reloads the operator each time (measured:
// 180 LDS/warp over 82 distinct addresses, operator elements fetched 9x). This
// is a two-phase issue, not an aliasing promise: with no store between the
// loads, eliminating the duplicates is valid regardless of what aliases what.
//
// Ms is make_index_sequence<members>, so it indexes `acc` directly.
template <typename EvalsT, std::size_t... Ms>
KOKKOS_FUNCTION void lg_store_ij(const EvalsT& evs, int i, int j,
                                 std::index_sequence<Ms...>) {
  using value_type =
      typename std::decay_t<decltype(evs.template get<0>())>::value_type;
  const Kokkos::Array<value_type, sizeof...(Ms)> acc{
      evs.template get<Ms>().compute(i, j)...};
  (evs.template get<Ms>().store(i, j, acc[Ms]), ...);
}

template <typename V, typename ES, typename LevelsT, std::size_t L,
          typename Store, typename Team, std::size_t... Ms>
KOKKOS_FUNCTION void lg_run_contraction_level(const LevelsT& levels,
                                              const Store&   store,
                                              const Team&    team,
                                              std::index_sequence<Ms...>) {
  using LevelT     = tuple_element_t<L, LevelsT>;
  using M0         = tuple_element_t<0, LevelT>;
  constexpr int SA = lg_member_sa_v<M0>;
  constexpr int SB = lg_member_sb_v<M0>;

  auto evs =
      DeviceTuple<decltype(lg_make_contraction_member<V, ES, LevelsT, L, Ms>(
          levels, store, team))...>{
          lg_make_contraction_member<V, ES, LevelsT, L, Ms>(levels, store,
                                                            team)...};

  Kokkos::parallel_for(Kokkos::TeamVectorRange(team, SA * SB), [=](int t) {
    lg_store_ij(evs, t / SB, t % SB, std::index_sequence<Ms...>{});
  });
  team.team_barrier();
}

// Where each operand K of a combine comes from: a slot in memory, or output
// out[K] of a register node. Operands of one register node share a reader
// (pos[K]), so a multi-output source is evaluated once per point, not once per
// output -- calling it per output is what made in-place reads 215x slower.
template <std::size_t N>
struct lg_reg_layout {
  std::array<std::size_t, N> pos{};        // slot position, or reader index
  std::array<std::size_t, N> slot_ks{};    // operands still read from memory
  std::array<std::size_t, N> reader_ks{};  // first operand of each reader
  std::size_t                num_slot    = 0;
  std::size_t                num_readers = 0;
};

template <std::size_t M, std::size_t N>
constexpr std::array<std::size_t, M> lg_prefix(
    const std::array<std::size_t, N>& a) {
  std::array<std::size_t, M> out{};
  for (std::size_t i = 0; i < M; ++i) out[i] = a[i];
  return out;
}

template <typename LevelsT, typename Node, typename KsSeq>
struct lg_combine_reg_map;
template <typename LevelsT, typename Node, std::size_t... Ks>
struct lg_combine_reg_map<LevelsT, Node, std::index_sequence<Ks...>> {
  using OpsT                     = typename Node::ops_tuple_t;
  static constexpr std::size_t N = sizeof...(Ks);
  template <std::size_t K>
  static constexpr std::size_t slot_of = tuple_element_t<K, OpsT>::SlotIdx;

  static constexpr std::array<bool, N> reg{
      lg_slot_is_register_v<LevelsT, slot_of<Ks>>...};
  static constexpr std::array<std::size_t, N> lvl{
      lg_slot_level_v<LevelsT, slot_of<Ks>>...};
  static constexpr std::array<std::size_t, N> mem{
      lg_slot_member_v<LevelsT, slot_of<Ks>>...};
  static constexpr std::array<std::size_t, N> out{
      (slot_of<Ks> - lg_member_base_v<LevelsT, lvl[Ks], mem[Ks]>)...};

  static constexpr lg_reg_layout<N> layout() {
    lg_reg_layout<N> r{};
    for (std::size_t k = 0; k < N; ++k) {
      if (!reg[k]) {
        r.pos[k]                = r.num_slot;
        r.slot_ks[r.num_slot++] = k;
        continue;
      }
      std::size_t j = 0;
      while (j < k && !(reg[j] && lvl[j] == lvl[k] && mem[j] == mem[k])) ++j;
      if (j < k) {
        r.pos[k] = r.pos[j];
      } else {
        r.pos[k]                     = r.num_readers;
        r.reader_ks[r.num_readers++] = k;
      }
    }
    return r;
  }
  static constexpr lg_reg_layout<N>           lay         = layout();
  static constexpr std::size_t                num_slot    = lay.num_slot;
  static constexpr std::size_t                num_readers = lay.num_readers;
  static constexpr std::array<std::size_t, N> pos         = lay.pos;
  using slot_seq   = array_to_seq_t<lg_prefix<num_slot>(lay.slot_ks)>;
  using reader_seq = array_to_seq_t<lg_prefix<num_readers>(lay.reader_ks)>;

  // A reader permutes the combine's coordinate with ONE operand's labels, so
  // every operand it serves must use those labels.
  static constexpr bool modes_agree =
      ((!reg[Ks] ||
        std::is_same_v<typename tuple_element_t<Ks, OpsT>::modes_seq,
                       typename tuple_element_t<lay.reader_ks[lay.pos[Ks]],
                                                OpsT>::modes_seq>) &&
       ...);
};

// A register node's source, read at a global coordinate given in the
// combine's label order: P[d] is the combine axis carrying source axis d.
template <typename Src, typename Perm>
struct LgPointReader;
template <typename Src, int... P>
struct LgPointReader<Src, std::integer_sequence<int, P...>> {
  Src src;
  template <std::size_t R>
  KOKKOS_FORCEINLINE_FUNCTION auto operator()(
      const Kokkos::Array<int, R>& g) const {
    return src(g[P]...);
  }
};

// The register node behind combine operand K, as a point reader: a functional
// input's functor, or an input's view. These are exactly what the stage copy
// would have read at that coordinate -- team tiles never overhang the tensor
// (subview_tile asserts it), so there is no boundary to reproduce.
template <typename LevelsT, typename Node, std::size_t K>
KOKKOS_FUNCTION auto lg_make_point_reader(const LevelsT& levels) {
  using Op                 = tuple_element_t<K, typename Node::ops_tuple_t>;
  constexpr std::size_t S  = Op::SlotIdx;
  constexpr std::size_t RL = lg_slot_level_v<LevelsT, S>;
  constexpr std::size_t RM = lg_slot_member_v<LevelsT, S>;
  using Operand =
      typename tuple_element_t<RM, tuple_element_t<RL, LevelsT>>::operand_type;
  using Perm =
      label_perm_seq_t<typename Op::modes_seq, typename Node::modes_seq>;
  const auto& op = levels.template get<RL>().template get<RM>().operand_;
  static_assert(
      has_node_tag_v<FunctionalTag, Operand> ||
          has_node_tag_v<InputTag, Operand>,
      "register node: on the team backend it must wrap an input or a "
      "functional input node, which the reading combine calls at its own "
      "coordinate; stage a gather with make_stage_node");
  static_assert(std::is_same_v<std::remove_cv_t<decltype(op.hook_op)>, NoHook>,
                "register node: a hooked source is not supported on the team "
                "backend; use make_stage_node");
  if constexpr (has_node_tag_v<FunctionalTag, Operand>)
    return LgPointReader<std::decay_t<decltype(op.fn_)>, Perm>{op.fn_};
  else
    return LgPointReader<std::decay_t<decltype(op.handle)>, Perm>{op.handle};
}

// A combine fn with its register operands bound in. Called as
// fn(i_0..i_{Rank-1}, slot values...) -- the evaluator only gathers the slot
// operands -- it evaluates each register reader ONCE at the global coordinate
// and calls the user's fn with the original operand order restored. After
// inlining this is the code a hand-captured lambda would produce.
template <typename Fn, typename V, int Rank, typename Map, typename... Readers>
struct RegisterBoundFn {
  Fn                      fn;
  DeviceTuple<Readers...> readers;

  template <typename... A>
  KOKKOS_FORCEINLINE_FUNCTION auto operator()(A... a) const {
    return call(std::make_index_sequence<Rank>{},
                std::index_sequence_for<Readers...>{},
                std::make_index_sequence<Map::N>{}, DeviceTuple<A...>(a...));
  }

 private:
  template <std::size_t O, typename T>
  static KOKKOS_FORCEINLINE_FUNCTION V output(const T& x) {
    if constexpr (std::is_arithmetic_v<T>)
      return static_cast<V>(x);
    else
      return static_cast<V>(x[O]);
  }

  template <std::size_t K, typename T, typename R>
  KOKKOS_FORCEINLINE_FUNCTION V pick(const T& t, const R& r) const {
    if constexpr (Map::reg[K])
      return output<Map::out[K]>(r.template get<Map::pos[K]>());
    else
      return static_cast<V>(t.template get<Rank + Map::pos[K]>());
  }

  template <std::size_t... Ds, std::size_t... Rs, std::size_t... Ks, typename T>
  KOKKOS_FORCEINLINE_FUNCTION auto call(std::index_sequence<Ds...>,
                                        std::index_sequence<Rs...>,
                                        std::index_sequence<Ks...>,
                                        const T& t) const {
    const Kokkos::Array<int, Rank> g{static_cast<int>(t.template get<Ds>())...};
    const DeviceTuple<std::decay_t<decltype(readers.template get<Rs>()(g))>...>
        r{readers.template get<Rs>()(g)...};
    return fn(t.template get<Ds>()..., pick<Ks>(t, r)...);
  }
};

// What the combine member does to its node before evaluating it: nothing, or
// bind its register operands into the fn and drop them from the operand list.
struct LgNoBind {
  template <typename N>
  KOKKOS_FORCEINLINE_FUNCTION const N& operator()(const N& n) const {
    return n;
  }
};

template <typename V, int Rank, typename Map, typename... Readers>
struct LgRegisterBind {
  DeviceTuple<Readers...> readers;

  template <typename N>
  KOKKOS_FUNCTION auto operator()(const N& n) const {
    return rebind_combine_fn_ops(
        n,
        RegisterBoundFn<typename N::combine_type, V, Rank, Map, Readers...>{
            n.fn, readers},
        typename Map::slot_seq{});
  }
};

template <typename LevelsT, typename Node, typename Map, std::size_t... RKs>
KOKKOS_FUNCTION auto lg_register_bind(const LevelsT& levels,
                                      std::index_sequence<RKs...>) {
  using Readers = DeviceTuple<decltype(lg_make_point_reader<LevelsT, Node, RKs>(
      levels))...>;
  return LgRegisterBind<typename Node::value_type, Node::Rank, Map,
                        decltype(lg_make_point_reader<LevelsT, Node, RKs>(
                            levels))...>{
      Readers(lg_make_point_reader<LevelsT, Node, RKs>(levels)...)};
}

// Ks are the operands read from slots (all of them unless a register node is
// bound in by `bind`).
template <typename V, typename ES, typename LevelsT, typename GridModes,
          std::size_t RootR, std::size_t L, std::size_t M, typename Store,
          typename Team, typename Bind, std::size_t... Ks, std::size_t... Os>
KOKKOS_FUNCTION auto lg_make_combine_member_impl(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const Team& team,
    std::index_sequence<Ks...>, std::index_sequence<Os...>, const Bind& bind) {
  using Node                 = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  constexpr std::size_t Base = lg_member_base_v<LevelsT, L, M>;

  using Gather   = gather_seq_t<typename Node::modes_seq, GridModes>;
  using OutTile  = member_out_tile_t<Node>;
  const auto idx = node_index<Node::Rank, RootR>(grid_idx, Gather{});

  Kokkos::Array<int, Node::Rank> origin{};
  for (int d = 0; d < Node::Rank; ++d) origin[d] = idx[d] * OutTile::extent(d);

  if constexpr (Node::NumOut == 0) {
    // Sink: no destination slot (Base would index past this level's slots), so
    // build the operand reads only and let the fn scatter to global itself.
    auto ops =
        make_combine_sink_operands<Node::Rank>(
            lg_read_slot<
                LevelsT,
                tuple_element_t<Ks, typename Node::ops_tuple_t>::SlotIdx,
                typename tuple_element_t<Ks,
                                         typename Node::ops_tuple_t>::modes_seq,
                typename Node::modes_seq>(store, team)...)
            .at(origin);
    const auto& node = levels.template get<L>().template get<M>();
    if constexpr (is_scatter_slot_fn_v<typename Node::combine_type>) {
      using Fn = typename Node::combine_type;
      static_assert(!lg_slot_is_register_v<LevelsT, Fn::idx_type::SlotIdx>,
                    "register node: a scatter index must be in memory on the "
                    "team backend; use make_index_node");
      const auto& sv = store.template get<Fn::idx_type::SlotIdx>();
      return make_evaluator<TeamPolicyTag<ES>>(
          bind(rebind_combine_fn(
              node, ScatterAddBoundFn<std::decay_t<decltype(sv)>,
                                      static_cast<std::size_t>(Node::Rank),
                                      typename Fn::dst_type>{sv, origin,
                                                             node.fn.dst})),
          ops, team);
    } else {
      return make_evaluator<TeamPolicyTag<ES>>(bind(node), ops, team);
    }
  } else {
    using OutNode = decltype(make_interm_node(store.template get<Base>()));
    Kokkos::Array<OutNode, static_cast<std::size_t>(Node::NumOut)> outs{
        make_interm_node(store.template get<Base + Os>())...};
    auto ops =
        make_combine_operands(
            lg_read_slot<
                LevelsT,
                tuple_element_t<Ks, typename Node::ops_tuple_t>::SlotIdx,
                typename tuple_element_t<Ks,
                                         typename Node::ops_tuple_t>::modes_seq,
                typename Node::modes_seq>(store, team)...,
            outs)
            .at(origin);
    return make_evaluator<TeamPolicyTag<ES>>(
        bind(levels.template get<L>().template get<M>()), ops, team);
  }
}

template <typename V, typename ES, typename LevelsT, typename GridModes,
          std::size_t RootR, std::size_t L, std::size_t M, typename Store,
          typename Team>
KOKKOS_FUNCTION auto lg_make_combine_member(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const Team& team) {
  using Node = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  using Ops  = std::make_index_sequence<static_cast<std::size_t>(Node::NumOps)>;
  using Outs = std::make_index_sequence<static_cast<std::size_t>(Node::NumOut)>;
  using Map  = lg_combine_reg_map<LevelsT, Node, Ops>;
  if constexpr (Map::num_readers == 0) {
    return lg_make_combine_member_impl<V, ES, LevelsT, GridModes, RootR, L, M>(
        levels, store, grid_idx, team, Ops{}, Outs{}, LgNoBind{});
  } else {
    static_assert(Map::modes_agree,
                  "register node: every operand read from one register node "
                  "must carry the same labels");
    return lg_make_combine_member_impl<V, ES, LevelsT, GridModes, RootR, L, M>(
        levels, store, grid_idx, team, typename Map::slot_seq{}, Outs{},
        lg_register_bind<LevelsT, Node, Map>(levels,
                                             typename Map::reader_seq{}));
  }
}

// A bare tile layout as something team_for_each_coord can walk.
template <typename Layout>
struct LgTileIter {
  Layout                        layout_;
  KOKKOS_FUNCTION const Layout& layout() const { return layout_; }
  KOKKOS_FUNCTION int           size() const { return layout_.size(); }
};

// Every member's GATHER, then every member's STORE -- the combine twin of
// lg_store_ij. Both sides are shared memory for a multi-output combine, so a
// member's store sitting between two members' gathers stops nvcc eliminating a
// load they share, exactly as it did on the contraction levels.
//
// sfpp_min has ONE combine member per level, so this is a no-op for this kernel
// and was measured as such. It is here for graphs whose combine levels are
// wider, where the same redundancy is available to collect.
//
// Uniform over member kinds: a sink's compute is its operand gather and its
// store is the fn application that scatters, so one driver phases both.
template <typename EvalsT, typename Coord, std::size_t... Ms>
KOKKOS_FUNCTION void lg_store_coord(const EvalsT& evs, const Coord& coord,
                                    std::index_sequence<Ms...>) {
  const DeviceTuple<decltype(evs.template get<Ms>().compute(coord))...> vals{
      evs.template get<Ms>().compute(coord)...};
  (evs.template get<Ms>().store(coord, vals.template get<Ms>()), ...);
}

template <typename V, typename ES, typename LevelsT, typename GridModes,
          std::size_t RootR, std::size_t L, typename Store, typename Team,
          std::size_t... Ms>
KOKKOS_FUNCTION void lg_run_combine_level(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const Team& team,
    std::index_sequence<Ms...>) {
  auto evs = DeviceTuple<
      decltype(lg_make_combine_member<V, ES, LevelsT, GridModes, RootR, L, Ms>(
          levels, store, grid_idx, team))...>{
      lg_make_combine_member<V, ES, LevelsT, GridModes, RootR, L, Ms>(
          levels, store, grid_idx, team)...};

  constexpr bool AllSink =
      ((tuple_element_t<Ms, tuple_element_t<L, LevelsT>>::NumOut == 0) && ...);
  if constexpr (AllSink) {
    // No output slot exists; drive the tile from a sink's operand-0 storage,
    // or -- when register binding left it no operand in memory -- from its
    // output tile, which enumerates the same coordinates.
    using Ev0 = std::decay_t<decltype(evs.template get<0>())>;
    if constexpr (Ev0::NumOps > 0) {
      const auto it = evs.template get<0>().iter_view();
      team_for_each_coord(team, it, [=](auto coord) {
        lg_store_coord(evs, coord, std::index_sequence<Ms...>{});
      });
    } else {
      using Tile0 =
          member_out_tile_t<tuple_element_t<0, tuple_element_t<L, LevelsT>>>;
      const LgTileIter<decltype(make_tile_layout(Tile0{}, LayoutRight{}))> it{
          make_tile_layout(Tile0{}, LayoutRight{})};
      team_for_each_coord(team, it, [=](auto coord) {
        lg_store_coord(evs, coord, std::index_sequence<Ms...>{});
      });
    }
  } else {
    constexpr std::size_t Base0 = lg_member_base_v<LevelsT, L, 0>;
    const auto            out0  = store.template get<Base0>();
    team_for_each_coord(team, out0, [=](auto coord) {
      lg_store_coord(evs, coord, std::index_sequence<Ms...>{});
    });
  }
  team.team_barrier();
}

// One leaf of a general-contraction member as its evaluator reads it. A slot
// leaf is its scratch view with the node-space label of each STORAGE axis (a
// contraction producer stores canonically, so the storage order is looked up,
// not assumed); a functional leaf is the node itself, called at the global
// coordinate.
template <typename LevelsT, typename Node, std::size_t K, typename Store>
KOKKOS_FUNCTION auto lg_gc_leaf(const Node& node, const Store& store) {
  using Leaf       = tuple_element_t<K, typename Node::ops_tuple_t>;
  using NodeLabels = lg_gc_leaf_labels_t<Node, K>;
  if constexpr (has_node_tag_v<FunctionalTag, Leaf>) {
    return GcFuncLeaf<Leaf, NodeLabels>{node.operands.template get<K>()};
  } else {
    constexpr std::size_t S = Leaf::SlotIdx;
    static_assert(!lg_slot_is_register_v<LevelsT, S>,
                  "register node: on the team backend only a combine may read "
                  "it (its values are recomputed at the combine's coordinate); "
                  "a general contraction needs the tile in memory, so use "
                  "make_stage_node");
    using Canon = typename lg_slot_canon_modes<LevelsT, S,
                                               typename Leaf::modes_seq>::type;
    using StorageLabels =
        map_labels_t<Canon, typename Leaf::modes_seq, NodeLabels>;
    const auto view = store.template get<S>();
    return GcSlotLeaf<std::decay_t<decltype(view)>, StorageLabels>{view};
  }
}

// Where general-contraction member output slot S goes: its scratch tile, or --
// a STREAMED root (LevelPlan.hpp) -- straight into its output view, the one at
// its position among the roots. The value dims are the member's if its level
// is blocked, so the root sink can read the view's strides along them once.
template <typename LevelsT, typename RootsSeq, std::size_t S, typename Node,
          bool Blocked, typename Store, typename ViewArr>
KOKKOS_FUNCTION auto lg_gc_out(const Store& store, const ViewArr& views) {
  if constexpr (lg_slot_streamed_v<LevelsT, RootsSeq, S>) {
    constexpr std::size_t I = lg_root_position_v<LevelsT, RootsSeq, S>;
    using RootView          = std::decay_t<decltype(views[I])>;
    using Dims = std::conditional_t<Blocked, typename Node::value_dims_seq,
                                    std::integer_sequence<int>>;
    return GcRootOut<RootView, Node::Rank, Dims>(views[I]);
  } else {
    const auto view = store.template get<S>();
    return GcScratchOut<std::decay_t<decltype(view)>>{view};
  }
}

template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          typename GridModes, std::size_t RootR, std::size_t L, std::size_t M,
          bool Blocked, typename Store, typename ViewArr, std::size_t... Ks>
KOKKOS_FUNCTION auto lg_make_gc_member_impl(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const ViewArr& views,
    std::index_sequence<Ks...>) {
  using Node                 = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  constexpr std::size_t Base = lg_member_base_v<LevelsT, L, M>;

  using Gather   = gather_seq_t<typename Node::modes_seq, GridModes>;
  using OutTile  = member_out_tile_t<Node>;
  const auto idx = node_index<Node::Rank, RootR>(grid_idx, Gather{});

  Kokkos::Array<int, Node::Rank> origin{};
  for (int d = 0; d < Node::Rank; ++d) origin[d] = idx[d] * OutTile::extent(d);

  const auto& node = levels.template get<L>().template get<M>();
  const auto  leaves =
      DeviceTuple<decltype(lg_gc_leaf<LevelsT, Node, Ks>(node, store))...>{
          lg_gc_leaf<LevelsT, Node, Ks>(node, store)...};
  return make_general_contraction_evaluator<Node, Blocked>(
      leaves, lg_gc_out<LevelsT, RootsSeq, Base, Node, Blocked>(store, views),
      origin);
}

template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          typename GridModes, std::size_t RootR, std::size_t L, std::size_t M,
          bool Blocked, typename Store, typename ViewArr>
KOKKOS_FUNCTION auto lg_make_gc_member(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const ViewArr& views) {
  using Node = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  return lg_make_gc_member_impl<V, ES, LevelsT, RootsSeq, GridModes, RootR, L,
                                M, Blocked>(
      levels, store, grid_idx, views,
      std::make_index_sequence<static_cast<std::size_t>(Node::NumOps)>{});
}

// Whether a general-contraction level runs VALUE BLOCKS: its first member has
// value labels, and every member has the same value dims over the same output
// tile -- so one structural iteration drives them all. Otherwise the level
// runs entry by entry, exactly as without value labels.
template <typename LevelT, std::size_t... Ms>
constexpr bool lg_gc_level_blocked_impl(std::index_sequence<Ms...>) {
  using M0 = tuple_element_t<0, LevelT>;
  using V0 = typename M0::value_dims_seq;
  return V0::size() > 0 &&
         ((std::is_same_v<typename tuple_element_t<Ms, LevelT>::value_dims_seq,
                          V0> &&
           std::is_same_v<member_out_tile_t<tuple_element_t<Ms, LevelT>>,
                          member_out_tile_t<M0>>) &&
          ...);
}
template <typename LevelT>
inline constexpr bool lg_gc_level_blocked_v = lg_gc_level_blocked_impl<LevelT>(
    std::make_index_sequence<tuple_size_v<LevelT>>{});

// Every member's value block, then every member's store: lg_store_coord's
// two-phase issue, one structural coordinate at a time.
template <typename EvalsT, typename Coord, std::size_t... Ms>
KOKKOS_FUNCTION void lg_store_block(const EvalsT& evs, const Coord& coord0,
                                    std::index_sequence<Ms...>) {
  const DeviceTuple<decltype(evs.template get<Ms>().compute_block(coord0))...>
      vals{evs.template get<Ms>().compute_block(coord0)...};
  (evs.template get<Ms>().store_block(coord0, vals.template get<Ms>()), ...);
}

// A GENERAL-CONTRACTION level: the combine driver's shape -- every member's
// compute, then every member's store, one range over the shared output tile.
// A blocked level ranges over the tile's STRUCTURAL coordinates instead (the
// value dims removed), each call computing and storing a whole value block.
template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          typename GridModes, std::size_t RootR, std::size_t L, typename Store,
          typename ViewArr, typename Team, std::size_t... Ms>
KOKKOS_FUNCTION void lg_run_gc_level(const LevelsT& levels, const Store& store,
                                     const Kokkos::Array<int, RootR>& grid_idx,
                                     const ViewArr& views, const Team& team,
                                     std::index_sequence<Ms...>) {
  constexpr bool Blocked = lg_gc_level_blocked_v<tuple_element_t<L, LevelsT>>;
  auto           evs =
      DeviceTuple<decltype(lg_make_gc_member<V, ES, LevelsT, RootsSeq,
                                             GridModes, RootR, L, Ms, Blocked>(
          levels, store, grid_idx, views))...>{
          lg_make_gc_member<V, ES, LevelsT, RootsSeq, GridModes, RootR, L, Ms,
                            Blocked>(levels, store, grid_idx, views)...};

  if constexpr (Blocked) {
    using E0 = std::decay_t<decltype(evs.template get<0>())>;
    // A local copy: TeamVectorRange takes the count by reference, and a
    // static member bound to a reference has no definition in device code.
    const int n = E0::structural_size;
    Kokkos::parallel_for(Kokkos::TeamVectorRange(team, n), [=](int s) {
      lg_store_block(evs, E0::structural_coord(s),
                     std::index_sequence<Ms...>{});
    });
  } else {
    // A streamed member-0 slot has no storage, but its view still carries the
    // tile's layout, which is all the iteration reads.
    constexpr std::size_t Base0 = lg_member_base_v<LevelsT, L, 0>;
    const auto            out0  = store.template get<Base0>();
    team_for_each_coord(team, out0, [=](auto coord) {
      lg_store_coord(evs, coord, std::index_sequence<Ms...>{});
    });
  }
  team.team_barrier();
}

// One staged member's SOURCE view: the global subview it copies FROM. This is
// exactly what the staged evaluator builds internally before its own copy loop
// (Evaluator/Team.hpp), lifted out so a whole level's sources can be built
// before any of them is stored.
template <typename IdxView, typename Source>
struct GatherSlotView {
  IdxView idx;
  Source  source;

  KOKKOS_FUNCTION auto layout() const { return idx.layout(); }
  KOKKOS_FUNCTION int  size() const { return idx.size(); }
  template <typename Coord>
  KOKKOS_FUNCTION auto operator[](const Coord& c) const {
    return source(idx[c]);
  }
};

template <typename V, typename ES, typename LevelsT, typename GridModes,
          std::size_t RootR, std::size_t L, std::size_t M, typename Store,
          typename Team>
KOKKOS_FUNCTION auto lg_stage_src(const LevelsT&                   levels,
                                  const Kokkos::Array<int, RootR>& grid_idx,
                                  const Store& store, const Team& team) {
  using Node     = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  const auto& op = levels.template get<L>().template get<M>().operand_;
  if constexpr (has_node_tag_v<GatherTag, typename Node::operand_type>) {
    static_assert(
        !lg_slot_is_register_v<LevelsT, Node::operand_type::idx_type::SlotIdx>,
        "register node: a gather index must be in memory on the team "
        "backend; use make_index_node");
    const auto& iv =
        store.template get<Node::operand_type::idx_type::SlotIdx>();
    return GatherSlotView<std::decay_t<decltype(iv)>,
                          typename Node::operand_type::source_type>{iv,
                                                                    op.source_};
  } else {
    using Gather   = gather_seq_t<typename Node::modes_seq, GridModes>;
    const auto idx = node_index<Node::Rank, RootR>(grid_idx, Gather{});
    return make_evaluator<TeamPolicyTag<ES>>(op, member_out_tile_t<Node>{},
                                             team)(idx)
        .node()
        .storage_;
  }
}

template <std::size_t B, typename Src, typename Store, typename Coord,
          std::size_t... Os>
KOKKOS_FUNCTION void lg_copy_member(const Src& src, const Store& store,
                                    Coord coord, std::index_sequence<Os...>) {
  if constexpr (sizeof...(Os) == 1) {
    store.template get<B>()[coord] = src[coord];
  } else {
    const auto r = src[coord];
    ((store.template get<B + Os>()[coord] = r[Os]), ...);
  }
}

// Is are positions in `srcs`; Ms the members they belong to (the copied ones
// only -- a register member has no source here and is never stored).
template <typename LevelT, typename SrcsT, typename Store, typename Coord,
          std::size_t... Is, std::size_t... Bs, std::size_t... Ms>
KOKKOS_FUNCTION void lg_copy_coord(const SrcsT& srcs, const Store& store,
                                   Coord coord, std::index_sequence<Is...>,
                                   std::index_sequence<Ms...>,
                                   std::index_sequence<Bs...>) {
  (lg_copy_member<Bs>(srcs.template get<Is>(), store, coord,
                      std::make_index_sequence<static_cast<std::size_t>(
                          tuple_element_t<Ms, LevelT>::NumOut)>{}),
   ...);
}

// A STAGE level: every member's global -> scratch copy, in ONE TeamVectorRange.
//
// This is the whole reason staging is a level. Run separately, each copy is its
// own range and the SASS comes out L S L S L S ... -- every store waiting on
// the load eight instructions ahead of it, because nvcc does not overlap
// consecutive ranges. Building all the sources FIRST and storing them after
// puts every LDG in flight together (L L L S S S) and turns the largest
// long_scoreboard site in the kernel into one round trip instead of N.
//
// Legal only because lg_layout_space_impl already forced every member of the
// level to share one output tile layout, which is what makes a single range
// able to drive all of them.
//
// Ms are the members copied (lg_copied_members_t): register members are read
// by their combines instead, so a level of nothing but register nodes is no
// loop and no barrier at all.
template <typename V, typename ES, typename LevelsT, typename GridModes,
          std::size_t RootR, std::size_t L, typename Store, typename Team,
          std::size_t... Ms>
KOKKOS_FUNCTION void lg_run_staged_level(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const Team& team,
    std::index_sequence<Ms...>) {
  if constexpr (sizeof...(Ms) > 0) {
    const auto srcs = DeviceTuple<
        decltype(lg_stage_src<V, ES, LevelsT, GridModes, RootR, L, Ms>(
            levels, grid_idx, store, team))...>{
        lg_stage_src<V, ES, LevelsT, GridModes, RootR, L, Ms>(levels, grid_idx,
                                                              store, team)...};

    using bases     = std::index_sequence<lg_member_base_v<LevelsT, L, Ms>...>;
    const auto src0 = srcs.template get<0>();
    team_for_each_coord(team, src0, [=](auto coord) {
      lg_copy_coord<tuple_element_t<L, LevelsT>>(
          srcs, store, coord, std::make_index_sequence<sizeof...(Ms)>{},
          std::index_sequence<Ms...>{}, bases{});
    });
    team.team_barrier();
  }
}

// `views` are the designated outputs, in RootsSeq order: a general-contraction
// level streams a root straight into its view (LevelPlan.hpp); every other
// member kind ignores them.
template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          typename GridModes, std::size_t RootR, std::size_t L, typename Store,
          typename ViewArr, typename Team>
KOKKOS_FUNCTION void lg_run_level(const LevelsT& levels, const Store& store,
                                  const Kokkos::Array<int, RootR>& grid_idx,
                                  const ViewArr& views, const Team& team) {
  using LevelT             = tuple_element_t<L, LevelsT>;
  constexpr std::size_t NM = tuple_size_v<LevelT>;
  if constexpr (lg_all_staged_v<LevelT>) {
    lg_run_staged_level<V, ES, LevelsT, GridModes, RootR, L>(
        levels, store, grid_idx, team, lg_copied_members_t<LevelsT, L>{});
  } else if constexpr (lg_all_contraction_v<LevelT>) {
    lg_run_contraction_level<V, ES, LevelsT, L>(levels, store, team,
                                                std::make_index_sequence<NM>{});
  } else if constexpr (lg_all_general_v<LevelT>) {
    lg_run_gc_level<V, ES, LevelsT, RootsSeq, GridModes, RootR, L>(
        levels, store, grid_idx, views, team, std::make_index_sequence<NM>{});
  } else {
    lg_run_combine_level<V, ES, LevelsT, GridModes, RootR, L>(
        levels, store, grid_idx, team, std::make_index_sequence<NM>{});
  }
}

template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          typename GridModes, std::size_t RootR, typename Store,
          typename ViewArr, typename Team, std::size_t... Ls>
KOKKOS_FUNCTION void lg_run_all_levels(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const ViewArr& views,
    const Team& team, std::index_sequence<Ls...>) {
  (lg_run_level<V, ES, LevelsT, RootsSeq, GridModes, RootR, Ls>(
       levels, store, grid_idx, views, team),
   ...);
}

template <typename V, typename ES, typename LevelsT, typename GridModes,
          std::size_t RootR, std::size_t R, typename Store, typename Team,
          typename ViewT>
KOKKOS_FUNCTION void lg_store_root(const LevelsT& levels, const Store& store,
                                   const Kokkos::Array<int, RootR>& grid_idx,
                                   const Team& team, const ViewT& view) {
  constexpr std::size_t L = lg_slot_level_v<LevelsT, R>;
  constexpr std::size_t M = lg_slot_member_v<LevelsT, R>;
  using Node              = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  using Gather            = gather_seq_t<typename Node::modes_seq, GridModes>;
  static_assert(!lg_slot_is_register_v<LevelsT, R>,
                "register node: it cannot be a graph output on the team "
                "backend (it is never stored); use make_stage_node");

  using Tile = typename lg_member_decl_tile<Node>::type;

  const auto idx   = node_index<Node::Rank, RootR>(grid_idx, Gather{});
  auto       seval = make_evaluator<TeamPolicyTag<ES>>(
      make_interm_node(store.template get<R>()), StoreTag<Tile>{Tile{}}, team);
  seval(idx, view, output_perm_seq<Node>());
}

// A streamed root was written to its view by its own level; only the others
// are copied out of scratch here.
template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          typename GridModes, std::size_t RootR, std::size_t R, typename Store,
          typename Team, typename ViewT>
KOKKOS_FUNCTION void lg_store_root_unless_streamed(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const Team& team,
    const ViewT& view) {
  if constexpr (!lg_slot_streamed_v<LevelsT, RootsSeq, R>)
    lg_store_root<V, ES, LevelsT, GridModes, RootR, R>(levels, store, grid_idx,
                                                       team, view);
}
template <typename V, typename ES, typename LevelsT, typename RootsSeq,
          typename GridModes, std::size_t RootR, typename Store, typename Team,
          typename ViewArr, std::size_t... Rs, std::size_t... Is>
KOKKOS_FUNCTION void lg_store_roots_impl(
    const LevelsT& levels, const Store& store,
    const Kokkos::Array<int, RootR>& grid_idx, const Team& team,
    const ViewArr& views, std::index_sequence<Rs...>,
    std::index_sequence<Is...>) {
  (lg_store_root_unless_streamed<V, ES, LevelsT, RootsSeq, GridModes, RootR,
                                 Rs>(levels, store, grid_idx, team, views[Is]),
   ...);
}

template <typename V, typename ES, typename LevelsT, typename GridModes,
          std::size_t RootR, typename Store, typename Team, typename ViewArr,
          std::size_t... Rs>
KOKKOS_FUNCTION void lg_store_roots(const LevelsT& levels, const Store& store,
                                    const Kokkos::Array<int, RootR>& grid_idx,
                                    const Team& team, const ViewArr& views,
                                    std::index_sequence<Rs...> roots) {
  lg_store_roots_impl<V, ES, LevelsT, std::index_sequence<Rs...>, GridModes,
                      RootR>(levels, store, grid_idx, team, views, roots,
                             std::make_index_sequence<sizeof...(Rs)>{});
}

// A streamed root is written at (tile origin + local coordinate) with no edge
// guard, as the scratch-to-global root store assumes too (subview_tile): every
// tile must lie inside the view. Checked host-side, once per launch.
template <typename LevelsT, typename RootsSeq, std::size_t R, typename ViewT>
void lg_check_streamed_root(const ViewT& view) {
  if constexpr (lg_slot_streamed_v<LevelsT, RootsSeq, R>) {
    using Node = typename lg_slot_member_node<LevelsT, R>::type;
    using Tile = member_out_tile_t<Node>;
    static_assert(static_cast<int>(ViewT::rank) == Node::Rank,
                  "LevelGraph::execute: a designated output view's rank must "
                  "equal its node's number of output labels");
    for (int d = 0; d < Node::Rank; ++d)
      assert(static_cast<int>(view.extent(d)) % Tile::extent(d) == 0 &&
             "LevelGraph::execute: a streamed output's extent is not a "
             "multiple of its tile along some label -- size the tensor to a "
             "multiple of the tile");
  }
  (void)view;
}
template <typename LevelsT, typename RootsSeq, typename ViewArr,
          std::size_t... Rs, std::size_t... Is>
void lg_check_streamed_roots(const ViewArr& views, std::index_sequence<Rs...>,
                             std::index_sequence<Is...>) {
  (lg_check_streamed_root<LevelsT, RootsSeq, Rs>(views[Is]), ...);
  (void)views;
}

// The grid's MODES: the map's labels filtered to those this graph actually
// carries, in map order.
//
// Not simply "every label in the map" -- a map may legitimately be shared by
// graphs that use different subsets of it, and a label no input carries has no
// extent to give. Taking the map wholesale makes such a label's tile count zero
// and collapses the league to zero teams, which is a silent wrong answer rather
// than an error. (That is not hypothetical; it is what the first version of
// this did, and LevelGraphDeclaredOrder.CombineFnSeesGlobalCoordinate caught
// it.)
// A general-contraction member reads its functional leaves directly, so they
// are inputs too: their labels (in the node's label space) enter the grid like
// a stage's.
template <typename Node, std::size_t... Ks>
constexpr bool lg_gc_carries(int32_t l, std::index_sequence<Ks...>) {
  return ((has_node_tag_v<FunctionalTag,
                          tuple_element_t<Ks, typename Node::ops_tuple_t>> &&
           arr_contains(seq_to_array(lg_gc_leaf_labels_t<Node, Ks>{}), l)) ||
          ...);
}
template <typename Node>
constexpr bool lg_member_carries(int32_t l) {
  if constexpr (has_node_tag_v<StagedTag, Node>)
    return arr_contains(seq_to_array(typename Node::modes_seq{}), l);
  else if constexpr (has_node_tag_v<GeneralContractionTag, Node>)
    return lg_gc_carries<Node>(
        l, std::make_index_sequence<static_cast<std::size_t>(Node::NumOps)>{});
  else
    return false;
}
template <typename LevelT, std::size_t... Ms>
constexpr bool lg_level_carries(int32_t l, std::index_sequence<Ms...>) {
  return (false || ... || lg_member_carries<tuple_element_t<Ms, LevelT>>(l));
}

// Extents enter the graph through STAGED members -- they are the only ones that
// read a real tensor -- so the grid's labels and its extents both come from
// them, wherever in the level list they sit.
template <typename LevelsT, std::size_t... Ls>
constexpr bool lg_label_carried(int32_t l, std::index_sequence<Ls...>) {
  bool found = false;
  ((found = found || lg_level_carries<tuple_element_t<Ls, LevelsT>>(
                         l, std::make_index_sequence<
                                tuple_size_v<tuple_element_t<Ls, LevelsT>>>{})),
   ...);
  return found;
}

template <typename LT, typename LevelsT>
constexpr std::size_t lg_grid_rank() {
  constexpr auto all = seq_to_array(label_seq_t<LT>{});
  using stage_seq    = std::make_index_sequence<tuple_size_v<LevelsT>>;
  std::size_t n      = 0;
  for (std::size_t i = 0; i < all.size(); ++i)
    if (label_gridded_of<LT>(all[i]) &&
        lg_label_carried<LevelsT>(all[i], stage_seq{}))
      ++n;
  return n;
}

template <typename LT, typename LevelsT>
constexpr auto lg_grid_labels() {
  constexpr auto all = seq_to_array(label_seq_t<LT>{});
  using stage_seq    = std::make_index_sequence<tuple_size_v<LevelsT>>;
  std::array<int32_t, lg_grid_rank<LT, LevelsT>()> out{};
  std::size_t                                      n = 0;
  for (std::size_t i = 0; i < all.size(); ++i)
    if (label_gridded_of<LT>(all[i]) &&
        lg_label_carried<LevelsT>(all[i], stage_seq{}))
      out[n++] = all[i];
  return out;
}

template <typename LT, typename LevelsT>
using lg_grid_modes_t = array_to_seq_t<lg_grid_labels<LT, LevelsT>()>;

template <typename LT, typename LevelsT>
using lg_grid_tile_t =
    typename Impl::TileFromLabels<LT, lg_grid_modes_t<LT, LevelsT>>::type;

// The grid's per-label extents, gathered from the stage inputs.
//
// Tiles are compile-time (the map) but extents are not -- they come from the
// views the caller staged. So this walks the stages and records, for each label
// it carries, that input's extent along it. Two inputs disagreeing about a
// label is a graph-level error: the label would have two different tile counts
// and no single grid could index both.
template <typename LT, typename GridModes, typename ModesSeq, std::size_t N,
          typename StageNode>
void lg_note_extents(std::array<int, N>& ext, std::array<bool, N>& seen,
                     const StageNode& n) {
  constexpr auto grid  = seq_to_array(GridModes{});
  constexpr auto modes = seq_to_array(ModesSeq{});
  const auto     shape = n.shape();
  for (std::size_t d = 0; d < modes.size(); ++d) {
    int slot = -1;
    for (std::size_t g = 0; g < grid.size(); ++g)
      if (grid[g] == modes[d]) slot = static_cast<int>(g);
    if (slot < 0) {
      // Declared LabelWhole, so it is not a grid mode and every team indexes 0
      // along it. If the tensor is actually longer than the tile, that is a
      // SILENT wrong answer -- every team would compute the first tile -- so
      // this is checked unconditionally rather than under assert, which a
      // release build would drop.
      if (shape[d] > label_tile_of<LT>(modes[d]))
        Kokkos::abort(
            "level graph: a label declared LabelWhole is longer than its tile, "
            "so it needs to be gridded -- declare it LabelTile instead");
      continue;
    }
    if (seen[static_cast<std::size_t>(slot)])
      assert(ext[static_cast<std::size_t>(slot)] == shape[d] &&
             "grid: two inputs disagree on a label's extent");
    ext[static_cast<std::size_t>(slot)]  = shape[d];
    seen[static_cast<std::size_t>(slot)] = true;
  }
}

template <typename LT, typename GridModes, std::size_t N, typename Node,
          std::size_t... Ks>
void lg_note_gc_extents(std::array<int, N>& ext, std::array<bool, N>& seen,
                        const Node& node, std::index_sequence<Ks...>) {
  ((void)([&] {
     using Leaf = tuple_element_t<Ks, typename Node::ops_tuple_t>;
     if constexpr (has_node_tag_v<FunctionalTag, Leaf>)
       lg_note_extents<LT, GridModes, lg_gc_leaf_labels_t<Node, Ks>, N>(
           ext, seen, node.operands.template get<Ks>());
   }()),
   ...);
}

template <typename LT, typename GridModes, std::size_t N, typename LevelT,
          std::size_t... Ms>
void lg_note_level_extents(std::array<int, N>& ext, std::array<bool, N>& seen,
                           const LevelT& lv, std::index_sequence<Ms...>) {
  ((void)([&] {
     using Member = tuple_element_t<Ms, LevelT>;
     if constexpr (has_node_tag_v<StagedTag, Member>)
       lg_note_extents<LT, GridModes, typename Member::modes_seq, N>(
           ext, seen, lv.template get<Ms>());
     else if constexpr (has_node_tag_v<GeneralContractionTag, Member>)
       lg_note_gc_extents<LT, GridModes, N, Member>(
           ext, seen, lv.template get<Ms>(),
           std::make_index_sequence<static_cast<std::size_t>(
               Member::NumOps)>{});
   }()),
   ...);
}

template <typename LT, typename LevelsT, std::size_t... Ls>
Kokkos::Array<int, lg_grid_rank<LT, LevelsT>()> lg_grid_shape(
    const LevelsT& levels, std::index_sequence<Ls...>) {
  constexpr std::size_t N = lg_grid_rank<LT, LevelsT>();
  using GridModes         = lg_grid_modes_t<LT, LevelsT>;
  std::array<int, N>  ext{};
  std::array<bool, N> seen{};
  (lg_note_level_extents<LT, GridModes, N>(
       ext, seen, levels.template get<Ls>(),
       std::make_index_sequence<tuple_size_v<tuple_element_t<Ls, LevelsT>>>{}),
   ...);
  Kokkos::Array<int, N> out{};
  for (std::size_t d = 0; d < N; ++d) {
    assert(seen[d] && "grid: a grid mode has no extent");
    out[d] = ext[d];
  }
  return out;
}

// League size: the product of every label's tile count. A label whose extent
// equals its tile contributes exactly 1, which is how a mode that is not really
// gridded costs nothing but a factor of one.
template <typename LT, typename GridModes, std::size_t N>
bool lg_every_tile_whole(const Kokkos::Array<int, N>& shape) {
  constexpr auto grid = seq_to_array(GridModes{});
  for (std::size_t d = 0; d < N; ++d)
    if (shape[d] % label_tile_of<LT>(grid[d]) != 0) return false;
  return true;
}

template <typename GridTile, std::size_t N>
int lg_league_size(const Kokkos::Array<int, N>& shape) {
  int total = 1;
  for (std::size_t d = 0; d < N; ++d) {
    const int t = GridTile::extent(static_cast<int>(d));
    total *= (shape[d] + t - 1) / t;
  }
  return total;
}

// Padded with `int` so index 0 exists even with zero views (a graph whose
// last level is all sinks). For any real view, index 0 is the first view and
// the pad is never selected; with zero views ViewT is int and the array is
// empty, so storing the (empty) roots is a no-op that never indexes it.
template <typename... ViewTs>
auto lg_view_array(const ViewTs&... views) {
  using ViewT = std::tuple_element_t<0, std::tuple<ViewTs..., int>>;
  static_assert((std::is_same_v<ViewT, ViewTs> && ...),
                "LevelGraph::execute: output views must share one type");
  return Kokkos::Array<ViewT, sizeof...(ViewTs)>{views...};
}

template <typename V, typename ES, typename LT, typename LevelsT, int Level,
          typename RootsSeq, typename... ViewTs>
int lg_execute_at(const LevelsT& levels, std::size_t bytes, int team_size,
                  RootsSeq roots, const ViewTs&... views) {
  using member_t            = team_member_t<ES>;
  constexpr std::size_t NL  = tuple_size_v<LevelsT>;
  constexpr std::size_t NLS = lg_num_slots_v<LevelsT>;
  // The grid is the LABEL SET, not a designated node: every label the map
  // knows is a grid mode, and a label whose extent equals its tile just has one
  // tile. Nothing has to be staged last, and reordering the stages cannot
  // silently change which modes are iterated.
  using GridModes     = lg_grid_modes_t<LT, LevelsT>;
  using GridTile      = lg_grid_tile_t<LT, LevelsT>;
  constexpr int RootR = static_cast<int>(GridModes::size());

  using level_slot_seq = std::make_index_sequence<NLS>;
  using level_seq      = std::make_index_sequence<NL>;

  const LevelsT ld = levels;

  const auto grid_shape = lg_grid_shape<LT>(levels, level_seq{});
  if (!lg_every_tile_whole<LT, GridModes>(grid_shape))
    Kokkos::abort(
        "level graph (Team): a gridded label's extent is not a multiple of its "
        "tile; pad the extent, or use the CuTe backend");
  const int wk = lg_league_size<GridTile>(grid_shape);

  Kokkos::TeamPolicy<ES> policy =
      team_size > 0 ? Kokkos::TeamPolicy<ES>(wk, team_size)
                    : Kokkos::TeamPolicy<ES>(wk, Kokkos::AUTO);
  policy.set_scratch_size(Level, Kokkos::PerTeam(static_cast<int>(bytes)));

  const auto varr = lg_view_array(views...);
  lg_check_streamed_roots<LevelsT, RootsSeq>(
      varr, roots, std::make_index_sequence<sizeof...(ViewTs)>{});

  Kokkos::parallel_for(
      "TensorOperations::execute_level_graph", policy,
      KOKKOS_LAMBDA(const member_t& team) {
        const auto grid_idx = decode_tile_index<RootR>(
            static_cast<int>(team.league_rank()), grid_shape, GridTile{});

        auto store =
            lg_carve<V, ES, LevelsT, RootsSeq, Level>(team, level_slot_seq{});

        lg_run_all_levels<V, ES, LevelsT, RootsSeq, GridModes, RootR>(
            ld, store, grid_idx, varr, team, level_seq{});
        lg_store_roots<V, ES, LevelsT, GridModes, RootR>(ld, store, grid_idx,
                                                         team, varr, roots);
      });
  return wk;
}

template <typename V, typename ES, typename LT, typename LevelsT,
          typename RootsSeq, typename... ViewTs>
int lg_execute(const LevelsT& levels, std::size_t bytes, int team_size,
               RootsSeq roots, const ViewTs&... views) {
  const int level = team_scratch_level<ES>(bytes);
  if (level < 0)
    Kokkos::abort(
        "level graph: the slot store exceeds this backend's team scratch at "
        "every level; use a smaller tile");
  return level == 0 ? lg_execute_at<V, ES, LT, LevelsT, 0>(
                          levels, bytes, team_size, roots, views...)
                    : lg_execute_at<V, ES, LT, LevelsT, 1>(
                          levels, bytes, team_size, roots, views...);
}

template <int Rank, typename NodeTile, typename GridTile, std::size_t GridRank>
bool lg_index_ok(const NodeTile& nt, const Kokkos::Array<int, Rank>& nshape,
                 const GridTile& gt, const Kokkos::Array<int, GridRank>& gshape,
                 const std::array<int, Rank>& g) {
  for (int i = 0; i < Rank; ++i) {
    if (g[i] < 0) {
      if (tile_count_along(nt, i, nshape[i]) != 1) return false;
    } else {
      if (nt.extent(i) != gt.extent(static_cast<std::size_t>(g[i])))
        return false;
      if (nshape[i] != gshape[static_cast<std::size_t>(g[i])]) return false;
    }
  }
  return true;
}

}  // namespace Impl

}  // namespace TensorOperations
