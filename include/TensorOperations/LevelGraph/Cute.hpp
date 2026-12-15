#pragma once
#include <TensorOperations/CutePointMap.hpp>
#include <TensorOperations/Evaluator.hpp>
#include <TensorOperations/LevelGraph/Team.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <Kokkos_Core.hpp>

namespace TensorOperations {
namespace Impl {

inline constexpr std::size_t lg_cute_default_smem_bytes = 48 * 1024;

struct LinearTileScheduler {
  static dim3 grid(int league) { return dim3(static_cast<unsigned>(league)); }

  template <std::size_t RootR, typename GridTile>
  __device__ static Kokkos::Array<int, RootR> tile_coord(
      const Kokkos::Array<int, RootR>& shape) {
    return decode_tile_index<static_cast<int>(RootR)>(
        static_cast<int>(blockIdx.x), shape, GridTile{});
  }
};

template <typename LevelT>
inline constexpr bool lg_cute_level_supported_v =
    lg_all_staged_v<LevelT> || lg_all_contraction_v<LevelT> ||
    lg_all_combine_v<LevelT>;

template <typename LevelsT, std::size_t... Ls>
constexpr bool lg_cute_supported(std::index_sequence<Ls...>) {
  return (lg_cute_level_supported_v<tuple_element_t<Ls, LevelsT>> && ...);
}

template <typename Operand, int R, typename Tag = typename Operand::node_tag>
struct lg_cute_stage_order {
  static_assert(has_node_tag_v<InputTag, Operand>,
                "CuTe level graph: a staged operand must be a View-backed or "
                "functional input node");
  using type = view_contiguity_t<
      R, typename std::decay_t<
             decltype(std::declval<Operand>().handle)>::array_layout>;
};

template <typename Operand, int R>
struct lg_cute_stage_order<Operand, R, FunctionalTag> {
  using type = order_contiguity_t<R, typename Operand::order_tag>;
};

template <typename T, bool = cute::is_tuple<T>::value>
struct cute_first_leaf {
  using type = T;
};
template <typename T>
struct cute_first_leaf<T, true> {
  using type = typename cute_first_leaf<
      std::remove_cvref_t<decltype(cute::get<0>(std::declval<T>()))>>::type;
};

template <typename Layout, int Mode>
using cute_mode_shape_t = std::remove_cvref_t<decltype(cute::get<Mode>(
    std::declval<const Layout&>().shape()))>;
template <typename Layout, int Mode>
using cute_mode_stride_t = std::remove_cvref_t<decltype(cute::get<Mode>(
    std::declval<const Layout&>().stride()))>;
template <typename Layout, int Mode>
using cute_first_stride_t =
    typename cute_first_leaf<cute_mode_stride_t<Layout, Mode>>::type;

template <int Mode, bool Static>
struct lg_cute_source_default_tv_stride {
  static_assert(Static,
                "level graph (CuTe): DefaultTV on a source orders its modes by "
                "the stride of each mode's first leaf, and this mode's is a "
                "runtime value; give make_stage_node, make_register_node or "
                "make_index_node an explicit thread-value layout");
  static constexpr bool ok = Static;
};

template <typename Leaf>
constexpr long long lg_cute_static_stride() {
  if constexpr (cute::is_static<Leaf>::value)
    return static_cast<long long>(Leaf::value);
  else
    return 0;
}

// DefaultTV on a source sorts its modes by the stride of their first leaf, so
// the thread layout walks the tile in the source's memory order.
template <typename Layout, std::size_t... Ms>
constexpr auto lg_cute_source_order(std::index_sequence<Ms...>) {
  constexpr std::size_t R = sizeof...(Ms);
  // Reading `ok` instantiates each mode's check; a runtime stride reports
  // itself there, naming the mode.
  [[maybe_unused]] constexpr bool all_static =
      (lg_cute_source_default_tv_stride<
           static_cast<int>(Ms),
           cute::is_static<
               cute_first_stride_t<Layout, static_cast<int>(Ms)>>::value>::ok &&
       ...);
  const long long    stride[] = {lg_cute_static_stride<
      cute_first_stride_t<Layout, static_cast<int>(Ms)>>()...};
  std::array<int, R> order{};
  for (std::size_t d = 0; d < R; ++d) order[d] = static_cast<int>(d);
  for (std::size_t a = 1; a < R; ++a)
    for (std::size_t b = a; b > 0 && stride[order[b]] < stride[order[b - 1]];
         --b)
      std::swap(order[b], order[b - 1]);
  return order;
}

template <typename Tensor>
using lg_cute_source_order_t =
    array_to_seq_t<lg_cute_source_order<typename Tensor::layout_type>(
        std::make_index_sequence<static_cast<std::size_t>(
            cute::rank_v<typename Tensor::layout_type>)>{})>;

template <typename Operand, int R>
struct lg_cute_stage_order<Operand, R, SourceTag> {
  using type = lg_cute_source_order_t<
      typename graph_source_traits<typename Operand::source_type>::tensor_type>;
};

template <typename Operand, int R>
struct lg_cute_stage_order<Operand, R, CuteExportTag> {
  using type = lg_cute_source_order_t<typename Operand::tensor_type>;
};

template <typename TV, std::size_t N>
constexpr bool lg_cute_tv_covers_tile() {
  if constexpr (!cute::is_static<TV>::value || cute::rank_v<TV> != 2)
    return true;
  else
    return cute_tv_is_bijection<TV, N>();
}

template <typename Node, int NumThreads, typename TV = typename Node::tv_type>
struct lg_cute_stage {
  using tile_shape = cute_shape_of_t<member_out_tile_t<Node>>;
  static constexpr std::size_t tile_size =
      decltype(cute::size(tile_shape{}))::value;

  static_assert(cute::is_static<TV>::value,
                "level graph (CuTe): a stage node's thread-value layout must "
                "be static");
  static_assert(cute::rank_v<TV> == 2,
                "level graph (CuTe): a thread-value layout has exactly two "
                "modes, (thread, value)");
  static_assert(lg_cute_tv_covers_tile<TV, tile_size>(),
                "level graph (CuTe): a stage node's thread-value layout must "
                "cover every coordinate of its tile exactly once");

  using part = CuteTVPartitioner<TV>;
  __device__ static part make() {
    return {TV{}, static_cast<int>(threadIdx.x)};
  }
};

template <typename OutModes, typename NodeModes, typename TileShape,
          typename GridModes>
constexpr auto lg_cute_static_ext() {
  constexpr auto o = seq_to_array(OutModes{});
  constexpr auto n = seq_to_array(NodeModes{});
  constexpr auto g = seq_to_array(GridModes{});
  constexpr auto t =
      cute_static_extents<TileShape>(std::make_index_sequence<n.size()>{});
  std::array<int, o.size()> e{};
  for (std::size_t d = 0; d < o.size(); ++d) {
    bool gridded = false;
    for (std::size_t k = 0; k < g.size(); ++k)
      gridded = gridded || g[k] == o[d];
    e[d] = 0;
    if (!gridded)
      for (std::size_t k = 0; k < n.size(); ++k)
        if (n[k] == o[d]) e[d] = t[k];
  }
  return e;
}

template <typename OutModes, typename NodeModes, typename TileShape,
          typename GridModes>
using lg_cute_static_ext_t = array_to_seq_t<
    lg_cute_static_ext<OutModes, NodeModes, TileShape, GridModes>()>;

template <typename Node, typename GridModes>
using lg_cute_input_ext_t =
    lg_cute_static_ext_t<typename Node::modes_seq, typename Node::modes_seq,
                         cute_shape_of_t<member_out_tile_t<Node>>, GridModes>;

template <typename Node>
constexpr bool lg_cute_global_input() {
  if constexpr (has_node_tag_v<StagedTag, Node>)
    return has_node_tag_v<InputTag, typename Node::operand_type>;
  else
    return false;
}

template <typename Node>
inline constexpr bool lg_cute_global_input_v = lg_cute_global_input<Node>();

template <typename Node, int NumThreads>
struct lg_cute_stage<Node, NumThreads, DefaultTV> {
  using tile_shape = cute_shape_of_t<member_out_tile_t<Node>>;
  using order      = typename lg_cute_stage_order<typename Node::operand_type,
                                                  Node::Rank>::type;
  using thr_layout = cute_thr_layout_t<tile_shape, order, NumThreads>;
  using part       = CuteThreadPartitioner<thr_layout>;
  __device__ static part make() {
    return {thr_layout{}, static_cast<int>(threadIdx.x)};
  }
};

template <typename Tile>
constexpr int lg_cute_mode_fit(int first, int last, int budget) {
  int best = 1, prefix = 1;
  for (int k = first; k < last && prefix <= budget; ++k) {
    const int e = Tile::extent(k);
    for (int d = 1; d <= e; ++d)
      if (e % d == 0 && prefix * d <= budget && prefix * d > best)
        best = prefix * d;
    prefix *= e;
  }
  return best;
}

template <typename Node>
struct lg_cute_default_mma {
  using V                     = typename Node::value_type;
  using Tile                  = member_out_tile_t<Node>;
  static constexpr int Budget = Node::mma_type::budget;
  static constexpr int FreeA  = Node::node_a_type::Rank - Node::NumContracted;
  static constexpr int TM     = lg_cute_mode_fit<Tile>(0, FreeA, Budget);
  static constexpr int TN =
      lg_cute_mode_fit<Tile>(FreeA, Node::Rank, Budget / TM);
  using type = decltype(cute::make_tiled_mma(
      cute::UniversalFMA<V, V, V>{},
      cute::Layout<cute::Shape<cute::Int<TM>, cute::Int<TN>, cute::_1>>{}));
};

template <typename Node>
using lg_cute_mma_t = typename std::conditional_t<
    is_default_mma_v<typename Node::mma_type>, lg_cute_default_mma<Node>,
    std::type_identity<typename Node::mma_type>>::type;

template <typename Node>
__device__ lg_cute_mma_t<Node> lg_cute_mma(const Node& n) {
  if constexpr (is_default_mma_v<typename Node::mma_type>)
    return {};
  else
    return n.mma;
}

inline constexpr int lg_cute_no_mma_threads = 128;

template <typename Node>
constexpr int lg_cute_member_threads() {
  if constexpr (has_node_tag_v<ContractionTag, Node>)
    return static_cast<int>(
        decltype(cute::size(std::declval<lg_cute_mma_t<Node>>()))::value);
  else if constexpr (has_node_tag_v<StagedTag, Node>) {
    if constexpr (is_default_tv_v<typename Node::tv_type> ||
                  !cute::is_static<typename Node::tv_type>::value)
      return 0;
    else
      return static_cast<int>(
          decltype(cute::size<0>(typename Node::tv_type{}))::value);
  } else
    return 0;
}

template <typename LevelT, std::size_t... Ms>
constexpr int lg_cute_level_threads(std::index_sequence<Ms...>) {
  int n = 0;
  ((n = std::max(n, lg_cute_member_threads<tuple_element_t<Ms, LevelT>>())),
   ...);
  return n;
}

template <typename LevelsT, std::size_t... Ls>
constexpr int lg_cute_graph_threads(std::index_sequence<Ls...>) {
  int n = 0;
  ((n = std::max(n, lg_cute_level_threads<tuple_element_t<Ls, LevelsT>>(
                        std::make_index_sequence<
                            tuple_size_v<tuple_element_t<Ls, LevelsT>>>{}))),
   ...);
  return n > 0 ? n : lg_cute_no_mma_threads;
}

template <typename LevelsT>
inline constexpr int lg_cute_num_threads_v = lg_cute_graph_threads<LevelsT>(
    std::make_index_sequence<tuple_size_v<LevelsT>>{});

template <typename Node, int NumThreads, typename Tag = typename Node::node_tag>
struct lg_cute_producer;

template <typename Node, int NumThreads>
struct lg_cute_producer<Node, NumThreads, StagedTag> {
  using S          = lg_cute_stage<Node, NumThreads>;
  using tile_shape = typename S::tile_shape;
  using part       = typename S::part;

  __device__ static part make(const Node&) { return S::make(); }
};

template <typename Node, int NumThreads>
struct lg_cute_producer<Node, NumThreads, ContractionTag> {
  using mma                  = lg_cute_mma_t<Node>;
  static constexpr int FreeA = Node::node_a_type::Rank - Node::NumContracted;
  using tile_shape           = cute_shape_of_t<member_out_tile_t<Node>>;
  using part                 = CuteMmaPartitioner<mma, FreeA>;

  __device__ static part make(const Node& n) {
    return {lg_cute_mma(n), static_cast<int>(threadIdx.x)};
  }
};

template <typename LevelsT, std::size_t S>
using lg_cute_slot_node_t = typename lg_slot_member_node<LevelsT, S>::type;

template <typename LevelsT, std::size_t S>
__device__ const auto& lg_cute_slot_node(const LevelsT& levels) {
  return levels.template get<lg_slot_level_v<LevelsT, S>>()
      .template get<lg_slot_member_v<LevelsT, S>>();
}

template <typename LevelsT, std::size_t L, std::size_t M, int N>
struct lg_cute_combine_plan;

template <typename Node>
constexpr long lg_cute_gather_idx_slot() {
  if constexpr (!has_node_tag_v<StagedTag, Node>)
    return -1;
  else if constexpr (!has_node_tag_v<GatherTag, typename Node::operand_type>)
    return -1;
  else
    return static_cast<long>(Node::operand_type::idx_type::SlotIdx);
}

template <typename LevelsT, std::size_t S>
inline constexpr long lg_cute_gather_idx_slot_v =
    lg_cute_gather_idx_slot<lg_cute_slot_node_t<LevelsT, S>>();

template <typename LevelsT, std::size_t S, int N>
struct lg_cute_direct_slot_producer {
  using P          = lg_cute_producer<lg_cute_slot_node_t<LevelsT, S>, N>;
  using tile_shape = typename P::tile_shape;
  using part       = typename P::part;

  __device__ static part make(const LevelsT& levels) {
    return P::make(lg_cute_slot_node<LevelsT, S>(levels));
  }
};

template <typename LevelsT, std::size_t S, int N,
          typename Tag = typename lg_cute_slot_node_t<LevelsT, S>::node_tag>
struct lg_cute_slot_producer : lg_cute_direct_slot_producer<LevelsT, S, N> {};

template <typename LevelsT, std::size_t S, int N>
struct lg_cute_slot_producer<LevelsT, S, N, CombineTag>
    : lg_cute_combine_plan<LevelsT, lg_slot_level_v<LevelsT, S>,
                           lg_slot_member_v<LevelsT, S>, N> {};

template <typename LevelsT, std::size_t S, int N,
          long I = lg_cute_gather_idx_slot_v<LevelsT, S>>
struct lg_cute_staged_slot_producer
    : lg_cute_slot_producer<LevelsT, static_cast<std::size_t>(I), N> {};
template <typename LevelsT, std::size_t S, int N>
struct lg_cute_staged_slot_producer<LevelsT, S, N, -1>
    : lg_cute_direct_slot_producer<LevelsT, S, N> {};

template <typename LevelsT, std::size_t S, int N>
struct lg_cute_slot_producer<LevelsT, S, N, StagedTag>
    : lg_cute_staged_slot_producer<LevelsT, S, N> {};

template <typename T, bool = has_node_tag_v<StagedTag, T>>
struct lg_cute_node_tv {
  using type = DefaultTV;
};
template <typename T>
struct lg_cute_node_tv<T, true> {
  using type = typename T::tv_type;
};

template <typename LevelsT, std::size_t S,
          long I = lg_cute_gather_idx_slot_v<LevelsT, S>>
struct lg_cute_slot_tv {
  using type =
      typename lg_cute_slot_tv<LevelsT, static_cast<std::size_t>(I)>::type;
};
template <typename LevelsT, std::size_t S>
struct lg_cute_slot_tv<LevelsT, S, -1> {
  using type = typename lg_cute_node_tv<lg_cute_slot_node_t<LevelsT, S>>::type;
};
template <typename LevelsT, std::size_t S>
using lg_cute_slot_tv_t = typename lg_cute_slot_tv<LevelsT, S>::type;

template <int R, std::size_t... Is>
auto lg_cute_right_order(std::index_sequence<Is...>)
    -> std::integer_sequence<int, (R - 1 - static_cast<int>(Is))...>;

template <typename LevelsT, std::size_t L, std::size_t M, int N>
struct lg_cute_combine_plan {
  using Node   = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  using CModes = typename Node::modes_seq;
  static constexpr std::size_t NumOps = static_cast<std::size_t>(Node::NumOps);
  using tile_shape = cute_shape_of_t<member_out_tile_t<Node>>;
  using thr_layout =
      cute_thr_layout_t<tile_shape,
                        decltype(lg_cute_right_order<Node::Rank>(
                            std::make_index_sequence<Node::Rank>{})),
                        N>;

  template <std::size_t K>
  using op_t = tuple_element_t<K, typename Node::ops_tuple_t>;
  template <std::size_t K>
  static constexpr std::size_t slot = op_t<K>::SlotIdx;
  template <std::size_t K>
  using canon_t =
      typename lg_slot_canon_modes<LevelsT, slot<K>,
                                   typename op_t<K>::modes_seq>::type;
  template <std::size_t K>
  using producer_t = lg_cute_slot_producer<LevelsT, slot<K>, N>;

  template <std::size_t K>
  using producer_node_t = lg_cute_slot_node_t<LevelsT, slot<K>>;

  template <std::size_t K>
  static constexpr bool staged_tv() {
    if constexpr (!has_node_tag_v<StagedTag, producer_node_t<K>>)
      return false;
    else
      return !is_default_tv_v<lg_cute_slot_tv_t<LevelsT, slot<K>>>;
  }

  template <std::size_t K>
  static constexpr bool eligible() {
    return !staged_tv<K>() && std::is_same_v<canon_t<K>, CModes> &&
           std::is_same_v<typename op_t<K>::modes_seq, CModes> &&
           std::is_same_v<typename producer_t<K>::tile_shape, tile_shape>;
  }

  template <std::size_t K>
  static constexpr bool point_fragment() {
    if constexpr (!has_node_tag_v<ContractionTag, producer_node_t<K>> &&
                  !staged_tv<K>())
      return false;
    else
      return same_label_set_v<canon_t<K>, CModes> &&
             std::is_same_v<typename op_t<K>::modes_seq, CModes>;
  }

  template <std::size_t K, bool = point_fragment<K>(), bool = staged_tv<K>()>
  struct point_tv {
    using type = void;
  };
  template <std::size_t K>
  struct point_tv<K, true, false> {
    using type =
        cute_point_tv_t<typename lg_cute_producer<producer_node_t<K>, N>::mma,
                        CModes, canon_t<K>, tile_shape>;
  };
  template <std::size_t K>
  struct point_tv<K, true, true> {
    using type = cute_point_tv_of_t<lg_cute_slot_tv_t<LevelsT, slot<K>>, CModes,
                                    canon_t<K>, tile_shape>;
  };
  template <std::size_t K>
  using point_tv_t = typename point_tv<K>::type;

  template <std::size_t K>
  static constexpr bool aligned_candidate() {
    if constexpr (!point_fragment<K>())
      return false;
    else
      return decltype(cute::size(point_tv_t<K>{}))::value ==
             decltype(cute::size(tile_shape{}))::value;
  }

  template <std::size_t... Ks>
  static constexpr std::size_t first_eligible(std::index_sequence<Ks...>) {
    const bool  e[] = {eligible<Ks>()..., false};
    std::size_t k   = 0;
    while (k < sizeof...(Ks) && !e[k]) ++k;
    return k;
  }

  template <std::size_t... Ks>
  static constexpr std::size_t first_aligned(std::index_sequence<Ks...>) {
    const bool  e[] = {aligned_candidate<Ks>()..., false};
    std::size_t k   = 0;
    while (k < sizeof...(Ks) && !e[k]) ++k;
    return k;
  }

  static constexpr std::size_t DS =
      first_eligible(std::make_index_sequence<NumOps>{});
  static constexpr std::size_t DA =
      first_aligned(std::make_index_sequence<NumOps>{});
  template <std::size_t K>
  static constexpr bool aligned_with_first() {
    if constexpr (!aligned_candidate<K>())
      return !point_fragment<K>();
    else
      return cute_points_aligned_v<point_tv_t<K>, point_tv_t<DA>>;
  }

  template <std::size_t... Ks>
  static constexpr bool all_aligned(std::index_sequence<Ks...>) {
    return (aligned_with_first<Ks>() && ...);
  }

  static constexpr bool aligned_driven =
      DS == NumOps && DA < NumOps &&
      all_aligned(std::make_index_sequence<NumOps>{});
  static constexpr std::size_t D               = aligned_driven ? DA : DS;
  static constexpr bool        register_driven = D < NumOps;

  template <bool Strict, bool Aligned, int Dummy = 0>
  struct pick {
    using part = CuteThreadPartitioner<thr_layout>;
    __device__ static part make(const LevelsT&) {
      return {thr_layout{}, static_cast<int>(threadIdx.x)};
    }
  };
  template <int Dummy>
  struct pick<true, false, Dummy> {
    using part = typename producer_t<D>::part;
    __device__ static part make(const LevelsT& levels) {
      return producer_t<D>::make(levels);
    }
  };
  template <int Dummy>
  struct pick<false, true, Dummy> {
    using part = CutePermutedPartitioner<typename producer_t<D>::part,
                                         label_perm_seq_t<canon_t<D>, CModes>>;
    __device__ static part make(const LevelsT& levels) {
      return {producer_t<D>::make(levels)};
    }
  };
  using picked = pick<register_driven && !aligned_driven, aligned_driven>;
  using part   = typename picked::part;

  template <std::size_t K, std::size_t Driver = D>
  static constexpr bool aligned_in_register() {
    if constexpr (!aligned_driven || !aligned_candidate<K>())
      return false;
    else
      return cute_points_aligned_v<point_tv_t<K>, point_tv_t<Driver>>;
  }

  template <std::size_t K>
  static constexpr bool in_register() {
    if constexpr (aligned_driven)
      return aligned_in_register<K>();
    else if constexpr (register_driven)
      return eligible<K>() &&
             std::is_same_v<typename producer_t<K>::part, part>;
    else
      return false;
  }

  template <std::size_t K>
  static constexpr bool in_register_v = in_register<K>();

  template <std::size_t K, std::size_t Driver = D>
  using remap_t = cute_value_remap_t<point_tv_t<K>, point_tv_t<Driver>>;

  template <int Z = 0>
  static constexpr auto self_tv_impl() {
    if constexpr (aligned_driven) {
      return std::type_identity<point_tv_t<DA>>{};
    } else if constexpr (register_driven) {
      using PN = producer_node_t<D>;
      if constexpr (has_node_tag_v<ContractionTag, PN>)
        return std::type_identity<
            cute_point_tv_t<typename lg_cute_producer<PN, N>::mma, CModes,
                            canon_t<D>, tile_shape>>{};
      else if constexpr (has_node_tag_v<CombineTag, PN>)
        return std::type_identity<typename lg_cute_combine_plan<
            LevelsT, lg_slot_level_v<LevelsT, slot<D>>,
            lg_slot_member_v<LevelsT, slot<D>>, N>::template self_tv_t<Z>>{};
      else if constexpr (has_node_tag_v<StagedTag, PN> &&
                         !is_default_tv_v<lg_cute_slot_tv_t<LevelsT, slot<D>>>)
        return std::type_identity<
            cute_point_tv_of_t<lg_cute_slot_tv_t<LevelsT, slot<D>>, CModes,
                               canon_t<D>, tile_shape>>{};
      else
        return std::type_identity<void>{};
    } else {
      return std::type_identity<void>{};
    }
  }
  template <int Z = 0>
  using self_tv_t = typename decltype(self_tv_impl<Z>())::type;

  __device__ static part make(const LevelsT& levels) {
    return picked::make(levels);
  }
};

template <std::size_t NS>
struct LgCuteReadRange {
  std::array<std::size_t, NS> first{};
  std::array<std::size_t, NS> last{};
};

template <std::size_t NS>
constexpr void lg_cute_note(LgCuteReadRange<NS>& r, std::size_t s,
                            std::size_t l) {
  if (l < r.first[s]) r.first[s] = l;
  r.last[s] = l;
}

template <typename Plan, std::size_t NS, std::size_t... Ks>
constexpr void lg_cute_note_combine(LgCuteReadRange<NS>& r, std::size_t l,
                                    std::index_sequence<Ks...>) {
  ((Plan::template in_register<Ks>()
        ? void()
        : lg_cute_note<NS>(r, Plan::template slot<Ks>, l)),
   ...);
}

template <typename LevelsT, std::size_t L, std::size_t M, int N, std::size_t NS>
constexpr void lg_cute_note_reads(LgCuteReadRange<NS>& r) {
  using Node = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  if constexpr (has_node_tag_v<ContractionTag, Node>) {
    lg_cute_note<NS>(r, Node::node_a_type::SlotIdx, L);
    lg_cute_note<NS>(r, Node::node_b_type::SlotIdx, L);
  } else if constexpr (has_node_tag_v<CombineTag, Node>) {
    using Plan = lg_cute_combine_plan<LevelsT, L, M, N>;
    lg_cute_note_combine<Plan, NS>(r, L,
                                   std::make_index_sequence<Plan::NumOps>{});
  }
}

template <typename LevelsT, std::size_t L, int N, std::size_t NS,
          std::size_t... Ms>
constexpr void lg_cute_note_level_reads(LgCuteReadRange<NS>& r,
                                        std::index_sequence<Ms...>) {
  (lg_cute_note_reads<LevelsT, L, Ms, N, NS>(r), ...);
}

template <typename LevelsT, int N, std::size_t... Ls>
constexpr auto lg_cute_read_range(std::index_sequence<Ls...>) {
  constexpr std::size_t NS = lg_num_slots_v<LevelsT>;
  LgCuteReadRange<NS>   r{};
  for (std::size_t s = 0; s < NS; ++s) r.first[s] = sizeof...(Ls);
  (lg_cute_note_level_reads<LevelsT, Ls, N, NS>(
       r,
       std::make_index_sequence<tuple_size_v<tuple_element_t<Ls, LevelsT>>>{}),
   ...);
  return r;
}

template <typename LevelsT, int N>
inline constexpr auto lg_cute_read_range_v = lg_cute_read_range<LevelsT, N>(
    std::make_index_sequence<tuple_size_v<LevelsT>>{});

template <typename LevelsT, int N, std::size_t S>
inline constexpr std::size_t lg_cute_first_reader_v =
    lg_cute_read_range_v<LevelsT, N>.first[S];

template <typename LevelsT, int N, std::size_t S>
inline constexpr std::size_t lg_cute_last_reader_v =
    lg_cute_read_range_v<LevelsT, N>.last[S];

template <typename LevelsT, int N, std::size_t S>
inline constexpr bool lg_cute_smem_slot_v =
    lg_cute_first_reader_v<LevelsT, N, S> < tuple_size_v<LevelsT>;

template <typename LevelsT, int N>
constexpr auto lg_cute_pool_of_slot() {
  constexpr std::size_t       NS = lg_num_slots_v<LevelsT>;
  constexpr std::size_t       NL = tuple_size_v<LevelsT>;
  constexpr auto              r  = lg_cute_read_range_v<LevelsT, N>;
  std::array<std::size_t, NS> def{}, last{};
  for (std::size_t s = 0; s < NS; ++s) {
    const bool smem = r.first[s] < NL;
    def[s]          = smem ? r.first[s] : NL + 1 + s;
    last[s]         = smem ? r.last[s] : NL + 1 + s;
  }
  return left_edge_colour<NS>(def, last);
}

template <typename LevelsT, int N, std::size_t S>
inline constexpr std::size_t lg_cute_slot_pool_v =
    lg_cute_pool_of_slot<LevelsT, N>()[S];

// A CuTe slot's span in the arena, rounded to 16 bytes. cute::copy on a static
// layout ASSUMES 128-bit aligned pointers (cute/algorithm/copy.hpp) and will
// emit LDS.128 / STS.128 for any 4-element contiguous run, so every slot base
// must really be 16-byte aligned -- Kokkos' scratch ALIGN (8) is not enough.
inline constexpr std::size_t lg_cute_slot_align = 16;

template <typename V>
constexpr std::size_t lg_cute_slot_step(std::size_t elems) {
  static_assert(lg_cute_slot_align % sizeof(V) == 0,
                "level graph (CuTe): the slot alignment must be a whole number "
                "of elements");
  const std::size_t b = elems * sizeof(V);
  return (b + lg_cute_slot_align - 1) / lg_cute_slot_align *
         lg_cute_slot_align / sizeof(V);
}

template <typename V, typename ES, typename LevelsT, int N, std::size_t... Ss>
constexpr std::array<std::size_t, sizeof...(Ss)> lg_cute_smem_steps(
    std::index_sequence<Ss...>) {
  static_assert(
      ((!lg_cute_smem_slot_v<LevelsT, N, Ss> ||
        std::is_same_v<lg_slot_elem_t<LevelsT, Ss, V>, V>) &&
       ...),
      "level graph (CuTe): an index slot never lives in shared memory");
  return {(
      lg_cute_smem_slot_v<LevelsT, N, Ss>
          ? lg_cute_slot_step<V>(slot_tile_elems<lg_slot_tile_t<LevelsT, Ss>>())
          : std::size_t{0})...};
}

template <typename V, typename ES, typename LevelsT, int N>
constexpr std::size_t lg_cute_smem_prefix(std::size_t i) {
  constexpr std::size_t NS = lg_num_slots_v<LevelsT>;
  const auto            steps =
      lg_cute_smem_steps<V, ES, LevelsT, N>(std::make_index_sequence<NS>{});
  const auto pools = lg_cute_pool_of_slot<LevelsT, N>();

  std::array<std::size_t, NS> pelems{};
  std::size_t                 np = 0;
  for (std::size_t k = 0; k < NS; ++k) {
    if (steps[k] > pelems[pools[k]]) pelems[pools[k]] = steps[k];
    if (steps[k] > 0 && pools[k] + 1 > np) np = pools[k] + 1;
  }
  const std::size_t upto = i >= NS ? np : pools[i];
  std::size_t       off  = 0;
  for (std::size_t p = 0; p < upto; ++p) off += pelems[p];
  return off;
}

template <typename V, typename ES, typename LevelsT, int N>
constexpr std::size_t lg_cute_unpooled_smem_prefix(std::size_t n) {
  constexpr std::size_t NS = lg_num_slots_v<LevelsT>;
  const auto            steps =
      lg_cute_smem_steps<V, ES, LevelsT, N>(std::make_index_sequence<NS>{});
  std::size_t o = 0;
  for (std::size_t k = 0; k < n && k < NS; ++k) o += steps[k];
  return o;
}

template <typename V, typename ES, typename LevelsT, int N, std::size_t S>
inline constexpr std::size_t lg_cute_smem_offset_v =
    lg_cute_smem_prefix<V, ES, LevelsT, N>(S);

template <typename V, typename ES, typename LevelsT, int N>
inline constexpr std::size_t lg_cute_smem_elems_v =
    lg_cute_smem_prefix<V, ES, LevelsT, N>(lg_num_slots_v<LevelsT>);

template <typename V, typename ES, typename LevelsT, int N>
inline constexpr std::size_t lg_cute_unpooled_smem_elems_v =
    lg_cute_unpooled_smem_prefix<V, ES, LevelsT, N>(lg_num_slots_v<LevelsT>);

template <typename LevelsT, int N, std::size_t L, std::size_t S>
constexpr bool lg_cute_slot_reuses_at() {
  if constexpr (lg_cute_first_reader_v<LevelsT, N, S> != L) {
    return false;
  } else {
    constexpr std::size_t NS    = lg_num_slots_v<LevelsT>;
    constexpr auto        r     = lg_cute_read_range_v<LevelsT, N>;
    constexpr auto        pools = lg_cute_pool_of_slot<LevelsT, N>();
    for (std::size_t t = 0; t < NS; ++t)
      if (t != S && pools[t] == pools[S] && r.first[t] < L && r.last[t] < L)
        return true;
    return false;
  }
}

template <typename LevelsT, int N, std::size_t L, typename Ss>
inline constexpr bool lg_cute_reuses_at_v = false;

template <typename LevelsT, int N, std::size_t L, std::size_t... Ss>
inline constexpr bool
    lg_cute_reuses_at_v<LevelsT, N, L, std::index_sequence<Ss...>> =
        (lg_cute_slot_reuses_at<LevelsT, N, L, Ss>() || ...);

template <typename LevelsT, int N, std::size_t L, typename Ss>
inline constexpr bool lg_cute_copies_at_v = false;

template <typename LevelsT, int N, std::size_t L, std::size_t... Ss>
inline constexpr bool
    lg_cute_copies_at_v<LevelsT, N, L, std::index_sequence<Ss...>> =
        ((lg_cute_first_reader_v<LevelsT, N, Ss> == L) || ...);

template <typename V, typename ES, int NumThreads, typename LevelsT,
          std::size_t S>
__device__ auto lg_cute_slot_smem(V* base) {
  using P = lg_cute_slot_producer<LevelsT, S, NumThreads>;
  static_assert(lg_cute_smem_offset_v<V, ES, LevelsT, NumThreads, S> *
                        sizeof(V) % lg_cute_slot_align ==
                    0,
                "level graph (CuTe): a slot base must be 16-byte aligned; "
                "cute::copy assumes it");
  return cute::make_tensor(
      cute::make_smem_ptr(base +
                          lg_cute_smem_offset_v<V, ES, LevelsT, NumThreads, S>),
      cute::make_layout(typename P::tile_shape{}, cute::LayoutRight{}));
}

template <typename Outs, std::size_t... Os>
__device__ auto lg_cute_outputs_tuple(const Outs& outs,
                                      std::index_sequence<Os...>) {
  return DeviceTuple<std::decay_t<decltype(outs[Os])>...>{outs[Os]...};
}

template <typename ES, int NumThreads, typename LevelsT, typename GridModes,
          std::size_t L, std::size_t M, typename Tile, typename Acc>
__device__ auto lg_cute_stage_member(const LevelsT& levels, const Tile& tile,
                                     const Acc& acc) {
  using Node = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  if constexpr (has_node_tag_v<GatherTag, typename Node::operand_type>) {
    using P = lg_cute_slot_producer<LevelsT, lg_member_base_v<LevelsT, L, M>,
                                    NumThreads>;
    const auto& f =
        acc.template get<Node::operand_type::idx_type::SlotIdx>().node().frag_;
    const auto ev = make_evaluator<CutePolicyTag<ES>>(
        levels.template get<L>().template get<M>(),
        CuteGatherTag<typename P::tile_shape, typename P::part,
                      std::decay_t<decltype(f)>>{P::make(levels), f});
    using R = DeviceTuple<decltype(ev())>;
    return R{ev()};
  } else {
    using S      = lg_cute_stage<Node, NumThreads>;
    using Gather = gather_seq_t<typename Node::modes_seq, GridModes>;
    using Ext = std::conditional_t<lg_cute_global_input_v<Node>,
                                   lg_cute_input_ext_t<Node, GridModes>, void>;
    const auto idx    = tile.template node_index<Node::Rank>(Gather{});
    const auto extent = tile.template node_extent<Node::Rank>(Gather{});
    auto       ev     = make_evaluator<CutePolicyTag<ES>>(
        levels.template get<L>().template get<M>(),
        CuteStagedTag<typename S::tile_shape, typename S::part, Ext>{
            S::make()});
    if constexpr (Node::NumOut == 1) {
      using R = DeviceTuple<decltype(ev(idx, extent))>;
      return R{ev(idx, extent)};
    } else {
      const auto outs = ev(idx, extent);
      return lg_cute_outputs_tuple(
          outs,
          std::make_index_sequence<static_cast<std::size_t>(Node::NumOut)>{});
    }
  }
}

template <typename V, typename ES, int NumThreads, typename LevelsT,
          std::size_t L, std::size_t S, typename Acc>
__device__ void lg_cute_materialize(const LevelsT& levels, const Acc& acc,
                                    V* base) {
  if constexpr (lg_cute_first_reader_v<LevelsT, NumThreads, S> == L) {
    using P = lg_cute_slot_producer<LevelsT, S, NumThreads>;
    make_evaluator<CutePolicyTag<ES>>(
        make_cute_interm_node<ES>(
            lg_cute_slot_smem<V, ES, NumThreads, LevelsT, S>(base)),
        CuteFragmentStoreTag<typename P::part>{P::make(levels)}) =
        acc.template get<S>();
  }
}

template <typename V, typename ES, int NumThreads, typename LevelsT,
          typename Op>
__device__ auto lg_cute_operand(V* base) {
  constexpr std::size_t S = Op::SlotIdx;
  using OpModes           = typename Op::modes_seq;
  using Canon = typename lg_slot_canon_modes<LevelsT, S, OpModes>::type;
  static_assert(same_label_set_v<Canon, OpModes>,
                "CuTe level graph: an operand's labels must be a permutation "
                "of the labels it is read as");
  const auto t = lg_cute_slot_smem<V, ES, NumThreads, LevelsT, S>(base);
  return make_cute_value_evaluator<ES>(
      cute::make_tensor(
          t.data(), select_seq(t.layout(), label_perm_seq_t<OpModes, Canon>{})),
      NoHook{});
}

template <typename V, typename ES, int NumThreads, typename LevelsT,
          std::size_t L, std::size_t M>
__device__ auto lg_cute_contract_member(const LevelsT& levels, V* base) {
  using Node       = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  using Mma        = lg_cute_mma_t<Node>;
  const auto& node = levels.template get<L>().template get<M>();
  const auto  a =
      lg_cute_operand<V, ES, NumThreads, LevelsT, typename Node::node_a_type>(
          base);
  const auto b =
      lg_cute_operand<V, ES, NumThreads, LevelsT, typename Node::node_b_type>(
          base);
  const auto c = make_evaluator<CutePolicyTag<ES>>(
      node, CuteContractTag<decltype(a), decltype(b), Mma>{
                a, b, lg_cute_mma(node), static_cast<int>(threadIdx.x)})();
  return DeviceTuple<decltype(c)>{c};
}

template <typename V, typename ES, int NumThreads, typename LevelsT,
          std::size_t L, std::size_t M, std::size_t K, typename Acc>
__device__ auto lg_cute_combine_operand(const LevelsT& levels, const Acc& acc,
                                        V* base) {
  using Plan = lg_cute_combine_plan<LevelsT, L, M, NumThreads>;
  if constexpr (Plan::template in_register_v<K> && Plan::aligned_driven) {
    using TileShape = typename Plan::tile_shape;
    const auto& f   = acc.template get<Plan::template slot<K>>().node();
    const auto  coords =
        Plan::make(levels)(cute::make_identity_tensor(TileShape{}));
    using Remap = typename Plan::template remap_t<K>;
    auto frag =
        cute::make_tensor<typename std::decay_t<decltype(f.frag_)>::value_type>(
            cute::shape(coords));
    CUTE_UNROLL
    for (int v = 0; v < static_cast<int>(cute::size(frag)); ++v)
      frag(v) = f.frag_(Remap{}(v));
    return make_cute_fragment_value_evaluator<ES, Plan::Node::Rank, TileShape>(
        frag, coords, f.hook_op);
  } else if constexpr (Plan::template in_register_v<K>)
    return acc.template get<Plan::template slot<K>>();
  else
    return lg_cute_operand<V, ES, NumThreads, LevelsT,
                           typename Plan::template op_t<K>>(base);
}

template <typename IdxTV, typename SelfTV, typename CModes, typename IdxModes,
          typename TileShape>
constexpr bool lg_cute_scatter_aligned() {
  if constexpr (std::is_void_v<SelfTV> || is_default_tv_v<IdxTV>)
    return false;
  else
    return cute_points_aligned_v<
        cute_point_tv_of_t<IdxTV, CModes, IdxModes, TileShape>, SelfTV>;
}

template <typename IdxTV, typename SelfTV, typename CModes, typename IdxModes,
          typename TileShape>
inline constexpr bool lg_cute_scatter_aligned_v =
    lg_cute_scatter_aligned<IdxTV, SelfTV, CModes, IdxModes, TileShape>();

template <typename V, typename ES, int NumThreads, typename LevelsT,
          typename GridModes, std::size_t L, std::size_t M, typename Tile,
          typename Acc, std::size_t... Ks, std::size_t... Os>
__device__ auto lg_cute_combine_member(const LevelsT& levels, const Tile& tile,
                                       const Acc& acc, V* base,
                                       std::index_sequence<Ks...>,
                                       std::index_sequence<Os...>) {
  using Node        = tuple_element_t<M, tuple_element_t<L, LevelsT>>;
  using Plan        = lg_cute_combine_plan<LevelsT, L, M, NumThreads>;
  using Gather      = gather_seq_t<typename Node::modes_seq, GridModes>;
  using OutTile     = member_out_tile_t<Node>;
  const auto idx    = tile.template node_index<Node::Rank>(Gather{});
  const auto extent = tile.template node_extent<Node::Rank>(Gather{});
  Kokkos::Array<int, Node::Rank> origin{};
  for (int d = 0; d < Node::Rank; ++d) origin[d] = idx[d] * OutTile::extent(d);

  using Ops = DeviceTuple<
      decltype(lg_cute_combine_operand<V, ES, NumThreads, LevelsT, L, M, Ks>(
          levels, acc, base))...>;
  const Ops   ops{lg_cute_combine_operand<V, ES, NumThreads, LevelsT, L, M, Ks>(
      levels, acc, base)...};
  const auto& node = levels.template get<L>().template get<M>();
  if constexpr (is_scatter_slot_fn_v<typename Node::combine_type>) {
    using Fn                = typename Node::combine_type;
    using IdxSlot           = typename Fn::idx_type;
    constexpr std::size_t I = IdxSlot::SlotIdx;
    using TileShape         = typename Plan::tile_shape;
    using IdxTV             = lg_cute_slot_tv_t<LevelsT, I>;
    using SelfTV            = typename Plan::template self_tv_t<>;
    static_assert(
        lg_cute_scatter_aligned_v<IdxTV, SelfTV, typename Node::modes_seq,
                                  typename IdxSlot::modes_seq, TileShape>,
        "scatter node: the index's thread-value layout must match "
        "the scatter's thread map; give make_index_node the layout "
        "of the scatter's driving MMA");
    using IdxPT   = cute_point_tv_of_t<IdxTV, typename Node::modes_seq,
                                       typename IdxSlot::modes_seq, TileShape>;
    using Remap   = cute_value_remap_t<IdxPT, SelfTV>;
    const auto& f = acc.template get<I>().node().frag_;
    const auto  coords =
        Plan::make(levels)(cute::make_identity_tensor(TileShape{}));
    auto frag =
        cute::make_tensor<typename std::decay_t<decltype(f)>::value_type>(
            cute::shape(coords));
    CUTE_UNROLL
    for (int v = 0; v < static_cast<int>(cute::size(frag)); ++v)
      frag(v) = f(Remap{}(v));
    const auto bound = rebind_combine_fn(
        node, ScatterAddFragFn<decltype(frag), typename Fn::dst_type>{
                  frag, node.fn.dst});
    make_evaluator<CutePolicyTag<ES>>(
        bound,
        make_cute_combine_tag<TileShape>(Plan::make(levels), origin,
                                         ops.template get<Ks>()...))(extent);
    return DeviceTuple<>{};
  } else {
    const auto ev = make_evaluator<CutePolicyTag<ES>>(
        node, make_cute_combine_tag<typename Plan::tile_shape>(
                  Plan::make(levels), origin, ops.template get<Ks>()...));
    if constexpr (Node::NumOut == 0) {
      ev(extent);
      return DeviceTuple<>{};
    } else {
      return lg_cute_outputs_tuple(ev(extent), std::index_sequence<Os...>{});
    }
  }
}

template <typename A, typename B, std::size_t... As, std::size_t... Bs>
__device__ auto lg_cute_concat(const A& a, const B& b,
                               std::index_sequence<As...>,
                               std::index_sequence<Bs...>) {
  using R = DeviceTuple<std::decay_t<decltype(a.template get<As>())>...,
                        std::decay_t<decltype(b.template get<Bs>())>...>;
  return R{a.template get<As>()..., b.template get<Bs>()...};
}

template <typename A, typename B>
__device__ auto lg_cute_cat(const A& a, const B& b) {
  return lg_cute_concat(a, b, std::make_index_sequence<tuple_size_v<A>>{},
                        std::make_index_sequence<tuple_size_v<B>>{});
}

template <typename A, typename B, typename... Rest>
__device__ auto lg_cute_cat(const A& a, const B& b, const Rest&... rest) {
  return lg_cute_cat(lg_cute_cat(a, b), rest...);
}

template <typename V, typename ES, int NumThreads, typename LevelsT,
          typename GridModes, std::size_t L, typename Tile, typename Acc,
          std::size_t... Ss, std::size_t... Ms>
__device__ auto lg_cute_run_level(const LevelsT& levels, const Tile& tile,
                                  const Acc& acc, V* base,
                                  std::index_sequence<Ss...>,
                                  std::index_sequence<Ms...>) {
  using LevelT = tuple_element_t<L, LevelsT>;
  if constexpr (lg_all_staged_v<LevelT>) {
    return lg_cute_cat(
        DeviceTuple<>{},
        lg_cute_stage_member<ES, NumThreads, LevelsT, GridModes, L, Ms>(
            levels, tile, acc)...);
  } else {
    if constexpr (lg_cute_reuses_at_v<LevelsT, NumThreads, L,
                                      std::index_sequence<Ss...>>)
      __syncthreads();
    (lg_cute_materialize<V, ES, NumThreads, LevelsT, L, Ss>(levels, acc, base),
     ...);
    if constexpr (lg_cute_copies_at_v<LevelsT, NumThreads, L,
                                      std::index_sequence<Ss...>>)
      __syncthreads();
    if constexpr (lg_all_contraction_v<LevelT>) {
      return lg_cute_cat(
          DeviceTuple<>{},
          lg_cute_contract_member<V, ES, NumThreads, LevelsT, L, Ms>(levels,
                                                                     base)...);
    } else {
      return lg_cute_cat(
          DeviceTuple<>{},
          lg_cute_combine_member<V, ES, NumThreads, LevelsT, GridModes, L, Ms>(
              levels, tile, acc, base,
              std::make_index_sequence<static_cast<std::size_t>(
                  tuple_element_t<Ms, LevelT>::NumOps)>{},
              std::make_index_sequence<static_cast<std::size_t>(
                  tuple_element_t<Ms, LevelT>::NumOut)>{})...);
    }
  }
}

template <typename V, typename ES, int NumThreads, typename LevelsT,
          typename GridModes, std::size_t L, typename Tile, typename Acc>
__device__ auto lg_cute_run_levels(const LevelsT& levels, const Tile& tile,
                                   const Acc& acc, V* base) {
  if constexpr (L == tuple_size_v<LevelsT>) {
    return acc;
  } else {
    constexpr std::size_t NM = tuple_size_v<tuple_element_t<L, LevelsT>>;
    constexpr std::size_t NA = tuple_size_v<Acc>;
    static_assert(lg_member_base_v<LevelsT, L, 0> == NA,
                  "CuTe level graph: slots must be numbered in level order");
    const auto lv = lg_cute_run_level<V, ES, NumThreads, LevelsT, GridModes, L>(
        levels, tile, acc, base, std::make_index_sequence<NA>{},
        std::make_index_sequence<NM>{});
    return lg_cute_run_levels<V, ES, NumThreads, LevelsT, GridModes, L + 1>(
        levels, tile, lg_cute_cat(acc, lv), base);
  }
}

template <typename ES, int NumThreads, typename LevelsT, typename GridModes,
          std::size_t Rt, typename Slots, typename Tile, typename ViewT>
__device__ void lg_cute_store_root(const LevelsT& levels, const Slots& slots,
                                   const Tile& tile, const ViewT& view) {
  using Node   = lg_cute_slot_node_t<LevelsT, Rt>;
  using P      = lg_cute_slot_producer<LevelsT, Rt, NumThreads>;
  using Gather = gather_seq_t<typename Node::modes_seq, GridModes>;

  const auto& f   = slots.template get<Rt>().node();
  const auto  idx = tile.template node_index<Node::Rank>(Gather{});
  const auto  node =
      make_cute_fragment_node<ES, Node::Rank, typename P::tile_shape>(
          f.frag_, f.coords_);
  using DeclModes = typename lg_member_decl_modes<Node>::type;
  using Ext       = lg_cute_static_ext_t<DeclModes, typename Node::modes_seq,
                                         typename P::tile_shape, GridModes>;
  const auto out  = make_handle_seq(view, DeclModes{});
  make_evaluator<CutePolicyTag<ES>>(
      node, CuteFragmentStoreTag<typename P::part>{P::make(levels)})(
      idx, out, output_perm_seq<Node>(), Ext{},
      tile.template node_extent<Node::Rank>(Gather{}));
}

template <typename ES, int NumThreads, typename LevelsT, typename GridModes,
          typename Slots, typename Tile, typename ViewArr, std::size_t... Rts>
__device__ void lg_cute_store_roots(const LevelsT& levels, const Slots& slots,
                                    const Tile& tile, const ViewArr& views,
                                    std::index_sequence<Rts...>) {
  int i = 0;
  (lg_cute_store_root<ES, NumThreads, LevelsT, GridModes, Rts>(
       levels, slots, tile, views[i++]),
   ...);
}

// Device-side check that the kernel really was launched as a (NumThreads, 1, 1)
// block -- the shape lg_cute_kernel ASSUMES. A debug-build check: on when
// NDEBUG is absent or Kokkos' bounds checking is on (the switch
// TileLayout.hpp's TENSOR_OPS_VERIFY_RESHAPE uses), off in a release build.
// Define it to 0 or 1 on the command line to override either way.
#if !defined(TENSOR_OPS_CHECK_CUTE_LAUNCH)
#if defined(KOKKOS_ENABLE_DEBUG_BOUNDS_CHECK) || !defined(NDEBUG)
#define TENSOR_OPS_CHECK_CUTE_LAUNCH 1
#else
#define TENSOR_OPS_CHECK_CUTE_LAUNCH 0
#endif
#endif

template <typename V, typename ES, int NumThreads, typename LevelsT,
          typename GridModes, typename RootsSeq, typename Tile,
          typename ViewArr>
__forceinline__ __device__ void lg_cute_run_tile(const LevelsT& levels,
                                                 const Tile&    tile,
                                                 const ViewArr& views,
                                                 V*             base) {
  const auto slots =
      lg_cute_run_levels<V, ES, NumThreads, LevelsT, GridModes, 0>(
          levels, tile, DeviceTuple<>{}, base);
  lg_cute_store_roots<ES, NumThreads, LevelsT, GridModes>(levels, slots, tile,
                                                          views, RootsSeq{});
}

template <typename V, typename ES, int NumThreads, typename LevelsT,
          typename GridModes, typename GridTile, typename Scheduler,
          typename RootsSeq, std::size_t RootR, typename ViewArr,
          bool EveryTileWhole>
__global__ void lg_cute_kernel(LevelsT levels, Kokkos::Array<int, RootR> shape,
                               ViewArr views) {
#if TENSOR_OPS_CHECK_CUTE_LAUNCH
  if (blockDim.x != NumThreads || blockDim.y != 1 || blockDim.z != 1) __trap();
#endif
  // lg_execute_cute launches this kernel with exactly a (NumThreads, 1, 1)
  // block, and it is the only launch site. Saying so lets every partitioner's
  // `thr_idx < size(...)` guard fold away whenever that size is at least
  // NumThreads, instead of costing a branch and reconvergence per member; on
  // sfpp_min that halved the wait stalls. If the shape were ever different
  // this is undefined behaviour, which is why the launch builds the block from
  // the same constant and the debug check above traps on any other shape.
  __builtin_assume(threadIdx.x < static_cast<unsigned>(NumThreads));
  extern __shared__ __align__(16) unsigned char lg_cute_smem[];
  V* const   base  = reinterpret_cast<V*>(lg_cute_smem);
  const auto index = Scheduler::template tile_coord<RootR, GridTile>(shape);
  if constexpr (!EveryTileWhole) {
    const auto clipped = clip_tile<GridTile>(shape, index);
    if (!clipped.template is_whole<GridTile>()) {
      lg_cute_run_tile<V, ES, NumThreads, LevelsT, GridModes, RootsSeq>(
          levels, PlacedTile{index, clipped}, views, base);
      return;
    }
  }
  lg_cute_run_tile<V, ES, NumThreads, LevelsT, GridModes, RootsSeq>(
      levels, PlacedTile{index, WholeTile{}}, views, base);
}

template <typename LT, typename Node>
void lg_cute_check_whole(const Node& n) {
  constexpr auto modes = seq_to_array(typename Node::modes_seq{});
  const auto     shape = n.shape();
  for (std::size_t d = 0; d < modes.size(); ++d)
    if (!label_gridded_of<LT>(modes[d]) &&
        shape[d] != label_tile_of<LT>(modes[d]))
      Kokkos::abort(
          "level graph (CuTe): a LabelWhole label's extent differs from its "
          "tile; the CuTe backend requires them to be equal");
}

template <typename LT, typename LevelsT, std::size_t... Ls>
void lg_cute_check_wholes(const LevelsT& levels, std::index_sequence<Ls...>) {
  (
      [&]<std::size_t... Ms>(const auto& lv, std::index_sequence<Ms...>) {
        (lg_cute_check_whole<LT>(lv.template get<Ms>()), ...);
      }(levels.template get<Ls>(),
        std::make_index_sequence<tuple_size_v<tuple_element_t<Ls, LevelsT>>>{}),
      ...);
}

template <typename GridModes, typename Node>
void lg_cute_check_global_input(const Node& n) {
  if constexpr (lg_cute_global_input_v<Node>)
    if (!cute_global_layout_holds<lg_cute_input_ext_t<Node, GridModes>>(
            n.operand_.handle))
      Kokkos::abort(
          "level graph (CuTe): an input view is padded, or a LabelWhole "
          "label's extent differs from its tile; the CuTe backend reads "
          "LayoutRight and LayoutLeft views as contiguous");
}

template <typename GridModes, typename LevelsT, std::size_t... Ls>
void lg_cute_check_global_inputs(const LevelsT& levels,
                                 std::index_sequence<Ls...>) {
  (
      [&]<std::size_t... Ms>(const auto& lv, std::index_sequence<Ms...>) {
        (lg_cute_check_global_input<GridModes>(lv.template get<Ms>()), ...);
      }(levels.template get<Ls>(),
        std::make_index_sequence<tuple_size_v<tuple_element_t<Ls, LevelsT>>>{}),
      ...);
}

template <typename GridModes, int NumThreads, typename LevelsT,
          typename ViewArr, std::size_t... Rts>
void lg_cute_check_global_outputs(const ViewArr& views,
                                  std::index_sequence<Rts...>) {
  int  i  = 0;
  bool ok = true;
  (
      [&] {
        using Node      = lg_cute_slot_node_t<LevelsT, Rts>;
        using P         = lg_cute_slot_producer<LevelsT, Rts, NumThreads>;
        using DeclModes = typename lg_member_decl_modes<Node>::type;
        using Ext = lg_cute_static_ext_t<DeclModes, typename Node::modes_seq,
                                         typename P::tile_shape, GridModes>;
        ok        = ok && cute_global_layout_holds<Ext>(
                              make_handle_seq(views[i++], DeclModes{}));
      }(),
      ...);
  if (!ok)
    Kokkos::abort(
        "level graph (CuTe): an output view is padded, or a LabelWhole "
        "label's extent differs from its tile; the CuTe backend writes "
        "LayoutRight and LayoutLeft views as contiguous");
}

template <typename V, typename ES, typename LevelsT>
std::size_t lg_cute_smem_bytes() {
  return lg_cute_smem_elems_v<V, ES, LevelsT, lg_cute_num_threads_v<LevelsT>> *
         sizeof(V);
}

template <typename V, typename ES, typename LevelsT>
std::size_t lg_cute_unpooled_smem_bytes() {
  return lg_cute_unpooled_smem_elems_v<V, ES, LevelsT,
                                       lg_cute_num_threads_v<LevelsT>> *
         sizeof(V);
}

template <typename V, typename ES, int NumThreads, typename LevelsT,
          typename GridModes, typename GridTile, typename Scheduler,
          typename RootsSeq, std::size_t RootR, bool EveryTileWhole,
          typename ViewArr>
void lg_cute_launch(const LevelsT&                   levels,
                    const Kokkos::Array<int, RootR>& grid_shape,
                    const ViewArr& varr, int wk) {
  const std::size_t bytes = lg_cute_smem_bytes<V, ES, LevelsT>();

  const auto kernel =
      lg_cute_kernel<V, ES, NumThreads, LevelsT, GridModes, GridTile, Scheduler,
                     RootsSeq, RootR, ViewArr, EveryTileWhole>;
  if (bytes > lg_cute_default_smem_bytes &&
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(bytes)) != cudaSuccess)
    Kokkos::abort(
        "level graph (CuTe): the graph's scratch exceeds the device's "
        "shared memory per block");

  // The kernel's own thread limit (registers included, not just the device's
  // 1024). A launch above it would fail anyway; this says why.
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess)
    Kokkos::abort("level graph (CuTe): cannot query the kernel's attributes");
  if (NumThreads > attr.maxThreadsPerBlock)
    Kokkos::abort(
        "level graph (CuTe): the kernel's register use allows fewer threads "
        "per block than the graph's contractions need; use a smaller tile");

  // Exactly (NumThreads, 1, 1): the shape lg_cute_kernel assumes.
  const dim3 block(static_cast<unsigned>(NumThreads), 1u, 1u);
  kernel<<<Scheduler::grid(wk), block, bytes, ES{}.cuda_stream()>>>(
      levels, grid_shape, varr);
  if (cudaGetLastError() != cudaSuccess)
    Kokkos::abort("level graph (CuTe): kernel launch failed");
}

// Graph sources become CuTe exports here, on the host, with one to_cute() per
// source per launch. Only operand types change, so slot, tile and liveness
// traits answer the same for the resolved levels.
template <typename Member, bool = lg_staged_source<Member>()>
struct lg_cute_resolve_member {
  using type = Member;
  static const Member& get(const Member& m) { return m; }
};
template <typename Member>
struct lg_cute_resolve_member<Member, true> {
  using Source = typename Member::operand_type;
  using Export =
      NodeHandle<CuteExportTag, cute_export_t<typename Source::source_type>,
                 typename Source::modes_seq, typename Source::exec_space>;
  using type =
      NodeHandle<StagedTag, Export, typename Member::modes_seq,
                 typename Member::tile_type, typename Member::tv_param>;
  static type get(const Member& m) {
    return type{Export{m.operand_.source().to_cute()}, m.tv_};
  }
};

template <typename LevelT, std::size_t... Ms>
auto lg_cute_resolve_level(const LevelT& lv, std::index_sequence<Ms...>) {
  return DeviceTuple<
      typename lg_cute_resolve_member<tuple_element_t<Ms, LevelT>>::type...>{
      lg_cute_resolve_member<tuple_element_t<Ms, LevelT>>::get(
          lv.template get<Ms>())...};
}

template <typename LevelsT, std::size_t... Ls>
auto lg_cute_resolve_sources(const LevelsT& levels,
                             std::index_sequence<Ls...>) {
  return DeviceTuple<decltype(lg_cute_resolve_level(
      levels.template get<Ls>(), std::make_index_sequence<tuple_size_v<
                                     tuple_element_t<Ls, LevelsT>>>{}))...>{
      lg_cute_resolve_level(
          levels.template get<Ls>(),
          std::make_index_sequence<
              tuple_size_v<tuple_element_t<Ls, LevelsT>>>{})...};
}

template <typename LevelsT>
auto lg_cute_resolve_sources(const LevelsT& levels) {
  return lg_cute_resolve_sources(
      levels, std::make_index_sequence<tuple_size_v<LevelsT>>{});
}

template <typename Member>
constexpr bool lg_staged_export() {
  if constexpr (has_node_tag_v<StagedTag, Member>)
    return has_node_tag_v<CuteExportTag, typename Member::operand_type>;
  else
    return false;
}

// Calls f(member) on every staged member that reads an export.
template <typename LevelsT, typename F, std::size_t... Ls>
void lg_cute_for_each_export(const LevelsT& levels, F&& f,
                             std::index_sequence<Ls...>) {
  (
      [&]<std::size_t... Ms>(const auto& lv, std::index_sequence<Ms...>) {
        (
            [&] {
              using Member =
                  std::remove_cvref_t<decltype(lv.template get<Ms>())>;
              if constexpr (lg_staged_export<Member>())
                f(lv.template get<Ms>());
            }(),
            ...);
      }(levels.template get<Ls>(),
        std::make_index_sequence<tuple_size_v<tuple_element_t<Ls, LevelsT>>>{}),
      ...);
}

template <typename LevelsT, typename F>
void lg_cute_for_each_export(const LevelsT& levels, F&& f) {
  lg_cute_for_each_export(levels, f,
                          std::make_index_sequence<tuple_size_v<LevelsT>>{});
}

template <typename Export, std::size_t... Ds>
bool lg_cute_export_empty(const Export& x, std::index_sequence<Ds...>) {
  return ((static_cast<int>(cute::get<Ds>(x.begin)) ==
           static_cast<int>(cute::get<Ds>(x.end))) ||
          ...);
}

// An export with begin == end in some mode is empty. Its tensor must not be
// dereferenced, so the whole launch is skipped.
template <typename LevelsT>
bool lg_cute_any_empty_source(const LevelsT& levels) {
  bool empty = false;
  lg_cute_for_each_export(levels, [&](const auto& m) {
    using Op = typename std::remove_cvref_t<decltype(m)>::operand_type;
    empty    = empty ||
               lg_cute_export_empty(
                   m.operand_.export_,
                   std::make_index_sequence<static_cast<std::size_t>(Op::Rank)>{});
  });
  return empty;
}

template <int32_t Label, int TE, int S>
struct lg_cute_source_storage_tile {
  static_assert(TE % S == 0 || S % TE == 0,
                "level graph (CuTe): a LabelTile tile TE must divide the "
                "source's storage tile S or be a multiple of it; Label, TE "
                "and S are the arguments of lg_cute_source_storage_tile");
  static constexpr bool ok = TE % S == 0 || S % TE == 0;
};

template <int32_t Label, int TE, int S, long long N>
struct lg_cute_source_storage_tiles {
  static_assert(TE <= S || N % (TE / S) == 0,
                "level graph (CuTe): a LabelTile tile spans TE / S storage "
                "tiles, and the source's static storage-tile count N is not a "
                "multiple of it; Label, TE, S and N are the arguments of "
                "lg_cute_source_storage_tiles");
  static constexpr bool ok = TE <= S || N % (TE / S) == 0;
};

template <int32_t Label, bool Ok>
struct lg_cute_source_tiled_shape {
  static_assert(Ok,
                "level graph (CuTe): a source's mode on a LabelTile label "
                "must be a single leaf or (S, n) with a static storage tile S "
                "and a single leaf n");
  static constexpr bool ok = Ok;
};

template <int32_t Label, int Tile, long long Extent>
struct lg_cute_source_whole_extent {
  static_assert(Extent == Tile,
                "level graph (CuTe): a source's static extent along a "
                "LabelWhole label differs from its tile; Label, Tile and "
                "Extent are the arguments of lg_cute_source_whole_extent");
  static constexpr bool ok = Extent == Tile;
};

// A tiled source mode the backend can cut: (S, n) with S static, n a leaf.
template <typename ModeShape>
constexpr bool lg_cute_two_level() {
  if constexpr (!cute::is_tuple<ModeShape>::value)
    return false;
  else if constexpr (cute::rank_v<ModeShape> != 2)
    return false;
  else
    return !cute::is_tuple<
               cute_mode_shape_t<cute::Layout<ModeShape>, 0>>::value &&
           cute::is_static<
               cute_mode_shape_t<cute::Layout<ModeShape>, 0>>::value &&
           !cute::is_tuple<
               cute_mode_shape_t<cute::Layout<ModeShape>, 1>>::value;
}

template <typename LT, int32_t Label, typename ModeShape>
constexpr bool lg_cute_source_mode_ok() {
  if constexpr (!label_gridded_of<LT>(Label)) {
    if constexpr (cute::is_static<ModeShape>::value)
      return lg_cute_source_whole_extent<
          Label, label_tile_of<LT>(Label),
          static_cast<long long>(
              decltype(cute::size(std::declval<ModeShape>()))::value)>::ok;
    else
      return true;
  } else if constexpr (!cute::is_tuple<ModeShape>::value) {
    return true;
  } else {
    if constexpr (!lg_cute_source_tiled_shape<
                      Label, lg_cute_two_level<ModeShape>()>::ok)
      return false;
    else {
      using Leaves     = cute::Layout<ModeShape>;
      constexpr int TE = label_tile_of<LT>(Label);
      constexpr int S  = cute_mode_shape_t<Leaves, 0>::value;
      using NLeaf      = cute_mode_shape_t<Leaves, 1>;
      if constexpr (!lg_cute_source_storage_tile<Label, TE, S>::ok)
        return false;
      else if constexpr (cute::is_static<NLeaf>::value)
        return lg_cute_source_storage_tiles<
            Label, TE, S, static_cast<long long>(NLeaf::value)>::ok;
      else
        return true;
    }
  }
}

template <typename LT, typename Node, std::size_t... Ds>
constexpr bool lg_cute_source_modes_ok(std::index_sequence<Ds...>) {
  using Layout         = typename Node::operand_type::tensor_type::layout_type;
  constexpr auto modes = seq_to_array(typename Node::modes_seq{});
  return (
      lg_cute_source_mode_ok<LT, modes[Ds], cute_mode_shape_t<Layout, Ds>>() &&
      ...);
}

template <typename LT, typename Member>
constexpr bool lg_cute_source_member_ok() {
  if constexpr (lg_staged_export<Member>())
    return lg_cute_source_modes_ok<LT, Member>(
        std::make_index_sequence<static_cast<std::size_t>(Member::Rank)>{});
  else
    return true;
}

// The source checks that need only types: shapes of tiled modes, storage tile
// against TE, static LabelWhole extents. Each failing static_assert names its
// values through the class template it sits in.
template <typename LT, typename LevelT, std::size_t... Ms>
constexpr bool lg_cute_source_level_ok(std::index_sequence<Ms...>) {
  return (lg_cute_source_member_ok<LT, tuple_element_t<Ms, LevelT>>() && ...);
}

template <typename LT, typename LevelsT, std::size_t... Ls>
constexpr bool lg_cute_source_types_ok(std::index_sequence<Ls...>) {
  return (lg_cute_source_level_ok<LT, tuple_element_t<Ls, LevelsT>>(
              std::make_index_sequence<
                  tuple_size_v<tuple_element_t<Ls, LevelsT>>>{}) &&
          ...);
}

template <typename LT, typename LevelsT>
inline constexpr bool lg_cute_source_types_ok_v =
    lg_cute_source_types_ok<LT, LevelsT>(
        std::make_index_sequence<tuple_size_v<LevelsT>>{});

template <typename LT, typename Member, std::size_t... Ds>
void lg_cute_check_source(const Member& m, std::index_sequence<Ds...>) {
  constexpr auto modes = seq_to_array(typename Member::modes_seq{});
  const auto&    x     = m.operand_.export_;
  const auto     shape = x.tensor.shape();
  bool           whole = true, full = true, tiles = true;
  (
      [&] {
        constexpr int32_t label  = modes[Ds];
        const int         extent = static_cast<int>(cute::size<Ds>(x.tensor));
        if (!label_gridded_of<LT>(label) && extent != label_tile_of<LT>(label))
          whole = false;
        if (static_cast<int>(cute::get<Ds>(x.begin)) != 0 ||
            static_cast<int>(cute::get<Ds>(x.end)) != extent)
          full = false;
        using ModeShape = std::remove_cvref_t<decltype(cute::get<Ds>(shape))>;
        if constexpr (label_gridded_of<LT>(label) &&
                      lg_cute_two_level<ModeShape>()) {
          constexpr int TE = label_tile_of<LT>(label);
          constexpr int S =
              cute_mode_shape_t<cute::Layout<ModeShape>, 0>::value;
          if constexpr (TE > S) {
            const auto n =
                static_cast<long long>(cute::get<1>(cute::get<Ds>(shape)));
            if (n % (TE / S) != 0) tiles = false;
          }
        }
      }(),
      ...);
  if (!whole)
    Kokkos::abort(
        "level graph (CuTe): a source's extent along a LabelWhole label "
        "differs from its tile");
  if (!full)
    Kokkos::abort(
        "level graph (CuTe): a source's valid box is not its whole extent in "
        "every mode; partial boxes need masking, which TensorOperations#103 "
        "adds");
  if (!tiles)
    Kokkos::abort(
        "level graph (CuTe): a LabelTile tile TE spans several storage tiles "
        "S of a source, and the source's storage-tile count is not a multiple "
        "of TE / S");
}

// Host checks on exports, after to_cute() and before the launch's own checks.
template <typename LT, typename LevelsT>
void lg_cute_check_sources(const LevelsT& levels) {
  lg_cute_for_each_export(levels, [](const auto& m) {
    using Member = std::remove_cvref_t<decltype(m)>;
    lg_cute_check_source<LT>(
        m, std::make_index_sequence<static_cast<std::size_t>(Member::Rank)>{});
  });
}

template <typename V, typename ES, typename LT, typename LevelsT,
          typename RootsSeq, typename... ViewTs>
int lg_execute_cute(const LevelsT& levels, RootsSeq, const ViewTs&... views) {
  static_assert(lg_cute_supported<LevelsT>(
                    std::make_index_sequence<tuple_size_v<LevelsT>>{}),
                "level graph (CuTe): every level must be all stage, all "
                "contraction or all combine members; a general contraction "
                "(make_contraction_node with more than two operands, a shared "
                "batch label or a structured operand) runs on the team "
                "backend only");
  // The block size. It is both the kernel's template argument and the launch's
  // block, and the kernel ASSUMES threadIdx.x < NumThreads -- so this one
  // constant must feed both, and nothing else may launch lg_cute_kernel.
  constexpr int NumThreads = lg_cute_num_threads_v<LevelsT>;
  static_assert(NumThreads >= 1 && NumThreads <= 1024,
                "level graph (CuTe): the block needs between 1 and 1024 "
                "threads; the largest contraction TiledMMA asks for more");
  using GridModes      = lg_grid_modes_t<LT, LevelsT>;
  using GridTile       = lg_grid_tile_t<LT, LevelsT>;
  using Scheduler      = LinearTileScheduler;
  constexpr auto RootR = GridModes::size();

  const auto grid_shape = lg_grid_shape<LT>(
      levels, std::make_index_sequence<tuple_size_v<LevelsT>>{});
  lg_cute_check_wholes<LT>(levels,
                           std::make_index_sequence<tuple_size_v<LevelsT>>{});
  lg_cute_check_global_inputs<GridModes>(
      levels, std::make_index_sequence<tuple_size_v<LevelsT>>{});
  const int  wk   = lg_league_size<GridTile>(grid_shape);
  const auto varr = lg_view_array(views...);
  lg_cute_check_global_outputs<GridModes, NumThreads, LevelsT>(varr,
                                                               RootsSeq{});
  if (lg_every_tile_whole<LT, GridModes>(grid_shape))
    lg_cute_launch<V, ES, NumThreads, LevelsT, GridModes, GridTile, Scheduler,
                   RootsSeq, RootR, true>(levels, grid_shape, varr, wk);
  else
    lg_cute_launch<V, ES, NumThreads, LevelsT, GridModes, GridTile, Scheduler,
                   RootsSeq, RootR, false>(levels, grid_shape, varr, wk);
  return wk;
}

}  // namespace Impl
}  // namespace TensorOperations
