#pragma once
#include <TensorOperations/Concept.hpp>
#include <TensorOperations/DeviceTuple.hpp>
#include <TensorOperations/TensorHandle.hpp>
#include <TensorOperations/TileLayout.hpp>
#include <array>
#include <cassert>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include <Kokkos_Core.hpp>

#if defined(TENSOR_OPS_ENABLE_CUTE)
#include <cute/tensor.hpp>
#endif

namespace TensorOperations {

// Tags for NodeHandle specializations
struct InputTag {};
struct FunctionalTag {};
struct IntermTag {};
struct ContractionTag {};
struct CombineTag {};
struct GeneralContractionTag {};
struct SlotTag {};
struct StagedTag {};
struct GatherTag {};
struct SourceTag {};

// Sentinel for "no hook"
struct NoHook {};

template <int Budget = 128>
struct DefaultMma {
  static_assert(Budget > 0 && Budget <= 1024,
                "DefaultMma: a block has between 1 and 1024 threads");
  static constexpr int budget = Budget;
};

namespace Impl {
template <typename M>
inline constexpr bool is_default_mma_v = false;
template <int B>
inline constexpr bool is_default_mma_v<DefaultMma<B>> = true;
}  // namespace Impl

struct DefaultTV {};

namespace Impl {
template <typename TV>
inline constexpr bool is_default_tv_v = std::is_same_v<TV, DefaultTV>;

template <typename TV>
struct RegisterTV {
  TV tv;
};

template <typename TV>
struct unwrap_tv {
  using type                        = TV;
  static constexpr bool is_register = false;
};
template <typename TV>
struct unwrap_tv<RegisterTV<TV>> {
  using type                        = TV;
  static constexpr bool is_register = true;
};
template <typename TV>
using unwrap_tv_t = typename unwrap_tv<TV>::type;
template <typename TV>
inline constexpr bool is_register_tv_v = unwrap_tv<TV>::is_register;
}  // namespace Impl

// Forward declaration — TiledLayout.hpp defines it; exec_space_of below has to
// look through it, and including it here would be a cycle.
template <typename ViewType, typename Layout>
struct View;

// Primary template — undefined; must use a specialization
template <typename Tag, typename... Args>
struct NodeHandle;

// ---------------------------------------------------------------------------
// Impl helpers
// ---------------------------------------------------------------------------
namespace Impl {

// Does Node instantiate NodeHandle with this tag? One trait covers all tags
// (InputTag, ContractionTag, ...).
//
// The _v alias strips cv-ref before matching, and that is a safety property
// rather than a convenience. A partial specialization on NodeHandle<Tag,...>
// does not match `const NodeHandle<Tag,...>`, which is exactly what
// `decltype(some_const_node)` yields -- so without the decay the trait answers
// FALSE for a node it should recognize. Answering false is not inert: the
// staging predicates in Evaluator.hpp are written as if-constexpr chains whose
// fallthrough branch is the permissive one ("copied into its own buffer,
// therefore shape-unconstrained"), so a cv-qualified node silently acquires
// permissions its bare type is denied. Decay here, once, rather than at each of
// the call sites that would have to remember.
template <typename Tag, typename Node>
struct has_node_tag : std::false_type {};
template <typename Tag, typename... Args>
struct has_node_tag<Tag, NodeHandle<Tag, Args...>> : std::true_type {};
template <typename Tag, typename Node>
inline constexpr bool has_node_tag_v =
    has_node_tag<Tag, std::remove_cv_t<std::remove_reference_t<Node>>>::value;

// Is T any NodeHandle instantiation? Guards factory operands against
// structurally node-like non-node types: a CombineOutputHandle carries
// modes_seq/Rank/shape() (so it passes every label check) but is a terminal
// output, and would otherwise only fail deep inside evaluator instantiation.
template <typename T>
struct is_node_handle : std::false_type {};
template <typename Tag, typename... Args>
struct is_node_handle<NodeHandle<Tag, Args...>> : std::true_type {};
// Decayed for the same reason as has_node_tag_v above.
template <typename T>
inline constexpr bool is_node_handle_v =
    is_node_handle<std::remove_cv_t<std::remove_reference_t<T>>>::value;

template <typename T, typename = void>
struct has_modes_seq : std::false_type {};
template <typename T>
struct has_modes_seq<T, std::void_t<typename T::modes_seq>> : std::true_type {};

// A STRUCTURED operand of make_contraction_node -- the result of
// make_delta_node, make_outer_product_node or make_stack_node, or a relabel of
// one (Structured.hpp). Not a node, and it carries no data: the
// general contraction lowers it to terms. Recognised by a nested
// `structured_operand_tag`, so this header need not include Structured.hpp.
template <typename T>
inline constexpr bool is_structured_operand_v = requires {
  typename std::remove_cv_t<std::remove_reference_t<T>>::structured_operand_tag;
};

// Anything make_contraction_node takes as an operand: a labelled node, or a
// structured operand.
template <typename T>
inline constexpr bool is_contraction_operand_v =
    (is_node_handle_v<T> &&
     has_modes_seq<std::remove_cv_t<std::remove_reference_t<T>>>::value) ||
    is_structured_operand_v<T>;

// Safely extracts T::value_type when it exists; falls back to void.
template <typename T, typename = void>
struct value_type_of {
  using type = void;
};
template <typename T>
struct value_type_of<T, std::void_t<typename T::value_type>> {
  using type = typename T::value_type;
};

// Extracts ExecSpace from a Kokkos View-like T (has ::execution_space).
// Falls back to DefaultExecutionSpace for plain TensorLike types.
template <typename T, typename = void>
struct exec_space_of {
  using type = Kokkos::DefaultExecutionSpace;
};
template <typename T>
struct exec_space_of<T, std::void_t<typename T::execution_space>> {
  using type = typename T::execution_space;
};
// A TensorOperations::View is a layout reinterpretation of a backing view and
// does not republish its typedefs, so look through to the backing. Without
// this, storage carved from a non-default space -- host scratch in a CUDA
// build, say -- would deduce Kokkos::DefaultExecutionSpace and disagree with
// the policy tag it is evaluated under, which shows up as an Evaluator with no
// matching specialization rather than as a diagnosable error.
template <typename ViewType, typename Layout>
struct exec_space_of<TensorOperations::View<ViewType, Layout>, void> {
  using type = typename exec_space_of<ViewType>::type;
};

// The traversal order a layout's tiles inherit from it. A functional input is
// declared as a LAYOUT -- extents and order together, in the library's own
// vocabulary -- and its tiles are then walked the way the tensor says, exactly
// as tiling a real view preserves that view's memory order.
//
// This is a TYPE-level projection on purpose. The order has to survive into the
// evaluator, where it selects make_tile_layout's overload at compile time; a
// runtime layout value could not do that, and the tile's traversal would be a
// branch instead of an addressing mode.
template <typename Layout>
struct layout_order;
template <int N>
struct layout_order<DynamicTileLayoutRight<N>> {
  using type = LayoutRight;
};
template <int N>
struct layout_order<DynamicTileLayoutLeft<N>> {
  using type = LayoutLeft;
};
template <int... E>
struct layout_order<StaticTileLayoutRight<E...>> {
  using type = LayoutRight;
};
template <int... E>
struct layout_order<StaticTileLayoutLeft<E...>> {
  using type = LayoutLeft;
};
// The arbitrary-order case: a static layout naming its own permutation hands
// that permutation straight through, so a tile of it is walked the same way.
template <typename Tile, int... Ord>
struct layout_order<StaticTileLayoutStride<Tile, Ord...>> {
  using type = std::integer_sequence<int, Ord...>;
};
template <typename Layout>
using layout_order_t = typename layout_order<
    std::remove_cv_t<std::remove_reference_t<Layout>>>::type;

// Kokkos's own layout tags, accepted as a convenience. They ARE layouts in the
// sense that matters here -- Kokkos::LayoutRight{nE,nA,nB} carries extents as
// well as order -- but they are distinct types from this library's own
// LayoutRight/LayoutLeft markers, so they get their own mapping and are
// converted to the native layout at the factory boundary. The node and the
// evaluator never see a Kokkos layout.
//
// LayoutStride is deliberately absent: its order lives in runtime strides, and
// the traversal order has to be a TYPE for make_tile_layout to select on it.
template <typename KL, int N>
struct kokkos_layout_as;
template <int N>
struct kokkos_layout_as<Kokkos::LayoutRight, N> {
  using type = DynamicTileLayoutRight<N>;
};
template <int N>
struct kokkos_layout_as<Kokkos::LayoutLeft, N> {
  using type = DynamicTileLayoutLeft<N>;
};

template <typename T>
inline constexpr bool is_kokkos_layout_v =
    std::is_same_v<std::remove_cv_t<std::remove_reference_t<T>>,
                   Kokkos::LayoutRight> ||
    std::is_same_v<std::remove_cv_t<std::remove_reference_t<T>>,
                   Kokkos::LayoutLeft>;

// Kokkos layouts carry no rank -- a View supplies it -- so the label count
// does, and the dimensions past it are the constructor's unset sentinel. Read
// exactly Rank of them and reject the sentinel, because a zero extent would
// collapse the league to no teams: a silent wrong answer, not an error.
template <int Rank, typename KL>
Kokkos::Array<int, Rank> kokkos_layout_extents(const KL& layout) {
  Kokkos::Array<int, Rank> ext{};
  for (int d = 0; d < Rank; ++d) {
    const auto n = static_cast<long long>(layout.dimension[d]);
    assert(n > 0 &&
           "functional input: the Kokkos layout has no extent for one of the "
           "node's labels -- pass one dimension per label");
    ext[d] = static_cast<int>(n);
  }
  return ext;
}

// Is T a layout this node accepts, i.e. one layout_order knows an order for?
// Separates the two public spellings -- `(layout, fn)` and `(extents, fn)` --
// which are otherwise distinguished only by argument type.
template <typename T, typename = void>
struct is_functional_layout : std::false_type {};
template <typename T>
struct is_functional_layout<
    T, std::void_t<typename layout_order<
           std::remove_cv_t<std::remove_reference_t<T>>>::type>>
    : std::true_type {};
template <typename T>
inline constexpr bool is_functional_layout_v = is_functional_layout<T>::value;

// --- fn return-type introspection -----------------------------------------
// Classify what a combine fn or a functional-input source returns: a scalar
// (one output), a Kokkos::Array<U, M> (M outputs), or void (a sink, none).
template <typename Ret>
struct fn_result_arity {  // scalar result
  static constexpr int num = 1;
  using elem               = Ret;
};
template <typename U, std::size_t M>
struct fn_result_arity<Kokkos::Array<U, M>> {  // Kokkos::Array<U, M> result
  static constexpr int num = static_cast<int>(M);
  using elem               = U;
};
template <>
struct fn_result_arity<void> {  // sink: fn returns nothing and scatters itself,
                                // so
  static constexpr int num = 0;  // it contributes no output slot to the graph
  using elem               = void;
};

// Number of output tensors a node emits: its `NumOut` when it declares one
// (combine, functional-input and stage nodes), otherwise 1.
template <typename Node, typename = void>
struct output_arity : std::integral_constant<int, 1> {};
template <typename Node>
struct output_arity<Node, std::void_t<decltype(Node::NumOut)>>
    : std::integral_constant<int, Node::NumOut> {};

}  // namespace Impl

// ---------------------------------------------------------------------------
// Input specialization — wraps an existing TensorHandle
// ---------------------------------------------------------------------------
template <TensorLike T, typename ModesSeq, typename HookOp>
struct NodeHandle<InputTag, T, ModesSeq, HookOp> {
  TensorHandle<T, ModesSeq>    handle;
  [[no_unique_address]] HookOp hook_op;

  using node_tag            = InputTag;
  static constexpr int Rank = TensorHandle<T, ModesSeq>::Rank;
  using value_type          = typename Impl::value_type_of<T>::type;
  using exec_space          = typename Impl::exec_space_of<T>::type;
  using modes_seq           = ModesSeq;

  KOKKOS_FUNCTION Kokkos::Array<int, Rank> shape() const {
    Kokkos::Array<int, Rank> s{};
    for (int i = 0; i < Rank; ++i) s[i] = static_cast<int>(handle.extent(i));
    return s;
  }
};

// ---------------------------------------------------------------------------
// Functional input specialization — a leaf whose value at a coordinate is
// COMPUTED by a caller-supplied functor instead of read from an address.
//
// This exists because a tensor is not always a strided array. A spectral-
// element field, for instance, lives in global-node order and is reached
// element-wise through a mesh index map: u(iglob(e,k,j,i), c). No stride
// expresses that, and a hook cannot either -- a hook fires AFTER the load, so
// it can transform a value but not redirect an address.
//
// The node carries the functor and the tensor's extents; it has no handle and
// no data pointer, because there is nothing to point at. Extents must be given
// explicitly for the same reason: LevelGraph sizes its league from the extents
// its stage members report, and a functor has none to read off.
//
// LEGAL ONLY AS A STAGE OPERAND. The contraction and combine factories reject
// it, because they read operands through regroup_view/slice, which is affine
// arithmetic over data() and stride(). Stage it first; everything downstream
// then reads the ordinary scratch tile the stage wrote.
//
// DECLARED AS A LAYOUT, not as bare extents. A layout carries the shape AND
// the order in one object, which is what a tensor actually is -- and it is the
// same vocabulary the rest of the library speaks, so a caller who already has
// a layout hands it over rather than taking it apart.
//
// The order is the TUNING KNOB, and for a functional input it is the only
// thing the layout decides. Correctness is order-independent: the staging copy
// is `dst[coord] = sv[coord]`, coordinate-indexed on both sides, so permuting
// the order permutes who does what and never what gets written. What it
// decides instead is COALESCING. Consecutive lanes take consecutive flat
// indices, so the order chooses which coordinate they differ in -- and for a
// gather that picks which addresses the functor's own reads land on.
// ---------------------------------------------------------------------------
template <typename Fn, typename ModesSeq, typename ValueType,
          typename ExecSpace, typename Layout, typename HookOp>
struct NodeHandle<FunctionalTag, Fn, ModesSeq, ValueType, ExecSpace, Layout,
                  HookOp> {
  Fn                           fn_;
  Layout                       layout_;
  [[no_unique_address]] HookOp hook_op;

  using node_tag              = FunctionalTag;
  static constexpr int Rank   = static_cast<int>(ModesSeq::size());
  using value_type            = ValueType;
  using exec_space            = ExecSpace;
  using modes_seq             = ModesSeq;
  using functor_type          = Fn;
  using layout_type           = Layout;
  using order_tag             = Impl::layout_order_t<Layout>;
  using result_type           = functional_value_t<Fn, Rank>;
  static constexpr int NumOut = Impl::fn_result_arity<result_type>::num;

  static_assert(Impl::labels_distinct_v<ModesSeq>,
                "functional input node: labels must be distinct");
  static_assert(static_cast<int>(Layout::rank) == Rank,
                "functional input node: the layout must have one axis per "
                "label");

  // Derived from the layout rather than stored alongside it, so the two cannot
  // disagree. LevelGraph sizes its league from this.
  KOKKOS_FUNCTION Kokkos::Array<int, Rank> shape() const {
    Kokkos::Array<int, Rank> s{};
    for (int d = 0; d < Rank; ++d) s[d] = layout_.extent(d);
    return s;
  }
};

namespace Impl {

// What the graph needs to know about a source object: element type, rank and
// extents. `is_graph_source` decides which objects the source factories accept,
// and every factory asks it rather than a concept, so a backend that reads
// another kind of source only adds a specialization of both.
template <typename Src>
struct graph_source_traits;

template <typename Src>
struct is_graph_source : std::false_type {};

#if defined(TENSOR_OPS_ENABLE_CUTE)
template <CuteSource Src>
struct graph_source_traits<Src> {
  using export_type = cute_export_t<Src>;
  using tensor_type =
      std::remove_cvref_t<decltype(std::declval<export_type>().tensor)>;
  using value_type = std::remove_cv_t<typename tensor_type::value_type>;
  static constexpr int rank = cute::rank_v<typename tensor_type::layout_type>;

  static Kokkos::Array<int, rank> shape(const Src& src) {
    return extents(src.to_cute().tensor, std::make_index_sequence<rank>{});
  }

 private:
  template <std::size_t... Is>
  static Kokkos::Array<int, rank> extents(const tensor_type& t,
                                          std::index_sequence<Is...>) {
    return {static_cast<int>(cute::size<Is>(t))...};
  }
};

template <CuteSource Src>
struct is_graph_source<Src> : std::true_type {};
#endif

template <typename Src>
inline constexpr bool is_graph_source_v =
    is_graph_source<std::remove_cvref_t<Src>>::value;

// The factory constraints, spelled as concepts so a constrained template
// parameter carries them. A source that is also TensorLike goes to the view
// overloads of make_register_node and make_index_node.
template <typename Src>
concept GraphSource = is_graph_source_v<Src>;
template <typename Src>
concept GraphSourceNotView = GraphSource<Src> && !TensorLike<Src>;

}  // namespace Impl

/**
 * @brief A graph input read from a source object, such as a SPECFEM++
 * `layout::View`, rather than from a `TensorLike` view.
 *
 * The node keeps a copy of the source and never converts it; the backend that
 * executes the graph reads it. Rank, extents and element type come from the
 * source's own layout. Make one with `make_source_node`, or pass the source to
 * `make_register_node` or `make_index_node`.
 *
 * Legal only as a stage operand. Stage it with `make_stage_node` before a
 * contraction or a combine reads it.
 *
 * @tparam Src The source type; `Impl::is_graph_source_v<Src>` is true.
 * @tparam ModesSeq One distinct label per top-level mode of the source.
 */
template <typename Src, typename ModesSeq>
struct NodeHandle<SourceTag, Src, ModesSeq> {
  Src src_;

  using node_tag    = SourceTag;
  using source_type = Src;
  using modes_seq   = ModesSeq;
  using value_type  = typename Impl::graph_source_traits<Src>::value_type;
  using exec_space  = typename Impl::exec_space_of<Src>::type;
  static constexpr int Rank = Impl::graph_source_traits<Src>::rank;

  static_assert(static_cast<int>(ModesSeq::size()) == Rank,
                "source node: one label per top-level mode of the source's "
                "layout");
  static_assert(Impl::labels_distinct_v<ModesSeq>,
                "source node: labels must be distinct");

  KOKKOS_FUNCTION const Src& source() const { return src_; }

  /// @brief Top-level mode sizes of the source, in label order. Host only.
  Kokkos::Array<int, Rank> shape() const {
    return Impl::graph_source_traits<Src>::shape(src_);
  }
};

// ---------------------------------------------------------------------------
// Intermediate specialization — a staged/computed tile, parameterized by its
// storage. Storage is a Kokkos::View (scratch / team tier) exposing value_type,
// extent(i) and operator()(idx...), so the tile is read uniformly. Also reused
// for deferred full-tensor intermediates (empty View storage).
// ---------------------------------------------------------------------------
template <typename Storage, typename IntRank, typename ExecSpace,
          typename HookOp>
struct NodeHandle<IntermTag, Storage, IntRank, ExecSpace, HookOp> {
  using node_tag            = IntermTag;
  static constexpr int Rank = IntRank::value;
  using storage_type        = Storage;
  using value_type          = typename Storage::value_type;
  using exec_space          = ExecSpace;

  Storage                      storage_;  // Kokkos::View (scratch tier)
  [[no_unique_address]] HookOp hook_op;
};

// Tile is `void` until the graph resolves it.
//
// Every other member kind DERIVES its output tile from its operands, so
// MemberOutTile can compute one from the node alone. A stage has no operands to
// derive from -- its tile is a property of the graph's label map, which the
// node does not know. So `make_stage_node(input)` leaves it unresolved and
// LevelGraph::add fills it in: `add` is the first place where both the node and
// the map are in scope. Downstream, `tile_type` is simply what MemberOutTile
// reports.
template <typename Operand, typename ModesSeq, typename Tile, typename TV>
struct NodeHandle<StagedTag, Operand, ModesSeq, Tile, TV> {
  Operand                  operand_;
  [[no_unique_address]] TV tv_;

  using node_tag                    = StagedTag;
  using operand_type                = Operand;
  using tile_type                   = Tile;
  using tv_param                    = TV;
  using tv_type                     = Impl::unwrap_tv_t<TV>;
  static constexpr bool is_register = Impl::is_register_tv_v<TV>;
  static constexpr int  Rank        = Operand::Rank;
  static constexpr int  NumOut      = Impl::output_arity<Operand>::value;
  using value_type                  = typename Operand::value_type;
  using exec_space                  = typename Operand::exec_space;
  using modes_seq                   = ModesSeq;

  static_assert(static_cast<int>(ModesSeq::size()) == Rank,
                "staged node: one label per axis");
  static_assert(Impl::labels_distinct_v<ModesSeq>,
                "staged node: labels must be distinct");

  KOKKOS_FUNCTION Kokkos::Array<int, Rank> shape() const {
    return operand_.shape();
  }

  // Relabelling keeps the tile UNRESOLVED even if it was resolved, because the
  // tile follows the labels: a different label order is a different tile, and
  // re-deriving it is the graph's job, not this node's.
  /// @brief Renames this node's labels by position; see
  /// docs/howto/reuse-a-tensor-under-new-labels.md. In generic code call it as
  /// `h.template as<...>()`.
  template <int32_t... Modes>
  KOKKOS_FUNCTION auto as() const {
    return NodeHandle<StagedTag, Operand,
                      std::integer_sequence<int32_t, Modes...>, void, TV>{
        operand_, tv_};
  }
};

// ---------------------------------------------------------------------------
// Slot specialization — a LABELLED, read-only view of a buffer some OTHER node
// owns.
//
// This is the node kind that lets a consumer NAME its operand rather than nest
// that operand's whole subtree by value. Nesting is what makes a shared subtree
// evaluate once PER CONSUMER, since each consumer would hold its own inner
// evaluator; naming it evaluates it once, full stop.
//
// Structurally this is an IntermTag node plus the two things an OPERAND needs
// and IntermTag does not carry: `modes_seq`, from which the contraction
// evaluator derives permA/permB, and `shape()`, which its k-tile counts index.
// A distinct tag rather than widening IntermTag, which is used pervasively for
// internal handoff between evaluators and whose Specializations 6/7/8 would all
// have to absorb the extra parameters.
//
// DELIBERATELY NO HOOK, and that is load-bearing rather than an omission. A
// hook is applied by writing back into the buffer it rides on (Evaluator/
// Team.hpp Specializations 7 and 8), which is sound only while a buffer has
// exactly one consumer. A slot exists in order to be shared, so the mutating
// paths must be unreachable from it — carrying no hook member makes that
// structural instead of a rule someone has to remember. The complementary
// restriction, on in-place REORDERING, cannot be expressed structurally and is
// stated in Impl::operand_stageable_v.
//
// Storage is the producing node's own output scratch view. Its type depends
// only on (value_type, exec space, output tile) — never on the producing node —
// so a slot is typeable from the tile alone, with no recursion into whatever
// computed it.
// ---------------------------------------------------------------------------
// WHICH buffer it names is a TEMPLATE parameter, not a member. A driver reads
// the store with `store.get<SlotIdx>()`, and the store is a heterogeneous tuple
// -- its element types differ per slot -- so the index has to be available at
// compile time. Carrying it in the node rather than in a table beside the node
// is what keeps the two from desynchronising: there is no second structure to
// get wrong.
//
// Two slot nodes may share an index and differ in their labels. That is the
// relabel mechanism (see make_slot_node_seq), and it is why the index alone
// does not determine the type.
template <typename IntSlotIdx, typename Storage, typename IntRank,
          typename ExecSpace, typename ModesSeq>
struct NodeHandle<SlotTag, IntSlotIdx, Storage, IntRank, ExecSpace, ModesSeq> {
  using node_tag            = SlotTag;
  static constexpr int Rank = IntRank::value;
  // Index of the buffer this node names, within the driver's slot store.
  static constexpr std::size_t SlotIdx = IntSlotIdx::value;
  using storage_type                   = Storage;
  using value_type                     = typename Storage::value_type;
  using exec_space                     = ExecSpace;
  using modes_seq                      = ModesSeq;

  Storage                  storage_;
  Kokkos::Array<int, Rank> shape_;  // the PRODUCER's full output extents

  KOKKOS_FUNCTION Kokkos::Array<int, Rank> shape() const { return shape_; }

  /// @brief Reads the same buffer under new labels, assigned to the axes in
  /// order and copying nothing; see
  /// docs/howto/reuse-a-tensor-under-new-labels.md. In generic code call it as
  /// `h.template as<...>()`.
  template <int32_t... Modes>
  KOKKOS_FUNCTION auto as() const {
    static_assert(static_cast<int>(sizeof...(Modes)) == Rank,
                  "slot node as(): one label per axis");
    return NodeHandle<SlotTag, IntSlotIdx, Storage, IntRank, ExecSpace,
                      std::integer_sequence<int32_t, Modes...>>{storage_,
                                                                shape_};
  }
};

// ---------------------------------------------------------------------------
// Factory functions
// ---------------------------------------------------------------------------

/**
 * @brief Wraps a labelled tensor as a graph input.
 *
 * Pass the result to `make_stage_node` to copy it into team scratch. The node
 * keeps `h`, which holds the view handle; the elements stay in your storage.
 *
 * @param[in] h A labelled tensor from `make_handle<Labels...>(view)`. Labels
 * name the view's axes in order.
 * @param[in] hook Optional function callable as `op(i_0, ..., i_{Rank-1},
 * value&)`; the default does nothing.
 * @see make_stage_node(), LevelGraph::add()
 */
template <TensorLike T, typename ModesSeq, typename HookOp = NoHook>
KOKKOS_FUNCTION NodeHandle<InputTag, T, ModesSeq, HookOp> make_input_node(
    TensorHandle<T, ModesSeq> h, HookOp hook = {}) {
  static_assert(
      std::same_as<HookOp, NoHook> ||
          HookLike<HookOp, TensorHandle<T, ModesSeq>::Rank,
                   typename Impl::value_type_of<T>::type>,
      "input hook must be callable as op(i_0, ..., i_{Rank-1}, value_type&)");
  return {std::move(h), std::move(hook)};
}

// Functional input node — a leaf backed by a functor rather than a view.
//
//   make_functional_input_node<'e','k','j','i'>(extents, fn)
//   make_functional_input_node<ExecSpace, 'e','k','j','i'>(extents, fn)
//
// `fn(i_0, ..., i_{Rank-1})` is called at the GLOBAL coordinate and returns the
// element; the value type is deduced from it. `extents` is the tensor's full
// per-mode shape, in label order.
//
// The exec-space overload takes its type argument FIRST, mirroring
// make_contraction_node's. That order is forced: a non-type pack is greedy, so
// `make_functional_input_node<'e','k', ExecSpace>` cannot work -- the pack
// swallows the whole list and ExecSpace has no slot to land in. Both public
// overloads therefore delegate to one Impl that puts the space first, rather
// than one forwarding to the other.
namespace Impl {

template <typename ExecSpace, int32_t... Modes, typename Layout, typename Fn,
          typename HookOp>
KOKKOS_FUNCTION auto make_functional_input_node_impl(Layout layout, Fn fn,
                                                     HookOp hook) {
  constexpr int Rank = static_cast<int>(sizeof...(Modes));
  static_assert(Rank > 0, "functional input node: needs at least one label");
  static_assert(FunctionalSourceLike<Fn, Rank>,
                "functional input source must be callable (const) as "
                "fn(i_0, ..., i_{Rank-1})");
  static_assert(is_functional_layout_v<Layout>,
                "functional input: the layout must be one of "
                "DynamicTileLayout{Right,Left}, StaticTileLayout{Right,Left}, "
                "or StaticTileLayoutStride -- these are the layouts whose "
                "traversal order a tile can inherit");
  using OutInfo   = fn_result_arity<functional_value_t<Fn, Rank>>;
  using ValueType = typename OutInfo::elem;
  static_assert(OutInfo::num >= 1,
                "functional input source must return a value or a "
                "Kokkos::Array<V, M> of M values; a void fn produces nothing");
  static_assert(OutInfo::num == 1 || std::same_as<HookOp, NoHook>,
                "a multi-output functional input takes no hook");
  static_assert(
      std::same_as<HookOp, NoHook> || HookLike<HookOp, Rank, ValueType>,
      "functional input hook must be callable as op(i_0, ..., i_{Rank-1}, "
      "value_type&)");
  return NodeHandle<FunctionalTag, Fn, std::integer_sequence<int32_t, Modes...>,
                    ValueType, ExecSpace, Layout, HookOp>{std::move(fn), layout,
                                                          std::move(hook)};
}

}  // namespace Impl

// The layout spelling: extents and traversal order together.
//
//   make_functional_input_node<'e','a','b'>(
//       DynamicTileLayoutLeft<3>{{nE, nA, nB}}, fn);
template <int32_t... Modes, typename Layout, typename Fn,
          typename HookOp = NoHook>
  requires(Impl::is_functional_layout_v<Layout>)
KOKKOS_FUNCTION auto make_functional_input_node(Layout layout, Fn fn,
                                                HookOp hook = {}) {
  return Impl::make_functional_input_node_impl<Kokkos::DefaultExecutionSpace,
                                               Modes...>(layout, std::move(fn),
                                                         std::move(hook));
}

// The Kokkos spelling, for callers who already think in Kokkos layouts:
//
//   make_functional_input_node<'e','a','b'>(Kokkos::LayoutLeft{nE,nA,nB}, fn);
//
// Converted here to the native layout; nothing downstream sees a Kokkos one.
template <int32_t... Modes, typename KL, typename Fn, typename HookOp = NoHook>
  requires(Impl::is_kokkos_layout_v<KL>)
KOKKOS_FUNCTION auto make_functional_input_node(KL layout, Fn fn,
                                                HookOp hook = {}) {
  constexpr int Rank = static_cast<int>(sizeof...(Modes));
  using Native       = typename Impl::kokkos_layout_as<KL, Rank>::type;
  return Impl::make_functional_input_node_impl<Kokkos::DefaultExecutionSpace,
                                               Modes...>(
      Native{Impl::kokkos_layout_extents<Rank>(layout)}, std::move(fn),
      std::move(hook));
}

template <typename ExecSpace, int32_t... Modes, typename KL, typename Fn,
          typename HookOp = NoHook>
  requires(Impl::is_kokkos_layout_v<KL>)
KOKKOS_FUNCTION auto make_functional_input_node(KL layout, Fn fn,
                                                HookOp hook = {}) {
  constexpr int Rank = static_cast<int>(sizeof...(Modes));
  using Native       = typename Impl::kokkos_layout_as<KL, Rank>::type;
  return Impl::make_functional_input_node_impl<ExecSpace, Modes...>(
      Native{Impl::kokkos_layout_extents<Rank>(layout)}, std::move(fn),
      std::move(hook));
}

// Extents only: LayoutRight is assumed, i.e. the last label varies fastest.
// Shorthand for the layout spelling above, and the only difference is that the
// order is chosen for you.
template <int32_t... Modes, typename Fn, typename HookOp = NoHook>
  requires(!Impl::is_functional_layout_v<Fn> && !Impl::is_kokkos_layout_v<Fn>)
KOKKOS_FUNCTION auto make_functional_input_node(
    Kokkos::Array<int, sizeof...(Modes)> extents, Fn fn, HookOp hook = {}) {
  return Impl::make_functional_input_node_impl<Kokkos::DefaultExecutionSpace,
                                               Modes...>(
      DynamicTileLayoutRight<static_cast<int>(sizeof...(Modes))>{extents},
      std::move(fn), std::move(hook));
}

template <typename ExecSpace, int32_t... Modes, typename Layout, typename Fn,
          typename HookOp = NoHook>
  requires(Impl::is_functional_layout_v<Layout>)
KOKKOS_FUNCTION auto make_functional_input_node(Layout layout, Fn fn,
                                                HookOp hook = {}) {
  return Impl::make_functional_input_node_impl<ExecSpace, Modes...>(
      layout, std::move(fn), std::move(hook));
}

template <typename ExecSpace, int32_t... Modes, typename Fn,
          typename HookOp = NoHook>
  requires(!Impl::is_functional_layout_v<Fn> && !Impl::is_kokkos_layout_v<Fn>)
KOKKOS_FUNCTION auto make_functional_input_node(
    Kokkos::Array<int, sizeof...(Modes)> extents, Fn fn, HookOp hook = {}) {
  return Impl::make_functional_input_node_impl<ExecSpace, Modes...>(
      DynamicTileLayoutRight<static_cast<int>(sizeof...(Modes))>{extents},
      std::move(fn), std::move(hook));
}

// Intermediate node — wraps an existing storage View (a scratch/team tile, or
// an empty View for a deferred full-tensor intermediate).
template <typename Storage, typename HookOp = NoHook>
KOKKOS_FUNCTION auto make_interm_node(Storage storage, HookOp hook = {}) {
  constexpr int Rank = static_cast<int>(Storage::rank);
  using ExecSpace    = typename Impl::exec_space_of<Storage>::type;
  static_assert(
      std::same_as<HookOp, NoHook> ||
          HookLike<HookOp, Rank, typename Storage::value_type>,
      "interm hook must be callable as op(i_0, ..., i_{Rank-1}, value_type&)");
  return NodeHandle<IntermTag, Storage, std::integral_constant<int, Rank>,
                    ExecSpace, HookOp>{std::move(storage), std::move(hook)};
}

/**
 * @brief Copies an input into team scratch once per team, so later levels read
 * it from fast memory.
 *
 * Add the staged node in an earlier level than the nodes that read it; stages
 * whose tiles have different shapes also need separate levels.
 * `LevelGraph::add` returns a handle to the scratch tile; pass that handle, not
 * the original view, to `make_contraction_node` or `make_combine_node`. The
 * tile extents come from the graph's tile map.
 *
 * @param[in] op The node to stage, usually from `make_input_node`.
 * @param[in] tv Thread-value layout; leave the default unless you stage for a
 * register-resident combine (see `make_register_node`).
 * @return A staged node to pass to `LevelGraph::add()`.
 * @see make_input_node(), make_contraction_node()
 */
template <typename Operand, typename TV = DefaultTV>
KOKKOS_FUNCTION auto make_stage_node(Operand op, TV tv = {}) {
  return NodeHandle<StagedTag, Operand, typename Operand::modes_seq, void, TV>{
      std::move(op), std::move(tv)};
}

/**
 * @brief Wraps a source object, such as a SPECFEM++ `layout::View`, as a graph
 * input.
 *
 * Pass the result to `make_stage_node`; a contraction or combine cannot read
 * it directly.
 *
 * @tparam Modes Distinct labels, one per top-level mode of the source's
 * layout, in mode order.
 * @param[in] src The source, copied by value.
 * @return A source node holding a copy of `src`. The copy borrows the storage
 * `src` refers to, as `src` does.
 * @pre The storage `src` refers to stays valid and accessible from the graph's
 * execution space until execution has completed. Nothing checks this.
 * @par Constraints
 * Accepted sources are those with `Impl::is_graph_source_v`; in a CuTe build
 * these are the `CuteSource` types. `static_assert` rejects a label count that
 * differs from the source's rank and duplicate labels.
 * @note Only the CuTe backend executes a graph with a source node.
 * @par Example
 * @code{.cpp}
 * auto [g1, s] =
 *     g0.add(make_stage_node(make_source_node<'e', 'k', 'j', 'i'>(src)));
 * @endcode
 * @see make_stage_node(), make_register_node(), make_index_node()
 */
template <int32_t... Modes, Impl::GraphSource Src>
auto make_source_node(Src src) {
  static_assert(static_cast<int>(sizeof...(Modes)) ==
                    Impl::graph_source_traits<Src>::rank,
                "source node: one label per top-level mode of the source's "
                "layout");
  return NodeHandle<SourceTag, Src, std::integer_sequence<int32_t, Modes...>>{
      std::move(src)};
}

template <typename Operand, typename TV>
KOKKOS_FUNCTION auto make_register_node(Operand op, TV tv) {
  static_assert(
      requires { typename Operand::node_tag; },
      "register node: label a view or handle source, as in "
      "make_register_node<'e', ...>(view, tv)");
  static_assert(!Impl::is_default_tv_v<TV>,
                "register node: give the thread-value layout of the combine "
                "that reads it, so its fragments stay in registers");
  return make_stage_node(std::move(op), Impl::RegisterTV<TV>{std::move(tv)});
}

namespace Impl {
template <typename Src, typename ModesSeq, bool = GraphSourceNotView<Src>>
struct register_source {
  static_assert(TensorLike<Src>,
                "register node: the source must be a view, a handle or a node");
  static_assert(static_cast<int>(Src::rank) ==
                    static_cast<int>(ModesSeq::size()),
                "register node: one label per view axis");

  static auto make(Src src) {
    return make_input_node(make_handle_seq(std::move(src), ModesSeq{}));
  }
};

template <typename T, typename HandleSeq, typename ModesSeq>
struct register_source<TensorHandle<T, HandleSeq>, ModesSeq, false> {
  static_assert(std::is_same_v<HandleSeq, ModesSeq>,
                "register node: a handle's labels must equal the labels "
                "given to make_register_node");

  static auto make(TensorHandle<T, HandleSeq> h) {
    return make_input_node(std::move(h));
  }
};

template <typename Src, int32_t... Modes>
struct register_source<Src, std::integer_sequence<int32_t, Modes...>, true> {
  static auto make(Src src) {
    return make_source_node<Modes...>(std::move(src));
  }
};
}  // namespace Impl

template <int32_t... Modes, typename Src, typename TV>
  requires(sizeof...(Modes) > 0)
auto make_register_node(Src src, TV tv) {
  return make_register_node(
      Impl::register_source<
          Src, std::integer_sequence<int32_t, Modes...>>::make(std::move(src)),
      std::move(tv));
}

/**
 * @brief Stages a table of integer indices so gathers and scatters can share
 * it.
 *
 * Use this when one connectivity table, such as `local_to_global(e, p)`, feeds
 * more than one gather or scatter. The table is staged into graph storage once
 * and the returned handle is passed to each consumer.
 *
 * Labels name the table's existing axes, in order; they never transpose it.
 * Every consumer must be added in a later level and must use exactly the same
 * labels in the same order. You can also pass the integer view straight to a
 * gather or scatter and skip this node. Neither form is known to be faster.
 *
 * @tparam Modes Distinct labels, one per axis of `view`, in axis order.
 * @tparam T Tensor type satisfying TensorLike whose elements are integral.
 * @tparam TV Thread-value layout type; leave as DefaultTV for Team staging.
 * @param[in] view Integer connectivity tensor, copied by value.
 * @param[in] tv Optional staging layout. Slot-fed gathers use this layout too.
 * @return A staged input holding `view`. Ownership follows T: a managed Kokkos
 * view shares its storage, while unmanaged storage remains borrowed.
 * @pre The storage behind `view` stays valid and accessible from the graph's
 * execution space until execution has completed.
 * @par Constraints
 * Static assertions reject non-integral elements, duplicate labels, and a label
 * count that differs from the tensor rank. An integer slot cannot be an operand
 * of a combine or contraction. On the Team path the slot must live in memory,
 * not in registers.
 * @note Index values are not validated; see the how-to guide
 * `howto/indirect-access` for the caller's obligations.
 * @par Example
 * @code{.cpp}
 * // local_to_global is an int** view with axes (element, point).
 * auto [with_map, map_slot] =
 *     graph.add(make_index_node<'e', 'p'>(local_to_global));
 * // Later levels pass map_slot to make_gather_node / make_scatter_add_node.
 * @endcode
 * @see make_gather_node(), make_scatter_add_node()
 */
template <int32_t... Modes, TensorLike T, typename TV = DefaultTV>
auto make_index_node(T view, TV tv = {}) {
  static_assert(std::is_integral_v<typename Impl::value_type_of<T>::type>,
                "index node: the view must hold integers");
  static_assert(static_cast<int>(T::rank) == static_cast<int>(sizeof...(Modes)),
                "index node: one label per view axis");
  return make_stage_node(make_input_node(make_handle<Modes...>(view)),
                         std::move(tv));
}

/**
 * @brief Stages a table of integer indices read from a source object, such as
 * a SPECFEM++ `layout::View`, so gathers and scatters can share it.
 *
 * Behaves as the view form above, with the table read through
 * `make_source_node`. Pass the layout of the scatter's driving MMA as `tv`
 * when the table also feeds a scatter.
 *
 * @tparam Modes Distinct labels, one per top-level mode of the source.
 * @param[in] src Integer source, copied by value; it borrows its storage.
 * @param[in] tv Optional staging layout. Slot-fed gathers use this layout too.
 * @return A staged source node to pass to `LevelGraph::add()`.
 * @pre As for make_source_node().
 * @par Constraints
 * Static assertions reject non-integral elements and a label count that
 * differs from the source's rank.
 * @note Only the CuTe backend executes a graph with a source node.
 * @see make_source_node(), make_gather_node(), make_scatter_add_node()
 */
template <int32_t... Modes, Impl::GraphSourceNotView Src,
          typename TV = DefaultTV>
auto make_index_node(Src src, TV tv = {}) {
  static_assert(
      std::is_integral_v<typename Impl::graph_source_traits<Src>::value_type>,
      "index node: the source must hold integers");
  return make_stage_node(make_source_node<Modes...>(std::move(src)),
                         std::move(tv));
}

namespace Impl {

template <typename S, typename = void>
struct int_indexable : std::false_type {};
template <typename S>
struct int_indexable<S, std::void_t<decltype(std::declval<const S&>()(0))>>
    : std::bool_constant<
          !std::is_void_v<decltype(std::declval<const S&>()(0))>> {};

template <typename S>
constexpr bool int_indexable_check() {
  if constexpr (Kokkos::is_view_v<S>)
    return S::rank == 1;
  else
    return int_indexable<S>::value;
}
template <typename S>
inline constexpr bool int_indexable_v = int_indexable_check<S>();

template <typename S>
using indexed_value_t = std::remove_cv_t<
    std::remove_reference_t<decltype(std::declval<const S&>()(0))>>;

template <typename IdxView, typename Source>
struct GatherFn {
  IdxView idx;
  Source  source;

  template <typename... I>
  KOKKOS_FUNCTION indexed_value_t<Source> operator()(I... i) const {
    return source(idx(i...));
  }
};

}  // namespace Impl

template <typename IdxSlot, typename Source, typename ModesSeq>
struct NodeHandle<GatherTag, IdxSlot, Source, ModesSeq> {
  IdxSlot idx_;
  Source  source_;

  using node_tag            = GatherTag;
  using idx_type            = IdxSlot;
  using source_type         = Source;
  static constexpr int Rank = static_cast<int>(ModesSeq::size());
  using value_type          = Impl::indexed_value_t<Source>;
  using exec_space          = typename IdxSlot::exec_space;
  using modes_seq           = ModesSeq;

  KOKKOS_FUNCTION Kokkos::Array<int, Rank> shape() const {
    return idx_.shape();
  }
};

/**
 * @brief Reads global values through an index table, one value per table entry.
 *
 * For every local coordinate `(i...)` of the index table, the result is
 * `source(idx(i...))`. The result has the index table's shape and axis order,
 * so it is a local array of values pulled from a global field.
 *
 * `idx` is either an integer Kokkos view or the slot returned by
 * make_index_node(). With a slot, the labels must match the slot's labels
 * exactly. The gathered values may feed combines and contractions as long as
 * the source's element type is not integral.
 *
 * @tparam Modes Distinct labels for the index table's axes, in axis order.
 * @tparam Idx Integer Kokkos view, or an integer slot from make_index_node().
 * @tparam Source Rank-one Kokkos view, or an object whose `const` call operator
 * accepts one integer and returns a value.
 * @tparam TV Thread-value layout type. Must stay DefaultTV for a slot-fed
 * gather.
 * @param[in] idx Index view or slot handle, copied by value.
 * @param[in] source Global values or an accessor, copied by value. To read a
 * column of a rank-two field, pass a rank-one subview; a rank-two view is not
 * accepted.
 * @param[in] tv Optional staging layout for the direct-view form. For a
 * slot-fed gather, give the layout to make_index_node() instead.
 * @return A staged value node. Ownership follows the copy semantics of `idx`
 * and `source`: managed Kokkos views share storage, unmanaged state is
 * borrowed.
 * @pre Every index is valid for `source`, including any conversion its call
 * operator performs. Extents agree per label across the workflow.
 * @par Constraints
 * Static assertions check integral indices, label count and order, that
 * `source` is callable with one integer on a `const` object and returns a
 * value, and the slot-fed layout rule. Slot producers must be in earlier levels
 * than their consumers.
 * @note The read happens in the kernel, so accessors must be device-callable
 * for the chosen backend. No index range check is added.
 * @par Example
 * @code{.cpp}
 * // gathered(e, p) == node_values(local_to_global(e, p))
 * auto [with_gather, gathered] =
 *     with_map.add(make_gather_node<'e', 'p'>(map_slot, node_values));
 * @endcode
 * Here `with_map` and `map_slot` come from make_index_node() and `node_values`
 * is a rank-one `float` view.
 * @see make_index_node(), make_scatter_add_node()
 */
template <int32_t... Modes, typename Idx, typename Source,
          typename TV = DefaultTV>
auto make_gather_node(Idx idx, Source source, TV tv = {}) {
  using ModesSeq = std::integer_sequence<int32_t, Modes...>;
  static_assert(Impl::int_indexable_v<Source>,
                "gather node: the source must be indexable by one integer, "
                "source(int)");
  if constexpr (Impl::has_node_tag_v<SlotTag, Idx>) {
    static_assert(std::is_integral_v<typename Idx::value_type>,
                  "gather node: the index must be an index node's handle or "
                  "an integer view");
    static_assert(std::is_same_v<typename Idx::modes_seq, ModesSeq>,
                  "gather node: an index handle must be read with the "
                  "gather's labels, in the same order");
    static_assert(Impl::is_default_tv_v<TV>,
                  "gather node: a gather fed by an index handle uses the "
                  "index's thread map; give the layout to make_index_node");
    return make_stage_node(NodeHandle<GatherTag, Idx, Source, ModesSeq>{
        std::move(idx), std::move(source)});
  } else {
    static_assert(
        Kokkos::is_view_v<Idx> && std::is_integral_v<typename Idx::value_type>,
        "gather node: the index must be an index node's handle or "
        "an integer view");
    static_assert(
        static_cast<int>(Idx::rank) == static_cast<int>(sizeof...(Modes)),
        "gather node: one label per index view axis");
    using ES = typename Idx::execution_space;
    return make_stage_node(
        make_functional_input_node<ES, Modes...>(
            idx.layout(), Impl::GatherFn<Idx, Source>{idx, std::move(source)}),
        std::move(tv));
  }
}

// Slot node — label an existing buffer (a producing node's output scratch) so
// it can be read as an operand.
//
// `shape` is the PRODUCER's full per-mode extents in the order the labels are
// given, NOT the tile's: a consumer computes its k-tile counts against the
// operand's global shape, exactly as it
// does for an input operand's tensor extents.
//
// Two slot nodes MAY alias one buffer with different labels, and that is the
// relabel mechanism. When a shared result has to be spelled in two consumers'
// differing canonical orders, declare it twice rather than moving data; the
// consumer whose labels do not match the storage order resolves the difference
// through its own gather permutation, zero-copy (the relabel evaluator in
// Evaluator/Team.hpp).
// `SlotIdx` names the buffer within the driver's slot store. Standalone uses --
// binding a buffer by hand, outside any driver -- can pass 0 and ignore it; it
// only means something to a graph driver.
template <std::size_t SlotIdx, typename ModesSeq, typename Storage>
KOKKOS_FUNCTION auto make_slot_node_seq(
    Storage storage, Kokkos::Array<int, ModesSeq::size()> shape) {
  constexpr int Rank = static_cast<int>(ModesSeq::size());
  using ExecSpace    = typename Impl::exec_space_of<Storage>::type;
  static_assert(static_cast<int>(Storage::rank) == Rank,
                "slot node: one label per storage mode");
  return NodeHandle<SlotTag, std::integral_constant<std::size_t, SlotIdx>,
                    Storage, std::integral_constant<int, Rank>, ExecSpace,
                    ModesSeq>{std::move(storage), shape};
}

// ---------------------------------------------------------------------------
// Contraction specialization — C{free modes} = sum{contracted} A × B
// ---------------------------------------------------------------------------
// ModesSeq holds the output labels in *canonical* (freeA ++ freeB) order; the
// stored shape_ is in that order too. PermCSeq maps canonical output axes back
// to the user-requested output order (canonical -> user), so the driver can
// present the user's output view/tile canonically.
template <typename NodeA, typename NodeB, typename IntCRank, typename Scalar,
          typename ExecSpace, typename HookOp, typename ModesSeq,
          typename PermCSeq, typename Mma>
struct NodeHandle<ContractionTag, NodeA, NodeB, IntCRank, Scalar, ExecSpace,
                  HookOp, ModesSeq, PermCSeq, Mma> {
  using node_tag                     = ContractionTag;
  static constexpr int Rank          = IntCRank::value;
  static constexpr int NumContracted = (NodeA::Rank + NodeB::Rank - Rank) / 2;
  using hook_type                    = HookOp;
  using value_type                   = Scalar;
  using exec_space                   = ExecSpace;
  using node_a_type                  = NodeA;
  using node_b_type                  = NodeB;
  using modes_seq                    = ModesSeq;  // canonical output labels
  using permC_seq                    = PermCSeq;  // canonical -> user output
  using mma_type                     = Mma;

  NodeA                        node_a;
  NodeB                        node_b;
  Kokkos::Array<int, Rank>     shape_;  // canonical output extents
  [[no_unique_address]] HookOp hook_op;
  [[no_unique_address]] Mma    mma;

  KOKKOS_FUNCTION Kokkos::Array<int, Rank> shape() const { return shape_; }
};

// ---------------------------------------------------------------------------
// Contraction node factory
//
// C{out modes} = sum{contracted} A x B, with the output modes given as
// compile-time labels. Contracted modes are inferred as the labels shared by A
// and B; free modes are those in exactly one input. The output is stored in
// canonical (freeA ++ freeB) order; the user's requested order is recorded as a
// canonical->user permutation so the driver can write the result back
// correctly.
// ---------------------------------------------------------------------------

namespace Impl {

template <typename ActualScalar, typename ExecSpace, int32_t... OutModes,
          typename NodeA, typename NodeB, typename HookOp, typename Mma>
auto make_contraction_node_impl(NodeA a, NodeB b, HookOp hook, Mma mma) {
  static_assert(Impl::is_node_handle_v<NodeA> && Impl::is_node_handle_v<NodeB>,
                "contraction operands must be node handles; a multi-output "
                "slice (CombineOutputHandle) is a terminal output, not an "
                "operand");
  static_assert(!Impl::has_node_tag_v<FunctionalTag, NodeA> &&
                    !Impl::has_node_tag_v<FunctionalTag, NodeB>,
                "a functional input has no address, and a contraction reads "
                "its operands as strided memory. Wrap it in make_stage_node "
                "first; the contraction then reads the staged tile");
  static_assert(!Impl::has_node_tag_v<SourceTag, NodeA> &&
                    !Impl::has_node_tag_v<SourceTag, NodeB>,
                "a source node has no address the contraction can read. Wrap "
                "it in make_stage_node first; the contraction then reads the "
                "staged tile");
  static_assert(!std::is_integral_v<typename NodeA::value_type> &&
                    !std::is_integral_v<typename NodeB::value_type>,
                "contraction node: an index slot is read only by gather and "
                "scatter nodes, not as a contraction operand");
  constexpr int Rank = static_cast<int>(sizeof...(OutModes));
  static_assert((NodeA::Rank + NodeB::Rank - Rank) % 2 == 0,
                "Output rank is inconsistent with input ranks");
  static_assert(
      std::same_as<HookOp, NoHook> || HookLike<HookOp, Rank, ActualScalar>,
      "contraction hook must be callable as "
      "op(i_0, ..., i_{Rank-1}, value_type&)");

  using AModes = typename NodeA::modes_seq;
  using BModes = typename NodeB::modes_seq;
  using OutSeq = std::integer_sequence<int32_t, OutModes...>;
  static_assert(
      Impl::valid_contraction<Rank, AModes, BModes, OutSeq>(),
      "each output mode must appear in exactly one input tensor, output modes "
      "must be pairwise distinct, and the output rank must equal the number "
      "of free modes");

  // Canonical output labels (freeA ++ freeB) and the canonical->user map.
  using CanonModes = Impl::canonC_modes_seq_t<Rank, AModes, BModes>;
  using PermC      = Impl::permC_seq_t<Rank, AModes, BModes, OutSeq>;

  // Canonical C is freeA ++ freeB, and permA/permB already locate those axes
  // in each operand: canonical output axis i draws its extent from A axis
  // pA[i] (i < FreeA) or from B axis pB[NC + (i - FreeA)].
  constexpr auto pA    = Impl::permA_v<AModes, BModes>;
  constexpr auto pB    = Impl::permB_v<AModes, BModes>;
  constexpr int  NC    = Impl::num_contracted<AModes, BModes>();
  constexpr int  FreeA = NodeA::Rank - NC;

  const auto a_shape = a.shape();
  const auto b_shape = b.shape();

  // Contracted extents must agree between A and B (A axis pA[FreeA + i] pairs
  // with B axis pB[i] on the same label).
  for (int i = 0; i < NC; ++i)
    assert(a_shape[pA[FreeA + i]] == b_shape[pB[i]] &&
           "contracted mode extents must match between A and B");

  Kokkos::Array<int, Rank> c_shape{};
  for (int i = 0; i < Rank; ++i)
    c_shape[i] = i < FreeA ? a_shape[pA[i]] : b_shape[pB[NC + (i - FreeA)]];

  return NodeHandle<ContractionTag, NodeA, NodeB,
                    std::integral_constant<int, Rank>, ActualScalar, ExecSpace,
                    HookOp, CanonModes, PermC, Mma>{
      std::move(a), std::move(b), c_shape, std::move(hook), std::move(mma)};
}

// Whether make_contraction_node<Out...>(a, b[, hook[, mma]]) is this binary
// GEMM: two node operands whose labels make a valid A x B -> C{Out} (each
// output label on exactly one side, every other label on both), and trailing
// arguments, if any, that are a hook and an MMA rather than more operands.
// Every other call is a general contraction -- GeneralContraction.hpp, whose
// overloads of make_contraction_node carry the complementary constraint (it
// cannot be included here: it includes this header).
template <typename OutSeq, typename A, typename B, typename... Rest>
constexpr bool gemm_call() {
  if constexpr (sizeof...(Rest) > 2 || !is_node_handle_v<A> ||
                !is_node_handle_v<B> || (is_contraction_operand_v<Rest> || ...))
    return false;
  else if constexpr (!has_modes_seq<A>::value || !has_modes_seq<B>::value)
    return false;
  else
    return valid_contraction_v<static_cast<int>(OutSeq::size()),
                               typename A::modes_seq, typename B::modes_seq,
                               OutSeq>;
}
template <typename OutSeq, typename... Args>
inline constexpr bool gemm_call_v = gemm_call<OutSeq, Args...>();

}  // namespace Impl

/**
 * @brief Contracts two operands over the labels they share:
 * `C[Out...] = sum over shared labels of A * B`.
 *
 * The output labels you list are the output's axis order, in the order you
 * write them; the output view you pass to `execute` has its axes in that
 * order. Labels on both operands are summed; a label on one operand must
 * appear in the output. Operands need not list their labels in the same order:
 *
 * @code{.cpp}
 * // a_tile has labels (i, k), b_tile has (k, j): C has axes (j, i).
 * auto product = make_contraction_node<'j', 'i'>(a_tile, b_tile);
 * @endcode
 *
 * @tparam OutModes The output labels, in output axis order.
 * @param[in] a First operand: a staged handle from `LevelGraph::add`.
 * @param[in] b Second operand, same requirement.
 * @param[in] hook Optional function callable as `op(i_0, ..., i_{Rank-1},
 * value&)`; the default does nothing.
 * @param[in] mma Matrix-multiply configuration; leave the default.
 * @return A contraction node to pass to `LevelGraph::add()`. Its output scalar
 * is the value type of `a`, and it runs in `Kokkos::DefaultExecutionSpace`;
 * use the explicit form below to change either.
 * @pre Contracted labels have equal extents on both operands. This is an
 * `assert`, so it is not checked under `NDEBUG`.
 * @par Constraints
 * Every output label appears on exactly one operand, output labels are
 * distinct, and the output rank equals the number of free labels. A call that
 * does not fit (more operands, a structured operand, a label shared with the
 * output) selects the general contraction overloads instead, so the compile
 * error then comes from there. An integer index slot is not an operand.
 * @see make_stage_node(), LevelGraph::add()
 */
template <int32_t... OutModes, typename NodeA, typename NodeB,
          typename HookOp = NoHook, typename Mma = DefaultMma<>>
  requires(Impl::gemm_call_v<std::integer_sequence<int32_t, OutModes...>, NodeA,
                             NodeB, HookOp, Mma>)
auto make_contraction_node(NodeA a, NodeB b, HookOp hook = {}, Mma mma = {}) {
  return Impl::make_contraction_node_impl<
      typename NodeA::value_type, Kokkos::DefaultExecutionSpace, OutModes...>(
      std::move(a), std::move(b), std::move(hook), std::move(mma));
}

/// @brief Like the form above, with the output scalar and execution space
/// given explicitly: `make_contraction_node<double, Space, 'i', 'k'>(a, b)`.
template <typename Scalar, typename ExecSpace = Kokkos::DefaultExecutionSpace,
          int32_t... OutModes, typename NodeA, typename NodeB,
          typename HookOp = NoHook, typename Mma = DefaultMma<>>
  requires(Impl::gemm_call_v<std::integer_sequence<int32_t, OutModes...>, NodeA,
                             NodeB, HookOp, Mma>)
auto make_contraction_node(NodeA a, NodeB b, HookOp hook = {}, Mma mma = {}) {
  return Impl::make_contraction_node_impl<Scalar, ExecSpace, OutModes...>(
      std::move(a), std::move(b), std::move(hook), std::move(mma));
}

// ---------------------------------------------------------------------------
// Combine specialization — P{modes} = fn(A{modes}, B{modes}, ...) (pointwise)
// ---------------------------------------------------------------------------
// A pure per-coordinate combine over N operands: every operand shares the same
// index set (no mode is reduced). ModesSeq holds the output labels, which also
// serve as the canonical order; operands may be presented in any axis order and
// are gathered into this order at the evaluator boundary. fn is applied per
// element with the global output coordinate (hook-style):
// fn(i_0, ..., i_{Rank-1}, v_0, ..., v_{N-1}). There is no separate store hook
// — fn already sees the coordinates and every operand value, so it subsumes any
// per-coordinate transform. The N operand nodes (heterogeneous types) are held
// in a DeviceTuple so the pack survives into device code. fn may return either
// a scalar (NumOut == 1) or a Kokkos::Array<Scalar, M> (NumOut == M): a
// multi-output combine emits M tensors that share these modes in one pass.
template <typename CombineFn, typename IntRank, typename Scalar,
          typename ExecSpace, typename ModesSeq, typename IntNumOut,
          typename... Ops>
struct NodeHandle<CombineTag, CombineFn, IntRank, Scalar, ExecSpace, ModesSeq,
                  IntNumOut, Ops...> {
  using node_tag              = CombineTag;
  static constexpr int Rank   = IntRank::value;
  static constexpr int NumOps = static_cast<int>(sizeof...(Ops));
  static constexpr int NumOut = IntNumOut::value;  // outputs emitted by fn
  using value_type            = Scalar;
  using exec_space            = ExecSpace;
  using combine_type          = CombineFn;
  using modes_seq             = ModesSeq;  // output labels (== canonical order)
  using ops_tuple_t           = DeviceTuple<Ops...>;

  [[no_unique_address]] CombineFn fn;
  ops_tuple_t                     operands;
  Kokkos::Array<int, Rank>        shape_;  // output extents (canonical order)

  KOKKOS_FUNCTION Kokkos::Array<int, Rank> shape() const { return shape_; }
};

// ---------------------------------------------------------------------------
// Combine node factory
//
// P{out modes} = fn(A, B, ...), pointwise, with the output modes given as
// compile-time labels. Every operand must carry exactly the output label set
// (in any order); no mode is reduced. The output is stored in the requested
// output order, which is treated as canonical (operands are gathered into it).
// Public signature is operands-first, combine fn last:
//   make_combine_node<'i','j'>(a, b, ..., fn)
// ---------------------------------------------------------------------------
namespace Impl {

// An operand's shape() gathered into the TargetSeq (output) axis order, so
// operand extents can be compared mode-for-mode whatever each operand's own
// axis order is.
template <typename TargetSeq, typename Op>
Kokkos::Array<int, TargetSeq::size()> gathered_shape(const Op& op) {
  constexpr int  Rank = static_cast<int>(TargetSeq::size());
  constexpr auto perm = compute_label_perm<TargetSeq, typename Op::modes_seq>();
  const auto     s    = op.shape();
  Kokkos::Array<int, TargetSeq::size()> out{};
  for (int i = 0; i < Rank; ++i) out[i] = s[perm[i]];
  return out;
}

template <typename ActualScalar, typename ExecSpace, int32_t... OutModes,
          typename CombineFn, typename... Ops>
auto make_combine_node_impl(CombineFn fn, Ops... ops) {
  constexpr int Rank = static_cast<int>(sizeof...(OutModes));
  constexpr int N    = static_cast<int>(sizeof...(Ops));
  static_assert(N >= 1, "combine node needs at least one operand");
  static_assert((Impl::is_node_handle_v<Ops> && ...),
                "combine operands must be node handles; a multi-output slice "
                "(CombineOutputHandle) is a terminal output, not an operand");
  static_assert((!Impl::has_node_tag_v<FunctionalTag, Ops> && ...),
                "a functional input has no address, and a combine reads its "
                "operands as strided memory. Wrap it in make_stage_node "
                "first; the combine then reads the staged tile");
  static_assert((!Impl::has_node_tag_v<SourceTag, Ops> && ...),
                "a source node has no address the combine can read. Wrap it "
                "in make_stage_node first; the combine then reads the staged "
                "tile");
  static_assert((!std::is_integral_v<typename Ops::value_type> && ...),
                "combine node: an index slot is read only by gather and "
                "scatter nodes, not as a combine operand");
  static_assert(((static_cast<int>(Ops::Rank) == Rank) && ...),
                "combine node: every operand and the output must have equal "
                "rank");

  using OutSeq = std::integer_sequence<int32_t, OutModes...>;
  static_assert(Impl::all_distinct(Impl::seq_to_array(OutSeq{})),
                "combine node: output labels must be pairwise distinct");
  static_assert(
      (Impl::same_label_set<typename Ops::modes_seq, OutSeq>() && ...),
      "combine node: each operand's label set must equal the output label set "
      "(a pointwise op reduces no mode)");
  static_assert(CombineLike<CombineFn, Rank, N, ActualScalar>,
                "combine fn must be const-callable as "
                "fn(i_0, ..., i_{Rank-1}, v_0, ..., v_{N-1}) -> value_type "
                "(the evaluator invokes it through a const kernel capture)");

  // Number of outputs, deduced from fn's return type: a scalar gives one
  // output, a Kokkos::Array<U, M> gives M. The element type must be the operand
  // scalar (homogeneous outputs sharing these modes).
  using Ret            = combine_ret_t<CombineFn, Rank, N, ActualScalar>;
  using OutInfo        = fn_result_arity<Ret>;
  constexpr int NumOut = OutInfo::num;
  static_assert(NumOut == 0 ||
                    std::is_convertible_v<typename OutInfo::elem, ActualScalar>,
                "combine fn output element type must be convertible to the "
                "operand scalar (multi-output combine is homogeneous). A "
                "void-returning fn is a SINK: it emits no output and writes to "
                "global itself");

  // Operand 0 fixes the output extents (its axes gathered into output order);
  // every operand must agree on every mode extent.
  const std::array<Kokkos::Array<int, Rank>, N> op_shapes{
      Impl::gathered_shape<OutSeq>(ops)...};
  const Kokkos::Array<int, Rank> shape = op_shapes[0];
  for (int k = 1; k < N; ++k)
    for (int i = 0; i < Rank; ++i)
      assert(op_shapes[k][i] == shape[i] &&
             "combine node: operand extents must match on every mode");

  return NodeHandle<CombineTag, CombineFn, std::integral_constant<int, Rank>,
                    ActualScalar, ExecSpace, OutSeq,
                    std::integral_constant<int, NumOut>, Ops...>{
      std::move(fn), DeviceTuple<Ops...>(ops...), shape};
}

// Split the operands-first / fn-last argument list: the last argument is the
// combine fn, the leading ones are the operands. Runs on the host, so std::get
// is fine here.
template <typename ActualScalar, typename ExecSpace, int32_t... OutModes,
          typename Tuple, std::size_t... Is>
auto combine_from_args(Tuple args, std::index_sequence<Is...>) {
  return make_combine_node_impl<ActualScalar, ExecSpace, OutModes...>(
      std::get<sizeof...(Is)>(std::move(args)),  // fn (last)
      std::get<Is>(std::move(args))...);         // operands (leading)
}

}  // namespace Impl

/**
 * @brief Applies your function at every point of the output, reading one value
 * from each operand.
 *
 * `fn` is called as `fn(i_0, ..., i_{Rank-1}, v_0, ..., v_{N-1})`: the global
 * coordinates in the order of `OutModes`, then one value per operand in the
 * order you passed them. Operands may store their labels in any order. See the
 * how-to guide `howto/write-device-callables` for what `fn` may return and for
 * the operand rules.
 *
 * @tparam OutModes Output labels, in output axis order.
 * @param[in] args The operand node handles, then `fn` last.
 * @return A node whose scalar is the first operand's `value_type`. Use the
 * overload with an explicit `Scalar` to choose another.
 * @pre Operand extents agree on every label. This is an `assert`, so it is not
 * checked under `NDEBUG`.
 * @par Constraints
 * Static assertions reject: a functional-input operand (wrap it in
 * make_stage_node() first), an integer index slot, an operand whose label set
 * differs from `OutModes`, and an `fn` that is not callable on a `const` object
 * with this argument list.
 */
template <int32_t... OutModes, typename... Args>
auto make_combine_node(Args... args) {
  constexpr std::size_t N = sizeof...(Args);
  static_assert(
      N >= 2, "make_combine_node needs at least one operand and a combine fn");
  using FirstOp = std::tuple_element_t<0, std::tuple<Args...>>;
  return Impl::combine_from_args<typename FirstOp::value_type,
                                 Kokkos::DefaultExecutionSpace, OutModes...>(
      std::tuple<Args...>(std::move(args)...),
      std::make_index_sequence<N - 1>{});
}

// Explicit scalar (and execution-space) override:
//   make_combine_node<double, Kokkos::DefaultExecutionSpace, 'i','j'>(a, b, fn)
template <typename Scalar, typename ExecSpace = Kokkos::DefaultExecutionSpace,
          int32_t... OutModes, typename... Args>
auto make_combine_node(Args... args) {
  constexpr std::size_t N = sizeof...(Args);
  static_assert(
      N >= 2, "make_combine_node needs at least one operand and a combine fn");
  return Impl::combine_from_args<Scalar, ExecSpace, OutModes...>(
      std::tuple<Args...>(std::move(args)...),
      std::make_index_sequence<N - 1>{});
}

namespace Impl {

template <typename D, typename = void>
struct atomic_target : std::false_type {};
template <typename D>
struct atomic_target<D, std::void_t<decltype(std::declval<const D&>()(0))>>
    : std::bool_constant<
          std::is_lvalue_reference_v<decltype(std::declval<const D&>()(0))> &&
          !std::is_const_v<
              std::remove_reference_t<decltype(std::declval<const D&>()(0))>>> {
};

template <typename D>
constexpr bool atomic_target_check() {
  if constexpr (Kokkos::is_view_v<D>)
    return D::rank == 1 && !std::is_const_v<typename D::value_type>;
  else
    return atomic_target<D>::value;
}
template <typename D>
inline constexpr bool atomic_target_v = atomic_target_check<D>();

template <typename Dst>
using atomic_elem_t =
    std::remove_reference_t<decltype(std::declval<const Dst&>()(0))>;

template <typename Dst, typename V>
KOKKOS_FORCEINLINE_FUNCTION void scatter_add_at(const Dst& dst, int ig, V v) {
  Kokkos::atomic_add(&dst(ig), static_cast<atomic_elem_t<Dst>>(v));
}

template <typename IdxView, typename Dst>
struct ScatterAddFn {
  IdxView idx;
  Dst     dst;

  template <typename... A>
  KOKKOS_FUNCTION void operator()(A... a) const {
    call(std::make_index_sequence<sizeof...(A) - 1>{}, DeviceTuple<A...>(a...));
  }

 private:
  template <std::size_t... Is, typename T>
  KOKKOS_FUNCTION void call(std::index_sequence<Is...>, const T& t) const {
    scatter_add_at(dst, static_cast<int>(idx(t.template get<Is>()...)),
                   t.template get<sizeof...(Is)>());
  }
};

template <typename IdxSlot, typename Dst>
struct ScatterAddSlotFn {
  using idx_type = IdxSlot;
  using dst_type = Dst;
  IdxSlot idx;
  Dst     dst;
};

template <typename SlotView, std::size_t R, typename Dst>
struct ScatterAddBoundFn {
  SlotView              slot;
  Kokkos::Array<int, R> origin;
  Dst                   dst;

  template <typename... A>
  KOKKOS_FUNCTION void operator()(A... a) const {
    call(std::make_index_sequence<sizeof...(A) - 1>{}, DeviceTuple<A...>(a...));
  }

 private:
  template <std::size_t... Is, typename T>
  KOKKOS_FUNCTION void call(std::index_sequence<Is...>, const T& t) const {
    scatter_add_at(
        dst,
        static_cast<int>(
            slot((static_cast<int>(t.template get<Is>()) - origin[Is])...)),
        t.template get<sizeof...(Is)>());
  }
};

template <typename Frag, typename Dst>
struct ScatterAddFragFn {
  Frag idx;
  Dst  dst;

  template <typename V>
  KOKKOS_FUNCTION void add(int v, V val) const {
    scatter_add_at(dst, static_cast<int>(idx(v)), val);
  }
};

template <typename Fn>
inline constexpr bool is_scatter_slot_fn_v = false;
template <typename I, typename D>
inline constexpr bool is_scatter_slot_fn_v<ScatterAddSlotFn<I, D>> = true;

template <typename Fn>
inline constexpr bool is_scatter_frag_fn_v = false;
template <typename F, typename D>
inline constexpr bool is_scatter_frag_fn_v<ScatterAddFragFn<F, D>> = true;

template <typename Fn>
constexpr int combine_idx_slot() {
  if constexpr (is_scatter_slot_fn_v<Fn>)
    return static_cast<int>(Fn::idx_type::SlotIdx);
  else
    return -1;
}

template <typename NewFn, typename Fn, typename IntRank, typename S,
          typename ES, typename ModesSeq, typename IntNumOut, typename... Ops>
KOKKOS_FUNCTION auto rebind_combine_fn(
    const NodeHandle<CombineTag, Fn, IntRank, S, ES, ModesSeq, IntNumOut,
                     Ops...>& n,
    NewFn                     fn) {
  return NodeHandle<CombineTag, NewFn, IntRank, S, ES, ModesSeq, IntNumOut,
                    Ops...>{std::move(fn), n.operands, n.shape_};
}

// rebind_combine_fn that also keeps only operands Ks. The new fn takes over
// the dropped operands itself (a team register node read at the coordinate),
// so the evaluator gathers -- and counts -- just the ones still in memory.
template <typename NewFn, typename Fn, typename IntRank, typename S,
          typename ES, typename ModesSeq, typename IntNumOut, typename... Ops,
          std::size_t... Ks>
KOKKOS_FUNCTION auto rebind_combine_fn_ops(
    const NodeHandle<CombineTag, Fn, IntRank, S, ES, ModesSeq, IntNumOut,
                     Ops...>& n,
    NewFn                     fn, std::index_sequence<Ks...>) {
  using OpsT = DeviceTuple<Ops...>;
  return NodeHandle<CombineTag, NewFn, IntRank, S, ES, ModesSeq, IntNumOut,
                    tuple_element_t<Ks, OpsT>...>{
      std::move(fn),
      DeviceTuple<tuple_element_t<Ks, OpsT>...>(
          n.operands.template get<Ks>()...),
      n.shape_};
}

}  // namespace Impl

/**
 * @brief Adds local values into a global array at positions given by an index
 * table.
 *
 * For every local coordinate `(i...)`, the contribution `val(i...)` is added to
 * `dst(idx(i...))`. Several contributions with the same index accumulate, even
 * across teams. Each addition is an atomic add on the destination element
 * type, after converting the contribution to that type.
 *
 * The destination is never cleared. Existing values are kept and added to, and
 * running the graph again adds again, so zero the destination before a fresh
 * sum. Atomic updates do not fix the order of floating-point additions, so
 * results may differ in the last bits between runs.
 *
 * A scatter produces no value. A level containing only scatters makes
 * `add(...)` return just the new graph, and you run it with no output views.
 *
 * @tparam Modes Distinct labels for the index table's axes, in axis order.
 * @tparam Idx Integer Kokkos view, or an integer slot from make_index_node().
 * @tparam Dst Writable rank-one Kokkos view, or an object whose `const` call
 * operator takes one integer and returns a non-`const` lvalue reference
 * suitable for `Kokkos::atomic_add`.
 * @tparam Val Node of non-integral values carrying the same label set as the
 * scatter. Its axis order may differ from `Modes`.
 * @param[in] idx Index view or slot handle, copied by value.
 * @param[in,out] dst Global destination or accessor, copied by value. Its
 * elements are updated. To target a column of a rank-two field, pass a rank-one
 * subview or an accessor.
 * @param[in] val Local contributions to add.
 * @return A sink node with no outputs, holding its inputs by value. Ownership
 * follows their copy semantics; unmanaged storage remains borrowed.
 * @pre Indices fit in `int` and are valid for `dst`. Index and value extents
 * agree per label. All storage is accessible from the execution space and stays
 * valid until execution completes.
 * @par Constraints
 * Static assertions check integral indices, index rank or exact slot labels,
 * the value's label set and non-integral type, and destination writability.
 * Slot producers must be in earlier levels. On the Team path the slot must live
 * in memory, not in registers.
 * @note Accessors must be `const`-callable and device-callable. No index range
 * check and no index/value extent comparison is performed. Execution does not
 * fence: call `Kokkos::fence()` before reading `dst` on the host, clearing it
 * or releasing its storage.
 * @par Example
 * @code{.cpp}
 * // node_sums(local_to_global(e, p)) += doubled(e, p)
 * Kokkos::deep_copy(node_sums, 0.0f);  // scatter never clears
 * auto done = with_math.add(
 *     make_scatter_add_node<'e', 'p'>(map_slot, node_sums, doubled));
 * done.outputs().execute(TeamPolicyTag<Space>{});
 * Kokkos::fence();
 * @endcode
 * Here `doubled` is a floating-point value node with labels `'e'` and `'p'`.
 * See the how-to guide `howto/indirect-access` for a complete program.
 * @see make_index_node(), make_gather_node()
 */
template <int32_t... Modes, typename Idx, typename Dst, typename Val>
auto make_scatter_add_node(Idx idx, Dst dst, Val val) {
  using ModesSeq     = std::integer_sequence<int32_t, Modes...>;
  constexpr int Rank = static_cast<int>(sizeof...(Modes));
  static_assert(Impl::atomic_target_v<Dst>,
                "scatter node: the destination must give an assignable "
                "element, dst(int) -> T&");
  static_assert(Impl::is_node_handle_v<Val> &&
                    !std::is_integral_v<typename Val::value_type>,
                "scatter node: the value must be a value node, not an index");
  static_assert(!Impl::has_node_tag_v<SourceTag, Val>,
                "a source node has no address the scatter can read. Wrap it "
                "in make_stage_node first; the scatter then reads the staged "
                "tile");
  if constexpr (Impl::has_node_tag_v<SlotTag, Idx>) {
    static_assert(std::is_integral_v<typename Idx::value_type>,
                  "scatter node: the index must be an index node's handle or "
                  "an integer view");
    static_assert(std::is_same_v<typename Idx::modes_seq, ModesSeq>,
                  "scatter node: an index handle must be read with the "
                  "scatter's labels, in the same order");
    static_assert(static_cast<int>(Val::Rank) == Rank &&
                      Impl::same_label_set<typename Val::modes_seq, ModesSeq>(),
                  "scatter node: the value must carry the scatter's labels");
    using Fn = Impl::ScatterAddSlotFn<Idx, Dst>;
    return NodeHandle<CombineTag, Fn, std::integral_constant<int, Rank>,
                      typename Val::value_type, Kokkos::DefaultExecutionSpace,
                      ModesSeq, std::integral_constant<int, 0>, Val>{
        Fn{std::move(idx), std::move(dst)}, DeviceTuple<Val>(val),
        Impl::gathered_shape<ModesSeq>(val)};
  } else {
    static_assert(
        Kokkos::is_view_v<Idx> && std::is_integral_v<typename Idx::value_type>,
        "scatter node: the index must be an index node's handle or "
        "an integer view");
    static_assert(static_cast<int>(Idx::rank) == Rank,
                  "scatter node: one label per index view axis");
    return make_combine_node<Modes...>(
        std::move(val),
        Impl::ScatterAddFn<Idx, Dst>{std::move(idx), std::move(dst)});
  }
}

}  // namespace TensorOperations
