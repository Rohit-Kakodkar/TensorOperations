# Graphs and nodes

For a worked contraction, see {doc}`../../howto/contract-with-a-level-graph`.
For a worked gather and scatter, with the caller obligations, see
{doc}`../../howto/indirect-access`. For when one `execute` is not enough, see
{doc}`../../explanation/level-graphs`.

## Building and launching a graph

```{doxygenfunction} TensorOperations::make_level_graph
```

```{doxygenstruct} TensorOperations::LevelGraph
:members: add, outputs
```

```{doxygenstruct} TensorOperations::LevelOutputs
:members: team_size, execute
```

Staging and contraction nodes are in {doc}`contraction`.

## Indirect access

```{doxygenfunction} TensorOperations::make_index_node(T view, TV tv = {})
```

```{doxygenfunction} TensorOperations::make_gather_node
```

```{doxygenfunction} TensorOperations::make_scatter_add_node
```

## Sources on the CuTe backend

A source is an object with a `to_cute()` member that returns a CuTe tensor and
its valid box, such as a SPECFEM++ `layout::View`. Use one when the data is not
a `TensorLike` view, for example storage in tiles of four elements. A source
needs the CuTe backend. Include the header that declares its `to_cute()` before
the TensorOperations factories, and execute with `CutePolicyTag`.

Three factories take a source directly:

```cpp
// u, jacobian and iglob are sources over (e, k, j, i).
auto [g1, s] = g0.add(make_stage_node(make_source_node<'e', 'k', 'j', 'i'>(u)));
auto [g2, idx, jac] = g1.add(
    make_index_node<'e', 'k', 'j', 'i'>(iglob, PointTV{}),
    make_register_node<'e', 'k', 'j', 'i'>(jacobian, PointTV{}));
```

Labels name the source's top-level modes in order. Stage a source before a
contraction or combine reads it; register and index nodes are stages already.

The default thread layout (`DefaultTV`) walks the tile in the source's memory
order, with modes sorted by the stride of their first leaf. If any mode's first
stride is a runtime value, pass an explicit thread-value layout instead. The
checks a source must pass are in {doc}`../checks-and-guards`.

The source must satisfy `CuteSource`, which `Concept.hpp` defines in builds
with `TENSOR_OPS_ENABLE_CUTE`. The full contract of `make_source_node` is in
its comment in `NodeHandle.hpp`.

```{doxygenfunction} TensorOperations::make_index_node(Src src, TV tv = {})
```

## Pointwise combine

`make_combine_node<'e', 'p'>(a, b, fn)` takes the scalar from the first operand.
`make_combine_node<double, Space, 'e', 'p'>(a, b, fn)` sets the scalar and
execution space. The Doxygen comment is on the first form in `NodeHandle.hpp`.
To write the function it calls, see
{doc}`../../howto/write-device-callables`.
