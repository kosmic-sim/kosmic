# Type-Driven Architecture

**Result:** Every structural invariant of a Kosmic simulation—field identity, lattice placement, index space, canonical conjugacy, stencil footprint, Hamiltonian separability, and inter-stage type chaining—is enforced at compile time via C++20 concepts and non-type template parameters, with zero per-site runtime overhead.

## 1. Structural Identity via `FixedString`

In naive C++ lattice codes, two real scalar fields $\phi(x)$ and $\chi(x)$ share the same C++ type (`Field<SITE, double>`), making type-indexed lookups ambiguous and forcing string-keyed hash maps inside inner loops.

`kosmic-core` solves this using `kosmic::core::utils::FixedString<N>`, a C++20 structural type usable as a non-type template parameter (NTTP):

```cpp
template <utils::FixedString Name, LatticePlacement Placement, typename ValueType>
struct Field {
  using valueType = ValueType;
  static constexpr LatticePlacement placement = Placement;
  static constexpr std::string_view name = Name.view();
};
```

Because `"phi"` and `"chi"` become part of the type identity:
- `Field<"phi", SITE, double>` and `Field<"chi", SITE, double>` are distinct types.
- `FieldSet<Fields...>` enforces pairwise distinctness at compile time via `consteval` `utils::allDistinct(...)`.
- `FieldConfiguration<L, B, Sectors...>` enforces unique sector names at compile time and resolves `config.field<S, F>()` to a direct `std::get` tuple access—$O(1)$ at compile time, zero runtime dispatch.

## 2. Strongly Typed Index Spaces

A major source of silent corruption in distributed lattice simulations is passing a global index into rank-local storage, or indexing a link field $A_i(x)$ with a site offset. `kosmic-core` eliminates this entire bug class by indexing storage with:

```cpp
template <IndexSpace Space, LatticePlacement Placement>
struct Index {
  std::size_t value = 0;
  constexpr explicit Index(std::size_t v) : value(v) {}
};
```

This defines 8 mutually incompatible index types: `GlobalSite`, `GlobalLink`, `GlobalCell`, `Index<GLOBAL, HOMOGENEOUS>`, and their `LOCAL` counterparts. Crossing between global and local index spaces is only possible through explicit `LocalLattice::toGlobal` and `LocalLattice::toLocal` maps.

## 3. Graded Concept Hierarchy

Rather than virtual base classes (which inhibit inlining and cannot run on CUDA/HIP devices), `kosmic-core` organizes abstractions into **graded C++20 concepts**:

| Concept Layer | Minimal Concept | Refined Concepts | What Compile-Time Checking Prevents |
| :--- | :--- | :--- | :--- |
| **Strategy** | `Strategy<S>` | `Mapping`, `InPlace`, `Configurable`, `PersistentStrategy` | Aliasing bugs in `Pipeline` composition; missing checkpoint hooks |
| **Geometry** | `SpacetimeGeometry<G>` | `MetricGeometry<G>` | Mixing `Position<D>` and `Displacement<D>` |
| **Lattice** | `Lattice<L>` | `StructuredLattice<L>`, `StorageLattice<L>`, `OwnershipLattice<L>`, `HierarchicalLattice<L>` | Running stencil operators on unstructured lattices; reducing over unowned ghosts |
| **Law** | `DynamicalLaw<L>` | `RateLaw`, `SeparableHamiltonianLaw`, `EnergyMomentumProvider`, `ConstraintProvider` | Applying symplectic leapfrog to non-separable dissipative/fluid laws |
| **Backend** | `Backend<E, M, D>` | `HostCopyableBuffer<H, T>` | Launching device kernels on inaccessible host buffers; host-reading GPU memory without transfer |
| **Stage & Sim** | `Evolver`, `StageLimit`, `Recorder` | `CheckpointRecorder`, `Transition` | Running `CHECKPOINT_AND_WARN` without a checkpoint-capable recorder; mismatched stage transition types |

## 4. Compile-Time Failure as Specification

In `kosmic-core`, negative invariants are verified by dedicated **compile-fail tests** (`tests/core/**/compile_fail/*.cc`) registered in CTest with `WILL_FAIL TRUE`. Examples include:
- `DuplicateFieldNames.cc` and `DuplicateSectorNames.cc`
- `FieldNotInSector.cc`
- `NestedGlobalFootprint.cc` (rejecting `Global<Global<Star<1>>>`)
- `SelfConsistentWithoutHostRead.cc`
- `MismatchedTransitionTypes.cc` and `RecorderTupleSizeMismatch.cc`
- `MismatchedStage0Config.cc`

## 5. Strategy Algebra and the `Pipeline` Aliasing Resolution

Every transformation in Kosmic—discretization, initialization, evolution, regridding, and stage transitions—models a `Strategy` $S : X \to Y$. Because `FieldConfiguration` aggregates lightweight reference-counted storage handles (`Buffer`), copying a configuration is $O(1)$ and **half-aliased**: field buffers are shared, while `Clock` and `parameters` are copied by value.

If a `Pipeline<S_1, \dots, S_n>` exposed `output apply(Context&, const input&)` while containing an `InPlace` step, it would silently mutate the caller's field buffers through a `const` reference while discarding clock updates. `Kosmic/Strategy/Compose.h` resolves this at compile time via concept-constrained overloads:
- **All steps are `Mapping`** (or `First` is a `Mapping` with `input != output`): exposes `output apply(Context&, const input&)`.
- **Any step is `InPlace` and `input == output`**: exposes only `void apply(Context&, input&)`.
- **`First` is `InPlace` and `input != output`**: exposes `output apply(Context&, input&)`.

Thus the C++ signature always reflects true mutation semantics.
