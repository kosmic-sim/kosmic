# Module Reference (15 Core Modules)

The modules are listed in topological dependency order (as declared in `src/core/CMakeLists.txt`).

| # | Module & CMake Target | Dependencies | Key Headers & Responsibilities |
| :-: | :--- | :--- | :--- |
| 1 | `utils` (`Kosmic::Utils`) | *(none)* | `FixedString.h` (NTTP identity + `allDistinct`), `Portability.h` (`KOSMIC_FUNCTION`, `KOSMIC_LAMBDA`), `Math.h`, `Range.h`, `CheckedArithmetic.h`, `CounterRNG.h` (Philox4x32-10), `Gaussian.h` (Box–Muller) |
| 2 | `strategy` (`Kosmic::Strategy`) | `Utils` | `Strategy.h` (`Strategy`, `Mapping`, `InPlace`, `Configurable`, `PersistentStrategy`), `Compose.h` (`Pipeline`, `Compose`), `Sequence.h` (`Identity`, `Sequence`) |
| 3 | `spacetime` (`Kosmic::Spacetime`) | `Utils` | `Spacetime.h` (`MetricSignature`, `Spacetime<D, Sig>`), `Geometry.h` (`Position`, `Displacement`, `CoordinateDomain`, `EuclideanGeometry`, `SpacetimeGeometry`, `MetricGeometry`) |
| 4 | `lattice` (`Kosmic::Lattice`) | `Spacetime`, `Strategy`, `Utils` | `Placement.h`, `Index.h`, `Lattice.h`, `Discretizer.h`, `UniformLattice.h`, `UniformDiscretizer.h`, `Decomposition.h`, `LocalLattice.h`, `StorageLattice.h` |
| 5 | `theory` (`Kosmic::Theory`) | `Utils`, `Lattice` | `Field.h` (`Field`, `FieldSet`), `Conjugate.h` (`Conjugate`, `ConjugateSet`), `Sector.h` (`NoParameters`, `Sector`) |
| 6 | `law` (`Kosmic::Law`) | `Theory`, `Lattice`, `Utils` | `DynamicalLaw.h` (`Point`, `Star`, `Box`, `Global`, `Reads`, `Accumulates*`, `LawSum`), `RateLaw.h`, `SeparableHamiltonianLaw.h`, `LawCapabilities.h`, `BackgroundLaw.h` |
| 7 | `execution` (`Kosmic::Execution`) | `Utils` | `Backend.h` (`StorageHandle`, `HostCopyableBuffer`, `ExecutionPolicy`, `MemoryPolicy`, `DistributionPolicy`, `Accessible`, `Backend`), `Serial.h` (`HostBuffer`, `SerialBackend`) |
| 8 | `configuration` (`Kosmic::Configuration`) | `Theory`, `Law`, `Lattice`, `Execution` | `Clock.h`, `FieldStorage.h`, `SectorStorage.h`, `FieldConfiguration.h`, `Traversal.h`, `WriteTargets.h`, `ConfigurationAlgebra.h` |
| 9 | `serialization` (`Kosmic::Serialization`) | `Configuration`, `Lattice`, `Theory`, `Strategy` | `Serializable.h`, `MetadataTree.h`, `ConfigurationVisit.h`, `FieldExport.h`, `CheckpointPayload.h`, `Restore.h` |
| 10 | `operators` (`Kosmic::Operators`) | `Lattice`, `Law`, `Utils` | `StencilGeometry.h`, `FiniteDifference.h` (`ForwardDifference`, `BackwardDifference`, `CentralDifference`, `Laplacian2`, `Laplacian4`, `ForwardGradientSquared`) |
| 11 | `context` (`Kosmic::Context`) | `Configuration`, `Law`, `Lattice`, `Execution` | `BoundaryCondition.h`, `GhostFill.h`, `SingleProcessContext.h` (`SerialContext`) |
| 12 | `evolution` (`Kosmic::Evolution`) | `Law`, `Configuration`, `Strategy` | `Evolver.h`, `SplittingEvolver.h` (`Leapfrog`, `Yoshida4`), `RungeKuttaEvolver.h` (`ClassicRK4`, `SSPRK3`, `Heun2`, `CarpenterKennedyRK45`) |
| 13 | `stage` (`Kosmic::Stage`) | `Utils`, `Strategy`, `Configuration`, `Evolution` | `Constraint.h`, `StageLimit.h`, `TimeStepController.h`, `Recorder.h`, `Logger.h`, `LatticeStrategy.h`, `Stage.h` (`StageSpec`, `StageExecutor`) |
| 14 | `simulation` (`Kosmic::Simulation`) | `Lattice`, `Stage`, `Strategy` | `Transition.h` (`PassThrough`), `SimulationSpec.h`, `Simulator.h` (`run`, `resumeFrom<K>`) |
| 15 | `setup` (`Kosmic::Setup`) | `Simulation`, `Configuration`, `Lattice`, `Stage` | `Initializer.h` (`InitialClock`), `SimulationSetup.h` (`requiredGhostWidth`, `SetupRequest`, `allocate`, `initialize`) |

## Module Dependency DAG

```{mermaid}
graph TD
    Utils --> Strategy
    Utils --> Spacetime
    Utils --> Execution
    Spacetime --> Lattice
    Strategy --> Lattice
    Lattice --> Theory
    Theory --> Law
    Theory --> Configuration
    Law --> Configuration
    Lattice --> Configuration
    Execution --> Configuration
    Configuration --> Serialization
    Strategy --> Serialization
    Lattice --> Operators
    Law --> Operators
    Configuration --> Context
    Law --> Context
    Configuration --> Evolution
    Law --> Evolution
    Evolution --> Stage
    Configuration --> Stage
    Stage --> Simulation
    Simulation --> Setup
    Configuration --> Setup
```
