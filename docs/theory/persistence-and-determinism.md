# Determinism, Persistence, and `KODAT-SPEC-001`

**Result:** Initial conditions are bit-identical across arbitrary MPI decompositions via stateless Philox4x32-10 (`CounterRNG`), and simulations achieve bit-exact restart and branching via canonical C-order field export and `kodat`'s transactional HDF5 commit protocol.

## 1. Decomposition-Independent Randomness (`CounterRNG.h`, `Gaussian.h`)

Stateful PRNGs (e.g., Mersenne Twister) depend on loop traversal order and rank count, breaking reproducibility across CPU/GPU and MPI decompositions. `kosmic-core` implements **Philox4x32-10** (Salmon et al. 2011) as a `constexpr`, device-callable counter-based RNG:

$$
R = \mathrm{Philox4x32\text{-}10}\big(\text{key} = \text{seed}, \; \text{counter} = (\text{globalIndex}_{\text{lo}}, \text{globalIndex}_{\text{hi}}, \text{stream}, \text{drawBlock})\big).
$$

- **Uniform conversion:** `uniformDouble` extracts 53 bits from two 32-bit words multiplied by $2^{-53}$, yielding bit-identical IEEE-754 values in $[0, 1)$ across platforms.
- **Gaussian sampling:** `normalPair` and `standardNormal` apply an explicit Box–Muller transform with $u_1 = 1 - U(2p) \in (0, 1]$ (avoiding $\ln 0$) and $u_2 = U(2p+1) \in [0, 1)$, never delegating to `std::normal_distribution`.
- **Stream isolation:** `streamId(name)` hashes field names via 32-bit FNV-1a; callers should use distinct streams when mixing uniform and Gaussian draws.

## 2. Canonical Field Export Layout

Every rank exports only its **owned** physical block (`FieldExport.h`) in C-order (axis 0 fastest):

| Placement | Exported Shape | Notes |
| :--- | :--- | :--- |
| `SITE`, `CELL` | `(extents[D-1], ..., extents[0])` | Invalid padded slots export as zero; ghosts never exported |
| `LINK` | `(extents[D-1], ..., extents[0], D)` | Link axis fastest |
| `HOMOGENEOUS` | `(1,)` | Written from rank 0; imported onto all ranks |

Import scatters owned values back into local storage without disturbing ghosts or padded slots; ghosts are rebuilt on demand by the next synchronization.

## 3. `KODAT-SPEC-001` HDF5 Container & Transactional Commits

`kodat` persists experiments, simulations, stages, snapshots, checkpoints, and lineage inside a self-describing HDF5 hierarchy:

```text
/                                    (attrs: kodat/schema_version="1.0", kodat/format="kodat-hdf5")
└── experiments/<exp_id>/
    ├── metadata/                    (open MetadataTree as HDF5 attributes)
    └── simulations/<sim_id>/
        ├── metadata/                (kosmic.core/*, kosmic.cli/*, user/*)
        ├── lineage/                 (parent_experiment, parent_simulation, parent_checkpoint, branch_step)
        └── stages/<idx>_<name>/
            ├── snapshots/step_<06d>/
            │   ├── metadata/
            │   └── fields/<sector>/<field>   (chunked, gzip, Fletcher32)
            └── checkpoints/
                ├── .staging/<ckpt_id>/       (uncommitted; invisible to readers)
                ├── committed/<ckpt_id>/      (atomically published)
                │   ├── metadata/
                │   ├── fields/<sector>/<field>
                │   └── strategies/<name>     (opaque uint8 + kodat/state_version)
                └── index
```

### Transactional Commit Protocol
1. Create `checkpoints/.staging/<ckpt_id>` with `kodat/committed = false`.
2. Write `MetadataTree`, all field datasets (chunked + deflate + Fletcher32 checksum), and all `PersistentStrategy` byte blobs.
3. Validate `record_version`, shapes, and flush the HDF5 file (`H5Fflush`).
4. Mark `kodat/committed = true`, atomically move `.staging/<ckpt_id>` $\to$ `committed/<ckpt_id>` (`H5Lmove`), update `checkpoints/index`, and flush.
5. Readers enumerate **only** `checkpoints/committed/` where `kodat/committed == true`. Crashed partial writes in `.staging/` can be reclaimed via `kodat` `gc_uncommitted()` or `kosmic inspect --gc`.

### Restart Validation & Bit-Exactness
`serialization::restoreInto` validates `record_version`, `DecompositionMetadata` (global extents, bounds, periodicity, process grid, rank coordinate—deliberately ignoring ghost width since ghosts are not persisted), and the sector list **before** mutating `config`. Combined with `Simulator::resumeFrom<K>`, restarting from a committed checkpoint reproduces an uninterrupted run bit-for-bit.
