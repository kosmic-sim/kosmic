# The `kosmic-core` $\leftrightarrow$ `kodat` Serialization Seam

To keep `kosmic-core` completely free of HDF5 while enabling full C++20 checkpointing and Python post-hoc analysis, persistence is split cleanly across the repository boundary:

| Layer | Repository | Responsibility |
| :--- | :--- | :--- |
| **Buffer I/O Capability** | `kosmic-core` (`Execution`) | `HostCopyableBuffer<H, T>`: synchronous `copyToHost` / `copyFromHost` |
| **Canonical Export & Restore** | `kosmic-core` (`Serialization`) | `Serializable<T>`, `MetadataTree`, `FieldExport` (C-order gather/scatter), `captureRecord`, `restoreInto` |
| **Schema & HDF5 Engine** | `kodat` (`cpp/schema`, `cpp/hdf5`) | `KodatFile` (chunking, deflate, Fletcher32, atomic `.staging/` $\to$ `committed/` commits) |
| **Adapter** | `kodat` (`cpp/adapters/kosmic`) | `KosmicBridge.h`, `KodatRecorder<D>` (satisfies `Recorder` + `CheckpointRecorder`), `restoreCheckpoint` |
| **Python Reader & Gateway** | `kodat` (`python/kodat`) | Pure-Python `h5py` reader/writer + `KodatGateway` for `kosmic-python` `@measurement` pipelines |

## Open `MetadataTree`

Neither `kosmic-core` nor `kodat` prescribes a rigid metadata schema. Both use an open map of `/`-separated namespaced key paths (`[A-Za-z0-9._-]+`) to scalars (`bool`, `int64`, `double`, `string`) or 1D scalar arrays:
- `kosmic.core/*` — reserved for clock, stage position, decomposition metadata, sector list, and sector parameters.
- `kosmic.cli/*` — provenance injected by `kosmic-tools` (`project`, `author`, `git_commit`, `manifest_sha256`).
- `kodat/*` — reserved for container structure (`schema_version`, `format`, `committed`, `state_version`).
- `user/*` — arbitrary researcher annotations.
