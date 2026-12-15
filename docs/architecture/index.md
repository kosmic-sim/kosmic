# Software Architecture (`kosmic-core`)

`kosmic-core` is a header-only C++20 library organized into **15 layered CMake `INTERFACE` modules**, unified under the umbrella target `Kosmic::Core`. Every module owns its namespaced include tree (`src/core/<module>/include/Kosmic/<Module>/*.h`) and declares its exact upstream dependencies in CMake.

```{toctree}
:maxdepth: 2

modules
simulation-model
execution-and-memory
serialization-seam
```
