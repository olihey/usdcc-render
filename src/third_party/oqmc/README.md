# OpenQMC 0.7.1, Sobol sampler subset

From https://github.com/AcademySoftwareFoundation/openqmc (Apache-2.0, see LICENSE and
LICENSE-NVIDIA): the headers the Owen-scrambled Sobol sampler (`oqmc/sobol.h`) needs, for
kernel/util/random.h.

Changed so the headers also compile as Metal Shading Language (every change is a macro that is
empty in C++):

- `gpu.h` defines `OQMC_THREAD` (`thread` in MSL) and `OQMC_CONSTANT` (`constant` in MSL).
- References, array parameters and `void*` cache pointers take `OQMC_THREAD`; namespace-scope and
  static `constexpr` values take `OQMC_CONSTANT`.

- Their includes of `cstdint`, `cstddef`, `cassert` and `cmath` go through the added `std.h`,
  which has stand-ins for them in MSL (quoted, so the run-time kernel source can inline it).
