# usdcc-render

A Hydra render delegate for OpenUSD: a path tracer with several backends, Metal first.
The design and the research behind it are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Status: M0.** The delegate loads, is listed as "usdcc Render", and renders one constant colour
through the Metal 4 backend or the CPU backend, from the same kernel source. Meshes are accepted
and ignored.

## Build

Needs Xcode (Metal 4 SDK) with the Metal toolchain, CMake 3.24+, Ninja, and an OpenUSD install
(26.08 or later). The Metal toolchain is a separate download:

```bash
xcodebuild -downloadComponent MetalToolchain
```

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUCR_PXR_ROOT=$HOME/deps/usd-onetbb
```

```bash
cmake --build build
```

`UCR_PXR_ROOT` is the folder holding `pxrConfig.cmake`; the default is `~/deps/usd-onetbb`.
The plugin is laid out in `build/plugin/usd` as USD expects, so it runs without installing.

The Metal kernels are compiled at build time (`-std=metal4.0 -Wall -Werror`) into
`ucr_kernels.metallib` beside `plugInfo.json`, so a shader error stops the build. Without the
Metal toolchain, configuring picks `UCR_METAL_KERNELS=SOURCE`: the kernel source is embedded in
the library (`cmake/embed_kernel.py`) and compiled at start-up instead. The log line
`usdcc Render: Metal 4, ...` says which one is running.

## Run

```bash
export PXR_PLUGINPATH_NAME=$PWD/build/plugin/usd
```

```bash
PYTHONPATH=$HOME/deps/usd-onetbb/lib/python3.13/site-packages $HOME/deps/usd-onetbb/bin/usdrecord -r "usdcc Render" --camera /World/Camera --imageWidth 320 tests/scenes/cube.usda out.png
```

## Settings

| Key | Default | |
|---|---|---|
| `ucr:backend` | `auto` | `auto` (Metal where available), `metal` or `cpu` |
| `ucr:debugColor` | (0.8, 0.35, 0.1) | M0's constant colour, scene-linear |

The environment variable `UCR_BACKEND` sets the default of `ucr:backend`.

On OpenUSD 26.08, `ucr:` attributes on a UsdRenderSettings prim reach the delegate through its
renderSettings Bprim, and only while the application has made that prim the active one.
`usdrecord` does not make it active, so use `UCR_BACKEND` there.

## Checking M0

Both backends must give the same pixels:

```bash
for b in metal cpu; do UCR_BACKEND=$b $HOME/deps/usd-onetbb/bin/usdrecord -r "usdcc Render" --camera /World/Camera --imageWidth 320 tests/scenes/cube.usda m0_$b.png; done; python3 tools/png_stats.py m0_metal.png m0_cpu.png
```

## Layout

```
src/kernel/    single-source device code (MSL and C++ today, CUDA later)
src/device/    backends behind one interface: metal/, cpu/
src/hydra/     the render delegate
cmake/         build helpers
tools/         checks and benchmarks
tests/scenes/  test stages
docs/          architecture and research
```
