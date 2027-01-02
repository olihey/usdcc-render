# usdcc-render

A Hydra render delegate for OpenUSD: a path tracer with several backends, Metal first.
The design and the research behind it are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**Status: M7, a CPU backend and light reuse.** A progressive path tracer on Metal hardware ray tracing: meshes, also those skinned by UsdSkel,
subdivision surfaces with displacement, curves, points, OpenVDB volumes,
implicit surfaces, tet meshes and NURBS as OpenUSD approximates them, point instancers and native instances (of lights too), display colours and opacities by face, point and instance for prims without a material, primvars of colours in their colour space, motion blur, depth of field, the camera's exposure and back plates, all UsdLux lights (rect, disk,
sphere, cylinder, distant, dome) with shaping and IES profiles, point and line lights (`treatAsPoint`, `treatAsLine`, or a radius of 0), textures on rect lights, dome images in every format of UsdLux and the pole axis of `DomeLight_1`, the colour spaces of their colours and textures, emissive meshes and mesh lights, a light tree,
light and shadow linking, UsdLux's shadow controls, OpenQMC sampling, denoised frames while navigating, and for final
frames AOVs with light path expressions, Cryptomatte, denoising by Open Image Denoise and
multi-part OpenEXR files from the `ucr` command. Materials go through our own
compiler: UsdPreviewSurface, MaterialX `open_pbr_surface` and `standard_surface` networks with
textures and the MaterialX standard library (all its value nodes), shaded by Adobe's
OpenPBR BSDF with volumes, thin walls and cut-outs, and with nested dielectrics by priority. The faces
of a mesh may have several, by `GeomSubset`s. The CPU backend runs the same code on Embree and is the reference for the others.

## Platforms

| Platform | Backends | Compiler | Where the GPU backend was tested |
|---|---|---|---|
| macOS arm64 | Metal 4 (macOS 26 and newer), CPU | Apple clang | Apple Silicon Macs |
| Windows x64 | OptiX, CPU | Visual Studio 2022 | an RTX 4090 |
| Linux x64 | OptiX, CPU | GCC 13, 14 | an RTX 4090 in WSL2 only, a setup NVIDIA does not support |
| Linux arm64 | CPU | GCC 14 | |
| Windows on Arm | CPU; OptiX is built | Visual Studio 2026 | **nowhere**: no such PC with an NVIDIA GPU was at hand |

All five pass the same CPU tests in CI, against the same golden images with the same thresholds
([docs/PARITY.md](docs/PARITY.md)).

## Build

Needs Xcode (Metal 4 SDK) with the Metal toolchain, CMake 3.24+, Ninja, and an OpenUSD install
(26.08 or later). The Metal toolchain is a separate download:

```bash
xcodebuild -downloadComponent MetalToolchain
```

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUCR_PXR_ROOT=$HOME/deps/usd-26.11
```

```bash
cmake --build build
```

`UCR_PXR_ROOT` is the folder holding `pxrConfig.cmake`; the default is `~/deps/usd-26.11`.
We build and test with OpenUSD 26.11. To use your own 26.08 install, point `UCR_PXR_ROOT` at it in
a build folder of its own.
The plugin is laid out in `build/plugin/usd` as USD expects, so it runs without installing.

### Windows

The CPU backend builds with Visual Studio 2022 (MSVC, x64) and Ninja, against the OpenUSD install
usdcc uses (26.11.1). From an "x64 Native Tools Command Prompt":

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DUCR_PXR_ROOT=C:/path/to/usd
```

```powershell
cmake --build build
```

```powershell
ctest --test-dir build --output-on-failure
```

Build `Release` or `RelWithDebInfo`: OpenUSD's libraries are release builds, and a `Debug` build
would use another C runtime. The tests find OpenUSD's DLLs by themselves; to run `build\bin\ucr.exe`
or `usdrecord`, put the install's `lib` and `bin` folders on `PATH`.

On x64, Linux too, the plugin needs a CPU with AVX2 (Intel's since 2013 and AMD's since 2015, but for some
low-end ones), and says so where there is none. `-DUCR_CPU_AVX2=OFF` builds it for every x64 CPU: CPU renders
take 5 to 26% longer (with `clang-cl`), with the same images to the bit.

On Windows the CPU backend's kernels are compiled by `clang-cl` where CMake finds one: "C++ Clang tools for
Windows" in the Visual Studio of the build, LLVM's own install, or the one `-DUCR_CLANG_CL=C:/path/to/clang-cl.exe`
names. It renders 1.1 to 1.4 times as fast as with MSVC, with the same images to the bit. Without one, or
with `-DUCR_CPU_CLANG=OFF`, MSVC compiles them as it does the rest; CMake's output says which it is.

With the CUDA toolkit (12.x, for its NVRTC) and the OptiX 9.1 headers,
`-DUCR_OPTIX_ROOT=C:/path/to/optix` (the folder that holds `include/optix.h`; the `OPTIX_ROOT`
environment variable works too) builds the OptiX backend. It needs an NVIDIA GPU with RT cores
(Turing or later) and a driver of the R590 series or newer, and nothing else at run time: the
plugin loads the CUDA driver only when it starts the backend, so it also loads on machines
without one and renders on the CPU there. `auto` picks OptiX when it starts; when it does not, the
log says why and the `backend` render stat says `cpu`.

The kernels are compiled at build time by NVRTC, not `nvcc` (`cmake/UcrCuda.cmake` says why),
into `ucr_kernels.ptx` (the film's programs) and `ucr_interactive.ptx` (those of frames while
navigating) beside `plugInfo.json`, without fused multiply-adds and without fast math, so that they
compute what the CPU computes. OptiX compiles each for the GPU the first time it runs (about 35 s;
the second in the background, the viewport showing the film until it is there) and keeps the
result in its disk cache, so later starts take a fraction of a second. `UCR_OPTIX_LOG=1` to `4` sets how much OptiX logs (warnings with `UCR_VERBOSE`, else
errors only), and `UCR_OPTIX_VALIDATION=1` turns on its validation mode.

Those kernels are for every scene. The film is rendered with them until a pipeline for what the
scene and the frame use alone is there, which the device makes in the background, as the Metal
backend does, in one of two ways:

- Where the machine has the headers of OptiX, NVRTC compiles the kernels' sources, which are beside
  the PTX in `kernels/`, for the scene's features (`src/device/optix/kernel_compiler.h`). An
  installed plugin needs `OPTIX_ROOT` (or `UCR_OPTIX_ROOT`) set to the folder that holds
  `include/optix.h`, of the OptiX it was built with, and nothing else: the headers are not installed
  with it, since OptiX's licence allows them in a package in binary form only, but NVRTC is, in
  `nvrtc/` with the CUDA toolkit's licence (`UCR_INSTALL_NVRTC=OFF` leaves its 93 MB out, and it is
  then looked for in `UCR_NVRTC_LIBRARY` and `CUDA_PATH`), and the kernels include no header of the
  toolkit (`src/kernel/compat/cuda_std` stands in for the two they would). The build writes where it
  found OptiX and NVRTC to `kernels/nvrtc_local.txt`. The PTX is kept in `UCR_KERNEL_CACHE`, by default
  `usdcc-render/kernels` in the user's cache folder (`LOCALAPPDATA`, `XDG_CACHE_HOME` or `~/.cache`).
- Elsewhere the features are a bound value of the kernels for every scene, which OptiX compiles
  again for them: of `ucr_kernels.optixir`, the film's kernels as OptiX-IR, from which OptiX takes
  what the scene does not use before it compiles the rest.

`UCR_OPTIX_SPECIALISE=0` renders with the kernels for every scene only, `=wait` with nothing before
the scene's own are there (the same image every time; for final frames and timings), and
`UCR_OPTIX_COMPILER=0` binds the features where there is a compiler too, `UCR_OPTIX_IR=0` in the PTX
kernels and not the OptiX-IR ones. The scene's own kernels have code for each of its materials'
programs; with `UCR_OPTIX_MATERIALS=0` they interpret them, as the kernels for every scene do.

Where there is a compiler the device has a second set of kernels for a scene, which reorder threads
after each ray of a path by the material it hit: up to 1.7 times as fast on some scenes and slower on
others. It times both on the film's first samples, which are the same from either, and renders the
rest with the faster (`UCR_VERBOSE=1` says which). `UCR_OPTIX_REORDER=0` leaves reordering and its
kernels out, `=1` renders with them without timing (`docs/PERFORMANCE_PLAN.md`, phase 1).
A launch traces up to 16 samples of each pixel side by side, as many as take a tenth of a second and
512 MB; `UCR_OPTIX_LAUNCH_SAMPLES` sets how many, 1 for one after another (phase 6).
`UCR_OPTIX_CLOSURES=called` or `=inlined` sets how those kernels hold the BSDFs of materials with a coat,
fuzz or transmission; by default they are inlined up to six kinds of them, which compile longer and
render faster (phase 3).

On Windows on Arm the CPU backend builds the same way with Visual Studio 2026 (MSVC, arm64), against
usdcc's `win-arm64` OpenUSD and with an arm64 Python 3.13. The OptiX kernels can be built too, with the
x64 CUDA 12.8 toolkit under emulation (`CUDAToolkit_ROOT`) and an x64 Python to load its NVRTC:
`-DUCR_ENABLE_OPTIX=ON -DUCR_NVRTC_PYTHON=C:/path/to/x64/python.exe`. They come out byte for byte as on
x64. No one has run them on an Arm PC with an NVIDIA GPU;
where OptiX does not start, the plugin renders on the CPU.

### Linux

It builds on x64 and arm64 with GCC 13 or 14 and Ninja, against usdcc's OpenUSD 26.11.1 for
Linux. On Ubuntu 24.04 that takes the packages `g++-14 cmake ninja-build libgl1-mesa-dev
libx11-dev libxext-dev libxt-dev`, and the Python OpenUSD was built with (3.13):

```bash
CXX=g++-14 cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUCR_PXR_ROOT=$HOME/deps/usd-26.11 -DPython3_ROOT_DIR=/path/to/python3.13
```

```bash
cmake --build build && ctest --test-dir build -LE gpu --output-on-failure
```

An installed `hdUcr.so` finds OpenUSD's libraries from where it is (`$ORIGIN/../../lib`), so it
belongs in an OpenUSD install's `plugin/usd`; `bin/ucr` finds them the same way.

On arm64 the CPU backend is all there is. On x64 the OptiX backend builds as on Windows, with
`-DUCR_OPTIX_ROOT=/path/to/optix` and the CUDA toolkit (`-DCUDAToolkit_ROOT=/path/to/cuda` where it is
not on `PATH`), and needs the same GPUs and NVIDIA's driver, R590 or newer. NVIDIA does not support OptiX in WSL yet: CUDA works there, but its
`libnvoptix.so.1` is a stand-in and the plugin renders on the CPU.

`cmake --install build --prefix <folder>` lays the plugin out for an OpenUSD install's
`plugin/usd`: `hdUcr.dll`, and `hdUcr/resources` with `plugInfo.json` and the two `.ptx` files.
Open Image Denoise is not part of it (below); usdcc's pack adds it.

Volumes need an OpenUSD install that was built with OpenVDB. Configuring prints which one it found,
or that volumes are left out.

The Metal kernels are compiled at build time (`-std=metal4.0 -Wall -Werror`) into
`ucr_kernels.metallib` beside `plugInfo.json`, so a shader error stops the build. Without the
Metal toolchain, configuring picks `UCR_METAL_KERNELS=SOURCE`: the kernel source is embedded in
the library (`cmake/embed_kernel.py`) and compiled at start-up instead. The log line
`usdcc Render: Metal 4, ...` says which one is running.

The build also compiles the generic pipelines for this machine's GPU into
`ucr_pipelines.mtl4archive` beside them, so the first image waits for no compile. On another GPU
or macOS version the archive is ignored and they are compiled on first use.

## Run

```bash
export PXR_PLUGINPATH_NAME=$PWD/build/plugin/usd
```

```bash
PYTHONPATH=$HOME/deps/usd-26.11/lib/python3.13/site-packages $HOME/deps/usd-26.11/bin/usdrecord -r "usdcc Render" --camera /World/Camera --imageWidth 800 tests/scenes/m1_features.usda out.png
```

## Final frames

`ucr` renders what a stage's RenderSettings prim asks for: each product is an OpenEXR file with a
part for every render var. Options say it for stages without one (`ucr --help` lists them):

```bash
build/bin/ucr tests/scenes/m5_products.usda
```

```bash
build/bin/ucr -c /World/Camera -r 1920x1080 -n 1024 -d color -a normal -a "lpe:C<RD>.*[LO]" -a cryptoObject -o frame.####.exr -f 1:10 scene.usda
```

Render passes (`UsdRenderPass`) work through Hydra's active pass, so also in `usdrecord -rp` and
usdcc: `prune` and `renderVisibility` take prims out, those outside `cameraVisibility` are not seen by
the camera but still throw shadows and show in reflections, and those in `matte` are holes in the image,
with alpha 0. A pass without lights has the default lighting. `ucr` renders one, several or all:

```bash
build/bin/ucr --pass /Render/hero --pass /Render/set -f 1:10 tests/scenes/render_passes.usda
```

Each has its own files: `shot.####.exr` becomes `shot_hero.####.exr`, or `"<pass>"` in a name says where
the pass goes. `--all-passes` renders those that others have as `inputPasses` first, and leaves out other
programs' (with a `fileName`) and other renderers'. `--list` shows them all; a pass's `command` is
printed there and never run.

A product can have `ucr:` settings of its own, over the settings prim's. `--set` goes over both.
`deepRaster` products are written flat, with a warning.

Subdivision surfaces are refined twice unless `--refine` says otherwise, or by their size on screen
with `--set edgePixels=2`. Motion blur follows the camera's shutter, and a prim's `motion:blurScale`. `--hide-dome` keeps dome lights out
of the background, with alpha 0 there, but not out of the lighting and reflections. `--back-plates` puts the
camera's back plates behind the scene, which a viewport does by itself and `ucr` leaves to compositing.

It finds the plugin beside itself (`build/plugin/usd`) unless `PXR_PLUGINPATH_NAME` names one.
Applications get the same AOVs through Hydra:

| AOV | |
|---|---|
| `color` | The image, premultiplied. Alpha is coverage: of the geometry, and of a dome light the camera sees |
| `depth`, `cameraDepth` | Hydra's 0 to 1 depth, and the distance along the view axis |
| `normal`, `Neye`, `albedo`, `primvars:<name>` | Of the first surface seen |
| `primId`, `instanceId`, `elementId` | Hydra's ids |
| `lpe:<expression>` | The light that came by paths the expression matches (a RenderVar with `sourceType = "lpe"`), in OSL's syntax: `C<RD>L` is direct diffuse light, `C<RD>.+L` indirect |
| `cryptoObject00` to `02`, `cryptoMaterial00`..., `cryptoAsset00`... | Cryptomatte ranks, two an AOV. In `ucr`, `cryptoObject` stands for all three. The names behind the ids are in the render stats' `aovMetadata` |

A light joins a light group with the attribute `inputs:ucr:lightGroup` (or RenderMan's
`inputs:ri:light:lightGroup`); `<L.'key'>` in an expression is the light of group `key`.

Where things that let light in overlap (water modelled into its glass, ice into the water), a priority says
which of them is there. MaterialX has no input for it, so it is read from where renderers have theirs: the
input `karma:dielectricpriority` of the material's MaterialX surface (as Houdini writes it; 0 wins over all,
higher numbers yield) or `ucr:dielectricPriority` there (higher wins), or on the prim, which goes first,
`primvars:ucr:dielectricPriority`, RenderMan's `primvars:ri:attributes:trace:intersectpriority` (both: higher
wins) or Karma's `primvars:karma:object:dielectricpriority`. A prim that says none has priority 0. Meshes
have to be closed, with normals outwards, and the camera outside of them
([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §7.2).

`ucr:viewportDenoise` and `ucr:denoise` use Open Image Denoise 2, which is not part of this repository and is loaded when
it is first needed. `UCR_OIDN_LIBRARY` names its library, as an environment variable or when
configuring with CMake; a copy beside the plugin's kernels is found by itself, and on macOS
common Homebrew (`/opt/homebrew/lib`, `/usr/local/lib`) and Blender installs are checked as fallbacks.
On Windows, OpenUSD does not ship it: OIDN's own release (`oidn-2.5.1.x64.windows.zip`) works,
named with `-DUCR_OIDN_LIBRARY=<its bin>/OpenImageDenoise.dll`, and denoises on an NVIDIA GPU with
its CUDA device (the images stay in pinned memory of the host, which the CPU may write while the GPU
works).
Without it images stay as rendered, with a warning if `ucr:denoise` asked for it.
An application that renders an image in tiles gets each tile denoised alone,
which may show at their edges: render whole frames with it.

## Diagnostics

`UCR_VERBOSE=1` logs the lights, materials and textures found, a summary of each scene rebuild
and, once the image has all its samples, the time it took. `UCR_DUMP_MATERIALS=1` prints the
bytecode of every compiled material. `ucr --bench` and `tools/bench/run.py` measure where the time
goes (docs/BENCHMARKS.md).

## Settings

| Key | Default | |
|---|---|---|
| `ucr:backend` | `auto` | `auto` (Metal, else OptiX, where available), `metal`, `optix` or `cpu` (Embree). The CPU has no denoised frames while navigating: it shows changes in blocks of pixels (`ucr:interactivePixelSize`) |
| `ucr:maxSamples` | 256 | Samples per pixel; the image is converged after these |
| `ucr:noiseThreshold` | 0.01 | Adaptive sampling: a pixel stops once its relative noise is below this (0 = off), with 8×8 tile compaction on Metal and 16×16-tile denoiser-aware early stopping in denoised viewports. Lower is cleaner and slower; 0.01 is a final-frame level |
| `ucr:minSamples` | 16 | Samples every pixel takes before adaptive sampling may stop it |
| `ucr:maxBounces` | 8 | Path length. All the scattering inside a material counts as one bounce |
| `ucr:clampIndirect` | 10 | Largest channel one sample may add by indirect light, against fireflies (0 = off, unbiased). Darkens bright indirect light a little; 30 or more keeps more of it |
| `ucr:fireflyReweight` | off | Asymptotically unbiased firefly re-weighting (Zirr et al. 2018): 5 logarithmic high-energy cascades corroborated over a 5×5 neighbourhood. Pair with `clampIndirect=0` to suppress fireflies without permanent clamp darkening (~3–4% cost) |
| `ucr:glossyFilter` | 1 | Glossy surfaces after a bounce become at least this share of the earlier bounces' roughness, so caustics converge (0 = off, unbiased) |
| `ucr:deepPass` | on | Metal: the paths still alive before their fourth ray (bounce 3) are finished in a dispatch of their own. The image is the same to the bit; samples took 1 to 28% less time in the scenes measured (docs/BENCHMARKS.md). It starts once its pipelines are compiled, nothing waits for them, and takes 134 MB at most. Without effect with path guiding, light path expressions, debug views or `ucr:maxBounces` of 3 or less |
| `ucr:pathGuiding` | off | Cosine-product vMF path guiding with indirect-only training, per-cell adaptive guiding probability, and adjoint-driven Russian roulette (ADRRS). ~30–35% faster to equal noise in rooms/slits and ~11% faster on `m3_lights`; off by default to preserve bit-identical determinism (design doc, §13.2) |
| `ucr:bsdf` | `fast` | `fast`: Adobe's OpenPBR lobes and formulas without the parts and lobes a material lacks, held to the reference's numbers by `bsdf_test`; the same image but for rounding, for less time. `reference`: Adobe's OpenPBR BSDF as it comes, which `fast` is checked against. On OptiX and Metal `fast` is in the kernels compiled for a scene; until they are there, and in interactive frames, a render has `reference`. `UCR_BSDF` sets the default (`docs/PERFORMANCE_PLAN.md`, phase 3) |
| `ucr:motionBlur` | on | Motion blur while the camera's shutter is open (`shutter:open`, `shutter:close`) |
| `ucr:depthOfField` | on | Depth of field from the camera's `fStop` and `focusDistance` (none while either is 0). Frames while navigating stay sharp. Applications that pass a view as matrices only give no lens |
| `ucr:exposureCompensation` | on | The image and its light path AOVs as the camera exposes them: `exposure`, `exposure:iso`, `exposure:time`, `exposure:fStop` and `exposure:responsivity`. The clamp of indirect light and the noise threshold are of the exposed image. A view passed as matrices has no exposure |
| `ucr:backPlates` | on (`ucr`: off) | The camera's back plates (`BackPlateAPI`) behind the image, where nothing of the scene is: each an image on a card at the camera's focus distance, with its tweaks, alpha image, grade and visibility. A camera that shows one shows no dome behind the scene. Off: alpha 0 there |
| `ucr:edgePixels` | 0 | Above 0, cuts subdivision surfaces and displaced meshes into edges about this many pixels long, in place of the application's complexity. 8 halves the Kitchen Set's memory at the same speed; 1 or 2 is for close displacement |
| `ucr:seed` | 0 | Another seed gives noise independent of the default's (references, animation frames) |
| `ucr:frameBudgetMs` | 33 | Time spent adding samples per Hydra render call; OptiX takes as many at once as fit |
| `ucr:interactiveDenoise` | on | While the camera or the scene changes, show one-sample frames denoised and upscaled by MetalFX (Metal) or OptiX's temporal denoiser (OptiX); the film takes over once nothing moves (off also with Hydra's `enableInteractive` at false). Not on the CPU. Without them a change is shown by the film in blocks of pixels |
| `ucr:interactivePixelSize` | 2 | 1, 2, 4, 8 or 16: the side of the block of pixels that one traced pixel stands for while the camera or the scene changes. Denoised frames are traced at one pixel a block and upscaled (MetalFX as far as it can). Without them the film is shown in such blocks, which halve for as long as `ucr:frameBudgetMs` has room and from frame to frame once nothing moves, then the film takes its samples. 1 is the film as it is |
| `ucr:interactiveReuse` | on | Those frames choose their light samples among the last frame's too (ReSTIR): 26-67% less error where lights are sampled, for about 1 ms |
| `ucr:interactiveCache` | off | Experiment: those frames' paths end at a small neural network that learns the light as you move. Better in some scenes, worse in others (design doc, §11.4) |
| `ucr:interactiveLightPaths` | off | For applications, and in no list of settings: those frames also where light path AOVs are asked for. They have none, so until the film takes over these AOVs are black with an alpha of 0. Otherwise an AOV beside the colour, the depth and the ids leaves such frames out, and all are the film's |
| `ucr:viewportDenoise` | on | A still viewport shows the image denoised by Open Image Denoise while it converges, and at the end. Final renders are not touched: those of applications that give no graphics device or set Hydra's `enableInteractive` to false. Only colour changes. `UCR_VIEWPORT_DENOISE=0` in the environment makes off the default (usdcc remembers the defaults a plugin had, so switch it off in its render settings) |
| `ucr:denoise` | `off` | Denoise the finished image with Open Image Denoise: `color`, or `all` for light path AOVs too. Alpha and data AOVs stay as they are |
| `ucr:debugView` | `none` | `shadingNormal`, `geometricNormal`, `baseColor`, or `sampleCount` (samples taken as a fraction of `ucr:maxSamples`) in place of the image |

`src/hydra/rendererHints.json` lays these out for usdcc, which has the format (its `docs/done/RENDERER_HINTS.md`):
groups, labels, descriptions, ranges and choices. It is installed beside `plugInfo.json`, where usdcc's pack
of this plugin finds it; other applications list the settings as the delegate gives them. A new setting goes
in there too: `renderer_hints_test` fails for one that is in no group.

Progress is in the render stats (`HdRenderDelegate::GetRenderStats`, `UsdImagingGLEngine::GetRenderStats`):
`progressText` ("95/256": samples taken of `maxSamples`, for an application to show as it is),
`samples` and `maxSamples`, `percentDone` (0-100; 100 once
converged, also when every pixel stopped early), `activePixels` of `pixels` (those adaptive
sampling has not stopped), `totalClockTime` in seconds, `converged`, and `backend`: the backend
that renders (`metal`, `optix` or `cpu`), which is the CPU's when the one asked for could not start.

The environment variables `UCR_BACKEND` and `UCR_DEBUG_VIEW` set the defaults of `ucr:backend`
and `ucr:debugView`. OpenUSD's `USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS=1` gives skinned meshes
their authored normals, without which polygon meshes shade flat: `ucr` sets it for itself, an
application has to as it starts. Hydra's `domeLightCameraVisibility` decides whether camera rays that miss
show the dome (`usdrecord --enableDomeLightVisibility`). Where they do, alpha is 1, so the image goes
over a background as it looks; for an alpha that cuts out the objects, turn it off (`ucr --hide-dome`) or
leave the dome out of a render pass's `cameraVisibility`. A scene without lights is lit by a white
dome of radiance 1, as Storm lights it, but camera rays do not see that dome: they leave alpha 0,
so the application's background shows through.

Lights follow UsdLux: a distant light's intensity is the radiance of its disc, so with
`normalize` off the irradiance is intensity times the disc's solid angle (and Hydra's fallback
intensity for a distant light is 50000); with it on, a surface facing the light gets the intensity
itself. A light with `ShapingAPI` has a cone of 90° unless it authors `shaping:cone:angle`, so a
sphere light lights only the half in front of it; 180 lights all round. `inputs:diffuse` and
`inputs:specular` scale what surfaces reflect of a light by their diffuse lobes (and subsurface
scattering) and by all others (hair included); volumes ignore them. Lights are not
seen by camera rays. Emissive meshes are sampled as lights when their emission is constant;
one-sided meshes from their front only. Applications such as `usdrecord` add a camera headlight
of their own (a 0.53° distant light; `--disableCameraLight` turns it off).

Of a prim's materials the active UsdRenderSettings prim's `materialBindingPurposes` chooses: by default
the one bound for `full`, then the one for all purposes. A `preview` one is used when there is no other.

`ucr:` attributes on the active UsdRenderSettings prim (stage metadata `renderSettingsPrimPath`
or `usdrecord --renderSettingsPrimPath`) override these. The delegate reads that prim from the
scene index's globals before each render, on 26.08 and 26.11 alike.

## Checking M1

Kitchen Set (https://openusd.org/files/Kitchen_set.zip, not in the repository) renders with
`usdrecord` from its default framing; `UCR_VERBOSE=1` prints 1788 meshes and the timing.

`tests/scenes/m1_features.usda` has every M1 feature in view of `/World/Camera`, and
`/World/Wide` also shows the native instances. Compare with Storm for geometry, camera and
instancing (not for shading: Storm's lighting is not physically based):

```bash
for r in "usdcc Render" Storm; do $HOME/deps/usd-26.11/bin/usdrecord -r "$r" --camera /World/Wide --imageWidth 800 tests/scenes/m1_features.usda "m1_${r// /_}.png"; done
```

## Checking M2

```bash
cmake --build build && ctest --test-dir build --output-on-failure
```

`material_tests` folds MaterialX nodes with constant inputs on the host, through the same
interpreter the GPU runs, and compares them with values worked out by hand; it also compiles
every stdlib nodedef and lists the ones without an implementation.

`tests/scenes/m2_materials.usda` shows each kind of network: an open_pbr node graph on `st`,
glass, a standard_surface coat, a procedural pattern, emission, a UsdPrimvarReader, a cut-out
and textured UsdPreviewSurface and MaterialX posters (colour and normal maps; the textures are
written by `tests/scenes/textures/make_textures.py`).

`tests/scenes/m2_patterns.usda` (written by `make_patterns.py`) shows MaterialX patterns as
emission, so they can be compared with Storm, which runs MaterialX's own GLSL:

```bash
for r in "usdcc Render" Storm; do $HOME/deps/usd-26.11/bin/usdrecord -r "$r" --camera /World/Camera --imageWidth 600 tests/scenes/m2_patterns.usda "pat_${r// /_}.png"; done
```

```bash
python3 tests/scenes/compare_patterns.py pat_usdcc_Render.png pat_Storm.png Noise3d,Fractal3d,Cell,Worley,Noise2d,Rotate
```

`embedded_kernels_test` compiles the kernels as `UCR_METAL_KERNELS=SOURCE` embeds them, whichever way the
build itself has them, with Metal's run-time compiler.

`render_pass_test` renders the collections of a render pass for every kind of prim against stages without
the prim, and `exr_test` runs `ucr`'s pass options on `tests/scenes/render_passes.usda`.

## Checking M3

`light_test` (in `ctest`) renders a white plane under each kind of light and compares the
irradiance with its closed form: every light type, exposure and normalize, the diffuse and
specular multipliers, shaping and IES, a rect light's texture and which way round it is, the colour spaces of colours, temperatures and textures,
point and line lights by `treatAsPoint`, `treatAsLine` and a radius of 0, emissive quads (both sides), cut-out shadows, light and shadow linking, shadow controls (off, a distance,
a falloff, a colour), and constant, textured
and rotated domes, their images as lat-long, mirrored ball, angular map and vertical cross, and the pole axis of `DomeLight_1`. `tests/scenes/m3_lights.usda` shows every light over diffuse, glossy and
mirror surfaces. For the comparison with Cycles see the design doc, §13.1, and
`tests/compare/`; render linear images with

```bash
usdrecord --colorCorrectionMode disabled --disableCameraLight -r "usdcc Render" --camera /World/Camera --imageWidth 640 tests/scenes/m3_lights.usda m3.exr
```

`bsdf_test` holds the fast BSDF (`ucr:bsdf`) to the reference one: its values, pdfs and samples are
the reference's but for rounding over some thousand materials, and so are images of nine materials on
the CPU and, as `optix_bsdf_sync_test`, on OptiX. `bsdf_kinds_test` does the same for more of the kinds
of material it is compiled for. The fast one is the default, so
every other test renders with it; `reference_bsdf_golden_test` and
`optix_reference_bsdf_parity_test` are the golden and the OptiX parity stages with the reference
one, and `optix_fast_bsdf_parity_test` the parity stages with the fast one from the first sample.

Path guiding is checked in `light_test` too (the same irradiances with `ucr:pathGuiding` on).
`tests/scenes/guiding_room.usda` is a room lit by the sun and sky through a window, the
benchmark of §13.2. `tests/compare/convergence.py` (run with a Python that has numpy and
OpenImageIO) renders a stage at increasing sample counts against a converged reference and
prints the error and time of each:

```bash
python3 tests/compare/convergence.py --plugin build/plugin/usd --stage tests/scenes/guiding_room.usda --camera /World/Camera --reference room_ref.exr --reference-samples 16384 --samples 64,256,1024 --set ucr:pathGuiding=1 --out runs --label guided
```

`tests/compare/pbrt_hair.py` holds hair to another renderer: it converts the hair scenes of
[pbrt-v4-scenes](https://github.com/mmp/pbrt-v4-scenes) to OpenUSD and compares this renderer's
images with pbrt's. The scenes are not in this repository, as their hair is for non-commercial use
only; the script says where to get them, and what is known to keep the images apart. It needs a
Python with numpy, OpenImageIO and OpenUSD, such as Blender's:

```bash
python3 tests/compare/pbrt_hair.py convert --scenes ~/deps/scenes/pbrt-v4-hair
```

```bash
python3 tests/compare/pbrt_hair.py compare --scenes ~/deps/scenes/pbrt-v4-hair --out runs/hair
```

## Checking M4

`latency_test` (in `ctest`, on its own as it measures time) renders through UsdImagingGL as an
application does and fails when the first image takes over 0.5 s or a moved prim or edited
material over 5 ms of scene update. On any stage:

```bash
PXR_PLUGINPATH_NAME=$PWD/build/plugin/usd build/tests/latency_test scene.usda --camera /World/Camera --prim /World/Thing --size 1920x1080
```

`--play 1:96` also plays those frames of the timeline.

`interactive_test` (in `ctest` on three cases) moves the camera, a prim, a material and a light.
`--measure` prints the error and time of the frames of an orbit, with `--set name=number` for settings.
It checks that the frames shown meanwhile are closer to the converged image than plain samples,
and that the image converges to what a fresh render of the edited stage gives. `--dump prefix`
writes the images.

The render stats carry `sceneUpdateMs`, `deviceUpdateMs` and `backgroundWork` (pipelines and
upscalers still being made) for both.

## Checking M5

In `ctest`: `lpe_test` compiles light path expressions and steps them along paths;
`aov_test` renders AOVs and checks that light passes add up to the image, that Cryptomatte's
coverage is the alpha (with the dome hidden) and its manifest has every name, that tiles are parts of
the whole image, and what denoising gains (when Open Image Denoise is found); `exr_test` runs `ucr` on
`tests/scenes/m5_products.usda` and reads its files back, and those of a dome seen and hidden.

## Checking the denoised viewport

`viewport_denoise_test` (in `ctest`) checks that the finished image is nearer to the converged one, that
alpha and final renders are untouched, and that no denoised image of an earlier view turns up after the
camera has moved; it needs Open Image Denoise. `viewport_without_denoiser_test` checks that nothing
changes without it. `tests/compare/settle.py` prints the error over time once the camera stops.

## Checking subdivision

Subdivision surfaces follow the application's complexity (`usdrecord --complexity high`, usdcc's
Complexity). `subdivision_test` (in `ctest`) changes it in a running viewport and checks that the
levels converge to one surface, that creases, texture seams and face ids survive, and that going
back gives the cage to the bit.

## Checking M6

In `ctest`, each against shapes or values worked out by hand, or against what a fresh scene gives after
an edit: `curves_test`, `displacement_test` (also `ucr:edgePixels`), `motion_test` (against the average
of still frames, with `MotionAPI`'s blur scale and its count of samples), `dof_test` (against a thin lens), `volume_test`, which writes the OpenVDB files it reads,
and `medium_test` (the inside of materials, against a walk in double precision). `exposure_test` checks the camera's exposure: the image and its light path AOVs by the scale of each attribute, and the same image of lights four times as bright through a camera two stops down. `back_plate_test` checks a camera's back plates: where a plate is in the frame against the card OpenUSD's own scene index makes of it, moved, turned, scaled, through an orthographic camera and through another camera; its alpha image, grade and visibility; two plates; with a scene, a dome and an exposure; and edits. What is supported and what is not is in the design doc, §4.4 to §4.10.

## Checking M7

In `ctest`: `metal_parity_test` renders the test scenes on the CPU and on Metal with the same random
numbers and compares them pixel by pixel ([docs/PARITY.md](docs/PARITY.md)); `cpu_curves_test`, `cpu_motion_test`, `cpu_dof_test`, `cpu_light_test`,
`cpu_aov_test`, `cpu_volume_test` and `cpu_medium_test` are the tests above on the CPU backend. They need the Embree that
OpenUSD installs when it is built with it; without one the CPU backend shows domes only.

Before a change that can touch Metal merges, `python3 tools/check_metal.py` on a Mac with Metal 4 builds,
runs every Metal test and fails unless Metal rendered them; CI has no such Mac.

## Checking OptiX

In `ctest`, with the label `gpu` (`ctest -LE gpu` leaves them out): `cuda_parity_test` runs the
sampler, the BSDFs, light sampling, texture filtering and the material programs on the GPU and on
the CPU from the same inputs and compares the results, and skips by itself without an NVIDIA GPU;
`cuda_parity_approximate_test` does so with the approximate division and square roots that OptiX renders with;
`kernel_stack_test`, which needs no GPU, compiles kernels as OptiX does for a scene and checks that they
keep nothing on a thread's stack, which costs time and changes no image;
`optix_parity_test` renders every test scene, every AOV, curves and points, motion blur, depth of
field, textures, re-weighting, adaptive sampling, volumes, hair and the hazards of hardware traversal
on OptiX and on the CPU with the same random numbers; `optix_converged_test` compares them converged,
with different seeds; `optix_curves_test` … `optix_volume_test` are the feature tests on OptiX. Apart
from path guiding, whose training sums in whatever order the GPU's threads arrive, the images agree
to within rounding. Where OptiX starts, the tests that run on `auto` run on it as well, and the
`cpu_*` ones on the CPU.

## Checking parity

[docs/PARITY.md](docs/PARITY.md) has the method, the thresholds and the figures. `golden_test` (every
build with Embree) compares the CPU with images it rendered on Windows (`tests/golden`), which ties the
CPU of each platform to the others; `python3 tools/update_goldens.py build` renders them again.
`python3 tools/parity_report.py build` writes a page of every case on every backend the build has,
with the differences.

## Checking memory

`mesh_sharing_test` (in `ctest`) checks that prims with the same geometry share one mesh without
being USD instances, that the image is the one separate meshes give, and that editing one copy
leaves the others alone. The render stats carry `meshes` (distinct ones) and `geometryBytes`.

## Releases

Publishing a GitHub Release in this repository runs `.github/workflows/release.yml`:

1. Builds and tests every supported OS variant against `olihey/usdcc`'s currently pinned OpenUSD
   install, and verifies the installed `hdUcr` plugin against `olihey/usdcc`'s `check.usda` scene
   (`tools/ci/check_plugin.py`): `macos-arm64` on `macos-26` (or, except for pull requests
   from forks, on the runner the repository variable `MACOS_RUNNER` names), which also compiles the Metal
   kernels, `win64` on `windows-2022` (Visual Studio 2022) and `linux-x64` on `ubuntu-24.04`
   (GCC 14), which build the OptiX kernels with CUDA 12.8.1's NVRTC from NVIDIA's redistributable
   archives and the OptiX 9.1 headers from `NVIDIA/optix-dev`, `linux-arm64` on
   `ubuntu-24.04-arm` (GCC 14), the CPU backend alone, and `win-arm64` on `windows-11-arm` (Visual
   Studio 2026), with the OptiX kernels of `win64`. Hosted runners have neither GPU,
   so all run the CPU tests (`ctest -LE gpu` on Windows and Linux); the Metal and OptiX tests run on a
   developer's machine ([docs/PARITY.md](docs/PARITY.md)). The same workflow runs on every pull
   request, without step 2.
2. Only after **all** OS builds succeed (and for non-prerelease releases), opens a pull request in
   `olihey/usdcc` updating `commit` and `version` in `deps/usd-plugins/usdcc-render.json` and
   enables squash auto-merge.
3. Once that PR merges into `olihey/usdcc`'s `master`, its `USD plugins` workflow publishes the
   new pack zip for the next `usdcc` release.

Requires a repository secret `USDCC_BUMP_TOKEN` in `olihey/usdcc-render`: a fine-grained PAT (or
GitHub App token) with **Contents (Read & Write)** and **Pull requests (Read & Write)** on
`olihey/usdcc`. You can also trigger the workflow manually (`workflow_dispatch`) with
`bump_usdcc=true` for a specific ref or prerelease.

## Layout

```
src/kernel/    single-source device code (MSL, C++ and CUDA)
src/core/      the scene as the renderer sees it, free of Hydra and GPU types
src/material/  the material compiler: networks to OpenPBR inputs and bytecode
src/third_party/openpbr/  Adobe's OpenPBR BSDF (Apache 2.0), unmodified
src/third_party/oqmc/     OpenQMC's Sobol sampler (Apache 2.0), changed to compile as MSL
src/device/    backends behind one interface: metal/, optix/, cpu/
src/hydra/     the render delegate
src/output/    final frames: denoising, Cryptomatte, OpenEXR files
cmake/         build helpers
tools/ci/      CI and release helpers (updating the pin in olihey/usdcc, the installed plugin's check)
tools/ucr/     the command that renders stages to files
tools/bench/   the benchmark: `python3 tools/bench/bench.py build` (docs/PERFORMANCE_PLAN.md)
tools/parity_report.py, update_goldens.py   parity between the backends (docs/PARITY.md)
tests/         tests and benchmarks
tests/scenes/  test stages
tests/golden/  the CPU's images of the parity cases, rendered on Windows
tests/compare/ the comparison with Cycles, convergence.py (error against a converged reference over samples and time), pbrt_hair.py (hair against pbrt's)
docs/          architecture, research, parity between the backends
```
