# Faster samples on OptiX and the CPU: measurements and plan

State 2026-12-25: phase 0 (`tools/bench`) and phase 2 (kernels for a scene's features, 1.4 to 5.6 times)
are built; of phase 1 a thread of those kernels carries under 1 KB where materials are plain, and
the device times a scene's kernels with and without reordering and keeps the faster (up to 1.76
times); of phase 3 a fast BSDF is built beside the reference one on OptiX and the CPU, with the
reference's numbers exactly and 1.01 to 1.45 times as fast on OptiX, 1.08 to 1.16 times on the CPU,
and is the default; of phase 5 light sampling costs less, with the same image (1.04 to 1.21 times as
fast on OptiX, 1.05 to 1.08 times on the CPU), and picking a light too (up to 1.20 times on OptiX), and
approximate division and square roots are the default on OptiX (1.05 to 1.71 times); the rest is a proposal. Numbers marked *measured* are
from this renderer on an RTX 4090 (driver 621.47) and a Ryzen 9 9950X3D (16 cores, 32 threads); the others
are the sources' own. Targets are goals, not predictions.

## 1. In short

1. **The OptiX kernel is slow because of how it is built, not because of what it computes.** The GPU is
   98-100% busy while rendering, a sample takes 10-77 ms at 1280×720, and one more bounce costs 7-13 ms
   (§2.1, §2.3). Fast math changes nothing (§2.2). The compiled kernel has 15 functions that were not
   inlined, 22 call sites between them and stack frames of up to 2.4 KB (§2.4). So: inline everything,
   keep little alive across a trace, and compile only what the scene uses. This comes first. Inlining
   alone turned out to give 3-30% (phase 1); compiling for the scene gives 1.4 to 5.6 times (phase 2).
2. **Then make the BSDF cheap, without giving up the reference.** OpenPBR calls are about half of a
   sample on both the CPU and OptiX. A fast BSDF with the same mathematics in a flatter shape goes beside
   the reference one, chosen by a render setting and held to the reference by tests (phase 3; its first
   step is built: the reference's own lobes without those a material lacks, the same image).
3. **Then compile materials and use the GPU's texture units,** and trim the smaller costs every bounce
   pays: sampler dimensions, the analytic light loop, the light tree walk, the dome search.
4. **Reordering and launch batching come last.** They only pay once a sample is cheap.
5. **The CPU has cheap compiler and Embree settings to try,** independent of all the above.
6. **Not a wavefront rewrite.** Published measurements show megakernels 2-7.7 times faster than
   wavefront on RTX hardware (§3).

Targets:

| | Today | Target |
|---|---|---|
| OptiX, ms per sample, every benchmark stage | 5-77 | under 3 |
| OptiX, cost of the second bounce, where it is 7-13 ms today | 7-13 ms | under 0.5 ms |
| CPU, ms per sample | 37-268 | half |
| Noise per sample | | unchanged within the parity thresholds |

## 2. What we measured

All *measured*. 1280×720, 8 bounces, adaptive sampling and denoisers off, final-frame mode, through Hydra
(`UsdImagingGLEngine`), fastest of three runs. A run's rate is taken from the last three quarters of its
samples. Runs differ by less than 1%, `guiding_room` by up to 17%.

§2.1 is the baseline of `tools/bench/baseline.json`, made by `tools/bench/bench.py`. §2.2, §2.3 and the
1080p and viewport figures are from the same harness before it came into the repository, with the chess
set under another dome image; where they repeat a number of §2.1 they are within 4% of it.

### 2.1 Baseline

Milliseconds per sample, and for OptiX what the second bounce adds and noise × ms: the relative squared
error of a sample times its cost, which is the time for a given noise in arbitrary units.

| Stage | OptiX | CPU, 32 threads | CPU / OptiX | Second bounce, OptiX | Noise × ms, OptiX |
|---|---|---|---|---|---|
| `m1_features` | 22.2 | 122 | 5.5 | 7.1 | 2.1 |
| `m2_materials` | 26.8 | 110 | 4.1 | 7.1 | 2.7 |
| `m2_patterns` | 4.9 | 36.7 | 7.6 | 0.0 | 0.0 |
| `m3_lights` | 34.8 | 147 | 4.2 | 11.6 | 38.0 |
| `guiding_room` | 76.7 | 268 | 3.5 | 12.6 | 58.6 |
| `dispersion` | 70.4 | 207 | 2.9 | 0.0 | 146 |
| `denoise_hard` | 9.9 | 86.3 | 8.7 | 1.2 | 0.25 |
| `chess_plain` | 27.0 | 153 | 5.6 | 8.7 | 14.8 |
| `chess_glass_metal` | 46.3 | 193 | 4.2 | 8.4 | 54.4 |
| `chess_textured` | 33.0 | 190 | 5.8 | 10.1 | 11.0 |
| `chess_textured_sss` | 41.2 | 200 | 4.8 | 9.8 | 17.0 |

- A 4090 that is only 3-9 times faster than 32 CPU threads is the clearest sign that the kernel, not
  the hardware, sets the pace.
- The second bounce costs the CPU 15-61 ms on the stages where it costs OptiX 7-13 ms.
- `m2_patterns` is unlit patterns: no bounce and no noise, only camera rays and material networks. On
  `dispersion` and `denoise_hard` a limit of two bounces changes little, so that column says little.
- The chess stages are MaterialX's chess set, written by `tools/bench/chess_stages.py` from the OpenUSD
  install; `chess_textured` is its textured materials without subsurface, `chess_textured_sss` with.
- The GPU is 99-100% busy on every stage.
- Time to the first sample with warm caches is 0.51-0.67 s on OptiX, and 2.9-3.0 s on the textured
  chess stages; on the CPU 0.28-0.59 s and 2.6-2.7 s.
- At 1920×1080 the times scale with the pixels: `m1_features` 51.3, `guiding_room` 178, textured chess
  set 73.8 ms.
- In viewport mode (33 ms budget, image shown through OpenGL) a sample costs another 10-22%, and the GPU
  is 93-94% busy on two of three stages. The harness in the repository does not measure this yet.

### 2.2 What does not help, and what helps

Milliseconds per sample on OptiX.

| Stage | Generic kernel | Fast math and fused multiply-add | Specialisation prototype |
|---|---|---|---|
| `m1_features` | 22.4 | 24.0 | 5.7 |
| `m3_lights` | 35.1 | 37.7 | 9.5 |
| `guiding_room` | 77.5 | 82.0 | 12.8 |
| Chess set, plain | 28.0 | 28.8 | 6.6 |
| Chess set, glass and metal | 47.3 | 40.7 | 31.0 |
| Chess set, textured | 33.5 | 31.9 | 23.6 |

- **Fast math is not the answer for this kernel.** It is built without it to stay close to the CPU. Turning
  it on made the PTX 30% smaller and changed the time by -14% to +8%. In the kernels compiled for a scene
  approximate division and square roots alone give 1.05 to 1.71 times (phase 5).
- **Specialising the kernel to the scene gives 1.4-6 times.** It helps least where textures and
  transmission dominate. A cold compile of a feature set took 7.5-42 s; with a warm cache the first
  sample comes as fast as today.

### 2.3 The cost of a bounce

Milliseconds per sample on OptiX against the bounce limit.

| Stage | 1 | 2 | 3 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| `m1_features` | 11.0 | 18.0 | 21.1 | | 22.3 | |
| `guiding_room` | 11.0 | 23.7 | 36.6 | 46.9 | 77.2 | 91.3 |
| Chess set, plain | 15.1 | 23.9 | | | 27.4 | |

The second bounce costs 7-13 ms: as much as everything before it, camera ray included. Whatever is slow
is paid again at every hit.

### 2.4 What the compiled kernel looks like

`ucr_kernels.ptx` has 313,567 lines: 9 entry points, and 15 functions with 22 call sites between them
(`tools/bench/kernel_check.py`). `ucr_device_fn` is plain `inline` in `src/kernel/compat/cuda.h`, and the
compiler keeps these as real functions: the path tracer, the lights along a ray, light sampling and its
two helpers for reuse, shadow transmittance, the material interpreter, and eight of OpenPBR's (lobe value,
lobe pdf, lobe sample, sample, pdf). The largest stack frames are the path tracer's 2400 bytes, shadow
transmittance's 1888, the material interpreter's 1616, with its register file of 96 × 4 floats, and the
ray generation program's 968.

Read from the code, not timed one by one:

- **Kernel:** nothing is specialised to the scene; large structs travel by value (the scene view is 232
  bytes, a material 288); much state stays alive across each trace.
- **BSDF:** the prepared OpenPBR struct is over 500 bytes, and value, pdf and sampling each walk the
  nested lobes again.
- **Materials and textures:** a bytecode interpreter; textures are filtered in software.
- **Every bounce:** every sampler dimension comes from OpenQMC at every depth; analytic lights are
  intersected along every segment; the light tree is always walked; the dome is found by binary search;
  cut-outs are handled by tracing again.
- **Host:** one sample per launch, with a synchronise after each; the whole film is downloaded on every
  `Render()` (about 41 MB at 1080p); every mesh is its own acceleration structure under an instance;
  curve and sphere primitives are always declared.
- **CPU:** MSVC `/O2 /Ob2` without AVX2 or link-time optimisation; Embree in robust mode at medium build
  quality, one ray at a time; every mesh behind an instance.

## 3. What the sources say

- **Inline, and keep little alive.** NVIDIA's OptiX guidance: inline aggressively, local memory costs
  like global memory, keep state across a trace small, and values bound at compile time stop working
  once a pointer to them passes through a function that is not inlined.
- **OptiX-IR over PTX** is recommended, but one report on a 4090 with OptiX 9.1 found it 6.5% slower. It
  has to be measured here.
- **Reordering pays more as live state shrinks:** reported gains grow from 11% to 24% and from 55% to
  87%. Ours measured as a loss, which fits a kernel with much live state.
- **Megakernel over wavefront:** Dr.Jit measured wavefront 2.0-7.7 times slower on RTX hardware.
- **A cheaper OpenPBR is sanctioned.** The OpenPBR specification describes layering by albedo scaling;
  MaterialX uses a scalar multiple-scattering compensation; Cycles dropped its multiple-scattering GGX
  for the same.
- **Hardware texture filtering** cost about 1% of a frame in Dr.Jit's measurements.
- **For noise, not speed:** sampling the environment with MIS compensation gave 1.52 times lower error,
  and bounded visible-normal sampling about 1.9 times better efficiency on one scene.

## 4. Phased plan

Each phase ends with the parity tests green and its timings set against §2.1.

### Phase 0: measurement in the repository (built)

- `python3 tools/bench/bench.py BUILD_DIR [--backend optix|cpu|metal] [--noise]` renders the stages of
  §2.1 with `ucr_bench`, a small Hydra application, and prints each one's ms per sample, time to first
  sample, cost of the second bounce and, with `--noise`, noise per sample and noise × ms, beside the
  baseline and how much faster the build is. A run took about 25 minutes on OptiX with `--noise`
  and 15 on the CPU.
- `tools/bench/baseline.json` holds §2.1 for OptiX and the CPU on the machine named above;
  `--write-baseline` renews it. Metal has no baseline yet.
- `python3 tools/bench/kernel_check.py KERNELS.ptx [--max-calls N] [--max-frame BYTES]` counts the
  kernel's functions, the calls between them and the largest stack frame, and fails above the limits.
- Not built: viewport mode, edit latency and memory, which `docs/ARCHITECTURE.md` §13 also asks of a
  harness. Nothing runs in CI: the numbers need a quiet machine with a GPU.

### Phase 1: the structure of the OptiX kernel (built, but for its to-do)

**Measured: forced inlining of the kernels for every scene.** `ucr_device_fn` as always-inline on CUDA
(`UCR_CUDA_FORCE_INLINE`). Not kept for those kernels, for what it costs to compile; the kernels of
phase 2 have it. All *measured*, as §2.1:

| Stage | Before | Inlined | Faster |
|---|---|---|---|
| `m1_features` | 22.2 | 20.1 | 1.10 |
| `m2_materials` | 26.8 | 25.1 | 1.07 |
| `m2_patterns` | 4.9 | 3.8 | 1.30 |
| `m3_lights` | 34.8 | 31.4 | 1.11 |
| `guiding_room` | 76.7 | 63.8 | 1.20 |
| `dispersion` | 70.4 | 67.0 | 1.05 |
| `denoise_hard` | 9.9 | 7.7 | 1.28 |
| `chess_plain` | 27.0 | 23.2 | 1.16 |
| `chess_glass_metal` | 46.3 | 44.8 | 1.03 |
| `chess_textured` | 33.0 | 30.6 | 1.08 |
| `chess_textured_sss` | 41.2 | 39.2 | 1.05 |

- The kernel is then the ray generation program and seven of OpenPBR's functions, with 11 call sites.
  The 22 OptiX tests pass.
- It costs compile time: NVRTC takes about 90 seconds for the three kernel files, and the first render
  after a kernel change waited 108 seconds for OptiX to compile the pipeline (about 40 before, measured
  2026-12-22). OptiX caches the result, so it is paid once for each kernel and driver.
- Inlining by itself is a small gain. What it is needed for is phase 2: a value bound at compile time
  only removes code it can reach through inlined calls.

**Found: what a thread carries.** OptiX reports the memory a ray generation thread keeps across each
trace (its continuation stack; `UCR_VERBOSE=1` prints it): 5792 bytes before, 5056 inlined. Of
that the stack frame is 4448 bytes; the rest is presumably the registers alive at a trace. By their sizes
the frame is mostly structs a hit needs only until its shadow ray: the prepared BSDF (720 bytes),
OpenPBR's resolved inputs (308), the material and its slots (288 and 272, at the hit and again for
shadow rays), the hair BSDF (240), the scene view (232), the surface (144). The AOV state of the path
(528) is the one large struct that has to be carried.

- **A smaller frame alone changes nothing.** With the material interpreter as a called function the frame
  is 3440 bytes and the carried memory 4064, and every stage takes the same time. Not kept.
- **A bounce costs more than the first hit.** `m1_features`: 1.7 ms a sample for camera ray, surface and
  material alone (a debug view), 3.2 ms with lighting at the first hit and no bounce, then 5.8 ms more
  for each bounce, which is the same work on rays that no longer go the same way. `guiding_room`: 1.7,
  3.5, then 5.8 and 10.2 ms. This fits threads of a group running different code after the first hit,
  one after another, which is the cost shader execution reordering is made for. It is not proven.
- **Reordering does not pay while a thread is this heavy.** A reorder after each camera and bounce ray,
  keyed by hit and instance, makes `m1_features` 20.1 → 34.1 ms, `chess_plain` 23.2 → 44.5,
  `chess_textured` 30.6 → 48.0, `m3_lights` 31.4 → 40.9, `guiding_room` 63.8 → 82.4: moving 4 KB a thread
  costs more than the order gains.

**Order.** Phase 2 came before the rest of this phase: it had measured gains, and a scene's kernel
carries less, having no state for features the scene lacks. What follows is about those kernels.

**Found: a scene's kernel.** All *measured* on the kernels of phase 2.

- **A bounce no longer costs more than the first hit** where materials are plain. `m1_features`: 1.1 ms
  a sample for camera ray, surface and material, 1.2 ms with no bounce, then 1.35, 1.36 and 1.10 ms for
  the first three bounces. `chess_textured`: 1.9 and 3.4 ms, then 6.7, 8.0 and 4.4: textures and
  transmission are what a bounce pays for there (phases 3 and 4).
- **The stack frame is the material interpreter.** With no feature at all the frame is 2128 bytes: the
  interpreter's registers are 1536 of them and the material's slots 272. Neither is needed across a trace.

**Built: the material's inputs as a called function.** `ucr_material_inputs` (surface environment and
interpreter) is a function that is called in the kernels for a scene (`ucr_device_call_fn`,
`UCR_CUDA_CALLS`), and inline everywhere else. Its registers are then not part of what a thread
carries: 2464 → 928 bytes on `m1_features`, 3296 → 1728 on `chess_textured`, 3616 → 2016 on
`m2_materials`. ms per sample, as §2.1, fastest of three:

| Stage | Phase 2 | Inputs called |
|---|---|---|
| `m1_features` | 5.7 | 5.6 |
| `m2_materials` | 18.6 | 18.8 |
| `m2_patterns` | 0.88 | 1.10 |
| `m3_lights` | 9.5 | 9.2 |
| `guiding_room` | 13.6 | 10.9 |
| `dispersion` | 44.4 | 45.8 |
| `denoise_hard` | 2.8 | 2.8 |
| `chess_plain` | 6.7 | 4.8 |
| `chess_glass_metal` | 30.9 | 30.1 |
| `chess_textured` | 23.3 | 23.4 |
| `chess_textured_sss` | 28.8 | 28.9 |

- `guiding_room` is 1.25 and `chess_plain` 1.4 times as fast; `m2_patterns`, where every hit runs a
  program and little else, loses 0.2 ms to the call; the others are within what runs differ by.
- **An argument larger than a vector is on the caller's stack.** Passing the scene view, the surface and
  the ray differentials by value put 416 bytes back and took the gain away. The function is given the
  hit, from which it finds the surface a second time, and for the scene what the device makes it from
  again (`UcrSceneKey`: on OptiX the sample's time, the rest being the launch parameters).
- **Tests:** the 22 OptiX tests pass with every scene on such a kernel, and the 26 others, where the
  function is inline. Noise per sample was not measured again; the samples are the same.
- All of hit shading as one called function was tried as a closure: 10.2 ms on `m1_features`, since
  everything it shares with the path then lives on the stack (2208 bytes). A function for it has to be
  given the path's state by value, in pieces; that is not built.

**Measured: reordering** (`optixReorder` after each ray of a path but the first).

- **What it costs goes with what a thread carries.** On `m1_features` it adds 13.8 ms a sample at 2368
  bytes, 3.8 ms at 1184 and nothing measurable at 900.
- **The order by material gains nothing.** A hint of ten bits from the instance takes the same time as
  one bit for hit or miss, on every stage: all materials run the same interpreter and the same BSDF, so
  there is no code to bring together. What reordering gains is threads that are done being set aside.
- **It cannot be switched while rendering.** Kernels that have the call and are told by a launch
  parameter not to make it are half as fast (`m1_features` 5.6 → 11.8 ms). It is compiled in or left out.
- **It pays where a path is long and shading dear, and costs elsewhere** (the table below): 1.76 times
  on `dispersion`, 1.33 on `chess_glass_metal`, 1.22 on `chess_textured`, 1.17 on `m3_lights`; with it
  `denoise_hard` takes 5.9 ms for 2.6, `chess_plain` 6.2 for 4.7, `guiding_room` 12.3 for 10.2.
  Nothing a scene is known by before it renders says which.

**Built: both kernels, timed.** Where there is a compiler the device makes a second pipeline for a
scene, of kernels that reorder, once the first is there (in the background; with
`UCR_OPTIX_SPECIALISE=wait` before the first sample). The film's launches then go to the two in turn:
one launch each that is not counted, then rounds of one, the other, the other, the one, so that samples
getting cheaper as pixels stop count for neither. A launch that is timed is waited for. When each has
rendered for 0.1 s, or after four rounds, the faster renders the rest; reordering has to be faster by
5%. The timing is of a scene, its features and the film's size, and starts again when one of them
changes, with what was chosen before going first; the camera is not part of it
(`OptixDevice::timedPipeline`). `UCR_OPTIX_REORDER=0` leaves reordering and its kernels out, `=1`
renders with them untimed; `UCR_VERBOSE=1` prints what was chosen and both times. ms per sample, as
§2.1, fastest of three:

| Stage | Without reordering | Timed | Chosen |
|---|---|---|---|
| `m1_features` | 5.17 | 5.15 | without |
| `m2_materials` | 18.28 | 17.04 | reordering |
| `m2_patterns` | 1.06 | 0.98 | reordering |
| `m3_lights` | 9.01 | 7.71 | reordering |
| `guiding_room` | 10.23 | 10.23 | without |
| `dispersion` | 44.21 | 25.09 | reordering |
| `denoise_hard` | 2.62 | 2.62 | without |
| `chess_plain` | 4.74 | 4.75 | without |
| `chess_glass_metal` | 29.36 | 22.01 | reordering |
| `chess_textured` | 23.20 | 19.05 | reordering |
| `chess_textured_sss` | 28.54 | 25.02 | reordering |

- No stage is slower than without, and seven are 1.07 to 1.76 times as fast. Against the baseline of
  §2.1 the stages are now 1.6 to 7.5 times as fast.
- **The image is the same.** The two kinds of kernels render the same image byte for byte, and so does
  a render that is timed (five stages at 32 samples), so it does not matter which of them renders a
  sample. Noise per sample is the baseline's on every stage.
- **What it costs:** a second compile for each set of features (NVRTC 7 to 14 s, then from the cache),
  and while the timing runs half the launches are the slower kernel's, six launches at the least.
- **Tests:** the 22 OptiX tests pass with every scene timed (`UCR_OPTIX_SPECIALISE=wait`), and the
  parity, AOV and light tests as they run by default.
- This table's runs read 5 to 8% faster than the table above where nothing changed (`m1_features` 5.6
  and 5.17): another day's state of the machine, not looked into. Compare within a table.

**To do.**

- A scene that changes with every frame starts the timing over each time and never ends it; its
  launches go to both kernels in turn. What that costs in a viewport is not measured.
- Carry less: the slots (272 bytes) and what is left of the frame. After phase 4 the interpreter and the
  slots are gone for materials that are compiled, and their code differs by material, which is when the
  order by material can start to pay.

### Phase 2: specialise the kernel to the scene (built)

The film's kernels are compiled for what a scene and a frame use (`UCR_FEATURE_*`, as Metal's function
constants), by NVRTC on the machine that renders, with every function inlined
(`src/device/optix/kernel_compiler.h`). The film renders with the kernels for every scene until the
scene's own are there. All *measured*, as §2.1, with `UCR_OPTIX_SPECIALISE=wait`, which `bench.py` sets:

| Stage | Baseline | Scene's kernel | Faster | Second bounce | Noise × ms |
|---|---|---|---|---|---|
| `m1_features` | 22.2 | 5.7 | 3.9 | 1.4 | 0.54 |
| `m2_materials` | 26.8 | 18.6 | 1.4 | 5.1 | 1.9 |
| `m2_patterns` | 4.9 | 0.88 | 5.5 | 0.0 | 0.0 |
| `m3_lights` | 34.8 | 9.5 | 3.6 | 2.1 | 10.4 |
| `guiding_room` | 76.7 | 13.6 | 5.6 | 2.3 | 10.4 |
| `dispersion` | 70.4 | 44.4 | 1.6 | 1.4 | 91.8 |
| `denoise_hard` | 9.9 | 2.8 | 3.6 | 0.2 | 0.07 |
| `chess_plain` | 27.0 | 6.7 | 4.1 | 1.5 | 3.6 |
| `chess_glass_metal` | 46.3 | 30.9 | 1.5 | 5.2 | 36.2 |
| `chess_textured` | 33.0 | 23.3 | 1.4 | 7.9 | 7.7 |
| `chess_textured_sss` | 41.2 | 28.8 | 1.4 | 8.1 | 11.9 |

- **Noise per sample is the same** on every stage, to three digits, so the time for a given noise falls
  by the same factors.
- **It gains least where a scene uses most**: textures, transmission, and `m2_materials`, which has
  nearly every feature. Those stages are what phases 3 and 4 are for.
- **What a thread carries** falls from 5792 bytes to 2464 on `m1_features` and `guiding_room` and to
  3296 on `chess_textured`.
- **Tests:** the 22 OptiX tests pass with every scene on its own kernel; the parity, AOV and light tests
  also in the default mode, where a render starts on the kernels for every scene.
- **Compiling:** a set of features not seen before took 27 to 56 s with empty caches (NVRTC 5.5 to
  13.7 s of it, the rest OptiX), and 0.04 s from the caches after. The pipeline for every scene takes
  37 s once, as before.
- **The kernels for every scene** now read which features their pipeline is for, and are 1 to 3% slower
  than the baseline (`UCR_OPTIX_SPECIALISE=0`).
- **A compile needs OptiX's headers** on the machine (`OPTIX_ROOT`). Without them the features are a
  bound value of the OptiX-IR kernels, 1.4 to 2.2 times as fast as the ones for every scene (measured
  2026-12-22, not again here). `README.md` has the switches and what a package carries.
- **Not measured:** the first sample in the default mode against today's. With `=wait` and warm caches
  it is 0.54 to 0.69 s, and 2.9 s on the textured chess stages, as in the baseline.

### Phase 3: a fast BSDF beside the reference one (step A built on OptiX and the CPU)

Speed must not cost correctness, so the reference OpenPBR code stays, and a faster BSDF has to prove
itself against it, now and after every update of the reference.

**Measured: the BSDF's share after phase 2.** The kernels for a scene, without reordering, with the
BSDF replaced by a white Lambert one, and with every value and pdf computed twice. ms per sample:

| Stage | As it is | Lambert in its place | Value and pdf twice |
|---|---|---|---|
| `m1_features` | 5.23 | 2.91 | 5.94 |
| `m2_materials` | 18.30 | 4.47 | 20.75 |
| `m3_lights` | 9.00 | 4.04 | 10.40 |
| `guiding_room` | 10.48 | 6.13 | 10.81 |
| `dispersion` | 44.20 | 5.37 | 56.80 |
| `chess_plain` | 4.77 | 2.84 | 5.16 |
| `chess_textured` | 23.24 | 7.67 | 25.46 |

- The BSDF is at most 40 to 76% of a sample (88% on `dispersion`). At most, because Lambert also takes
  the glass and the subsurface paths away.
- Values and pdfs are 3 to 16% of a sample (29% on `dispersion`). Preparing the BSDF and sampling it
  are the larger part.
- The share is not small, so the phase went on.

**Built: the switch.** A render setting, `ucr:bsdf`, with the values `fast` (the default, below) and
`reference`; the environment variable `UCR_BSDF` sets its default, for tests that render everything with
either.

- The path tracer calls a small interface (`kernel/closure/bsdf.h`: prepare, emission, volume, value,
  pdf, sample) in place of the reference's entry points. Both BSDFs label their lobes alike.
- **OptiX:** part of the specialisation (`UCR_FEATURE_FAST_BSDF`). The kernels compiled for a scene
  hold the one that was asked for, and no hit pays for the choice. The kernels for every scene hold
  the reference, and the hand-over to the scene's own is the one that was there (below).
- **CPU:** one branch per hit, from the frame (`UCR_FRAME_FAST_BSDF`).
- **Metal:** the reference alone, as before. To do.
- Not a build option: the tests below need both in one binary.
- **Found:** a kernel must hold one prepared BSDF. A struct with both in it raised what an OptiX thread
  carries across a trace from 928 to 2400-2528 bytes and `m1_features` from 5.2 to 7.5 ms per sample,
  with either BSDF. So a kernel that knows its BSDF has that one's type alone.

**Built: `fast`, step A.** The reference's own code, put together differently.

- The reference is layers: the prepared BSDF, in it the fuzz, in that the coat, in that the six base
  lobes (`impl/openpbr_aggregate_lobe.h`), each layer holding the one below by type. `fast` is the
  layers from the prepared BSDF down to the coat compiled a second time, unchanged, in a namespace of
  their own, around our own aggregate of the base lobes (`kernel/closure/openpbr_fast_aggregate.h`).
  No file in `third_party/openpbr` is changed (`kernel/closure/openpbr.h` includes them twice).
- The six lobes are the reference's and so is every formula. The reference sets up and walks all six
  for every hit; ours only those whose colour is not zero for the material: no diffuse lobe for a
  metal, no multiple-scattering lobes where they have no weight, no thin-wall lobes but for a thin
  wall.
- A kernel that knows its scene has no thin-walled material has no thin-wall lobes at all. The material
  compiler marks a material that may be thin-walled (`UCR_MATERIAL_THIN_WALLED`), and the OptiX device
  compiles a scene's kernels with or without them (`UCR_FEATURE_THIN_WALLED`).
- **It gives the reference's numbers exactly, not to a tolerance.** A lobe that is left out has a
  colour of zero, and in the reference such a lobe weighs nothing, is never sampled and adds zero to a
  value and to a pdf. The sums are in the reference's order.
- **Found: on the GPU, code that is not there is worth more than code that is not run.** Leaving the
  lobes out by a test at run time alone gains nothing on OptiX (`m1_features` 5.16 to 5.06 ms,
  `guiding_room` 10.43 to 10.74). Without the two thin-wall lobes in the kernel: 4.63 and 7.21. Why a
  branch that is never taken costs this much in the megakernel is not looked into. It says where the
  rest of the BSDF's cost can be had: by knowing more when the kernel is compiled (phase 4, code by
  material), not by testing more when it runs.

ms per sample, as §2.1 but one run each, `reference` and `fast` in one sitting:

OptiX, RTX 4090:

| Stage | `reference`, no reordering | `fast`, no reordering | × | `reference`, timed | `fast`, timed | × |
|---|---|---|---|---|---|---|
| `m1_features` | 5.15 | 4.69 | 1.10 | 5.16 | 4.69 | 1.10 |
| `m2_materials` | 17.73 | 16.25 | 1.09 | 16.45 | 16.26 | 1.01 |
| `m2_patterns` | 1.06 | 1.02 | 1.04 | 0.98 | 0.94 | 1.04 |
| `m3_lights` | 9.01 | 8.35 | 1.08 | 7.71 | 7.03 | 1.10 |
| `guiding_room` | 10.45 | 7.21 | 1.45 | 10.44 | 7.21 | 1.45 |
| `dispersion` | 44.15 | 37.12 | 1.19 | 25.80 | 24.27 | 1.06 |
| `denoise_hard` | 2.63 | 2.30 | 1.14 | 2.62 | 2.30 | 1.14 |
| `chess_plain` | 4.73 | 4.23 | 1.12 | 4.72 | 4.23 | 1.12 |
| `chess_glass_metal` | 29.10 | 25.70 | 1.13 | 22.26 | 21.31 | 1.04 |
| `chess_textured` | 23.04 | 22.20 | 1.04 | 19.13 | 18.62 | 1.03 |
| `chess_textured_sss` | 28.35 | 26.95 | 1.05 | 25.32 | 24.32 | 1.04 |

- `fast` is faster on every stage: 1.04 to 1.45 times without reordering, 1.01 to 1.45 times as the
  device renders by default (reordering timed, phase 1). Most where the thin-wall lobes were most of
  what a hit walked (`guiding_room`), least where patterns and textures are most of a sample.
- `m2_materials` gains 1.09 times without reordering and 1.01 timed: with `fast` reordering was 4.6%
  faster, short of the 5% it has to win by, so the device kept the kernels without.
- What a thread carries across a trace is the same with both (928 bytes on `m1_features`).
- Against the baseline of §2.1 the stages are now 1.65 to 10.6 times as fast.

CPU, Ryzen 9 9950X3D, the faster of two runs each:

| Stage | `reference` | `fast` | × |
|---|---|---|---|
| `m1_features` | 120.6 | 110.1 | 1.09 |
| `m2_materials` | 106.2 | 96.6 | 1.10 |
| `m2_patterns` | 35.6 | 30.8 | 1.16 |
| `m3_lights` | 142.3 | 128.0 | 1.11 |
| `guiding_room` | 265.6 | 232.7 | 1.14 |
| `dispersion` | 207.2 | 183.2 | 1.13 |
| `denoise_hard` | 86.5 | 78.8 | 1.10 |
| `chess_plain` | 152.7 | 138.5 | 1.10 |
| `chess_glass_metal` | 193.8 | 173.5 | 1.12 |
| `chess_textured` | 193.1 | 179.1 | 1.08 |
| `chess_textured_sss` | 202.5 | 187.2 | 1.08 |

- 1.08 to 1.16 times on the CPU, where a lobe that is not walked is simply not paid for. The CPU's
  kernel holds both BSDFs and branches per hit; two instantiations of the path tracer were not tried.

- The image is the same: all eleven stages at 32 samples, byte for byte, with `reference` and `fast`
  on OptiX.

**Built: staying in sync.**

- The reference stays in `third_party/openpbr`, untouched and pinned to an upstream version. Taking a
  new version is a bump and a run of the tests. `fast` follows the reference's aggregate, which is 300
  lines; a change there that `fast` has not followed fails the first test below.
- **BSDF level**, in `tests/bsdf_test.cpp`: what `fast` prepares, its values, pdfs and samples against
  the reference's, for equality: 1,457,808 comparisons over 3012 materials, none differs. The materials are the test's own and 3000 random ones with
  every part there, gone or between, three in ten thin-walled; the views are from anywhere, the back
  too, with a path's throughput and wavelengths. The furnace, pdf and sample checks that were there
  run for both.
- **Render level:** nine materials rendered with both, two of them thin-walled, the images equal value
  for value, on the CPU and on OptiX (`bsdf_test` where the CPU renders, `cpu_bsdf_test`,
  `optix_bsdf_sync_test`). The golden stages with `fast` on the CPU against the images the reference
  rendered (`golden_test`, and `reference_bsdf_golden_test` with the reference), and the parity
  stages with `fast` on OptiX and the CPU (`optix_fast_bsdf_parity_test`; with the reference
  `optix_reference_bsdf_parity_test`), with the thresholds those tests have.
- The OptiX tests render with the kernels for a scene from the first sample
  (`UCR_OPTIX_SPECIALISE=wait`), since the others hold the reference. Checked that they would notice:
  with the diffuse lobe taken out of `fast` in the kernels, `optix_bsdf_sync_test` fails on every
  material that has one.
- **Found: the kernels for every scene and a scene's own do not render the same image**, with the
  reference BSDF and before this phase: 0.5 and 1% of the bytes of `m2_materials` and
  `chess_textured_sss` differ at 32 samples. So a render in the default mode, which starts on the one
  and goes on with the other, differs a little from run to run, and only `=wait` gives the same image
  every time. The comparison of images above is therefore not made on a GPU in the default mode (it
  failed there once, on the subsurface material, for this reason). Why the two differ is not looked
  into; both are compiled without fused multiply-add.
- **Tests:** all 52 pass with `fast` as the default. Before it was, all 51 there were then passed
  with `reference`; with `fast` and `=wait` forced on every test 50 passed and `optix_latency_test`
  waited 8.9 s for the scene's kernels before its first image, which is what `=wait` does.
- After a change to a kernel's source every scene's kernels are compiled again, and the OptiX tests
  wait for that: `optix_light_test` took 747 s with empty caches and 33 s with them filled.

**To do.**

- Metal: `fast` as a function constant, and the two tests there. Nothing of this phase was built or
  run on Metal, and its kernels read the reference through the same interface as before.
- Step A as it was planned had more in it: one flat struct, and value and pdf in one pass. Not built.
  Values and pdfs are 3 to 16% of a sample (above), so one pass for both can gain less than that, and
  what the GPU pays for is the code that is there more than the work that is done.
- The coat and the fuzz are left out by scene (`UCR_FEATURE_COAT_FUZZ`), not by material: a scene with
  one coated material walks the coat's code for every hit. On OptiX that waits for code by material
  (phase 4), where it is known when the kernel is compiled. On the CPU, where every feature is always
  compiled in, a test at run time pays: an earlier prototype that chose per hit between the reference
  and a copy of it without coat, fuzz, translucency and dispersion rendered 20 to 36% faster there (and
  10 to 13% slower on OptiX). Its images differed from the reference's in the last bit in up to 0.06% of
  the pixels, so it is not the same numbers and needs a threshold of its own: a step B decision.
- Both tests in CI on every backend.

**Step B: approximations, only if step A is not enough.**

- Each place where `fast` would compute something other than the reference (§3 names candidates the
  OpenPBR specification and MaterialX describe) is its own decision, with its gain and its error
  measured alone, and its own threshold in the tests. None is taken.

**The default** is `fast` (decided 2026-12-25), since it passes both tests on every stage on OptiX and
the CPU and is the same image. `reference` stays as the oracle and one setting away. What the default
now rests on:

- The material compiler's mark for a thin-walled material. A material that is thin-walled without it
  would render without its thin-wall lobes in a scene's kernels on OptiX, and nothing would say so.
  Every write to that input goes through the compiler today, and two thin-walled materials are in the
  tests.
- `fast` following the reference's aggregate after an update of OpenPBR; the tests fail until it does.
- On Metal, and on OptiX where no kernels can be compiled for a scene, `fast` renders as `reference`.

### Phase 4: compiled materials and hardware textures

- Turn each material's bytecode into straight-line code and compile it into the specialised kernel of
  phase 2. The interpreter stays for the generic kernel and the other backends.
- Use texture objects on OptiX behind `texture_sample.h`. Filtering then differs slightly from the CPU;
  the parity bar is statistical and has to hold.

### Phase 5: what every bounce pays (light sampling built on OptiX, the sequence everywhere)

Without light sampling (the choice of a light, a point on it, the BSDF towards it and the shadow ray) a
sample took about half the time or less on scenes with plain materials. Two changes, neither of which changes the image:

- **The kernels compiled for a scene leave out the light code it has no use for** (`UCR_FEATURE_LIGHT_*`,
  `UCR_FEATURE_SOLIDS`): light types it lacks, shaping, light linking, diffuse and specular multipliers,
  and the second trace that finds the inside of points and curves, which followed every ray, shadow rays
  too. A thread carries 64 bytes less across a trace.
- **The Sobol sequence in straight code** (`kernel/util/random.h`): the same numbers as OpenQMC's, whose
  loop over a table in local arrays costs more on OptiX and the CPU. `random_test` compares the two: every
  index of the four dimensions, and four million draws.

*Measured* on OptiX without reordering, each before and after in one sitting, ms per sample:

| Stage | Before | After | Faster |
|---|---|---|---|
| `m1_features` | 4.72 | 4.28 | 1.10 |
| `m2_materials` | 17.01 | 16.41 | 1.04 |
| `m2_patterns` | 1.05 | 0.88 | 1.19 |
| `m3_lights` | 8.38 | 7.59 | 1.10 |
| `guiding_room` | 7.82 | 6.48 | 1.21 |
| `dispersion` | 37.30 | 35.40 | 1.05 |
| `denoise_hard` | 2.32 | 2.12 | 1.09 |
| `chess_plain` | 4.24 | 3.58 | 1.18 |
| `chess_glass_metal` | 25.79 | 24.43 | 1.06 |
| `chess_textured` | 23.05 | 21.91 | 1.05 |
| `chess_textured_sss` | 27.68 | 26.36 | 1.05 |

All 11 stages render byte-identical images at 32 samples. Some stages vary by a few percent between
runs: one of three had `chess_textured` 1.5% slower, and a first run had `m2_materials` 1.17 times as fast. On the CPU, where only the sequence changed, `m1_features`,
`chess_plain`, `m3_lights` and `chess_textured` are 1.05 to 1.08 times as fast. Metal has the new sequence
too, not built or measured there.

What was tried and not kept, on the same stages:

| Tried | Result |
|---|---|
| A cheap generator (a hash) in place of the sequence, at every depth | 2-3% less time, and white noise. Not worth it |
| The sequence as a function that is called, not inlined | 4-5% slower |
| Lights and tree nodes by reference, to load only what is read | 1-7% slower |
| The light loop split: first find the light a ray meets, then shade it | no difference |
| An index over the dome's table, so that a search takes a few steps in place of 19 | 1% at most on OptiX and the CPU |

The index stands in for the alias table planned here, which would also lose the stratification that the
table's order along a Hilbert curve keeps. Since a search that is all but free gains 1%, neither is needed.

A trap for later probes: a generator that gives neighbouring pixels the same numbers makes their rays run
alike, and halved the time of `m1_features`. With numbers of its own for each pixel the same generator
gained 2-3%.

**The pick of a light, made cheaper (2026-12-25).** Doing the pick twice added 1.7 ms to `m1_features`, which
has 3040 emissive triangles and 12 levels of light tree, and 1.1 ms to `m3_lights`, which has six lights.
A second point on the light added 0.2 and 0.9 ms, a second MIS probability 0.1 and 0.4 ms. Three changes to
`kernel/light/light_tree.h`:

- a node's importance takes no divisions, and square roots that are good to about a last bit
  (`ucr_fast_sqrt`): it only decides which light is picked, and the same function gives the probability
  that the result is divided by;
- a node holds the centre and the size of its bounds in place of their corners, 48 bytes in place of 64;
- each level reads the tree once, not twice.

| Stage, *measured* on OptiX without reordering | Before | After | Faster |
|---|---|---|---|
| `m1_features` | 4.27 | 3.57 | 1.20 |
| `m3_lights` | 7.59 | 6.65 | 1.14 |
| `m2_materials` | 15.70 | 14.60 | 1.08 |
| `dispersion` | 35.39 | 33.46 | 1.06 |

The CPU gains 1% at most. Stages without a tree render the same image as before. In the others a random number that falls next to the
border between two lights can pick the other one: at 32 samples 2 to 9% of the image's bytes differ, and at
2048 samples the mean and the noise per sample are the same to four digits. Tried and not kept: 4 and 8
children to a node (3 to 21% slower than two: the arithmetic is what costs, not the reads), and going down
far, narrow clusters by power alone (3 to 10% on `m1_features` with the old square roots, slower on
`m3_lights`).

**Approximate division and square roots (built 2026-12-26).** The kernels were compiled with exactly rounded
division and square roots. With NVRTC's approximate ones (`--prec-div=false --prec-sqrt=false`, good to
about two last bits), on top of the above:

| Stage | Exact | Approximate | Faster |
|---|---|---|---|
| `m1_features` | 3.57 | 2.38 | 1.50 |
| `m2_materials` | 14.60 | 12.00 | 1.22 |
| `m2_patterns` | 0.86 | 0.82 | 1.05 |
| `m3_lights` | 6.63 | 3.88 | 1.71 |
| `guiding_room` | 6.10 | 4.04 | 1.51 |
| `dispersion` | 33.38 | 21.74 | 1.54 |
| `denoise_hard` | 2.10 | 1.70 | 1.24 |
| `chess_plain` | 3.55 | 2.69 | 1.32 |
| `chess_glass_metal` | 24.60 | 20.82 | 1.18 |
| `chess_textured` | 21.34 | 18.88 | 1.13 |
| `chess_textured_sss` | 26.00 | 22.58 | 1.15 |

Fused multiply-add would give another 5% (`m1_features` 2.28, `m3_lights` 3.65, `dispersion` 20.60). The mean of
an image moves by less than 0.01%, and noise per sample by at most 0.2% (`dispersion`, which renders its own
512 samples whatever it is asked for, has no noise figure). This corrects §2.2, which measured fast math on
the kernels for every scene, where other costs hid it.

On by default since 2026-12-26, in every OptiX kernel alike; `UCR_CUDA_EXACT_DIVISION=ON` builds them exact.
All kernels alike matters: in a first trial only the kernels compiled for a scene were approximate, and
`optix_aov_test`, `optix_displacement_test` and `optix_volume_test` failed, since a render starts on the
kernels for every scene and two renders changed over at different samples. With both alike they pass with
their limits as they were, and a render that waits for its scene's kernels repeats to the last bit.
[PARITY.md](PARITY.md) has what it does to single evaluations.

To do:

- Cut-outs in an any-hit program on flagged geometry only.
- If noise per sample allows more: MIS-compensated environment sampling, bounded visible-normal sampling.

### Phase 6: reordering and the host

- Shader execution reordering is on for the scenes it pays for (phase 1, built). Left: the order by
  material, once materials have code of their own (phase 4).
- Several samples per launch in final-frame mode, without a synchronise per sample.
- Download the film only when a frame is shown or written.
- One acceleration structure for all static meshes; declare curve and sphere primitives only when the
  scene has them.

### Alongside: the CPU

Independent of the phases above, and cheap. Profile first, since §2.4's CPU points are read from the code.

- AVX2, link-time optimisation, and forced inlining as on the GPU.
- Embree without robust mode and at high build quality, each measured and checked for leaks at edges.
- No instance level for meshes used once.
- Phase 3 may be the largest CPU gain, since OpenPBR calls are about half of a CPU sample. Its first
  step gives 1.08 to 1.16 times there; leaving out coat, fuzz and translucency by material is the next
  (phase 3, to do).

### Not planned

- A wavefront integrator (§3).
- A choice per hit between a lean and a full BSDF on the GPU: specialisation does the same at compile
  time without the branch. (Phase 3's switch is per render, and compiled in.)
- Turning the light tree off by default.

## 5. Open decisions

1. **The BSDF: decided 2026-12-24.** The reference OpenPBR implementation stays. A fast one may go
   beside it, behind a switch, if tests keep it in sync with the reference (phase 3). Still open: whether
   step B is ever wanted, which the measurements after step A decide. `fast`, which gives the
   reference's numbers on OptiX and the CPU, is the default since 2026-12-25.
2. **One kernel source.** Phases 1-3 keep it. Phase 4 adds texture code and generated material code that
   exist only on OptiX. Is that acceptable?
3. **The harness: decided 2026-12-24.** It is in `tools/bench` (phase 0).
4. **Approximate division and square roots on OptiX: decided 2026-12-26.** They are the default, with a
   build option for exact ones (phase 5).
