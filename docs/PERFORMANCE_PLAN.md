# Faster samples on OptiX and the CPU: measurements and plan

State 2026-12-28: phase 0 (`tools/bench`) and phase 2 (kernels for a scene's features, 1.4 to 5.6 times)
are built; of phase 1 a thread of those kernels carries 256 to 512 bytes, all that a hit works out being
in one function that is called where materials are dear (up to 1.48 times), and the device times a
scene's kernels with and without reordering and keeps the faster (up to 1.76 times); of phase 3 a fast
BSDF is built beside the reference one on OptiX and the CPU, with the reference's numbers but for
rounding, compiled for each kind of material, and is the default (step A, then kinds and less to carry:
up to 2.7 times more on OptiX, but 0.8 on one stage, and 1.25 to 1.6 times on the CPU), and draws its
direction before it evaluates anything (1.0 to 1.6 times on the stages on OptiX, 2.7 on car paint,
nothing on the CPU); phase 4, code for
each material and the GPU's texture units, is built on OptiX (up to 1.45 times on the textured stages, 2
to 5 times on two with programs on plain materials); of phase 5 light sampling costs less, with the same
image (1.04 to 1.21 times as fast on OptiX, 1.05 to 1.08 times on the CPU), and picking a light too (up
to 1.20 times on OptiX), and approximate division and square roots are the default on OptiX (1.05 to 1.71
times), and a scene's kernels keep nothing on a thread's stack and have denormal numbers as zero (1.06 to
1.60 times); of phase 6 the launches of a call are waited for once and the film is copied only when it is read
(1.02 to 1.25 times), a launch traces several samples side by side and a scene's kernels have lost more code
that they never ran (1.2 to 2.3 times together), and threads are ordered by material after each ray while a dome's
texture is sampled through an index (up to 1.2 times), and a path carries less across its rays (1.1 to 1.5 times);
scenes with large textures start 2.6 to 3.2 times as soon; the CPU's
kernels are compiled for AVX2 with more inlining (1.03 to 1.07 times), and by clang-cl where there is one, with
texture filtering and light weights written for AVX2 (1.2 to 1.5 times together);
the rest is a proposal. Numbers marked *measured* are from this renderer on an RTX 4090 (driver 621.47)
and a Ryzen 9 9950X3D (16 cores, 32 threads); the others are the sources' own. Targets are goals, not
predictions.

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
3. **Then compile materials and use the GPU's texture units** (phase 4, built on OptiX), and trim the
   smaller costs every bounce pays: sampler dimensions, the analytic light loop, the light tree walk, the
   dome search.
4. **Reordering and launch batching come last.** They only pay once a sample is cheap.
5. **MSVC's options and Embree's settings give the CPU little:** 1.03 to 1.07 times together. Its time is in
   the kernels, and clang makes faster code of those than MSVC does.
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
- **Host (before phase 6):** one sample per launch, with a synchronise after each; the whole film is
  downloaded on every `Render()` (about 41 MB at 1080p); every mesh is its own acceleration structure
  under an instance; curve and sphere primitives are always declared.
- **CPU (before the settings under "Alongside"):** MSVC `/O2 /Ob2` without AVX2 or link-time
  optimisation; Embree in robust mode at medium build quality, one ray at a time; every mesh behind an
  instance.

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
  everything it shares with the path then lives on the stack (2208 bytes). As a function given the path's
  state and nothing else it pays, once so little else is carried (below).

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

**Built: both kernels, timed** (what counts was changed on 2026-12-27, below). Where there is a compiler
the device makes a second pipeline for a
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
- **Changed 2026-12-27: nothing counts before the GPU is awake.** After the seconds a scene's kernels take to
  compile, the GPU has gone to its lowest clocks (210 MHz for 2745), and the timing was over before it had
  left them. A scene's first render could then keep the slower kernels: 2.68 ms a sample for 1.48 on a
  scene of car paint, in two of three first renders. Now the launches of the first 0.25 s do not count, and
  neither does what came before a round that took less than 0.8 of those until then. Two of two first
  renders since chose right.
- This table's runs read 5 to 8% faster than the table above where nothing changed (`m1_features` 5.6
  and 5.17): another day's state of the machine, not looked into. Compare within a table.

**Built: a hit as one called function** (2026-12-26, after phase 3's kinds and less to carry).

- **Measured first: what a carried byte costs.** With reordering on, 256 bytes more in the ray generation
  program, written and read and of no other use, cost 1.2 to 1.6 ms a sample on `m3_lights`, 2.0 to 2.7
  on `m2_materials`, `chess_textured` and `chess_glass_metal`. The scenes that carried 670 to 900 bytes
  had milliseconds to gain.
- **`ucr_shade_hit`** has all of a hit: the surface, the material's inputs, the light sample, the closure and
  the path set up to go on. What a path is between two hits is one struct, `UcrPath`, and what the hit leaves
  to its shadow ray another, `UcrNext`; the function gets both by address, the hit as five numbers, and for
  the scene what the device makes it from again. The 272 bytes of slots and the closure's query and
  result are on its own stack, which is gone before the next ray.
- **It is called only where a closure is a call** (then: a coat, fuzz or transmission; since 2026-12-27 only in
  scenes with more than six such kinds, phase 3). Called around plain
  closures it cost `m2_patterns` 0.27 ms of 0.71, since the path then has to be in memory. Inlined, the
  rest of the change still gains there.
- **A cut-out's opacity is a called function too** (`ucr_opacity_at`): a shadow ray through a material with
  a program had a second set of slots on the stack. Without that `m2_materials` takes 6.8 ms for 4.85.
- **Again every field had to be set on every way through.** With `UcrNext` left unset where a hit ends early,
  `m1_features` took 1.52 ms for 1.32 and carried 288 bytes for 256.

ms per sample, before and after in one sitting, and the bytes carried in the kernel that reorders:

| Stage | Before, no reordering | Before, reordering | After, no reordering | After, reordering | Bytes | Before, best | After, best | × |
|---|---|---|---|---|---|---|---|---|
| `m1_features` | 2.38 | 1.35 | 2.43 | 1.32 | 256 → 256 | 1.35 | 1.32 | 1.02 |
| `m2_materials` | 7.17 | 8.06 | 6.91 | 4.85 | 896 → 480 | 7.17 | 4.85 | 1.48 |
| `m2_patterns` | 0.81 | 0.77 | 0.71 | 0.71 | 544 → 480 | 0.77 | 0.71 | 1.08 |
| `m3_lights` | 5.00 | 1.97 | 4.93 | 1.91 | 256 → 256 | 1.97 | 1.91 | 1.03 |
| `guiding_room` | 3.27 | 2.05 | 3.51 | 2.13 | 256 → 256 | 2.05 | 2.13 | 0.96 |
| `dispersion` | 20.03 | 11.61 | 19.69 | 9.28 | 832 → 512 | 11.61 | 9.28 | 1.25 |
| `denoise_hard` | 2.12 | 4.54 | 2.20 | 3.16 | 800 → 480 | 2.12 | 2.20 | 0.96 |
| `chess_plain` | 2.09 | 1.55 | 2.12 | 1.57 | 224 → 256 | 1.55 | 1.57 | 0.99 |
| `chess_glass_metal` | 11.25 | 7.38 | 12.34 | 6.92 | 672 → 416 | 7.38 | 6.92 | 1.07 |
| `chess_textured` | 10.58 | 8.13 | 10.97 | 7.13 | 800 → 512 | 8.13 | 7.13 | 1.14 |
| `chess_textured_sss` | 14.76 | 12.14 | 15.20 | 11.04 | 800 → 512 | 12.14 | 11.04 | 1.10 |

- **The image is the same**, byte for byte, on all eleven stages on OptiX at 32 samples, and on the two
  compared on the CPU.
- With the reference BSDF the image is the same as before too (two stages), and `chess_glass_metal` takes
  10.8 ms for 13.2.
- **It gains less than the bytes alone promise** on most stages: 256 fewer give `chess_glass_metal` 0.5 ms, not
  2.5. The path in memory and the call have their own cost; how it divides is not measured.
- `guiding_room` and `denoise_hard` lose 0.08 ms each, and the CPU, where all of it is inline, 1%
  (`chess_plain` 97.4 → 98.7 ms, `m2_materials` 65.5 → 66.5, `chess_glass_metal` 129.7 → 130.5).
- **Tests:** all 56 pass on Windows with OptiX and the CPU. Not built or run on Metal.

**To do.**

- A scene that changes with every frame starts the timing over each time and never ends it; its
  launches go to both kernels in turn. What that costs in a viewport is not measured.
- Carry less still: of the 280 to 340 bytes the path has in memory where the hit is called, the ray's
  differentials are 52 and of use to the first hit only, and what is left to the shadow ray 52 more, of no
  use once it is traced. The two could share their place.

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
- **Metal:** a function constant (`UCR_METAL_CONSTANT_KINDS`): the kinds of the scene's materials, at
  most four, and 0 for the reference. The pipeline compiled for a scene holds the fast BSDF for those
  kinds, with all of it inlined; the pipeline for every scene and interactive frames hold the reference
  (`docs/BENCHMARKS.md`, "A scene's own pipeline").
- Not a build option: the tests below need both in one binary.
- **Found:** a kernel must hold one prepared BSDF. A struct with both in it raised what an OptiX thread
  carries across a trace from 928 to 2400-2528 bytes and `m1_features` from 5.2 to 7.5 ms per sample,
  with either BSDF. So a kernel that knows its BSDF has that one's type alone.

**Built: `fast`, step A.** The reference's own code, put together differently.

- The reference is layers: the prepared BSDF, in it the fuzz, in that the coat, in that the six base
  lobes (`impl/openpbr_aggregate_lobe.h`), each layer holding the one below by type. `fast` is the
  layers from the prepared BSDF down to the coat compiled again, unchanged, in a namespace of
  their own, around our own aggregate of the base lobes (`kernel/closure/openpbr_fast_aggregate.h`).
  No file in `third_party/openpbr` is changed. Since the kinds below this is done for each kind of
  material, and the thin-wall lobes are a part of a kind like the others.
- The six lobes are the reference's and so is every formula. The reference sets up and walks all six
  for every hit; ours only those whose colour is not zero for the material: no diffuse lobe for a
  metal, no multiple-scattering lobes where they have no weight, no thin-wall lobes but for a thin
  wall.
- A kernel that knows its scene has no thin-walled material has no thin-wall lobes at all. The material
  compiler marks a material that may be thin-walled (`UCR_MATERIAL_THIN_WALLED`).
- **It gave the reference's numbers exactly** (since the kinds, but for rounding). A lobe that is left out has a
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

**Built: a BSDF for each kind of material** (2026-12-26). All *measured* on an OptiX kernel for the scene.

- **Found: code that is there and not run is most of what a BSDF costs.** `chess_plain`, whose materials
  are all plain, takes 2.67 ms a sample; with the coat's code compiled in and never run 7.7, with
  transmission's 4.3, with coat, transmission and metal 14.1. The paths are not longer for it. The layers are
  why: fuzz, coat and base each hold the one below, for the value, the pdf and the sample. OpenPBR's table
  lookups are 0.1 to 0.3 ms.
- **So a scene's kernel has the fast BSDF once for each kind of its materials.** The material compiler
  says which parts a material may have (`UCR_PART_*`: coat, fuzz, transmission or subsurface, dispersion,
  metal, thin film, thin wall), the device makes the list of kinds from that (`bsdfKinds`,
  `device/scene_tables.h`), and a hit goes to the first kind with every part its inputs need
  (`kernel/closure/bsdf.h`). A kind has no code for a part it lacks: OpenPBR's switches leave out what they
  can, and where there is none the input is written as the constant zero (`closure_call.h`).
- **A hit asks once.** Value and pdf towards the light and the next direction come from one call, so
  that a kind can be one function. Kinds with a coat, fuzz or transmission are called: inlined,
  `chess_glass_metal` takes 13.6 ms for 11.7 (no longer so with the direction drawn first, below). A plain
  one is inlined: called it costs 2 ms more. There is one
  plain kind a scene: two copies of it, with metal and without, cost `guiding_room` 0.2 ms and
  `m3_lights` 0.5.
- **Found: OpenPBR's fuzz layer is of use where there is no fuzz.** Where the layers below it have nothing to
  sample by (a nearly black metal at a grazing angle), the reference samples the fuzz for half of the
  paths, there or not, and so finds the little that is still reflected. A kind with a coat and no fuzz
  leaves such a hit to it. A plain kind has neither layer, as Adobe's own switch for the two has it, and
  loses that light: 2e-6 of what random materials reflect, and at most 0.002 of the light in one view.
- **Found: a result left undefined on one way through costs every way.** With fields set only where they
  are asked for `chess_plain` took 3.6 ms for 2.7.
- The CPU has seven kinds, always the same ones, and picks per hit in the same way.
- **The numbers are the reference's but for rounding.** A layer that is not there is a multiplication
  less. `bsdf_test` and `bsdf_kinds_test` hold fifteen kinds to Adobe's code with the same switches set: value,
  pdf, sample, emission and the medium behind the surface agree to 1.2e-7 of a value. (With other switches
  the reference differs from itself by more: with dispersion compiled in, light refracted without
  it is worked out by another formula.) Images of scenes with one plain kind are the same byte for byte; in
  the others 1 to 6% of the bytes differ in their last bits, and the odd path goes another way.

**Built: less to carry** (2026-12-26; a hit as one called function, phase 1, came after it). What a thread has in memory across a trace turned out to be there for
code the scene does not run:

- 240 bytes were the hair BSDF, in kernels for scenes without hair (now `UCR_FEATURE_HAIR`);
- 356 were a material's inputs, the ray's differentials and the texture table, in memory for the call of
  the material's program, where no material has one (now `UCR_FEATURE_MATERIAL_CODE`);
- and the path is set up to go on before the shadow ray is traced, not after, so nothing of the hit is kept
  for it. Alone this changes little.

Together 864 bytes fall to 256 where materials are plain, and to 670 to 900 where they have programs or
a kind that is called. By itself that changes a sample's time either way. **What it does is make
reordering pay** (phase 1), which moves those bytes: on nine of eleven stages, where it was three.

ms per sample at the committed state before (kernels of phases 1 to 5) and after, in one sitting. The
device times both kinds of kernel and keeps the faster, so the columns to compare are the last two:

| Stage | Before, no reordering | Before, reordering | After, no reordering | After, reordering | Before, best | After, best | × |
|---|---|---|---|---|---|---|---|
| `m1_features` | 2.42 | 4.01 | 2.37 | 1.35 | 2.42 | 1.35 | 1.79 |
| `m2_materials` | 11.90 | 15.32 | 7.18 | 8.05 | 11.90 | 7.18 | 1.66 |
| `m2_patterns` | 0.82 | 0.78 | 0.81 | 0.78 | 0.78 | 0.78 | 1.00 |
| `m3_lights` | 3.92 | 5.30 | 5.00 | 1.97 | 3.92 | 1.97 | 1.99 |
| `guiding_room` | 4.08 | 9.96 | 3.27 | 2.05 | 4.08 | 2.05 | 1.99 |
| `dispersion` | 21.56 | 22.09 | 20.04 | 11.61 | 21.56 | 11.61 | 1.86 |
| `denoise_hard` | 1.71 | 5.37 | 2.13 | 4.53 | 1.71 | 2.13 | 0.80 |
| `chess_plain` | 2.68 | 5.58 | 2.09 | 1.56 | 2.68 | 1.56 | 1.72 |
| `chess_glass_metal` | 20.78 | 19.93 | 11.15 | 7.34 | 19.93 | 7.34 | 2.72 |
| `chess_textured` | 18.72 | 18.03 | 10.59 | 8.14 | 18.03 | 8.14 | 2.21 |
| `chess_textured_sss` | 22.41 | 23.39 | 14.77 | 12.14 | 22.41 | 12.14 | 1.85 |

- **`denoise_hard` is slower, by a quarter.** Its material has a program, so little of the above helps it.
  The one closure call and the constants for absent parts each cost it something; none of the parts
  does by itself. Not explained.
- **The time of one kernel without reordering is not smooth in what is in it.** `m3_lights` takes 5.0 ms
  without the hair code and 3.4 with it, never run, from half the PTX. It comes from OptiX's own compiler.
  With reordering the kernel without hair is the faster on every stage. So a change of this kind has to be
  timed on every stage, both ways.
- Kernels compile faster: `chess_glass_metal` 5.2 s for 9.5.
- **OptiX (driver 621.47) compiled some of these kernels wrongly**: in frames with AOVs, a pointer to the frame's
  AOVs that might be null was at times taken for null, and up to two thirds of the light was in no light
  path expression, while the image was right. The PTX was not at fault. A scene's kernels are now for
  frames with AOVs or for those without, and have no such pointer (`kernels.cu`). The parity and AOV
  tests see this kind of error; an image alone does not.

CPU, Ryzen 9 9950X3D, two runs each, which agree to 1%:

| Stage | Before | After | × |
|---|---|---|---|
| `m2_materials` | 90.4 | 65.8 | 1.37 |
| `m3_lights` | 119.0 | 80.9 | 1.47 |
| `guiding_room` | 214.4 | 134.2 | 1.60 |
| `chess_plain` | 130.4 | 99.1 | 1.32 |
| `chess_glass_metal` | 161.6 | 128.5 | 1.26 |
| `chess_textured` | 170.9 | 136.2 | 1.25 |

All 56 tests pass on Windows with OptiX and the CPU. Nothing of this was built or run on Metal.

**Built: the direction first** (2026-12-27).

- **Found: Adobe's sampler holds the evaluation many times over.** Each lobe that can be picked draws its
  direction and then has the value and the pdf of all the other lobes worked out behind it, in code of its own:
  18,900 lines of PTX for a kind with coat and glass, and 770 to 880 bytes of stack. That is why such a
  closure had to be a call, and the hit around it.
- **So `fast` picks the lobe, draws the direction, and evaluates once** (`kernel/closure/openpbr_fast_sample.h`).
  The lobe picked and the direction are worked out by the reference's own functions from the same random
  numbers. Value and pdf then come from the code that answers for the light, one time for all lobes. The stack
  is 28 bytes.
- **It is not the reference's arithmetic any more, only its result.** The reference takes the value of the
  lobe it drew from the half vector it drew; we work the half vector out from the direction. For a very smooth
  surface the two round differently. The tests now ask for the reference's lobe and direction, and for the
  density and value the reference itself gives for that direction, within 2e-5. Over two sets of 288,000
  comparisons, one of them with roughness up to 0.1, none differs. The weights of the samples, summed over a
  set, are 4e-5 from the reference's on ordinary materials and 3e-5 on smooth ones.
- **Found: a mirror seen within a hundredth of a degree of edge-on has no density left to divide by.** The
  reference's own pdf loses the lobe to rounding there, and value over pdf came to 1e11. Above 100 the sample
  is given weight one, which is what such a mirror reflects.
- **And that has to go by the light the path still has of each colour.** Behind dispersive glass a path has one
  colour left, and a direction drawn for it may rightly weigh a million for the others. Asked of every
  colour alike the limit took 0.13% of the light from a dispersive sphere. The comparison of images found it
  (`cpu_bsdf_test`), not that of single samples, whose paths had some of every colour; they now have paths of
  one colour, and glass that spreads colours widely.
- **Large kinds are inlined now**, with one evaluation in a loop of two turns, the light's and the
  sample's, and so is the hit. Called, the same code is up to 1.35 times as slow (`denoise_hard`), and no
  stage is faster for it. Each inlined kind takes the compiler longer: at eight large kinds the
  sample time is the same and NVRTC takes 19 s for 8, so with more than six they are called, as before
  (`bsdfKindsCalled`, `device/scene_tables.h`). `UCR_OPTIX_CLOSURES=called` or `=inlined` sets it by hand.
- What is kept for exactness and costs: a coated kind without fuzz still samples the fuzz where nothing else
  is left (above). That is 13% of a scene of car paint. As a call it is slower still, and drawing by the
  cosine there instead would give 5% back for directions that are not the reference's.

ms per sample, before and after in one sitting, as rendered by default (reordering timed):

| Stage | Before | After | × |
|---|---|---|---|
| `m1_features` | 1.27 | 1.21 | 1.05 |
| `m2_materials` | 3.72 | 3.33 | 1.12 |
| `m2_patterns` | 0.127 | 0.128 | 0.99 |
| `m3_lights` | 1.82 | 1.58 | 1.15 |
| `guiding_room` | 2.00 | 1.82 | 1.10 |
| `dispersion` | 7.26 | 5.64 | 1.29 |
| `denoise_hard` | 1.01 | 0.90 | 1.12 |
| `chess_plain` | 1.30 | 1.24 | 1.05 |
| `chess_glass_metal` | 6.44 | 4.00 | 1.61 |
| `chess_textured` | 5.20 | 4.81 | 1.08 |
| `chess_textured_sss` | 7.37 | 6.29 | 1.17 |
| car paint and glass (not a stage) | 4.04 | 1.48 | 2.72 |

- Every stage is faster but `m2_patterns`, which has no such material and is the same. A scene's first
  quarter of a second goes to waking the GPU for the timing (phase 1): 2000 samples of that stage, which
  take 0.26 s, take 0.03 s more.
- **The image is the same but for rounding.** On seven stages, the car paint and two scenes made for this
  (roughness 0 to 0.3; eighteen materials of eight large kinds) at 200 samples, 99.6% of the pixels or more are within 0.001 and the mean
  within 0.0006%. Another seed moves the mean by up to 0.13%.
- **The CPU gains nothing**: 61 to 121 ms a sample before and 62 to 122 after, 0.3 to 1.6% slower on the four stages
  timed. There a lobe that is not picked costs no time.
- Kernels with two or more large kinds take longer to compile: `chess_textured_sss` 7.4 s for 3.8, `m2_materials`
  5.3 for 3.2, twice (with and without reordering), then from the cache.
- **The kernels for every scene and a scene's own are a little further apart**, since the first have the
  reference: about 20 of 3.7 million values of `m2_materials` and `m1_features` differ by more than 0.1% at
  64 samples, where it was 0 and 6, and the mean by 2e-7. A render in the default mode starts on the one and
  goes on with the other. `aov_test` compares two such renders value for value and noticed. It now has the
  reference in both, and `optix_aov_test` the fast BSDF with `UCR_OPTIX_SPECIALISE=wait`, with the limits
  they had.
- **Tests:** all 67 pass on Windows with OptiX and the CPU. Not built or run on Metal, which has the reference.

**Built: staying in sync** (as it was for step A; what the kinds and the direction changed is above).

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

- Metal has `fast` as a function constant since, and `metal_bsdf_sync_test`. The rest of this phase was
  not built or run there.
- Step A as it was planned had one flat struct in it. Not built.
- MaterialX's translation of `standard_surface` marks a coat and a fuzz on materials that have neither:
  it mixes two zeros by a varying weight, which the material compiler now folds. Other graphs may still
  leave a part in that nothing uses; the test per hit then sends them to the right kind, but the scene's
  kernel holds one kind too many.
- Both tests in CI on every backend.

**Step B: approximations, only if step A is not enough.**

- Each place where `fast` would compute something other than the reference (§3 names candidates the
  OpenPBR specification and MaterialX describe) is its own decision, with its gain and its error
  measured alone, and its own threshold in the tests. None is taken.

**The default** is `fast` (decided 2026-12-25), since it passes both tests on every stage on OptiX and
the CPU and is the same image. `reference` stays as the oracle and one setting away. What the default
now rests on:

- The material compiler's marks for the parts a material may have. A material with a part it is not
  marked for would render without it in a scene's kernels on OptiX, and nothing would say so. Every
  write to those inputs goes through the compiler today, and every part is in the rendered tests.
- `fast` following the reference's aggregate after an update of OpenPBR; the tests fail until it does.
- On Metal, and on OptiX where no kernels can be compiled for a scene, `fast` renders as `reference`.

### Phase 4: compiled materials and hardware textures (built on OptiX)

*Measured* ceiling, before the kinds of phase 3 and without reordering: with the materials' programs taken out
a sample is 5.3 ms shorter on `chess_textured`, of which textures are 3.2, 2.6 on `m2_materials` and 0.3 on
`chess_glass_metal`. That is the most this phase can gain, about a quarter then and a larger share now.

**Built** (2026-12-26), on OptiX. Kernels compiled for a scene have a function for each of its materials'
programs, and every OptiX kernel reads textures through the GPU's texture units. The interpreter stays for
the kernels for every scene, for interactive frames and for the other backends.

- **A function is the interpreter's own code** (`src/device/optix/material_programs.h`). It calls what the
  interpreter calls for an instruction (`ucr_material_step`), one line for each, with the instruction known
  when it is compiled: there is no second meaning of an operation to keep in step.
- **Programs that differ in their constants, textures and primvars share a function**, which reads those
  from the scene's tables. The 15 textured materials of the chess set are three functions, and a slider
  needs no new kernels.
- **An edit that makes another program needs new kernels.** Until they are there the scene renders with the
  ones for every scene, or with its last ones where those call the hit (below) or have the program already.
- **Called where the hit is called, inline elsewhere.** Inline in a called hit and again in a cut-out's
  opacity, the programs made the kernel so large that NVRTC left small functions of every closure as calls:
  `m2_materials` went from 4.4 to 5.4-6.7 ms. As a part of a hit that is not called they are up to three times as
  fast as interpreted (`m2_patterns`). The interpreter beside them costs nothing where the hit is called and up
  to twice a sample elsewhere, so only the first kernels have it, and those of a scene past the limit.
- **The limit** is 128 functions of a scene, or their length; the rest is interpreted. Noise is
  functions of its own once there is much of it.
- **The ray's differentials are carried only where a program reads a texture.**
- **Texture units** (`src/device/optix/texture_objects.h`): the mip level is chosen as on the CPU, the blending is the
  hardware's, in steps of 1/256. An image larger than the hardware takes starts at the first level that fits.

ms per sample, before and after in one sitting, and the bytes carried in the kernel that reorders:

| Stage | Before, no reordering | Before, reordering | After, no reordering | After, reordering | Bytes | Before, best | After, best | × |
|---|---|---|---|---|---|---|---|---|
| `m1_features` | 2.41 | 1.33 | 2.41 | 1.34 | 256 → 256 | 1.33 | 1.34 | 0.99 |
| `m2_materials` | 6.92 | 4.85 | 5.31 | 3.81 | 480 → 448 | 4.85 | 3.81 | 1.27 |
| `m2_patterns` | 0.71 | 0.71 | 0.14 | 0.19 | 480 → 160 | 0.71 | 0.14 | 5.1 |
| `m3_lights` | 4.93 | 1.92 | 4.93 | 1.89 | 256 → 256 | 1.92 | 1.89 | 1.02 |
| `guiding_room` | 3.51 | 2.13 | 3.51 | 2.11 | 256 → 256 | 2.13 | 2.11 | 1.01 |
| `dispersion` | 19.70 | 9.28 | 17.40 | 7.73 | 512 → 384 | 9.28 | 7.73 | 1.20 |
| `denoise_hard` | 2.20 | 3.16 | 1.05 | 1.21 | 480 → 160 | 2.20 | 1.05 | 2.10 |
| `chess_plain` | 2.12 | 1.57 | 1.75 | 1.32 | 256 → 256 | 1.57 | 1.32 | 1.19 |
| `chess_glass_metal` | 12.34 | 6.93 | 11.09 | 6.60 | 416 → 416 | 6.93 | 6.60 | 1.05 |
| `chess_textured` | 10.96 | 7.12 | 6.61 | 5.28 | 512 → 448 | 7.12 | 5.28 | 1.35 |
| `chess_textured_sss` | 15.20 | 11.03 | 9.47 | 7.59 | 512 → 448 | 11.03 | 7.59 | 1.45 |

- **The image.** From compiled programs it is the same, byte for byte, as from the interpreter (five stages).
  Texture units change it by rounding: the mean of six stages is within 0.002%, and at most 3% of the values of a
  stage are off by more than 0.001 at 32 samples. Stages without textures are byte-identical.
- **The texture units against the CPU's filtering,** on 60000 lookups of every format, address mode and
  level: at the centre of a texel the same, blends within 0.8% of the range of the texels, sRGB within 0.004 (less
  than half of a byte's last step) and 0.00007 on average.
- **Compiling.** With no kernels cached a scene's pipeline is there a little sooner than before: 5.6 s for 6.8 on
  `chess_textured`, 8.5 for 8.8 on `m2_materials`, 2.8 for 3.8 on `m2_patterns`. 32 programs of noise take about
  8 s, 128 take 19 to 30 with others compiling beside them. That needed an instruction's parts to be
  arguments of their own, which the compiler knows before it copies the step, and noise as functions that
  are called: 32 programs took over 6 minutes at first.
- **On the CPU** nothing is compiled for a material. The interpreter's loop, split into steps, takes up to 1%
  longer (`chess_textured` 134.9 → 136.4 ms, `m2_materials` 65.4 → 65.9), with the same image on the three
  stages compared.
- **Tried and left out:** forcing more functions inline (no gain; it is NVRTC's budget for the whole kernel that
  counts), and reordering by material (5.68 / 4.23 / 6.59 ms without it on `chess_textured`, `m2_materials` and
  `chess_glass_metal`, 5.68 / 4.37 / 6.59 with it).
- **Tests:** `material_edit_test` edits materials while they render and compares with the CPU, which interprets:
  values, nodes, textures, a coat, no program, and 200 programs. `cuda_parity_test` has the texture units,
  `material_programs_test` which functions a scene gets. All 59 pass on Windows with OptiX and
  the CPU. Not built or run on Metal, whose kernels share the interpreter that was split into steps.

**To do.** The same on Metal, whose texture units are in use already, and in the kernels of interactive frames,
which interpret.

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
| An index over the dome's table, so that a search takes a few steps in place of 19 | 1% at most on OptiX and the CPU then; built since, when a sample had become cheap enough for it to count (phase 6) |

The index stands in for the alias table planned here, which would also lose the stratification that the
table's order along a Hilbert curve keeps.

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

**Nothing on the stack, and denormals as zero (built 2026-12-27).** The kernels compiled for a scene still had
28 to 256 bytes of arrays in a thread's memory, where registers would do. Three things put them there:

- `ucr_primvar_at` went over the elements up to the primvar's width, which is known at run time only;
- a material's select step read one of two registers, chosen at run time;
- every `sin` and `cos` came with CUDA's code for angles beyond 105615, which has seven words of memory and
  never runs here. `kernel/compat/cuda.h` has the same steps without it, to the bit the same for every
  smaller angle (all 2.4 billion compared).

None of it is left, but where a material's own nodes ask for a sine or cosine or where closures are called.
`kernel_stack_test` compiles three such kernels and fails if some comes back. Denormal numbers, those
below 1.2e-38, are now zero (`--ftz=true`), which alone took 9% off `chess_glass_metal` and 14% off
`m3_lights`; `UCR_CUDA_DENORMALS=ON` keeps them. Both together, *measured* at 1280×720, ms per sample, the
faster of with and without reordering, one round:

| Stage | Before | After | Faster |
|---|---|---|---|
| `m1_features` | 1.21 | 1.14 | 1.06 |
| `m2_materials` | 3.34 | 2.51 | 1.33 |
| `m2_patterns` | 0.131 | 0.112 | 1.17 |
| `m3_lights` | 1.59 | 1.21 | 1.31 |
| `guiding_room` | 1.82 | 1.61 | 1.13 |
| `dispersion` | 5.66 | 4.10 | 1.38 |
| `denoise_hard` | 0.89 | 0.77 | 1.16 |
| `chess_plain` | 1.24 | 1.16 | 1.07 |
| `chess_glass_metal` | 4.01 | 3.45 | 1.16 |
| `chess_textured` | 4.82 | 3.01 | 1.60 |
| `chess_textured_sss` | 6.30 | 4.68 | 1.35 |

The images of all 11 stages are the same to the bit at 512 samples. On the CPU so are those of the seven
stages tried, and the time is the same within 1.2%.
`chess_textured` gains from reordering now, which it lost by before. All 68 tests pass on Windows with OptiX
and the CPU. Metal has the new primvar and select steps too, not built or measured there.

What was tried and not kept:

| Tried | Result |
|---|---|
| `sinpi` and `cospi` of the angle over π | As fast, but it rounds the angle once more: 0.31% of the OpenPBR evaluations in `cuda_parity_test` were more than 1e-4 off, 0.07% now, 0.2% allowed |
| The texture coordinates and edges a hit has read already, used again for the texture's footprint | 1 to 3% on three textured stages, none on `m2_materials` |
| All of `--use_fast_math` | About 9% more on `chess_glass_metal` and `m3_lights`, most of it from fused multiply-adds, which move single evaluations beyond the parity limits |
| Threads ordered by the material they hit | No gain, as before |
| Several light candidates at a vertex, one kept by what it would add (resampling), in final frames | At equal noise 1.65 times on `m3_lights` with four and 1.2 on `m1_features` with two, but 0.7 on car paint under a dome and small lights, for a reason not found |

To do:

- Cut-outs in an any-hit program on flagged geometry only.
- If noise per sample allows more: MIS-compensated environment sampling, bounded visible-normal sampling.

### Phase 6: reordering and the host (built on OptiX)

- Shader execution reordering is on for the scenes it pays for (phase 1, built). Ordering by material too
  gained nothing when materials got code of their own (phase 4), and does now that a sample costs a quarter (below).
- **A call's launches are handed over together and waited for once.** The render pass asks for as many
  samples as the rest of the frame budget has room for (`Device::samplesAtOnce`). Each look through the
  film for noise has its own counter, read at the end; samples launched after every pixel stopped do
  nothing and are not counted.
- **The film is copied from the GPU only when it is read,** and then the parts asked for alone, into
  pinned memory (25 GB/s against 14). An application that shows every frame copies as before.
- **Pipelines for scenes without points and curves declare triangles alone.**

*Measured* at 1280×720, ms per sample. The first columns have a frame budget of 200 ms, where the film is
copied five times a second, and the faster of with and without reordering:

| Stage | Before | After | Faster |
|---|---|---|---|
| `m1_features` | 1.36 | 1.31 | 1.04 |
| `m2_materials` | 4.00 | 3.89 | 1.03 |
| `m2_patterns` | 0.148 | 0.130 | 1.14 |
| `m3_lights` | 1.94 | 1.89 | 1.03 |
| `guiding_room` | 2.17 | 2.06 | 1.05 |
| `dispersion` | 7.95 | 7.52 | 1.06 |
| `denoise_hard` | 1.07 | 1.03 | 1.04 |
| `chess_plain` | 1.34 | 1.28 | 1.05 |
| `chess_glass_metal` | 6.83 | 6.64 | 1.03 |
| `chess_textured` | 5.48 | 5.33 | 1.03 |
| `chess_textured_sss` | 7.81 | 7.65 | 1.02 |

With the default budget of 33 ms, where the copies were a larger share: `denoise_hard` 1.16 → 1.04 (1.11
times), `m2_patterns` 0.159 → 0.130 (1.22), `chess_plain` at 1920×1080 3.40 → 2.72 (1.25). One round each
for most stages; runs differ by about 1%. The images and the samples taken are the same to the bit
(`tests/batch_test.cpp`), but for path guiding, which differs between any two runs.

**Several samples in a launch, and no code a scene does not run (built, 2026-12-27).** Two causes of what was
left, both found by leaving something out of the kernels or the launch and timing the rest:

- **A launch ends when its longest path does,** and most of the GPU is idle by then: at 720p a pixel cost up to
  1.6 times what it did at 4K. A launch now has a thread for each of up to 16 samples of each pixel (eight at
  first, see below). They are kept, an image each, and added to the film in their order, so that the image is the same to the bit
  (`ucr_film_resolve`, `kernel/film/film.h`). It takes a tenth to a fifth off a sample at 720p, less at 4K,
  and up to 512 MB of the GPU's memory (`kTogetherBytes`); where that is not enough for all, fewer go together.
  A launch is kept under a tenth of a second (`kLaunchSeconds`), ends where the noise is looked at, and is one
  sample while the two kernels of a scene are timed, and with AOVs, path guiding and firefly re-weighting.
  `UCR_OPTIX_LAUNCH_SAMPLES` sets the number by hand.
- **Code that no ray reaches costs every hit.** A triangle of clear glass out of sight took nine tenths of what
  all the glass in sight did on `chess_textured`. A scene's kernels now have no code for light that meets
  something inside a material where no material has a depth of transmission or subsurface
  (`UCR_FEATURE_MEDIUM`, up to 22% of a sample), no loop around the path, which the second path of an open lens
  needed and which is a launch of its own now (`UCR_FRAME_LENS_CENTRE`), none for a lens where the camera has
  none (`UCR_FEATURE_LENS`), none for link masks where nothing is linked, and none for the debug views, which
  the kernels for every scene render. These features are past 32 bits, which Metal's do not have.

*Measured* at 1280×720, ms per sample, the faster of with and without reordering, the faster of two rounds:

| Stage | Before | After | Faster |
|---|---|---|---|
| `m1_features` | 1.12 | 0.80 | 1.40 |
| `m2_materials` | 2.51 | 1.75 | 1.44 |
| `m2_patterns` | 0.116 | 0.097 | 1.20 |
| `m3_lights` | 1.21 | 0.91 | 1.32 |
| `guiding_room` | 1.60 | 1.23 | 1.31 |
| `dispersion` | 4.10 | 2.42 | 1.69 |
| `denoise_hard` | 0.76 | 0.53 | 1.45 |
| `chess_plain` | 1.14 | 0.88 | 1.29 |
| `chess_glass_metal` | 3.43 | 1.73 | 1.98 |
| `chess_textured` | 3.03 | 1.34 | 2.25 |
| `chess_textured_sss` | 4.68 | 3.74 | 1.25 |

At 3840×2160 `chess_textured` went from 23.1 to 11.1 ms (2.1 times) and `chess_plain` from 9.0 to 7.6 (1.2). The
images of all 11 stages are the same to the bit at 64 samples, and so
are those of the debug views, the reference BSDF, the kernels for every scene and those with the features bound
on the stages tried. `m2_materials` is 6% faster with the code for media in, which it does not run: that is the
compiler's doing, and was left. All 69 tests pass on Windows with OptiX and the CPU. Metal has the same film code,
not built or measured there; it and the CPU take samples as before.

**Threads ordered by material, and an index for the dome (built, 2026-12-27).** Both had been tried when a sample
took several times as long, and gave nothing then:

- **Reordering goes by the material a ray hit,** three bits of its number, and by whether it hit anything, after
  every ray of a path and not all but the first (`kernels.cu`). Two bits more gained nothing. The device still times
  the kernels with and without, and `denoise_hard` still renders without.
- **A dome's texture is sampled through an index.** A search of the whole CDF of 524,288 texels took 19 reads, each
  of which waits for the one before. A table has the step that each of as many equal parts of [0, 1) begins in, so that
  one or two reads are left, and what a step needs is in one group of four floats (`src/core/dome_map.h`,
  `ucr_dome_sample`). It finds the very step the search did (`tests/dome_map_test.cpp`). The map takes 11.5 MB for
  6.3 before.

*Measured* at 1280×720, ms per sample, the faster of two rounds, with reordering but for `denoise_hard`:

| Stage | Before | After | Faster |
|---|---|---|---|
| `m1_features` | 0.800 | 0.795 | 1.01 |
| `m2_materials` | 1.747 | 1.464 | 1.19 |
| `m3_lights` | 0.917 | 0.819 | 1.12 |
| `guiding_room` | 1.228 | 1.079 | 1.14 |
| `dispersion` | 2.431 | 2.223 | 1.09 |
| `denoise_hard` | 0.527 | 0.527 | 1.00 |
| `chess_plain` | 0.886 | 0.818 | 1.08 |
| `chess_glass_metal` | 1.740 | 1.614 | 1.08 |
| `chess_textured` | 1.339 | 1.204 | 1.11 |
| `chess_textured_sss` | 3.746 | 3.317 | 1.13 |

The images of these stages are the same to the bit at 64 samples. The chess stages are the ones with a dome's
texture. Metal has the index too, not built or measured there; its threads are ordered by the GPU.

**Nothing carried that a path does not need (built, 2026-12-27).** Of what a thread keeps across a ray, only what
changes along the path costs. Launch parameters and what is worked out from the thread's place are read or worked
out again. In the PTX of `chess_plain` 162 bytes changed, where a path needs about 50; taking twelve of
them out gave 2 to 3% of a sample. Where they came from, and what each cut gave alone on `chess_plain`,
`chess_textured` and a stage of car paint under area lights:

| Cut | Faster by |
|---|---|
| Every value set on every way through a bounce: the light sample, the light a ray meets. What is set on some ways alone, the compiler keeps from the bounce before | 8.5, 5.5, 5.5% |
| The same for the base lobes a material does not have (`ucr_fast_no_lobe`), on top of the others | 3, 3, 1.5% |
| The sampler's state worked out from the sample's own at every bounce, not changed once at the third and kept | 7, 6, 7% |
| Depth and ids written where the camera ray hits (`ucr_write_first_hit`), not kept to the path's end by every sample, of which one writes them | 3, 5, 4% |
| The point a path was last scattered at forgotten where no light is at a place | 2, 3, 0% |

86 bytes are left on `chess_plain`. *Measured* at 1280×720, ms per sample, the faster of two rounds:

| Stage | Before | After | Faster |
|---|---|---|---|
| `m1_features` | 0.804 | 0.662 | 1.21 |
| `m2_materials` | 1.466 | 0.990 | 1.48 |
| `m3_lights` | 0.822 | 0.713 | 1.15 |
| `guiding_room` | 1.091 | 0.880 | 1.24 |
| `dispersion` | 2.225 | 1.738 | 1.28 |
| `denoise_hard` | 0.528 | 0.471 | 1.12 |
| `chess_plain` | 0.826 | 0.622 | 1.33 |
| `chess_glass_metal` | 1.618 | 1.196 | 1.35 |
| `chess_textured` | 1.226 | 1.007 | 1.22 |
| `chess_textured_sss` | 3.327 | 2.837 | 1.17 |

The images of these stages are the same to the bit at 64 samples, and on the CPU on the five tried, which takes as
long as before. The normal a path was last scattered at has to stay: a distant light and a dome share the light
samples by it. None of the stages has the two without a local light, so `light_test --domes` does
(`optix_dome_light_test`). Metal has the same path tracer, not built or measured there.

**A loop of its own for the inside of materials (built, 2026-12-28).** Every scattering inside a material was a turn
of the path's own loop and one of its bounces. With the default of 8 a path was cut off in there, and what is
white and dense came out dark: a cube that scatters all light gave back 0.45 of it, the heads of two chess kings 0.92
and 0.82 of what 256 bounces give. Now the way from the first scattering to the surface it leaves through is one
bounce (`ucr_walk_medium`). Its rays go no further than the next scattering, nothing in it is shaded, and threads
are reordered once, at its end; without that the stage took three times as long. Russian roulette
goes by what is left of the light that came in, so that a sample is never more than that; 8192 steps are the end,
as 1024 lost 2.6% of a light deep inside a white cube. A light inside a material was counted whole at every
scattering before, 2.5 times too bright in the test's case; it is dimmed by the way to it now, but on the ray that
enters the material, which is as before. `tests/medium_test.cpp` compares with a walk in double precision.
`chess_textured_sss` takes 2.23 ms a sample for 2.81 by this alone, and its noise is the same.

**The better of two lights (built, 2026-12-28).** Next event estimation draws two lights and points on them, and takes
one in proportion to what the surface would reflect of it (`ucr_better_light`), for one shadow ray as before.
All its numbers are four dimensions of one point of the sequence, the second point half a light from the first: with
numbers of their own for the second and for which is taken, a stage of car paint under area lights needed 1.5 times
the time for the same noise. Not where there is one light without an image, whose images are the same to the
bit as before, nor on surfaces that let light through. *Measured* on OptiX at 1280×720 with both changes; time to equal
noise is the time of a sample times its variance, against before:

| Stage | Before, ms | After, ms | Variance | Time to equal noise |
|---|---|---|---|---|
| `m1_features` | 0.67 | 0.78 | 0.72 | 0.84 |
| `m2_materials` | 0.98 | 1.04 | 0.81 | 0.86 |
| `m3_lights`, evenly lit | 0.72 | 0.88 | 0.58 | 0.70 |
| `dispersion`, evenly lit | 1.24 | 1.39 | 0.96 | 1.07 |
| `guiding_room`, `denoise_hard` | 0.88, 0.47 | 0.88, 0.47 | 1.00 | 1.00 |
| `chess_plain` | 0.62 | 0.71 | 0.76 | 0.86 |
| `chess_glass_metal` | 1.19 | 1.34 | 0.95 | 1.07 |
| `chess_textured` | 0.99 | 1.12 | 0.80 | 0.90 |
| `chess_textured_sss` | 2.83 | 2.48 | 0.85 | 0.74 |
| car paint under area lights | 0.67 | 0.77 | 0.94 | 1.08 |

A sample on the CPU takes 1.10 to 1.20 times as long on the five stages tried. The images are as bright as before with
`ucr:clampIndirect` at 0, to 0.05%. With the clamp at its default they are up to 0.3% brighter, as there is less
for it to cut.

Metal has both changes. There the loop over the two lights has to be unrolled: as a loop, the two pipelines of
`ucr:deepPass` gave other values in groups of 32 pixels now and then (a tenth of `dispersion`'s pixels in a
render, none with one dispatch), with fast math and without. The source reads nothing that is not set, and unrolling
it is all it takes, so it looks like a fault of Apple's compiler. Tried and not kept:

| Tried | Result |
|---|---|
| Two lights at the first surface, or the first two, and one after that | 1.0 to 1.3 times the time to equal noise of none: the code for both costs more than the second light |
| Four lights | No better than two |
| The coat in what a surface reflects | Nothing |

**Lamps one by one, and not looked for from rough surfaces (built, 2026-12-28).** Two changes to how lamps are found:

- *Three to eight emitters are weighed one by one* (`ucr_few_emitters`), both candidates in one pass. On the floor of a stage
  with a long tube close to it, the light tree had 3.4 times the noise of this. OptiX compiles it for scenes with so
  many alone (`UCR_FEATURE_FEW_EMITTERS`): the loop costs up to 6% of a sample.
- *A rough opaque surface leaves lamps to next event estimation* (`ucr_lamps_sampled_alone`), with their full weight. The
  search for lamps along its rays was 10% of a sample with 8 lamps and 36% with 64. Not for emissive triangles, which
  the ray meets anyway, nor under a coat, with path guiding, or in hair, volumes and subsurface scattering.

*Measured* on OptiX at 1280×720 with both changes:

| Stage | Before, ms | After, ms | Variance | Time to equal noise |
|---|---|---|---|---|
| `m3_lights` | 0.86 | 0.78 | 0.85 | 0.77 |
| `m3_lights`, evenly lit | 0.79 | 0.74 | 0.62 | 0.58 |
| `dispersion` | 2.01 | 1.94 | 0.99 | 0.96 |
| `denoise_hard` | 0.47 | 0.45 | 1.00 | 0.95 |
| 2, 8 and 32 small lamps | 0.62, 0.72, 1.00 | 0.59, 0.75, 0.73 | 1.00, 0.97, 1.29 | 0.95, 1.01, 0.94 |
| large lamps close over rough metal | 0.64 | 0.60 | 1.07 | 1.00 |
| the other nine | | | 1.00 | 1.00 |

A sample on the CPU takes 0.93 times as long on `m3_lights` and 0.98 on `dispersion`. With `ucr:clampIndirect` at 0
the images are as bright as before to 0.01%; at its default `m3_lights` is 0.17% darker, as the rare bright samples of
BSDF rays that are gone were cut differently. `light_sampling_test` holds each pick to its probability, and `light_test`
rough surfaces, and a tube close to one, to exact values. Not built or measured on Metal.

| Tried | Result |
|---|---|
| Rough from 0.3 on | 1.10 times the time to equal noise for large lamps over rough metal; `m3_lights`, evenly lit, and 64 lamps the same as from 0.5 on |

**Sixteen samples in a launch, and lamp picks that are always set (built, 2026-12-28).** The images are the same to the
bit.

- *A launch has up to 16 samples of each pixel*, for eight: 1 to 3% off a sample, for 240 MB of the GPU's memory at
  1280×720 and not 120. With 32 it is less than 1% more, for twice the memory again.
- *`ucr_better_light` sets both picks where it does not use them*, which is where lamps are not weighed one by one. Unset,
  the compiler kept them from the bounce before, 16 bytes that each thread carried across the ray.

*Measured* on OptiX at 1280×720 with both changes, ms per sample, the best of several runs in turns:

| Stage | Before | After | Ratio |
|---|---|---|---|
| `m3_lights` | 0.78 | 0.73 | 0.94 |
| `vfx_studio` | 0.77 | 0.73 | 0.95 |
| `dispersion` | 1.95 | 1.86 | 0.96 |
| `m2_materials` | 1.05 | 1.02 | 0.98 |
| the other seven | | | 0.98 to 0.99 |

What gained nothing:

| Tried | Result |
|---|---|
| The sky's image read for the light that is taken alone, its brightness in the choice from the importance map | 3 to 5% off a sample on the chess stages, and 4 to 8% more noise |
| Threads not reordered after the camera's ray | 1.06 to 1.16 times the time of a sample on four stages |

What was tried and not kept of the rest:

| Tried | Result |
|---|---|
| No light sample where a surface is nearly a mirror | 0 to 3% |
| A loop over several samples in each thread of a launch | Without reordering, 16 samples took 0.45 times the speed on `denoise_hard` and 0.78 on `m2_materials`, and up to 1.5 times on others: neighbouring threads are at different samples. With reordering, which most of those others use, 0.93 to 1.13 times. One sample a launch is never slower than before |
| The camera ray's differentials worked out at the first hit, not carried | 2% on `chess_textured` alone, nothing with the lobes set |
| One acceleration structure for all static meshes, transformed as it is built, with no instances | 0.89 times the speed on `chess_plain` and `m1_features`, 0.94 on `chess_glass_metal` |

### Alongside: the first sample (built, 2026-12-27)

What comes before a scene's first sample, *measured* with timers on `chess_textured_sss` with its kernels in the
cache: of 2.8 s on OptiX, 2.0 were the smaller levels of its 44 textures, worked out on one thread, one image after
another, on the CPU backend as on OptiX. The start of CUDA and OptiX is 0.25 s, reading the files 0.18 (in parallel
already), the materials 0.08, the copies to the GPU 0.09. The levels' rows are worked out in parallel now, and the first
of them from the image's own texels and not a copy of it as floats (`src/core/mip_chain.cpp`):

| Seconds to the first sample | Before | After |
|---|---|---|
| `chess_textured_sss`, OptiX | 2.90 | 1.11 |
| `chess_textured`, OptiX | 2.86 | 1.09 |
| `chess_textured_sss`, CPU | 2.69 | 0.84 |

Stages with little or no texture take 0.4 to 0.6 s on OptiX as before. The levels are the same to the bit, but for one
error that is gone: a 16-bit float whose mantissa rounded up to the next power of two lost the carry where the
exponent was odd, and came out half as large (about one in 6,000 values of noise; `tests/mip_chain_test.cpp`).
None of the benchmark's images change by it. Metal uses the same function, not measured there.

**What does not need another's result runs beside it (built, 2026-12-28).** The device starts on a thread of its own
while the render pass reads the scene (`HdUcrRenderDelegate::StartDevice`), and in it the kernels' files are read and the
compiler looked for while CUDA and OptiX start. The levels of a texture of up to 4K are made where the image is
loaded, side by side with others (`TextureImage::prepareMipChain`). A device that cannot start still
leaves its work to the CPU. *Measured* on OptiX with the kernels in the cache, seconds to the first image of 64 samples:

| Stage | Before | After |
|---|---|---|
| `m1_features` | 0.52 | 0.37 |
| car paint under area lights | 0.50 | 0.37 |
| `chess_plain` | 0.65 | 0.39 |
| `chess_textured` | 1.25 | 0.86 |
| `chess_textured_sss` | 1.25 | 0.87 |

### Alongside: the CPU (compiler settings, clang-cl and code for AVX2 built)

- **`cpu_device.cpp` is compiled with `/Ob3`** where the compiler is MSVC (gcc and clang inline as much in
  a release build by themselves).
- **On x64 it is compiled for AVX2,** which the plugin then needs; `UCR_CPU_AVX2=OFF` builds without.
  Images are the same to the bit either way, but for path guiding, which differs between any two runs.

*Measured* on 16 cores at 1280×720, ms per sample, the faster of two runs, which mostly differ by less
than 1%:

| Stage | Before | `/Ob3` | `/Ob3` and AVX2 | Faster with both |
|---|---|---|---|---|
| `m1_features` | 69.2 | 67.8 | 65.1 | 1.06 |
| `m2_materials` | 65.2 | 63.9 | 61.2 | 1.07 |
| `m2_patterns` | 19.5 | 19.1 | 18.4 | 1.06 |
| `m3_lights` | 79.5 | 78.2 | 74.4 | 1.07 |
| `guiding_room` | 134.1 | 131.2 | 126.2 | 1.06 |
| `dispersion` | 131.5 | 129.8 | 125.1 | 1.05 |
| `denoise_hard` | 52.7 | 51.9 | 50.4 | 1.04 |
| `chess_plain` | 99.0 | 98.0 | 94.6 | 1.05 |
| `chess_glass_metal` | 127.2 | 127.2 | 121.5 | 1.05 |
| `chess_textured` | 135.6 | 135.9 | 130.9 | 1.04 |
| `chess_textured_sss` | 141.8 | 143.1 | 137.3 | 1.03 |

Embree takes 8 to 19% of the threads' time, the kernels the rest, so Embree's settings can give little.
What was tried and not kept, with `/Ob3` and AVX2 as the base:

| Tried | Result |
|---|---|
| Link-time optimisation | No gain: the kernels are one file already |
| Profile-guided optimisation | 1.01 to 1.06 times on four stages, for a training run with every build |
| No stack checks (`/GS-`) | 1.01 to 1.02 times; not worth the protection |
| Every kernel function forced inline | Not measured: the file had not compiled after 110 s |
| Embree at high build quality | No gain on two stages |
| Embree without robust mode | 1.01 to 1.02 times (`m2_patterns` 0.97); rays may slip between triangles, so not checked further |

Not built, and the largest of these: **no instance level for meshes used once.** 1.06 to 1.07 times on
the chess stages and 1.02 on `guiding_room`, but 0.97 to 1.00 on the other six. Moving one object would
build the tree over all such meshes again, and the hits, on corners transformed beforehand, would no
longer be those the kernels compute. It would need a rule for when it pays, and a check of the offsets of
secondary rays.

**Texture filtering and light weights for AVX2, structs by reference, and clang-cl (built, 2026-12-28).** A profile
of the threads had textures at about a quarter of `chess_textured`, and picking lights at 17% of `m1_features`.

- **A texture's four texels are blended four channels at a time,** with the format looked at once a lookup
  and not once a texel, 16-bit floats read by the CPU's own instruction, and no 64-bit remainder for a texel that is
  inside the image (`kernel/scene/texture_sample_sse.h`).
- **Light tree nodes are weighed four at a time** (`kernel/light/light_tree_sse.h`).
- **Large structs are passed by reference** (`ucr_in` in `kernel/compat/cpu.h`): a scene's or a surface's few
  hundred bytes were copied for each call.
- **`cpu_device.cpp` is compiled by `clang-cl`** where CMake finds one that works with the Visual Studio of the build
  (`UCR_CPU_CLANG=OFF` leaves it to MSVC, `UCR_CLANG_CL` names one).

The images are the same to the bit on all eleven stages, with either compiler, and what the GPUs compile is
unchanged: the same PTX, and the same tokens for Metal. *Measured* as above, ms per sample (clang-cl 19.1.0):

| Stage | Before | MSVC | clang-cl | Faster with clang-cl |
|---|---|---|---|---|
| `m1_features` | 79.0 | 75.4 | 64.9 | 1.22 |
| `m2_materials` | 71.7 | 67.3 | 55.5 | 1.29 |
| `m2_patterns` | 19.8 | 18.4 | 13.1 | 1.50 |
| `m3_lights` | 83.8 | 78.1 | 61.8 | 1.36 |
| `guiding_room` | 130.2 | 128.4 | 101.1 | 1.29 |
| `dispersion` | 135.2 | 130.1 | 104.3 | 1.30 |
| `denoise_hard` | 51.0 | 47.8 | 39.1 | 1.30 |
| `chess_plain` | 110.4 | 94.7 | 79.9 | 1.38 |
| `chess_glass_metal` | 139.0 | 122.1 | 100.9 | 1.38 |
| `chess_textured` | 152.2 | 128.7 | 104.0 | 1.46 |
| `chess_textured_sss` | 163.6 | 138.2 | 113.9 | 1.44 |

Tried and not kept: several samples of a pixel in one pass, kernels compiled for a scene's features (1.01
times), and code for AVX-512 (0.94 times). Fused multiply-adds change the images and gave nothing clear.

- Phase 3 is the largest CPU gain so far: 1.08 to 1.16 times for its first step and 1.25 to 1.60 more for
  a BSDF by kind of material.

### Not planned

- A wavefront integrator (§3).
- Turning the light tree off by default.

## 5. Open decisions

1. **The BSDF: decided 2026-12-24.** The reference OpenPBR implementation stays. A fast one may go
   beside it, behind a switch, if tests keep it in sync with the reference (phase 3). Still open: whether
   step B is ever wanted, which the measurements after step A decide. `fast`, which gives the
   reference's numbers on OptiX and the CPU, is the default since 2026-12-25, and since the kinds of
   phase 3 (2026-12-26) they are the reference's but for rounding.
2. **One kernel source: decided 2026-12-26.** Phases 1-3 keep it. Phase 4 adds texture code and generated
   material code that exist only on OptiX, which is accepted. The generated code calls the shared source
   for every operation, and tests hold the texture units to the CPU's filtering.
3. **The harness: decided 2026-12-24.** It is in `tools/bench` (phase 0).
4. **Approximate division and square roots on OptiX: decided 2026-12-26.** They are the default, with a
   build option for exact ones (phase 5).
