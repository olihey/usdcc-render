# Faster samples on OptiX and the CPU: measurements and plan

State 2026-12-24: phase 0 is built (`tools/bench`); the rest is a proposal, and the specialisation
prototype is not merged. Numbers marked *measured* are from this renderer on an RTX 4090 (driver 621.47)
and a Ryzen 9 9950X3D (16 cores, 32 threads); the others are the sources' own. Targets are goals, not
predictions.

## 1. In short

1. **The OptiX kernel is slow because of how it is built, not because of what it computes.** The GPU is
   98-100% busy while rendering, a sample takes 10-77 ms at 1280×720, and one more bounce costs 7-13 ms
   (§2.1, §2.3). Fast math changes nothing (§2.2). The compiled kernel has 15 functions that were not
   inlined, 22 call sites between them and stack frames of up to 2.4 KB (§2.4). So: inline everything,
   keep little alive across a trace, and compile only what the scene uses. This comes first.
2. **Then make the BSDF cheap, without giving up the reference.** OpenPBR calls are about half of a
   sample on both the CPU and OptiX. A fast BSDF with the same mathematics in a flatter shape goes beside
   the reference one, chosen by a render setting and held to the reference by tests (phase 3).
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

- **Fast math is not the answer.** The kernel is built without it to stay close to the CPU. Turning it
  on made the PTX 30% smaller and changed the time by -14% to +8%. The parity flags can stay.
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

### Phase 1: the structure of the OptiX kernel

No image should change.

- Force inlining of kernel functions on CUDA through `ucr_device_fn`.
- Pass the scene view and materials by reference.
- Shrink the material interpreter's register file to what the scene's materials need.
- Go through what `path_trace.h` keeps alive across each trace, and recompute after the trace what is
  cheap to recompute.
- Measure OptiX-IR against PTX and keep the faster.
- **Done when:** `kernel_check.py --max-calls 0 --max-frame 256` passes, and the timings are in this
  document.

### Phase 2: specialise the kernel to the scene

- Merge the prototype on top of phase 1, with the scene's feature word bound at compile time so that
  unused code disappears. Its gain should grow once the bound value reaches inlined code; that is to be
  measured.
- Compile in the background and render with the generic kernel until the specialised one is ready.
- Keep the disk cache.
- **Done when:** the first sample is no later than today, cold or warm.

### Phase 3: a fast BSDF beside the reference one

Speed must not cost correctness, so the reference OpenPBR code stays, and a faster BSDF has to prove
itself against it, now and after every update of the reference.

**First, measure again.** Part of the BSDF's cost today is calls and stack traffic, which phases 1 and 2
remove. How much is not known. If the OpenPBR share of a sample is small after phase 2, this phase stops
here.

**The switch.** A render setting, `ucr:bsdf`, with the values `reference` and `fast`.

- It is resolved when the kernel is compiled: part of the specialisation on OptiX, a function constant
  on Metal. A compiled kernel holds one BSDF, and no hit pays for the choice.
- On the CPU it is two instantiations of the path tracer or one branch per hit, whichever measures
  faster.
- The path tracer calls a small BSDF interface (prepare, value with pdf, sample) in place of the
  reference's five entry points. Both BSDFs label their lobes alike, for light path expressions.
- Not a build option: the tests below need both in one binary.

**Staying in sync.**

- The reference stays in `third_party/openpbr`, untouched and pinned to an upstream version. Taking a
  new version is a bump and a run of the tests.
- BSDF level, in `tests/bsdf_test.cpp`: value, pdf and sample weight of `fast` against `reference` over
  a grid of parameters and directions, beside the furnace and pdf checks already there, which run for
  both.
- Render level: the parity stages rendered with both, compared with the thresholds the backends are
  held to against each other.
- Both run in CI on every backend. A fast BSDF that drifts, or a reference that changes, fails a test.

**Step A: the same mathematics in another shape.**

- One flat struct; view-dependent terms computed once per hit; value and pdf in one pass; no lobe walked
  twice. The formulas are the reference's.
- It should agree with the reference to floating-point tolerance, so the BSDF-level test can be tight.
- **Done when:** both tests pass on every backend and CPU and OptiX timings are in this document.

**Step B: approximations, only if step A is not enough.**

- Each place where `fast` would compute something other than the reference (§3 names candidates the
  OpenPBR specification and MaterialX describe) is its own decision, with its gain and its error
  measured alone, and its own threshold in the tests.

**The default** stays `reference` until `fast` passes both tests on every stage. After that `fast`, with
`reference` kept as the oracle and for comparison.

### Phase 4: compiled materials and hardware textures

- Turn each material's bytecode into straight-line code and compile it into the specialised kernel of
  phase 2. The interpreter stays for the generic kernel and the other backends.
- Use texture objects on OptiX behind `texture_sample.h`. Filtering then differs slightly from the CPU;
  the parity bar is statistical and has to hold.

### Phase 5: what every bounce pays

- OpenQMC for the first dimensions and depths, a cheap generator after.
- Skip the analytic light loop and the light tree walk, by feature bit, in scenes that do not need them.
- An alias table for the dome in place of the binary search.
- Cut-outs in an any-hit program on flagged geometry only.
- If noise per sample allows more: MIS-compensated environment sampling, bounded visible-normal sampling.

### Phase 6: reordering and the host

- Measure shader execution reordering again, now that live state is small.
- Several samples per launch in final-frame mode, without a synchronise per sample.
- Download the film only when a frame is shown or written.
- One acceleration structure for all static meshes; declare curve and sphere primitives only when the
  scene has them.

### Alongside: the CPU

Independent of the phases above, and cheap. Profile first, since §2.4's CPU points are read from the code.

- AVX2, link-time optimisation, and forced inlining as on the GPU.
- Embree without robust mode and at high build quality, each measured and checked for leaks at edges.
- No instance level for meshes used once.
- Phase 3 may be the largest CPU gain, since OpenPBR calls are about half of a CPU sample.

### Not planned

- A wavefront integrator (§3).
- A choice per hit between a lean and a full BSDF on the GPU: specialisation does the same at compile
  time without the branch. (Phase 3's switch is per render, and compiled in.)
- Turning the light tree off by default.

## 5. Open decisions

1. **The BSDF: decided 2026-12-24.** The reference OpenPBR implementation stays. A fast one may go
   beside it, behind a switch, if tests keep it in sync with the reference (phase 3). Still open: whether
   step B is ever wanted, which the measurements after step A decide.
2. **One kernel source.** Phases 1-3 keep it. Phase 4 adds texture code and generated material code that
   exist only on OptiX. Is that acceptable?
3. **The harness: decided 2026-12-24.** It is in `tools/bench` (phase 0).
