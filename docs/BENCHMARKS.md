# Benchmarks

How to measure where usdcc Render spends its time, and the scenes to measure it on. The tools are
`ucr --bench` (one render, measured) and `tools/bench/run.py` (the suite: many renders, compared).

```
python3 tools/bench/run.py                         # every scene, as the renderer is, 5 processes each
python3 tools/bench/run.py --set attribution       # each part of the path tracer left out in turn
python3 tools/bench/run.py --set openpbr           # OpenPBR: each call twice, each feature on or off
python3 tools/bench/run.py --set hit               # a hit before its material: the ray, the surface, the sampler
python3 tools/bench/run.py --set workload          # what the paths do, counted on the CPU backend
python3 tools/bench/run.py --compare build/bench/results/before.json
python3 tools/bench/run.py --scale 0.1 --samples 24 --resolution 640x360 --repeats 2   # a check of the tools
```

Results go to `build/bench/results/LABEL.json` (every run) and `LABEL.md` (the tables).

## What is measured

A final frame on Metal is one compute dispatch for each sample over the whole film, committed and
waited for (docs/ARCHITECTURE.md §6). So the unit is the **time of one sample**, and a render reports
it for every sample:

| series (`bench` in the JSON) | what it is |
|---|---|
| `sampleGpuMs` | the GPU's own time for the sample's commands, start to end, from the command queue's commit feedback (`MTL4CommitFeedback`). The number to optimise the kernel against |
| `sampleWallMs` | `Device::render()` on the host, from its start until the sample is there |
| `sampleEncodeMs` | of that, the part before the commands go to the GPU. For the first sample it holds the wait for the scene's own pipeline to compile |
| `sampleCallMs` | the same call as the render pass sees it |
| `passMs` (with `--profile 2`) | GPU time of each pass of a sample (`pathTrace`, `guide`, `blend`, `reweight`, `adaptiveError`, `adaptiveStop`) from timestamps in a counter heap. Precise timestamps may split the encoder, so use level 2 to see the shares and level 1 for the numbers to keep |

`run.py` takes the median of a run's samples after a warm-up (16 by default: the GPU's clock comes up
with load, and the first sample compiles), then the median of that over the processes, with a 95%
bootstrap interval and the spread between runs. A comparison counts as a change only beyond the
larger of 2% and either result's spread.

Around the samples, `ucr --bench` times opening the stage, starting the engine, the scene build
(`sceneUpdateMs`), the upload and acceleration structures (`deviceUpdateMs`), every call of the
engine, reading the buffers back and writing files.

**While a benchmark runs the renderer waits for the pipeline compiled for exactly the scene's
features** (`UCR_BENCH_EXACT`, on with `UCR_PROFILE`). Otherwise the first samples of a process run
on the generic pipeline while the specialised one compiles, and the time of a short render says
which of the two it happened to get. `pipelineExact` and `inexactSamples` say what ran.

### What a part costs: ablation

`ucr --ablate LIST` renders with a variant of the kernel that leaves work out. On Metal it is a
function constant (`ucr_ablate`, `src/kernel/util/bench.h`), so the compiler removes the code as it
would if it had never been written; renders without it use the pipelines they always did.

| name | leaves out |
|---|---|
| `primaryOnly` | everything after the camera ray's traversal: what the film, the dispatch and one ray a pixel cost |
| `noMaterialCode` | material programs and their textures: materials are their constants |
| `noTextures` | texture lookups (programs run, lookups give grey) |
| `noNee` | light sampling, and so shadow rays |
| `noShadowRays` | shadow rays alone: lights are sampled and count as visible |
| `lambert` | OpenPBR: a Lambert surface of the base colour in its place |
| `hashSampler` | the Owen-scrambled Sobol sequence: a hash of pixel, sample and domain in its place. The image is the scene's with more noise, and paths go where they went on average |

The suite's `attribution` set adds the bounce limit (1, 2, 4) and half the resolution. The image of
an ablated render is wrong; only its time means something. The differences do not add up to the
whole, because leaving a part out changes the rest: paths get shorter or longer, fewer values are
live across the loop, other code becomes dead. Read each as "this much goes away if that part were
free", not as a share.

### What a call costs: twice, and idle

Leaving out one of OpenPBR's four calls at a surface would send the paths elsewhere. `--ablate` can
have one done twice instead: `twicePrepare`, `twiceEval`, `twicePdf` (the last two towards the
light sample), `twiceSample`. The second call gets the first's arguments through a factor the
compiler cannot know is 1, and its result is averaged with the first's, so the image is the
scene's and the time added is that call's.

That time is of two kinds, and `idle` tells them apart: with it the second call is compiled in and
never runs (`--ablate=twiceSample,idle`). What `idle` adds is what the second call site costs the
kernel by being there; the rest is its work. It found that a function with two call sites was no
longer inlined, and that the call was what cost: up to as much again as the whole sample. With
OpenPBR inlined (see the results) `idle` adds nothing.

Two more are done twice, for what every hit has before its material: `twiceTrace` traces each
camera and bounce ray a second time (shadow rays are not: `noShadowRays` has those), and
`twiceSurface` reads the triangle and makes the shading frame (`ucr_surface_at`) a second time,
through indices the compiler cannot know are the same. With `lambert,noNee` beside them (the
suite's `bare`) they split what is left of a sample into traversal and what is done with a hit.
The suite's `hit` set runs them, each with `idle` too.

### The deep bounces' dispatch

On Metal a sample is two dispatches by default (`ucr:deepPass`, docs/ARCHITECTURE.md §7.1), and
the image is the same to the bit as in one. `--set deepPass=0` renders in one; the suite's
`oneDispatch` configuration is that, and its `deep` set runs it beside `full` and `bounces2`.
`sampleDeepPaths` in a result says how many paths each sample's second dispatch had, -1 where the
sample was one dispatch. With `UCR_PROFILE=2` the two are passes of their own (`pathTraceFirst`,
`pathTrace`), unless the image takes more than one band.

`UCR_DEEP_PASS_MIN` is the number of paths (4096) below which an image goes back to one dispatch.

### What a feature's code costs

`ucr --features LIST` compiles the kernel with (`+`) or without (`-`) what materials may use,
whatever the scene's materials do: `coatFuzz`, `dispersion`, `translucency`, `metallic`. With one
more, the image is the scene's and the time added is what the feature costs a scene whose
materials do not use it. That is not only code that sits there: OpenPBR evaluates a layer at
weight 0 as it does any other. Without one the scene uses, that part of its look is gone, as with
an ablation.

Such a render has the reference BSDF: the fast one is compiled for the kinds of material the scene has.

The suite's `openpbr` set runs all of these.

### What the paths do: counts

`ucr --count-paths` with `UCR_BACKEND=cpu` counts, in the same kernel source the GPU runs: rays by
depth, shadow rays, surfaces shaded, material programs and their instructions, texture lookups,
light samples, hair and volume events, how paths end and how long they are. The counters are
compiled into the CPU backend only and cost a null check there when off. They turn a time into a
workload: a scene that is slow because its paths are long needs something else than one whose
samples each cost much.

### One sample in Xcode

`ucr --gpu-trace FILE.gputrace` captures the commands of one sample (`--gpu-trace-sample`, default
the ninth) for Xcode's Metal debugger, which shows the kernel's cost by line and its register use.
The file holds the scene's buffers (1.2 GB for the Kitchen Set). Under capture the pipelines are
compiled rather than read from the archive: looking them up in one crashes in the driver
(macOS 26), as does a capture scope made from a Metal 4 queue.

For the whole process, `xctrace record --template 'Metal System Trace' --launch -- build/bin/ucr ...`.

## The scenes

`tools/bench/suite.json` lists them: a stage, a camera, and what to render with. Cameras are pinned
because the share of the frame a scene fills decides the time as much as the scene does.

| tier | scenes | where they come from |
|---|---|---|
| micro | `lights` (1024 lights), `instances` (250 000 instances), `displaced` (2.9 M displaced triangles), `hair` (150 000 fibres), `motion`, `glass`, `textures` (32 of 2048²), `patterns` (procedural networks) | written by `tools/bench/make_scenes.py`, each loading one part of the renderer |
| lookdev | `room`, `materials`, `closures` | `tests/scenes` |
| production | `kitchen`, `kitchen_lit` | Pixar's Kitchen Set, under the assets folder, through `tools/bench/scenes/*.usda.in` |

Assets that are not in the repository are looked for under `$UCR_BENCH_ASSETS` (default
`~/deps/scenes`); a scene whose asset is missing is skipped and said so. To add a production scene,
write an overlay `tools/bench/scenes/NAME.usda.in` that sublayers `{asset}` and defines a camera,
and add it to `suite.json` with `requires`.

## Before trusting a number

- Nothing else on the machine. Before every run `run.py` looks for a second at what else uses the CPU
  and the GPU (a virtual machine's graphics show only there, not in the load average) and waits
  until it is free, up to `--wait-idle` minutes; then it stops, and `--resume` goes on from where it
  was. The result is saved after every run. `--force` runs regardless and marks the runs. With other
  work under them times spread by 5 to 30% between runs; on a free machine by under 1%.
- A screen that stands still. Each time the screen is redrawn the compositor takes the GPU for about
  a millisecond and a sample waits for it: a progress animation costs 3%, a window someone works in
  10 to 15%, with next to no CPU or GPU use to show for it. `run.py` therefore also looks at the
  window server's CPU time, waits while it is above 5% of a core, and marks a run during which it
  was. Lock the screen or leave the machine alone while a pass runs.
- Runs are only ever slowed, never sped up, by what disturbs them. A run marked as disturbed, or more
  than 1.5% above the best run of its scene and configuration, is left out of the figures (the
  notes say how many), and what then has no two runs that agree is run again, up to three times.
- Mains power, no low power mode: said as a warning and in the result.
- Compare results of the same machine, OS and resolution only; the result file records them and the
  commit.
- `drift` in a run is the end of its samples against the start; above 1.05 the machine slowed down
  under it and the table says so.
- The first process after a build compiles the scene's pipeline (about a second); the system keeps
  it for later processes. Both show in "first sample", neither in the time of a sample.

## First results (December 2026)

Apple M5 Pro, macOS 27.3, Metal, 1920×1080, GPU ms a sample (median of five runs, which agree to
about 0.1%). "Before" is the renderer as the suite first measured it; "after" has the two changes
its attribution pointed to.

| scene | before | after | change |
|---|---|---|---|
| lights | 195 | 22.7 | −88% |
| kitchen | 28.1 | 17.6 | −37% |
| displaced | 25.7 | 16.6 | −36% |
| kitchen_lit | 45.4 | 31.4 | −31% |
| instances | 20.9 | 15.8 | −24% |
| room | 39.7 | 30.5 | −23% |
| motion | 30.9 | 26.2 | −15% |
| hair | 178 | 171 | −4% |
| textures | 18.6 | 18.5 | −1% |
| glass | 87.9 | 87.5 | 0% |
| patterns | 38.0 | 37.8 | 0% |
| materials | 42.5 | 43.2 | +2% |

- **The material program interpreter cost scenes that never ran it.** With it compiled out, a
  scene of constant materials took a fifth to a third less time; an interpreter with an empty loop
  did the same, one that only wrote constants to its registers did not. The registers are an array
  indexed at run time, which is what a kernel on an Apple GPU pays for whether a path gets there or
  not. Now a scene feature (`UCR_FEATURE_MATERIAL_CODE`). Scenes with programs still pay it: the
  remedy for them is shader code generated from the program.
- **A ray that left a surface tested every local light.** With 1024 lights that was nine tenths
  of a sample. Such rays now walk the light tree's bounds (ARCHITECTURE.md §7.2). The CPU backend
  gains the same: 459 to 70 ms at 960×540, its other scenes within 1%.

### OpenPBR inlined, and its outer layers skipped

The `openpbr` set (calls done twice, calls compiled in and never run, features added and taken
out) pointed to two things, both changed in `kernel/closure/openpbr.h`. Same machine and
resolution, median of three runs, which agree to 0.2%; "guided" is the same kernel with path
guiding on.

| scene | before | after | change | guided, after |
|---|---|---|---|---|
| glass | 85.8 | 73.2 | −15% | 81.9 |
| materials | 43.2 | 36.9 | −14% | 41.5 |
| instances | 16.7 | 15.4 | −8% | 20.6 |
| motion | 26.1 | 24.3 | −7% | 31.6 |
| room | 32.3 | 30.2 | −6% | 43.5 |
| lights | 22.5 | 21.1 | −6% | 28.5 |
| displaced | 16.6 | 15.9 | −4% | 24.8 |
| kitchen_lit | 32.2 | 31.4 | −2% | 46.3 |
| kitchen | 17.7 | 17.3 | −2% | 30.5 |
| patterns | 38.3 | 37.5 | −2% | 43.6 |
| textures | 18.9 | 18.6 | −2% | 23.2 |
| hair | 171 | 171 | 0% | 170 |

- **A call costs far more than the code it saves.** The compiler inlines a function with one call
  site and keeps one with two out of line. A second call of `openpbr_sample` that never ran doubled
  the time of `glass` and `materials`; with every OpenPBR function kept out of line a sample took
  6 to 25 times as long. Path guiding has such second call sites, for `openpbr_eval` and
  `openpbr_pdf`: before the change `glass` took 191 ms a sample with it, `kitchen_lit` 51.5,
  `materials` 49.2 and `room` 45.4 (single runs, not a clean pass). Every OpenPBR function is
  inlined now. That is not free: the kernel library is 4.7 MB instead of 1.2, the archive of the
  generic pipelines 82 MB instead of 38, and a scene with coat waits about 4.5 s for its pipeline
  the first time instead of 3.
- **OpenPBR evaluates a layer whatever its weight.** Fuzz lies over coat over the base lobes, and
  a surface with neither paid for both wherever the scene had one of them somewhere. Such a
  surface now goes to the base lobes directly, with the same result (`bsdf_test`). The layers'
  set-up in `openpbr_prepare` still runs; skipping that needs a change in OpenPBR.
- **What did not help, or misled.** Reading OpenPBR's tables with one fetch a lookup in place of
  up to eight, as a texture would, gained 0 to 10%. A constant in the tables' place looked like 35
  to 55%, and was only darker materials and shorter paths: a change that alters what the materials
  return measures the scene it made, not the code it removed.

### A hit before its material: the ray, the surface, the sampler

The `hit` set, 1280×720, median of five runs (spread 0.4% and 1.0%); the Kitchen Set under its
dome and with sun, lamp and soft boxes.

| scene | full | primaryOnly | bare | twiceTrace | idleTrace | twiceSurface | idleSurface | hashSampler |
|---|---|---|---|---|---|---|---|---|
| kitchen | 7.95 | 0.43 | 5.71 | 12.88 (+62%) | 8.08 (+2%) | 8.47 (+7%) | 8.15 (+3%) | 7.91 (−1%) |
| kitchen_lit | 14.32 | 0.43 | 6.75 | 17.98 (+26%) | 14.29 (0%) | 14.37 (0%) | 14.29 (0%) | 13.52 (−6%) |

- **Traversal is what is left of a sample once OpenPBR and the lights are out.** Tracing every
  camera and bounce ray again adds 4.9 ms to the dome-lit kitchen, of the 5.7 that `bare` takes,
  and 3.7 ms to the lit one. The second trace finds the nodes the first one read still in the
  cache, so this is the least traversal can cost.
- **Reading the triangle and making the frame is 0 to 4% of a sample, the Sobol sequence 0 to
  6%.** Neither is where to look.
- **Camera rays are nearly free and deep bounces dear.** `primaryOnly` with the ray twice is 0.59
  against 0.43 ms: 0.16 ms for 921 600 camera rays. The CPU backend's counts for the dome-lit
  kitchen give 1.8 bounce rays a path, 0.22 of them at depth 3 or more (Russian roulette starts
  there); the bounce limit says those take 3.1 ms (7.95 against 4.81 at `maxBounces=2`), 39% of
  the sample for 12% of its bounce rays. A ray there costs about eight times one of the first
  two bounces: the kernel still runs over every pixel for the few paths that are left.
- **Several samples in one dispatch do not mend that.** With the kernel's own sample loop
  (`samplesPerPixel` 2 to 16, tried and taken out again) a sample took 4 to 7% longer in both
  scenes, at 8 bounces and at 2: paths that start again at different times are at different
  places in the loop.

### The paths left after two bounces, in dispatches of their own

This is what `ucr:deepPass` was chosen by: gathered once, before bounce 3. It was measured with a
prototype behind a benchmark switch, which could gather up to four times; that code is no longer
in the kernel, commit `6f9921c` has it. The configurations' names below are the prototype's.
GPU ms per sample, 1280×720, median of three runs on a quiet machine.

| configuration | gathered before bounce | kitchen | kitchen_lit |
|---|---|---|---|
| full | | 7.98 | 14.28 |
| gatherSurvivors | 3 | 6.86 (−14%) | 11.31 (−21%) |
| gatherTwice | 3, 5 | 6.74 (−16%) | 11.02 (−23%) |
| gatherThrice | 3, 4, 5 | 6.61 (−17%) | 10.96 (−23%) |
| gatherEach | 3, 4, 5, 6 | 6.61 (−17%) | 10.87 (−24%) |
| bounces2 | | 4.73 | 7.64 |

- **It is faster, and the image is the same.** 0 pixels differ from the one-dispatch kernel in
  either scene for six layouts (640×360, 32 samples).
- **The first gathering does most of it.** Two more take another 3 to 4%, a fourth 1% at most.
  Of 230,400 paths 26,612 (11.5%) reach bounce 3, 5,809 bounce 5 and 2,933 bounce 6.
- **It takes back 40 to 50% of what the deep bounces cost.** Bounces 3 and deeper are 3.3 ms of
  the dome-lit sample and 6.6 ms of the lit one (`full` against `bounces2`); gathered three times
  they are 1.9 and 3.3 ms.
- **Before bounce 2 is too early.** Most paths are still alive, and the sample took longer than
  in one dispatch (+12% and +5%); gathered before bounces 2 and 4, −1% and −11%. (Measured before
  the change in the next point, which gave the other layouts 2 to 4%: not enough to matter here.)
- **The first dispatch must not be able to go on past the gathering.** With one list that could
  be full, a path had to go on where it was when there was no room. That never happened, and the
  code for it alone cost 2% (lit) to 7% (dome). Two lists of an entry a pixel, read and filled in
  turn, are never full. They are 256 bytes a pixel: 236 MB at 1280×720, 2.1 GB at 3840×2160.
- **The gain is in the tail, not at the bounce where the paths are gathered.** With the bounce
  limit at 3, 4 and 8 (gathered once, a busy machine, so only the differences mean something): one
  dispatch 5.9, 6.7 and 9.3 ms, two dispatches 6.0, 6.4 and 7.4 ms in the dome-lit kitchen. What
  one dispatch loses is in the bounces after, where its paths end one by one.

The same in other scenes, with the paths listed over all three gatherings as a share of the paths
started (a path counts each time it is listed; Kitchen Set 19%):

| scene | listed | full | gatherSurvivors | gatherThrice |
|---|---|---|---|---|
| room | 79% | 13.09 | 9.42 (−28%) | 9.13 (−30%) |
| instances | 9% | 6.97 | 6.11 (−12%) | 5.97 (−14%) |
| lights | 6% | 9.62 | 8.98 (−7%) | 8.90 (−8%) |
| hair | 12% | 77.12 | 73.86 (−4%) | 73.64 (−5%) |
| materials | 3% | 16.66 | 16.21 (−3%) | 16.44 (−1%) |
| glass | 21% | 33.78 | 33.50 (−1%) | 34.50 (+2%) |

- **Gathering once was not slower in any of the eight scenes**, and gains most where many paths
  go on for long. 0 pixels differ in these six either (gathered three times).
- **Gathering three times is not for every scene.** Against once it is 2 to 4% faster in both
  kitchens, `room` and `instances`, within 1% in `lights` and `hair`, and slower in `materials`
  (1%) and `glass` (3%). Why has not been measured; a path inside a medium cannot be listed.
  Once also needs one list instead of two, 128 bytes a pixel.

As the setting, in renders as users make them: adaptive sampling as it is by default, 256 samples,
and nothing waits for a pipeline, so the first samples are one dispatch. Median of two runs each way
(`room` five), alternating, on a machine that was in use: differences of a few percent mean nothing.

| scene | all samples after the first, `deepPass=0` | default |
|---|---|---|
| kitchen | 2600 ms | 2161 ms (−17%) |
| kitchen_lit | 4601 ms | 3484 ms (−24%) |
| instances | 1978 ms | 1751 ms (−11%) |
| room | 4232 ms | 3047 ms (−28%) |
| kitchen_lit, 3840×2160, 40 samples, no adaptive sampling | 5355 ms | 4331 ms (−19%) |

- **Nothing waits.** With the pipelines in the cache the pass began at the third sample, and the
  first sample took as long as without it.
- **Few paths are not worth a dispatch.** With 1,700 of them (`m1_features`, 320×180) every sample
  took 0.07 ms longer, 12%. So an image whose last sample had fewer than 4096 goes back to one
  dispatch, which is also what adaptive sampling's last pixels get.
- **The list is 134 MB at most**, whatever the resolution: 3840×2160 is traced in eight bands.

### A scene's own pipeline: what it has no code for, and the fast BSDF

What OptiX's kernels for a scene leave out, Metal's pipeline for a scene leaves out too: the types of
light it has none of, shaping, linking and camera visibility, a light's multipliers, points and curves
as solids, hair, media, a choice between lights, few emitters and debug views (bits of one more function constant),
and it has the fast BSDF
for the kinds of the scene's materials, four at most, in place of the reference
(`docs/PERFORMANCE_PLAN.md`, phase 3). The pipeline for every scene keeps all of it, with the reference.

GPU ms a sample, 1280×720, 96 samples, median of five runs, the two builds in turn on a quiet machine
(M5 Pro; spread below 2.1%):

| scene | before | scene's own pipeline | |
|---|---|---|---|
| `m1_features` | 7.13 | 5.10 | 1.40x |
| `m2_materials` | 16.76 | 10.37 | 1.62x |
| `m2_patterns` | 1.35 | 1.15 | 1.17x |
| `m3_lights` | 8.01 | 5.93 | 1.35x |
| `guiding_room` | 7.84 | 5.76 | 1.36x |
| `dispersion` | 33.49 | 21.91 | 1.53x |
| `denoise_hard` | 7.72 | 6.89 | 1.12x |
| Kitchen Set | 6.68 | 5.14 | 1.30x |
| Kitchen Set, lit | 10.57 | 8.80 | 1.20x |

- **Code a scene never runs is not free.** Each half alone, as a prototype: without the unused code
  `m1_features` took 5.63 ms and `guiding_room` 6.17 (from 7.12 and 7.82), with the fast BSDF alone 6.56
  and 6.54, with both 5.30 and 5.74.
- **The image is the reference's but for rounding and the odd path.** At 64 samples and 640×360, 0 to
  0.15% of the values differ from the build before in the seven test scenes, 0.3% and 1.2% in the two
  kitchens, with the same mean to five digits. `metal_bsdf_sync_test` holds nine materials to the
  reference.
- **An image that began on the pipeline for every scene differs from one that did not** in those
  paths, where before it differed in rounding: the tests that compare two renders wait for the scene's
  own (`UCR_BENCH_EXACT=1`).
- **Interactive frames have the reference BSDF**, as on OptiX, and the rest.
- **The lens is in every pipeline.** Without it, the first of the deep pass's two dispatches lost the
  alpha of a whole threadgroup in an image's first sample, about once in ten thousand threadgroups
  with AOVs and in other places every run. No cause was found in the source: deciding either of the
  lens's branches when the kernel runs ended it, and so did reading the alpha once more.
  `deep_pass_bands_test` renders an image large enough to see it. It costs nothing that could be measured.
- **`rsqrt` for the light pick's square roots changed nothing** (5.928 and 5.929 ms in `m3_lights`):
  the rest of OptiX's cheaper pick is shared code, which Metal ran already.
- The library of kernels is 6.2 MB (4.7 before), the archive with the pipelines for every scene 87 MB (94).

## Environment

`ucr` sets these from its options; an application can be measured with them too.

| variable | |
|---|---|
| `UCR_PROFILE` | 1 times every sample (render stats `bench`); 2 also each GPU pass |
| `UCR_BENCH_EXACT` | wait for the scene's own pipeline (default on with `UCR_PROFILE`) |
| `UCR_BENCH_ABLATE` | `UCR_ABLATE_*` and `UCR_TWICE_*` bits of `src/kernel/util/bench.h` (Metal) |
| `UCR_BENCH_FEATURES_ON`, `UCR_BENCH_FEATURES_OFF` | `UCR_FEATURE_*` bits of the materials to compile with or without (Metal) |
| `UCR_DEEP_PASS_MIN` | paths below which an image has no dispatch for its deep bounces (4096; 0 = always has it; Metal) |
| `UCR_BENCH_COUNT` | count what the paths do (CPU) |
| `UCR_GPU_TRACE`, `UCR_GPU_TRACE_SAMPLE` | capture one sample; the process needs `MTL_CAPTURE_ENABLED=1` |
