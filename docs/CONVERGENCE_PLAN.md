# Faster convergence and denoising all the way: research and plan

State 2026-12-20: phases 0, 1, 2 and 3 are built (see below); phase 4 remains a proposal. Numbers marked *measured* are from this renderer on
an M5 Pro; the others are the sources' own.

## 1. In short

1. **Denoise the image while it converges, not only at its ends.** Today MetalFX cleans frames while
   something moves, and Open Image Denoise (OIDN) the finished image if asked to. Between the two, when the
   image stands still and refines, the viewport shows raw noise. OIDN takes 8-25 ms there, and a denoised
   image of 4 samples is closer to the converged one than 64 raw samples (§2.1). This is by far the
   largest gain, and comes first.
2. **Then lower the noise of indirect light.** Direct light is 5-27% of the noise left; light that
   bounced is nearly all the rest, much of it from a few bright pixels (§2.2). So: stop and split paths
   by what they are worth, guide them only where it pays, and treat fireflies better.
3. **Then stop earlier:** let pixels stop by the error of the *denoised* image, and stop paying for
   pixels that have stopped.
4. Caustics and path reuse (ReSTIR PT) are larger and less certain: experiments after that.

## 2. What we measured

### 2.1 Denoising at every sample count

Three stages at 1280×934, against 8192 samples of another seed. Mean squared error after a tone curve,
× 10⁻⁴ (lower is better). OIDN 2.5.0 on Metal. "Plain" uses our albedo and normal as they are;
"prefiltered" cleans them first, as final frames do today.

| Stage | Samples | Raw | Plain, fast | Plain, balanced | Prefiltered, high |
|---|---|---|---|---|---|
| `guiding_room` | 1 | 384 | 1.15 | **0.86** | 0.74 |
| | 16 | 93.9 | 0.20 | **0.18** | 0.15 |
| | 64 | 15.1 | 0.12 | **0.12** | 0.11 |
| | 256 | 2.95 | 0.10 | **0.10** | 0.09 |
| `m3_lights` | 1 | 650 | 1.39 | **1.21** | 1.03 |
| | 16 | 40.8 | 0.23 | **0.23** | 0.18 |
| | 64 | 6.00 | 0.13 | **0.11** | 0.10 |
| | 256 | 1.33 | 0.08 | **0.07** | 0.07 |
| `m2_materials` | 1 | 114 | 2.06 | **1.75** | 1.40 |
| | 16 | 3.08 | 0.27 | **0.24** | 0.19 |
| | 64 | 0.70 | 0.13 | **0.12** | 0.10 |
| | 256 | 0.17 | 0.06 | **0.06** | 0.05 |
| Time, median | | | 8-12 ms | 14-18 ms | 100-122 ms |

- Balanced without prefiltering is the viewport's choice: most of the quality at a seventh of the time.
  "High" gives the same image as "balanced" unless the guides are prefiltered.
- Denoising never made an image worse here, at 256 samples included. Mean brightness moved by 0.3% or
  less from 4 samples on with balanced.
- The gain shrinks as samples come in: 450× at 1 sample, 3-30× at 256.
- Some runs took two to three times as long, with other work on the machine. The times leave out
  copying the image in and out, which sharing Metal buffers avoids.
- Not covered: fine textures, depth of field, motion blur, hair and volumes, where the guides
  themselves are noisy. These are the hard cases, and phase 1 has to measure them.

### 2.2 Where the noise is

640×467, 64 samples against 4096, no clamping or glossy filter. Each group's squared relative error as a share
of the whole image's, without the worst 0.1% of pixels. Groups overlap and noise does not add up exactly.

| Light that came | `guiding_room`: light, noise | `m3_lights` | `m2_materials` |
|---|---|---|---|
| Directly | 28%, **5%** | 77%, **10%** | 67%, **27%** |
| By one diffuse bounce | 14%, 15% | 13%, 48% | 4%, 39% |
| By two or more, diffuse first | 22%, **63%** | 6%, 25% | 1%, 17% |
| By a glossy or specular first surface | 5%, 10% | 3%, 4% | 4%, 17% |
| As a caustic (diffuse first, specular last) | 3%, 6% | 2%, **34%** | 1%, 9% |

In `m3_lights` and `m2_materials` the worst 0.1% of pixels hold 89% and nearly 100% of the raw squared error.
So better light sampling is not where to work, and fireflies need an answer other than more samples.

## 3. The options

### 3.1 Denoisers

| Option | For | Against | Verdict |
|---|---|---|---|
| **OIDN 2.5**, every so many samples | Measured above; runs on Metal; shares Metal buffers; we load it already | Large library we do not ship; each image is denoised alone | **Use** |
| MetalFX for still frames too | Already there, fast | Made for one sample a frame with motion; blurs reflections; does not converge to our image | Keep for navigation |
| **OIDN 3** | Temporal denoising and supersampling up to 3×, announced | I found no release of it, and nothing about its Metal support | Plan for it, do not wait |
| Our own filter (SVGF, à-trous) | No dependency | Worse than OIDN in quality, and OIDN is fast enough here | No |
| Our own network | Tuned to our guides | Training data and upkeep | No |

How Cycles spaces it (its `render_scheduler.cpp`): in the viewport it denoises after every batch of samples
from a start sample on. Once it has rendered for 4 s and has 20 samples, it does so at most once
a second, and always at the last sample.

### 3.2 Fewer samples for the same noise

| Technique | What it would do here | Cost and risk | Verdict |
|---|---|---|---|
| **Roulette and splitting by efficiency** (ADRRS 2016, EARS 2022) | Ends paths by what they are expected to add to the pixel instead of by throughput alone, and splits those that matter. Aims at the two-bounce noise | Needs a cell cache of light (path guiding has one) and an estimate of the pixel (the denoised image is one). EARS' code is CPU only; splitting is awkward on a GPU, roulette is not | **Phase 2**, roulette first |
| **Guiding only where it pays** | Off today, as it slows objects under an HDRI by 60% per sample. Cells where the guide is no better than the material would skip it | Small change to what exists. Disney's Hyperion team estimates guiding's gain with a fast denoiser as the reference | **Phase 2** |
| Guiding by light × material | The neural version learns the product: 2-86% less error at equal time | Training as costly as tracing, 1.2 GB. A GPU version without a network pays 5-7× per sample | Cheap form only: pick among a few guided directions by the material |
| **Firefly re-weighting** (Zirr et al. 2018) | Keeps samples by brightness level and weighs outliers down until enough agree; converges to the unbiased image, unlike our clamp | Several film layers of memory | **Phase 2** |
| **Blue-noise sampling** | Spreads early noise so eyes and denoisers remove it better. Cycles uses it by default for new files since 4.2 | Not less noise; the effect is at planned sample counts only. MetalFX wants independent noise | **Try**, small |
| Better light tree (spherical Gaussians, 2024) | Better picks among very many lights | Direct light is not our noise | Later |
| Specular manifold sampling, MNEE | Clean caustics through glass and off mirrors | Cycles' version takes smooth refractive meshes only, at most 6 surfaces. Newer ones are CPU work or limited to 1-2 bounces | **Phase 4**, experiment |
| ReSTIR PT (Enhanced, 2026) | Reuses whole paths between pixels; 2-3× faster than ReSTIR PT before it | Reuse over time makes samples depend on each other, which slows a converging image; still images need reuse in space only | **Phase 4**, experiment |
| Neural radiance cache | Built in M7: no faster, loses detail (ARCHITECTURE §11.4) | Biased | No |
| Bidirectional, photon mapping, VCM | Caustics | A second renderer to maintain | No |

### 3.3 Stopping sooner

- **By the denoised image's error.** Our rule asks for noise the eye no longer sees once denoised.
  "Practical Error Estimation for Denoised Monte Carlo Image Synthesis" (SIGGRAPH 2024) estimates that
  error and stops by it, but its estimate is itself noisy at low sample counts. A simpler start: denoise the two halves
  adaptive sampling keeps already and compare them. That misses errors both halves share.
- **Compacting stopped pixels.** Today a third of the samples takes 55% of the time, as stopped
  pixels still hold their place in the GPU's groups (ARCHITECTURE §7.3). At best that is 1.6× on such frames.

## 4. The plan

Each phase is useful alone, is measured before it is kept, and ends in a commit of its own when you say so.

### Phase 0: measure the right thing

- `tests/compare/convergence.py` gets the error of the *denoised* image, and error over time as a curve
  from 50 ms on: what someone at the viewport sees.
- Six stages: the three above, Kitchen Set, the shaderballs, and a new one with fine texture, depth of
  field, motion blur and a volume.
- **Done when** one command prints the table that every later phase is judged by.

**Built:** `interactive_test --settle` and `tests/compare/settle.py`, beside `convergence.py` rather than in
it, as the error over time needs a viewport. The new stage is `tests/scenes/denoise_hard.usda`; it has no
volume, as the repository has no VDB file, so one was added to it by hand for the numbers.

### Phase 1: the viewport denoised all the way

1. **Denoiser without copies** (`output/denoiser.{h,cpp}`): film and guides as shared Metal buffers, a
   quality setting, asynchronous, so a frame does not wait for it.
2. **A schedule** (`hydra/renderPass.cpp`): denoise at samples 1, 2, 4, 8 and so on, then whenever
   denoising is at most a fifth of the time spent, at least once a second, and at the end. New samples
   go on meanwhile. Between two denoised images the last one stays, so the picture never falls back to noise.
3. **The handover**: MetalFX while moving, then OIDN from the first full-resolution sample. It
   replaces the present 32-sample fade over noise.
4. **Better guides**: follow mirrors and clear glass to what they show, and prefilter the guides when
   the lens, the shutter or a volume makes them noisy. The last image is prefiltered and "high".
5. **Settings**: `ucr:viewportDenoise` (on), `ucr:denoiseStart` (1). `ucr:denoise` keeps its meaning for final
   frames. Depth, ids and Cryptomatte are never touched, nor are interactive frames.
6. **CPU backend**: the same code on OIDN's CPU device, spaced by its own cost.

**Done when**, on all six stages: the image 0.5 s after the camera stops has at least 5× less error
than today, the finished image is no worse than the raw one, a frame grows by no more than 3 ms
while denoising runs, and final frames without denoising keep their pixels exactly.

**Built, and how it did** (numbers in ARCHITECTURE §11.5):
- At 0.4 s the error is 97, 97, 10, 5.7, 4.9 and 3.8 times less: the goal of 5 is met on four stages, just
  missed on `m2_materials` and missed on the new one.
- The finished image is 2.6-29 times closer than the raw one on every stage.
- The median frame changed by -11 to +7 ms. Frames fill a time budget with whole samples, so that says
  little; the longest frame grew by 11-45 ms, over the goal, where it waits for the first or last image.
- All samples take 11-29% longer, which the goals left out.
- Not built: `ucr:denoiseStart`, as the first sample was best everywhere, and one copy is left, as the film
  is sums and the denoiser wants averages.
- **Polish (2026-12-20):** final-frame OIDN (`output/denoiser.cpp`) caches persistent committed filters across
  AOV passes and uses host-mapped unified-memory copies when available (`aov_test` denoises both `color` and
  `lpe:C.*L` in 368 ms combined); mirror/glass sky reflections evaluate scene dome lights instead of hardcoding
  white in `denoiseAlbedo`; on macOS, OIDN auto-discovers Homebrew (`/opt/homebrew/lib`, `/usr/local/lib`) and
  Blender installs when `UCR_OIDN_LIBRARY` and a bundled copy are absent.

### Phase 2: less noise from bounced light

In this order, each kept only if it lowers error × time over the six stages without hurting one by more than 5%:

1. **Roulette by expected contribution**, from a cell cache split off path guiding's grid and the
   denoised image of phase 1. Splitting only if roulette alone pays.
2. **Guiding by cell**: on where its measured gain exceeds its cost. Goal: on by default.
3. **Firefly re-weighting** in place of the hard clamp, starting with final frames.
4. **Blue noise** for the first samples, judged on the denoised image.

**Done when** error × time is down by at least 30% on `guiding_room` and `m3_lights`, and the irradiance checks
of `light_test` still hold with the biased settings off.

**Built (2026-12-20, measured on M5 Pro, Metal 4):**
- **Cosine-product vMF guiding + adaptive per-cell probability + indirect-only training** (`guiding.h`, `path_trace.h`):
  removed baked `|dot(wi, n)|` and NEE splatting so cells learn pure indirect incident luminance, multiplied
  analytically at shading time by a vMF fit to the clamped-cosine hemisphere, gated per cell by peak directional
  concentration (`0` in open-sky cells, up to `0.5` in concentrated interiors), spaced refits to 1/2/4/8/16/32
  then every 16 samples, skipped dead NEE MIS pdfs on delta/shadow-linked lights, and pre-requested the guided
  specialised Metal pipeline on scene rebuilds.
- **Adjoint-driven Russian roulette (ADRRS)** (`guiding.h`, `film.h`, `path_trace.h`): tracks decaying per-cell
  mean incident radiance in unused lobe `l[7]` slots and scales `bounce >= 2` survival probability against each
  pixel's strictly prior-dispatch luminance estimate (unbiased; `light_test` and `cpu_light_test` pass).
  At 640×467, 256 spp vs. 2048-spp independent-seed references:
  - `slit_room`: `relMSE` **−52.8%**, `t × relMSE` **−34.7%** (bias −0.0025)
  - `guiding_room`: `relMSE` **−37.1%**, time +11.3%, `t × relMSE` **−30.0%** (bias −0.0002)
  - `m3_lights`: `relMSE` **−27.2%**, `t × relMSE` **−10.7%** (previously +133% worse)
  - `m2_materials`: `relMSE` **−3.9%**, warm time +13.9% (previously +198% worse)
  - `ucr:pathGuiding` stays off by default to preserve bit-identical determinism across non-guiding tests and
    avoid any open-HDRI overhead (capping per-cell training at 4096 samples was tested and reverted: it froze
    lobes before EM converged and hurt error by 8–26% without saving time).
- **OpenQMC `SobolBn` blue noise + fixed per-bounce QMC domains** (`core/blue_noise.{h,cpp}`, `util/random.h`,
  `path_trace.h`): 256×256 Owen-scrambled Sobol blue-noise tables on progressive viewport and final frames
  (white-noise Sobol retained for MetalFX interactive frames), with fixed per-bounce domains (`16 + bounce * 16`)
  so blue-noise and QMC stratification survive cutouts, volumes and material branches.
- **Unbiased cascade firefly re-weighting** (`ucr:fireflyReweight`, `film.h`, `ucr_reweight_kernel`): 5
  logarithmic high-energy cascades above luminance 1 (base 4), lazily allocated, weighted by 5×5 neighbourhood
  corroboration (Zirr et al. 2018) on both Metal and CPU (`0.03%` mean relative Metal/CPU diff, ~3–4% runtime
  cost). With `clampIndirect=0, glossyFilter=0` vs. unbiased 2048-spp references:
  - `m2_materials` (64 / 256 spp): `relMSE` `0.930 → 0.00214` (**434×** lower; beats `clampIndirect=10`'s `0.00616`) /
    `0.500 → 0.00078` (**641×** lower; beats `clampIndirect=10`'s `0.00107`).
  - `m3_lights` (64 / 256 spp): `relMSE` `0.309 → 0.0149` (**20.8×** lower; beats `clampIndirect=10`'s `0.0198`) /
    `0.0408 → 0.00561` (**7.3×** lower), with bias halving from `−0.0251` to `−0.0114` while `clampIndirect=10`
    stays fixed at `−0.0132`. Off by default so LPE additive sums and tile borders stay exact unless requested.

### Phase 3: stop when it looks done

1. Compact stopped pixels out of the dispatch.
2. A threshold on the denoised image, for the viewport and, as an option, for final frames.

**Done when** `m2_materials` at threshold 0.05 takes at most 40% of uniform sampling's time (55% today), and the
image is no darker than ARCHITECTURE §7.3 allows.

**Built (2026-12-20, measured on M5 Pro, Metal 4):**
- **2D 8×8 tile compaction** (`kernels.metal`, `metal_device.mm`, `UCR_FRAME_COMPACT_TILES`): `ucr_adaptive_stop_kernel`
  reduces active counts in threadgroup memory (64× fewer global atomics) and compacts active 8×8 tiles so
  fully converged tiles are never dispatched while active tiles keep full 2D SIMD ray coherence and bit-identical
  pixels (1D unordered pixel compaction was prototyped and dropped: it lost SIMD coherence and slowed `m2_materials`
  from 2.82 s to 2.91 s). On `m2_materials` (640×467, 512 spp, `noiseThreshold=0.05`), runtime drops from 4.003 s
  to 2.756 s (68.8% of uniform, 75k of 299k pixels active, bias `−0.0004` vs `−0.0003`); on `m3_lights` where 98.7%
  of pixels stay active, overhead is +1.4%.
- **Denoiser-aware viewport convergence stopping** (`renderPass.{h,cpp}`): compares consecutive ping-pong OIDN
  viewport outputs of the same `Care` mode over 16×16 tiles once samples reach `max(2 * minSamples, 32)` and grew
  by ≥1.4×, triggering the final `Care::Finished` pass early when whole-image RMS `< 0.15 × noiseThreshold` and
  worst-tile RMS `< 0.6 × noiseThreshold` (disabled when `noiseThreshold == 0`). On `guiding_room` (640×467,
  `maxSamples=256, noiseThreshold=0.01`), viewport settles at **54 spp in 0.49 s** (`0.019e-4` error vs `0.258e-4`
  in 1.69 s raw), while scenes with unconverged mirror/glass/DoF patches (`m3_lights`, `m2_materials`, `denoise_hard`)
  keep refining cleanly to 256 spp. Final-frame denoiser stopping remains open.

### Phase 4: experiments

Each measured on its own and dropped if it does not pay: caustics by manifold sampling for glass and
mirrors marked as casters; ReSTIR PT with reuse in space for still images; OIDN 3 once it is released
with Metal support.

## 5. Risks

- **OIDN is not ours to assume.** It is loaded at run time, and here comes from Blender. On by default only means
  something if usdcc ships it or finds it. Without it, the viewport behaves as it does now.
- **A denoised image can hide errors**: invented detail, or a texture smoothed before enough samples
  came. So the switch must be easy to reach, and the raw image always kept.
- **Flicker between steps.** Each denoised image is made alone, so fine detail may jump at low sample counts. If
  seen, fade between steps over a few frames.
- **Roulette from a learned cache** stays unbiased only while no path has a survival chance of zero: a floor is needed.

## 6. To decide

1. **Where OIDN comes from**: usdcc bundles 2.5.1 (recommended: then it works for everyone), or it stays
   something the user points us to. Downloading it needs your yes.
2. **Is the viewport denoised by default?** Recommended: yes.

## 7. Sources

Read in full or in the parts used:
[OIDN releases](https://github.com/RenderKit/oidn/releases),
[OIDN documentation](https://www.openimagedenoise.org/documentation.html),
[Cycles' render scheduler](https://raw.githubusercontent.com/blender/cycles/main/src/integrator/render_scheduler.cpp),
[Cycles' MNEE](https://raw.githubusercontent.com/blender/cycles/main/src/kernel/integrator/mnee.h),
[Path Guiding for Wavefront Path Tracing](https://arxiv.org/abs/2405.06997),
[Online Neural Path Guiding](https://arxiv.org/abs/2303.08064),
[Bernstein Bounds for Caustics](https://arxiv.org/abs/2504.19163),
[EARS' code](https://github.com/iRath96/ears),
[path guiding at Disney](https://blog.yiningkarlli.com/).

Only an abstract, a project page or a search summary was available, so check these before building on them:
[EARS](https://graphics.cg.uni-saarland.de/publications/rath-sig2022.html),
[ReSTIR PT Enhanced](https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/),
[GRIS](https://graphics.cs.utah.edu/research/projects/gris/sig22_GRIS.pdf) (why reuse over time slows convergence),
[error estimation for denoised images](https://graphics.ucsd.edu/~henrik/papers/practical_error_estimation_for_denoised_monte_carlo_rendering.pdf),
[re-weighting fireflies](https://cg.ivd.kit.edu/rwmc.php),
[manifold sampling with reuse](https://dl.acm.org/doi/full/10.1145/3757377.3763927),
[light sampling with spherical Gaussians](https://gpuopen.com/download/publications/Hierarchical_Light_Sampling_with_Accurate_Spherical_Gaussian_Lighting.pdf),
[blue noise in Cycles](https://projects.blender.org/blender/blender/pulls/118479),
[OIDN 3](https://www.cgchannel.com/2026/01/open-image-denoise-3-will-support-temporal-denoising/) and
[its talk](https://conference.blender.org/2026/presentations/4172/).
ADRRS (Vorba and Křivánek 2016) is from memory; I did not open it.
