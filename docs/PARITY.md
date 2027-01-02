# Parity between the backends

usdcc Render draws the same image on Metal, OptiX and the CPU. This page says what "the same" means,
how it is checked and where the backends still differ.

## What is held to what

The CPU backend (Embree, `device/cpu/`) is the reference: the others are compared with it, not with
each other.

```
 Metal (macOS)  ──metal_parity_test──┐
                                     ├── CPU ──golden_test── tests/golden (CPU, Windows)
 OptiX (Windows) ─optix_parity_test──┘
```

- **Metal against the CPU** on a Mac, **OptiX against the CPU** on a PC with an NVIDIA GPU: the same
  scenes and features rendered on both sides with the same random numbers (OpenQMC is a pure function
  of pixel, sample and seed, in every backend's compilation of `kernel/util/random.h`).
- **The CPU of one platform against the CPU of another** through `tests/golden`: images the CPU
  rendered on Windows (MSVC, x64), which `golden_test` compares with the CPU of the machine it runs
  on, with the same statistics. That ties Metal to OptiX without a machine that has both.

Bit-identical images are not the goal and do not happen: the hardware's triangle tests, the order
of BVH traversal and the rounding of each compiler's libm differ. A ray that rounding sends past
an edge on one side and not on the other is another path from there on. So the checks are of two
kinds: pixel by pixel where the same random numbers should give the same pixel, and statistical
where paths may part ways.

## The tests

`tests/parity_test.cpp`, one executable:

```
parity_test [--test metal|optix|golden] [--ref cpu] [--goldens DIR] [--converged [--samples N]] [scenes]
```

| ctest | what | label |
|---|---|---|
| `metal_parity_test` | Metal against the CPU (Metal builds) | `metal` |
| `optix_parity_test` | OptiX against the CPU | `gpu` |
| `golden_test` | the CPU against `tests/golden` (every build with Embree) | |
| `metal_converged_test`, `optix_converged_test` | converged images, below | `metal`, `gpu` |
| `optix_curves_test` … `optix_volume_test` | the feature tests on OptiX, beside the `cpu_*` ones | `gpu` |
| `cuda_parity_test` | the kernels' functions on CUDA and the CPU from the same inputs, with exact division and square roots | `gpu` |
| `cuda_parity_approximate_test` | the same with the approximate ones OptiX renders with (Floating point, below) | `gpu` |
| `optix_launch_samples_test` | several samples in one OptiX launch against one call a sample, the same to the bit | `gpu` |
| `cpu_simd_test` | what the CPU backend has written for AVX2 (texture filtering, light tree weights, 16-bit floats) against the code of every target, the same to the bit | |
| `kernel_stack_test` | the kernels OptiX compiles for a scene keep nothing on a thread's stack; compiles, but runs nothing on a GPU | |

`ctest -LE gpu` leaves out what needs an NVIDIA GPU: that is what `release.yml`'s Windows and
`linux-x64` rows run on GitHub's runners, which build the OptiX kernels but cannot run them, and all
there is on `linux-arm64`. The `gpu` tests, and the `metal` ones, run on a developer's machine before a
change merges.

A backend that cannot start falls back to the CPU, where most tests pass as well. So `ucr_test_env`
(`tests/CMakeLists.txt`), which every test that renders goes through, has CTest look for the warning the
plugin then gives:

- An `optix_*` test fails.
- In a Metal build the tests that run on Metal have the label `metal`. They fail when Metal should have
  started, as when its kernels do not compile, and are skipped on a Mac that has no Metal 4 or no ray
  tracing, as the virtual machines of CI. A skipped test has shown nothing about Metal.

On a Mac with Metal 4, with no other work on the GPU:

```bash
python3 tools/check_metal.py
```

It builds, runs the `metal` tests on Metal alone and fails if one fails, is skipped, or does not say that
Metal 4 rendered. Then it runs `metal_parity_test` again in a second build (`build-source`) whose kernels are
compiled at start-up (`UCR_METAL_KERNELS=SOURCE`), as in the packages.

OptiX on Linux passes the same `gpu` tests as on Windows. They ran on an RTX 4090 in WSL2 with OptiX's
libraries of NVIDIA's Linux driver 620.85.02 on `LD_LIBRARY_PATH`, which NVIDIA does not support; no
machine that runs Linux itself has been tried.

On Windows on Arm OptiX has never run. Its kernels are those of Windows x64, byte for byte (`release.yml`
prints their hashes in both rows); what calls them is compiled for another processor and unproven.

The cases, each rendered at 160×160 on both sides:

1. The test scenes at 32 samples (`m1_features`, `m2_materials`, `m2_patterns`, `m3_lights`,
   `m5_products`, `m6_closures`, `m7_lights_and_glass`, `guiding_room` with path guiding). The last but
   one has a rect light with a texture, a mesh light, glass that overlaps by priority, and ribbons of hair.
2. Every AOV of `m5_products`: depth, ids, normals, albedos, roughness, light path expressions,
   Cryptomatte.
3. What each backend does its own way: curves and points, motion blur, depth of field, textures in
   every address mode with an ACEScg working space, firefly re-weighting, adaptive sampling,
   OpenVDB volumes, Chiang hair, mipmaps on a tilted plane.
4. The hazards of hardware traversal:
   - `empty`: a stage with nothing to hit (OptiX has no acceleration structure then);
   - `glass_points_curves`: glass spheres and a thick glass tube, whose refracted rays start inside;
   - `inside_point`: the camera inside a glass sphere;
   - `straight_curves`: the joints and the ends of wide straight curves, close up;
   - `deforming`: a mesh, points and curves whose points move while the shutter is open.
5. Interactive frames (`interactive_features`, `_materials`, `_lights`), before and after the camera
   moves, below.

The measures (`compareColor`): **relMean**, the difference of the image means over the larger;
**apart**, the share of pixels more than 5% apart in some channel; **tileRelRms**, the RMS of the
differences of 16×16 tile means over the image mean; **pairedZ**, the mean tile difference over its
standard error. Ids are compared exactly per pixel, depth to 0.01, Cryptomatte by its first rank.
The thresholds, per case in the source, are mostly relMean < 1% and apart < 3% for the scenes, and
relMean < 1.5–2%, tileRelRms < 3–5% for the features; path guiding gets relMean < 3% and
tileRelRms < 12%, because its training sums arrive in another order on a GPU and so its paths go
other ways.

### Interactive frames

The denoised frame cannot be compared: MetalFX and OptiX's denoiser are different networks, and the
CPU has none. What they are given can. With `ucr:interactiveCapture` (for tests), every change is one
interactive frame (`kernel/integrator/interactive.h`) traced through the pixels' centres, at full
size, and kept as traced: its colour, depth, ids and every guide, which the render stats return
(`interactiveCapture`). The CPU traces the same frame. Each case is a frame of a scene and one after
the camera moved a little, which has motion (4.5–5.6 pixels on average) and, from the second frame
on, light sample reuse across frames.

Colour is held to what the scenes are (relMean < 1%, apart < 3%), depth and ids as in the AOVs; the
normals, albedos, roughness, the denoise mask and the motion per pixel: more than 0.01 off in at
most 1% of the pixels; the distance to what a glossy bounce hit in at most 2%, since a path that
rounding sends elsewhere hits something else.

### Converged

`--converged` renders each test scene at 256 samples three times: the reference with seeds 0 and
1, the backend under test with seed 1. The test's difference from the reference's seed 0 must be no
more than 1.5 times the reference's own seed 1 difference from it (relMSE over 8×8 tile means, so a
few fireflies do not decide it). Same-seed comparisons cannot see a bias where paths part ways; this
one does, because a backend that converges elsewhere is further from the reference than the
reference's own noise.

### Golden images

`tests/golden/<case>.exr`, one per case: each AOV's channels as `<aov>.R` … `<aov>.A` (only those
that are not all 0), halfs where the checks allow for their rounding and floats for ids, depth and
sample counts, ZIP-compressed, with `ucr:backend` and `ucr:platform` in the header. About 6 MB in
all; noise does not pack smaller (PIZ was tried).

What a random number picks must not depend on the platform's standard library: `std::sort` and
`std::nth_element` leave the order of equal elements to it. The light tree did until Linux was added,
where two lights at one height changed sides and `m3_lights` had 79% of its pixels apart, with the
right mean but other noise. Ties are broken by index now (`core/light_tree.cpp`).

Since then the platforms agree. Against the goldens (Windows x64) on GitHub's runners, in all five
rows, no scene's colour has its mean more than 0.02% off or more than 0.03% of its pixels apart, on two
processors, three compilers and Embree 4.3.3 and 4.5.0 (`win-arm64`). Path guiding is the exception, whose
training sums arrive in another order in every run: 73-94% of the pixels of `scene_guided` are apart,
its mean within 0.4% and its tiles 0.7-1.2%. Each row of `release.yml` prints its own figures.
`golden_test` holds the scenes' colour to the mean (< 1%) and the tiles (< 2%), not to the share of
pixels apart, and no threshold is wider for any platform.

What every backend gets wrong alike, no comparison between them shows. Shadow rays kept the direction
and length from the surface although they start a little off it, so close to an emissive mesh they hit
the light itself: a third of its light was missing in `light_test`'s cases,
on the CPU and on OptiX alike. `light_test` has the
exact answer for a panel close to the surface now, and the goldens are from after the fix.

They change only when the CPU's images are meant to change. Then, on Windows, with the build the
others are held to:

```
python3 tools/update_goldens.py build
```

renders them again (`UCR_WRITE_GOLDENS=1` makes `golden_test` write in place of compare), checks
them once more and shows what changed in git. Commit them with the change that moved them.

### The report

```
python3 tools/parity_report.py build [out] [--converged]
```

runs the parity tests the build has through ctest and writes, for each, a page with every case's
two images, their difference ×8 and its checks, and an index of them (`UCR_PARITY_REPORT=<dir>` makes
`parity_test` write one).

## Floating point

| | multiply-add contraction | division and square roots | fast math |
|---|---|---|---|
| CPU, MSVC, and `clang-cl` for the kernels | no (`/fp:precise`; `-ffp-contract=off`), the same images to the bit | exact | no |
| CPU, clang and gcc | no: `-ffp-contract=off`, so that every platform's CPU rounds alike | exact | no |
| OptiX (NVRTC) | no: `--fmad=false` (`UCR_CUDA_FMAD`) | approximate, off by a last bit or two (`UCR_CUDA_EXACT_DIVISION` for exact) | no (`UCR_CUDA_FAST_MATH`) |
| Metal | yes | approximate | `-ffast-math` |

Measured on OptiX (RTX 4090), with contraction or fast math on: the images stay within every check of
`optix_parity_test` and `optix_converged_test`, with no measurable change in the converged ratios;
`cuda_parity_test` fails, because single BSDF and light evaluations move past its 1e-4 (2.4–2.5% of
the OpenPBR evaluations, 0.9–1.5% of the light samples, the largest a different lobe chosen). Both
stay off.

Approximate division and square roots are on, for their speed (`docs/PERFORMANCE_PLAN.md`, phase 5).
Images stay within every check, and the mean of a long render is the same to 0.01%. Of single
evaluations 1.5% of OpenPBR's and 0.13% of the light samples are more than 1e-4 from the CPU's. Nearly
all of OpenPBR's are ill-conditioned: of 929 in 60000, the CPU's own result moves at least half as far in
919 when what goes in changes by a last bit or two. The mean weight over mirrors and smooth glass is the
CPU's to 2e-6. The 5 weights more than 1% off are all of dispersive glass: at worst 0.65 for 0.46, where
such a change takes the CPU's anywhere from 0.12 to 0.95.

So `cuda_parity_test` compiles the functions with exact division, which tests that both sides have the
same mathematics, and `cuda_parity_approximate_test` as they are rendered with. The second leaves out up
to 2% of the evaluations as ill-conditioned, by the test above, and holds the rest to the same limits.

Numbers below 1.2e-38 are zero on OptiX (`--ftz=true`; `UCR_CUDA_DENORMALS` keeps them), as fast math has
them on Metal. The CPU keeps them. `cuda_parity_test` keeps them too, with the exact division.

`sin` and `cos` on OptiX are CUDA's without its reduction of angles beyond 105615 (`kernel/compat/cuda.h`),
to the bit the same below. A material's own sine and cosine nodes, whose angles may be of any size, have
CUDA's. (`sinpi` of the angle over π rounds once more, and `cuda_parity_test` failed with it: 0.31% of the
OpenPBR evaluations were more than 1e-4 off.)

Comparing backends does not see an error they share. `light_sampling_test` compares the solid angles of
lights, from 1 sr to 1e-9 sr, with double precision, and `light_test` rendered irradiance with sums done by
hand, down to a sphere of 0.1 mm radius at 2 m: until 2026-12-26 lights below about 1e-4 sr were too bright
or too dark on every backend.

Metal is held to the CPU by the statistical checks; its pixels are not expected to match bit for bit.

## Where they differ

- **Path guiding**: the training sums of a GPU arrive in another order, so after the first pass
  the guided paths differ (85% of the pixels more than 5% apart at 32 samples, the mean 0.0–0.3%,
  tile RMS 0.9%); converged, the ratio is 0.93–1.07.
- **Points and curves seen from inside**: Embree hits the wall of a sphere or tube that a ray starts
  inside. OptiX's built-in spheres and curves report no hit from inside; Metal's report one to a ray
  that starts well inside (a camera in a glass sphere) but not to one that starts just inside, as a
  refracted ray does: glass points looked like thin shells on both (`glass_points_curves` 6.8% apart
  in the mean on Metal, 12% on OptiX). So both search for that wall backwards
  (`kernel/integrator/solids.h`): a ray that starts inside the sphere around the points and curves
  whose material is not hair looks back from no further than the longest way through one of them,
  and the first wall it leaves through is one a ray coming the other way enters. OptiX searches a
  second instance acceleration structure of those alone; Metal, whose instance masks have no bit to
  spare from light linking, searches the whole scene, skipping the surface it starts on (the forward
  search has found every triangle and every wall entered before its hit, so nothing else can come up).
  Both ways give the CPU's images on OptiX. Hair needs none of it: its BSDF has the inside of the
  fibre, and rays pass through the back walls of fibres. The cost, in a scene of 40,000 diffuse
  points and 3,000 diffuse curves, was 1.2–1.6 times the time per sample on OptiX, measured on a GPU
  that was busy with something else; it is to be measured again.
- **A closed tube seen from inside**: rays that leave the inner wall of a straight tube of Embree's,
  or of any tube of OptiX's, slip out about once in a thousand; in Embree's Bezier tubes almost never.
  Only a camera inside a tube with no light inside shows it.
- **Ends and joints of straight curves**: 0.2% of the pixels of `straight_curves` are apart.
- **Faces in the same place**: which of two a ray hits is a tie that Embree and OptiX break differently.
  The prism of `dispersion.usda` stood with its bottom face in the floor: the image was 0.1–0.3% brighter
  on OptiX, with 3.8% of its pixels apart. 1 mm above the floor they are the same. Scenes that compare
  backends should have no such faces.

## Figures

OptiX against the CPU, RTX 4090 and 32 threads, at the state of this page:

| case | relMean | apart |
|---|---|---|
| test scenes | 0.00% | ≤ 0.01% |
| path guiding | 0.0–0.3% | 85% (tile RMS 0.9%) |
| every AOV, ids, depth, Cryptomatte | 0.00% | 0.00% |
| curves and points, motion blur, depth of field, textures, mipmaps, volumes, hair, re-weighting, adaptive sampling | 0.00% | ≤ 0.01% |
| glass points and curves, camera inside a glass point | 0.00% | ≤ 0.2% |
| straight curves, deforming points and curves | 0.02–0.05% | 0.2–0.3% |
| converged, all scenes | ratio 1.00, guiding 0.93–1.07 | |
| interactive frames as traced: colour | 0.00% | ≤ 0.01% |
| their depth, ids, normals, albedos, roughness, denoise mask, motion, hit distance | identical: no value 0.01 apart | |

The CPU of Windows against its own goldens is exact but for the halfs' rounding (relMean ≤ 0.02%).
The CPU of macOS (Apple clang 21, arm64) against them: every case within its checks but the colour
of `m5_products`, which is the same image a few paths apart (above).
