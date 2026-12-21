# MaterialX & OpenPBR shading verification: plan

State 2026-12-20: Phases 0–4 implemented and passing on Metal & CPU (9 CTest targets). Covers
proving correctness of our MaterialX compiler, bytecode evaluator, shading environment, and
OpenPBR 1.1 surface/displacement/volume integration in a form that runs cleanly and license-free
on GitHub Actions CI.

---

## 1. In short

Our shading stack has three distinct layers:

1. **Hydra ingestion & MaterialX compiler (ours):** `src/hydra/sceneObserver.cpp` (`ReadNetwork`)
   and `src/material/compiler.cpp` (`ucr::MaterialCompiler`). Lower pattern nodes to our bytecode
   opcodes (`src/kernel/material/material_types.h`) or expand MaterialX's XML stdlib `NodeGraph`
   implementations down to those opcodes, folding constants on the host.
2. **Pattern evaluator & shading environment (ours):** `ucr_material_run`
   (`src/kernel/material/material_eval.h`), ported MaterialX noise (`src/kernel/material/mx_noise.h`),
   and `UcrShadingEnv` (`src/kernel/integrator/path_trace.h`). The same interpreter runs on host
   folding, CPU rendering, and Metal GPU rendering.
3. **Surface BSDF closure (Adobe OpenPBR 1.1):** Vendored unmodified in `src/third_party/openpbr/`,
   wrapped by `src/kernel/closure/openpbr.h` and `ucr_resolve_openpbr`. `open_pbr_surface` maps
   directly, `standard_surface` through MaterialX's `ND_standard_surface_to_open_pbr_surface`,
   and `UsdPreviewSurface` through `surfaceUsdPreview`.

In floating-point shading, "100% correct" is established by locking down every layer with
**differential oracles**, **compiler-equivalence checks**, **exact physical invariants**, and a
**coverage ratchet** — all license-free and CI-ready:

- **MaterialX pattern nodes (exact, zero-noise):** differential oracle against MaterialX's own
  `MslShaderGenerator` + `MslRenderer` (FP32 `RGBA32Float`), plus compiler folded-vs-unfolded and
  CPU-vs-Metal bytecode parity across all supported `NodeDef`s.
- **OpenPBR 1.1 BSDF & integrator wiring (exact physics):** direct `sample`/`eval`/`pdf` numerical
  integrals, direct + end-to-end rendered white furnace tests (`L = 1` dome → exact `1.0`), and
  `UCR_FEATURE_*` specialization-constant invariance.
- **Path-traced lookdev & USD scenes (GitHub CI):** open-source OSL `testrender` (MaterialX's
  official reference path tracer via `MaterialXRenderOsl`) and compact offline-generated linear
  half-float EXR goldens diffed in CI.

---

## 2. Current baseline and known gaps

Today's material checks (`docs/ARCHITECTURE.md` §8.2):

- `tests/material_tests.cpp`: 61 hand-computed constant values + coverage report showing **668 of
  678** MaterialX 1.39.5 stdlib/pbrlib/cmlib value `NodeDef`s compile (160 of 169 categories;
  missing: `bump`, `heighttonormal`, `flake2d`, `flake3d`, `hextiledimage`, `hextilednormalmap`,
  and 3 hair helpers). Only probes 3 channels (`base_color`) or 1 (`specular_roughness`), so
  4th components (`.w`/`.a`) are untested.
- `tests/scenes/m2_patterns.usda` + `compare_patterns.py`: 8-bit PNG comparison of a handful of
  emissive pattern quads against `hdStorm`.

Concrete gaps already visible in the current code that verification will catch or scope:

| Area | Location | Issue |
|---|---|---|
| Object-space tangents | `src/kernel/integrator/path_trace.h` (`UcrShadingEnv::tangent`, `bitangent`) | Ignores `space`; always returns world space |
| Coat tangent | `src/material/compiler.cpp` (`geometryDirections`) | `UCR_SLOT_GEOMETRY_COAT_TANGENT` is defined but never wired |
| `burn` / `dodge` | `src/material/compiler.cpp` (`native`) | Divides by `fg` / `1 - fg` and relies on `clamp`; `0/0` produces `NaN` with backend-dependent clamp behavior vs. MaterialX's explicit branch |
| `normalmap` space | `src/material/compiler.cpp` (`native`) | Assumes `space="tangent"`; does not handle `space="object"` |
| `UsdPreviewSurface` | `src/material/compiler.cpp` (`surfaceUsdPreview`) | `opacityMode` (`transparent` vs. `presence`) not handled; specular workflow approximated via dielectric IOR + tint |
| `frame` vs. `time` | `src/material/compiler.cpp` (`native`) | `frame` emits `UCR_OP_TIME` (only equal when `fps == 1`) |
| Register limit | `src/material/compiler.cpp` (`allocateRegisters`) | Hard cap of 48 registers (`UCR_MAT_MAX_REGISTERS`); overflow drops all varying inputs with a warning |
| Out-of-scope features | `compiler.cpp`, `ARCHITECTURE.md` §8.1 | `gltf_pbr`, `bump`/`heighttonormal` (derivatives), hex tiling, flakes, hair nodes, non-constant matrix ops, arbitrary custom BSDF closure graphs (`dielectric_bsdf`/`layer`/`mix`), ray-footprint mip filtering |

---

## 3. Reference renderers and GitHub CI constraints

No single external renderer is ground truth for everything, and proprietary renderers cannot run
on GitHub Actions CI.

| Reference | License / CI? | Authoritative for | Limitations |
|---|---|---|---|
| **MaterialX `MaterialXRenderMsl` / `MslShaderGenerator`** | Apache 2.0 · **Live on macOS CI** | Exact FP32 reference for all MaterialX pattern, math, noise, color, and compositing `NodeDef`s | Rasterizer (single-bounce IBL); not a multi-bounce path tracer |
| **OSL `testrender` (`MaterialXRenderOsl`)** | BSD-3 · **Live on Linux/macOS CI** | MaterialX's official open-source path-traced reference for `.mtlx` `open_pbr_surface`, `standard_surface`, and `TestSuite` | Standalone `.mtlx` shaderball scenes only; does not read USD stages, UsdLux, OpenSubdiv, curves, or volumes |
| **White furnace & BSDF integrals** | Self-contained · **Live on all CI** | Exact OpenPBR 1.1 energy conservation, `sample`/`eval`/`pdf` consistency, basis handedness, MIS, `UCR_FEATURE_*` invariance | Tests physical invariants, not artistic/convention parity with other engines |
| **Our CPU vs. Metal backends** | Self-contained · **Live on macOS CI** | Bytecode VM & integrator parity across `-ffast-math` MSL and C++ | Catches backend divergence, not shared bugs |
| **OpenUSD `hdStorm` / `hdEmbree`** | Apache 2.0 · **Live on CI** | Geometry, camera, instancing, subdivision, primvars, MaterialX emission patterns | Storm is a rasterizer; hdEmbree is minimal |
| **Cycles (Blender 5.2+)** | GPL · **Live or offline goldens** | Multi-bounce light transport, shadows, volumes, curves, convergence | Does **not** natively evaluate MaterialX / OpenPBR 1.1 (translates a subset to Principled BSDF); UsdLux intensity scaling differs (~30%) |
| **RenderMan 28 (`prman` / `hdPrman`)** | Proprietary · **Offline goldens only** | Full USD/Hydra conventions (UsdLux, light linking, OpenSubdiv, volumes, LPEs, Cryptomatte) | Cannot run on GitHub CI (requires license) |
| **Arnold (`kick`)** | Proprietary · **Offline only (if licensed)** | Gold-standard OpenPBR + MaterialX + USD path tracer | Watermarked without a license; cannot run on GitHub CI |

**CI strategy:**
- Run **live** in GitHub Actions: `MaterialXRenderMsl` node oracle, compiler equivalence, CPU vs.
  Metal parity, OpenPBR BSDF integrals + white furnace, specialization invariance, coverage ratchet,
  and analytic geometry/radiometry tests (`light_test`, `volume_test`, `dof_test`, `aov_test`,
  `lpe_test`, etc.).
- Use **pre-rendered linear half-float EXR goldens** (e.g., 256×256, ~150–300 KB each) for full
  path-traced MaterialX shaderballs and USD scenes — generated once offline with open-source OSL
  `testrender` (for `.mtlx` OpenPBR/standard_surface) and/or Cycles/RenderMan (for full USD
  scenes), stored in LFS or versioned CI test assets, and diffed in CI via `ucr`.

---

## 4. Phased plan

Each phase stands on its own, adds automated CTest coverage, and lands as its own commit.

### Phase 0: Node-level differential oracle & compiler equivalence

Build `tests/material_oracle_test.mm` (plus `tests/material_eval_kernel.metal`, compiled with the
same `-std=metal4.0 -Wall -Werror -ffast-math` flags as production kernels):

- **4-path differential evaluation** across all ~668 supported MaterialX stdlib/pbrlib/cmlib value
  `NodeDef`s, testing **every output** of multi-output nodes and **all 4 channels** (extracting
  `.w`/`.a` via `ND_extract_*`):
  - **Path A (Folded Host):** `MaterialCompiler` with constant inputs (`code.empty()`).
  - **Path B (Unfolded CPU VM):** All numeric inputs routed through `ND_geompropvalue_*` so
    nothing folds; full bytecode (CSE, identity stripping, register allocation) executed by
    `ucr_material_run` on CPU.
  - **Path C (Unfolded Metal GPU VM):** Exact same bytecode executed in a single Metal compute
    dispatch running `ucr_material_run` under `-ffast-math`.
  - **Path D (MaterialX Official Oracle):** Identical `mx::Document` compiled by
    `MaterialX::MslShaderGenerator` and rendered to an FP32 `RGBA32Float` offscreen target via
    `MaterialX::MslRenderer` (`hwSrgbEncodeOutput = false`).
- **Assertions:**
  - `|Path A - Path B| <= 1e-4` (proves constant folding, CSE, identity removal, and linear-scan
    register allocation preserve semantics).
  - `|Path B - Path C| <= 1e-4` (proves CPU and Metal GPU VM parity).
  - `|Path B - Path D| <= tol` (`1e-3` default, `5e-3` for `blackbody` approximations; proves
    exact agreement with MaterialX's reference implementation).
- **Explicit edge-case battery:** `burn` & `dodge` (`fg=0, 1`, `bg=0, 1`), negative `modulo`,
  halfway `round` (`±0.5, ±1.5, ±2.5`), `smoothstep` (`low >= high`), `safepower` with negative
  base, `disjointover` (`ba == 0`, `fa + ba > 1`), `unpremult` (`alpha == 0`), `rgbtohsv`/`hsvtorgb`
  across all 6 hue sectors + grays + hue wrap, `blackbody` across 800K–25000K, `normalmap` in
  `tangent` and `object` space, `worleynoise` styles 0/1/2, `roughness_anisotropy` negative/high.
- **Coverage ratchet:** Fail CI if any previously supported `NodeDef` category regresses into the
  unsupported list.
- **Done when:** `ctest -R material_oracle_test` runs in a few seconds and every genuine failure
  is either fixed or explicitly documented.

### Phase 1: OpenPBR 1.1 BSDF physics & specialization invariance

Build `tests/bsdf_test.cpp` (registered for both Metal and `UCR_BACKEND=cpu`):

- **Direct OpenPBR unit checks** (compiling `src/kernel/closure/openpbr.h` directly in C++):
  - **PDF normalization:** Monte Carlo sphere integral of `openpbr_pdf` equals `1.0` across
    diffuse, glossy dielectric, metallic, clearcoat, fuzz, thin-film, thin-walled, and volumetric
    transmissive configurations at normal and grazing incidence.
  - **Sampling vs. evaluation consistency:** Directional-hemispherical reflectance from
    `openpbr_sample` matches uniform Monte Carlo integration of `openpbr_eval`, and
    `openpbr_eval(wi) / openpbr_pdf(wi)` matches the returned sample weight for non-delta lobes.
  - **Direct white furnace:** Directional-hemispherical reflectance `<= 1.0` everywhere and
    `≈ 1.0` for lossless unit-albedo configurations (Lambert, Oren–Nayar, rough/smooth metal,
    dielectric, clearcoat over white diffuse, thin-walled transmission).
- **End-to-end rendered white furnace** (through `UsdImagingGL` + `hdUcr`, linear AOV, unclamped,
  `glossyFilter = 0`):
  - Sphere inside a uniform white dome (`L = 1`) for `open_pbr_surface` (diffuse, rough diffuse,
    glossy dielectric, metal across roughnesses 0.05/0.3/0.8, clearcoat, fuzz, thin-walled glass,
    solid glass), `standard_surface` (testing `ND_standard_surface_to_open_pbr_surface`), and
    `UsdPreviewSurface` (metallic and specular workflows).
  - Converged pixel values must equal `(1, 1, 1)` within tight MC tolerance (~1–2%).
- **Specialization-constant invariance:**
  - Render a test material alone (minimal `UCR_FEATURE_*` bitmask) vs. in a scene that forces all
    `UCR_FEATURE_MATERIAL_ALL` bits ON (same seed, same camera). Outputs must match within
    floating-point noise floor / bit-for-bit on Metal and CPU.
- **Done when:** `bsdf_test` and `cpu_bsdf_test` pass on Metal and CPU.

### Phase 2: Fix bugs surfaced by Phases 0–1 and code audit

Address concrete divergences found by `material_oracle_test`, `bsdf_test`, and §2:

1. Fix `burn` / `dodge` divide-by-zero handling to match MaterialX's explicit branch semantics.
2. Wire `geometry_coat_tangent` in `Compilation::geometryDirections`.
3. Support `space="object"` in `normalmap`.
4. Support object-space `tangent` and `bitangent` in `UcrShadingEnv` (or transform world tangent
   back to object space via inverse instance transform).
5. Handle `UsdPreviewSurface` `opacityMode` (`transparent` vs. `presence`).
6. Separate `frame` from `time` properly (or supply `framesPerSecond` in `UcrShadingEnv`).
7. Add register-pressure fuzz test (wide DAGs near and above 48 registers) and either raise the
   register budget or implement spilling so complex production MaterialX graphs never silently
   drop varying inputs.
- **Done when:** Every Phase 0 edge case and every item above has a passing regression test.

### Phase 3: Shading environment, textures, primvars, color spaces, displacement & volumes

Build `tests/shading_env_test.cpp` (rendered end-to-end on Metal and CPU, linear float AOVs):

- **Coordinate spaces & transforms:** Verify `position`, `normal`, `tangent`, `bitangent`,
  `transformpoint`, `transformvector`, `transformnormal`, and `normalmap` on meshes with
  rotation, non-uniform scale, and negative-determinant mirrors against analytic ground truth.
- **Textures & UDIMs:** Synthetic asymmetric test texture checked across all 4 MaterialX address
  modes (`periodic`, `clamp`, `mirror`, `constant` outside `[0, 1]`), `uv_scale`/`uv_offset`,
  missing-texture `default` fallback, grayscale & gray-alpha swizzles, UDIM seams (1001–1004),
  and `UsdUVTexture.sourceColorSpace` (`raw`, `sRGB`, `auto`) vs. MaterialX `colorspace`.
- **Primvars:** `geompropvalue`, `texcoord`, `UsdPrimvarReader` across `constant`, `uniform`,
  `vertex`, and `faceVarying` interpolations plus missing-primvar fallback.
- **Color management:** Verify constant inputs, textures, `blackbody`, and `luminance` under both
  `lin_rec709` and ACEScg (`lin_ap1_scene`).
- **Displacement & Volume terminals:** Verify `compileDisplacement` (scalar & vector displacement,
  scale) and `compileVolume` (`absorption_vdf`, `anisotropic_vdf`, `uniform_edf`, `add`, `mix`,
  `multiply`) against analytic expectations.
- **Done when:** All environment, texture, color, displacement, and volume checks pass on both
  Metal and CPU.

### Phase 4: Path-traced golden EXR regression suite

- Curate a compact set (~15–20) of canonical `.mtlx` / `.usda` lookdev scenes from MaterialX's
  `resources/Materials/Examples/` and `TestSuite/` (covering `open_pbr_surface` metals, rough
  dielectrics, clearcoat, fuzz, thin-film iridescence, glass/transmission, subsurface,
  `standard_surface` translations, `UsdPreviewSurface`, procedural/textured shaderballs, and
  multi-bounce Cornell/lights scenes).
- Generate 256×256 linear half-float EXR goldens offline using **OSL `testrender`**
  (`MaterialXRenderOsl`, BSD-3) for MaterialX shaderballs and converged unbiased references for
  full USD scenes.
- Add a CTest target that renders each scene with `ucr` (linear EXR, matched bounces, unclamped)
  and asserts per-scene linear relMAE / RMSE / FLIP thresholds against the goldens.
- **Done when:** A single command validates end-to-end path-traced appearance against open-source
  reference goldens.

### Phase 5: GitHub Actions CI integration

- **macOS Apple Silicon job (`macos-15`):**
  - Build with offline Metal kernels + CPU Embree backend.
  - Run `material_tests`, `material_oracle_test` (all 4 paths + coverage ratchet), `bsdf_test`
    (Metal + CPU), `shading_env_test`, golden EXR regression test, and existing CTest suite.
- **Linux CPU job (`ubuntu-latest`, optional/later):**
  - Build CPU backend + `MaterialXRenderOsl` (`oslc` + `testrender`) to run the MaterialX OSL
    reference path tracer live in CI without requiring a Mac GPU.
- **CI gates:**
  - Zero compiler/shader warnings (`-Werror`).
  - Zero coverage regressions in the MaterialX `NodeDef` manifest.
  - Zero tolerance failures across node oracle, furnace tests, specialization invariance, and
    golden EXR diffs.

---

## 5. Implementation status (2026-12-20)

| Phase | Test targets | Status |
|---|---|---|
| Phase 0 — Node oracle & compiler equivalence | `material_tests`, `material_oracle_test`, `material_testsuite_test` | **Done** — **678/678 (100%)** stdlib value nodedefs across all 169/169 categories (`798` 4-path cases: folded / CPU VM / Metal VM / MaterialX MSL), `427` official `TestSuite/stdlib/` outputs on 16×16 UV grid vs. MSL, **65/65** official `Examples/` surface materials (`StandardSurface` incl. `hextiled`, `OpenPbr`, `GltfPbr`, `UsdPreviewSurface`, `DisneyPrincipled`, CPU == GPU), 100% coverage ratchet |
| Phase 1 — OpenPBR BSDF physics & invariance | `bsdf_test`, `cpu_bsdf_test` | **Done** — direct `sample == eval/pdf`, spherical `pdf`/`eval` integrals, direct & rendered white furnace, `UCR_FEATURE_*` specialization invariance (`maxDiff = 0`) |
| Phase 2 — Compiler & environment fixes | All of the above | **Done** — fixed 10+ bugs + closed all remaining stdlib & surface gaps: `deon_hair_absorption_from_melanin`, `chiang_hair_absorption_from_color`, `chiang_hair_roughness`, `flake2d`/`flake3d` (`UCR_OP_FLAKE`), `hextiledimage`/`hextilednormalmap`, `heighttonormal`/`bump` (finite-difference UV/position shift), `disney_principled`, custom `ND_surface` BSDF/EDF closure graphs, `gltf_pbr` `anisotropy_rotation`, `UsdUVTexture` 2.2 `rgba`, `UsdPreviewSurface` explicit `opacityMode="transparent"`, `UCR_MAT_MAX_REGISTERS=96`, recursion guard 256 |
| Phase 3 — Shading environment, textures, primvars, displacement & volumes | `shading_env_test`, `cpu_shading_env_test`, `material_tests` | **Done** — MaterialX & UsdUVTexture address modes, UDIMs, raw vs. sRGB, grayscale, HDR float32 (> 65504), `UsdTransform2d`, non-uniform & mirror transforms, all 4 primvar interpolations, `opacityThreshold`, `timeCode`/`frame` plumbing (`HdSceneGlobalsSchema::GetCurrentFrame()` / `ucr:frame`), `GfColorSpace` working-space conversion (e.g. ACEScg `lin_ap1_scene`) for textures and color-space-tagged constants, `hextiledimage`, `compileDisplacement` & `compileVolume` |
| Phase 4 — Path-traced lookdev verification | `lookdev_test`, `cpu_lookdev_test` | **Done (analytic & cross-translation)** — `gltf_pbr` / `standard_surface` / `UsdPreviewSurface` == `open_pbr_surface` (`rmse = 0`), `surface_unlit`, Beer–Lambert glass volume transmittance, thin-film iridescence, `coat_darkening`, anisotropic `geometry_tangent`, independent `geometry_coat_normal`. External OSL `testrender` EXR goldens remain optional for Phase 5 CI |
| Phase 5 — GitHub Actions CI & CPU/Metal parity | `.github/workflows/release.yml`, `.github/workflows/metal-parity.yml`, `texture_parity_test`, `metal_parity_test` (was `cpu_test`) | **Done** — `release.yml` runs the CPU suite on hosted `macos-26` on every PR; `metal-parity.yml` runs the Metal 4 + CPU parity suite on self-hosted Apple Silicon runners; direct `CpuTextures` vs. Metal `texture2d` sampler parity across all 9 formats/address modes/UDIMs (`2314` lookups, max rel diff `0.0017`); expanded `cpu_test` with paired-tile statistical checks covering all 13 AOVs, curves/points, motion blur, DoF, textures/ACEScg, `fireflyReweight`, adaptive sampling, and OpenVDB volumes |
