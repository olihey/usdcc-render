# Render pass plan

Support for `UsdRenderPass` and the gaps left in the rest of `UsdRender`. Written 2026-12-24 against
commit 014bd2d. We build and test with OpenUSD 26.11; it has to keep building against a user's own 26.08,
which we can no longer try here.

**usdcc's side** is [olihey/usdcc#353](https://github.com/olihey/usdcc/pull/353): passes in Render
Settings, final renders, the queue, `usdcc_node`, Python and the viewport. It was open when this was
updated the same day, at commit eab86ad0; its design is usdcc's `docs/RENDER_PASSES.md`. What it means
for this plan is in §2.

| Phase | State |
|---|---|
| 1. The pass reaches the scene | Built (`hydra/renderPassSceneIndexPlugin`) |
| 2. Kernels | Built, on Metal and the CPU. OptiX uses the same kernel code, but could be neither compiled nor run here |
| 3. `ucr` | Built |
| 4. The rest of UsdRender | Built |
| 5. usdcc | PR 353, except for what is left in phase 5 below |

**What came out differently from the plan below:**

- **The camera bit** is bit 0, which every instance has, and hidden ones give up. A bit of its own at the
  top, as planned, does not work: Metal looks only at the lowest 8 bits of an instance's mask (measured on
  an M5 Pro). So there are still 31 link collections, and nothing changes for scenes without hidden prims.
- **Shadow linking on Metal** was wrong after 7 collections for the same reason, before this too: a light
  whose shadow collection was a later one threw no shadows. Fixed since for all 31 (`LinkOrder` in
  `metal_device.mm`, docs/ARCHITECTURE.md §7.2), also beside prims hidden from the camera.
- **Predicates** are USD's (`isa`, `kind`, `hasAPI`...), as for OpenUSD's own `prune`. Hydra's
  (`hdType`...) are errors in both.

**For the release notes**, as existing scenes can look different:

- Where a prim has a material for `full` and one for all purposes, `full` now wins (problem A).
- `ucr` with a settings prim without products now follows its `includedPurposes`, so prims with the purpose
  `render` show only when it lists that, as with products (problem D).
- A product's `ucr:` settings now count (problem C).

**Measured** on an M5 Pro, OpenUSD 26.11, Kitchen Set without a pass, 1280x720, 64 samples, 15 rounds of the
old build, a copy of it and the new one in turn: no difference between old and new (best 1.47 s each, median
of the pairs 0.0%). The copy shows the noise, half of the pairs within about 2.6%, so a difference of
1% would not show for sure. The images are the same bit for bit. Not measured on OptiX.

## 1. Where we were

This and what follows is the plan as it was, before any of it was built. At commit 014bd2d
`UsdRenderSettings`, `UsdRenderProduct` and `UsdRenderVar` worked (ARCHITECTURE.md §9). `UsdRenderPass`
did not: nothing in `src/` or `tools/` read one.

Checked with `usdrecord -rp` on a scene with one pass for each collection, each naming a sphere and a
native instance. "No effect" means the PNG is the same file, byte for byte, as without the collection.

| Collection | 26.08 | 26.11 |
|---|---|---|
| `prune` | No effect | Works, instances too: OpenUSD 26.11 prunes for every renderer |
| `renderVisibility` | No effect | No effect |
| `cameraVisibility` | No effect | No effect |
| `matte` | No effect | No effect |

Hydra carries the active pass to us in the scene globals (`activeRenderPassPrim`), but each renderer
applies the last three collections itself. Storm and hdPrman do so in scene indices of their own.

| Other pass property | State |
|---|---|
| `renderSource` | `usdrecord` follows it. `ucr` has no option for a pass |
| `inputPasses`, `fileName`, `passType`, `command` | Not read |
| `hydra:rendererName` (`HydraRenderPassAPI`) | `usdrecord` follows it. `ucr` does not |

With PR 353 usdcc names the active pass in final renders (`SetActiveRenderPassPrimPath`) and in each
viewport (`HdsiSceneGlobalsSceneIndex`).

### Problems found

| # | Problem | Checked by |
|---|---|---|
| A | A material bound for all purposes wins over one bound for `full`. UsdRender's default order is `["full", ""]`, and `materialBindingPurposes` is never read (`BoundMaterial` in `sceneObserver.cpp`) | Rendered |
| B | A `deepRaster` product is written as a flat image without a warning | Rendered |
| C | `ucr:` settings on a RenderProduct are ignored (asked for 4 samples, got the settings prim's 32) | Rendered |
| D | `ucr` with a settings prim that has no products ignores its `aspectRatioConformPolicy`, `dataWindowNDC` and `includedPurposes` | Read in code |
| E | A pass whose `renderVisibility` leaves out every light would be black, while one that prunes them all gets the default dome | Read in code |

## 2. What usdcc's PR means for us

- **usdcc doesn't make up for a renderer.** It says which pass is active; the collections are the
  renderer's work, and what one doesn't support is ignored without a warning. With this renderer
  Everything Except, Only These, Hidden from Camera and Holdout therefore do nothing until phases 1 and 2
  are in the pack usdcc ships. Remove from Scene should work already, as usdcc has OpenUSD 26.11.
- **The fallback light must survive the pass.** When a pass leaves no light, usdcc adds Hydra's dome.
  Storm then hides that dome too, since it is not in the collection, and "Only These" without a light
  comes out black. Ours should not: see phase 1.
- **A pass without lights isn't meant to be black**, whether they are pruned or left out. This turns our
  fix for problem E around: it was to be black, and now gets the default lighting.
- **Expressions:** usdcc hands them on as written, and notes that Storm hides the whole scene for
  `{hasAPI:LightAPI}`. With USD's predicates, as RenderMan has them, ours reads what USD does.
- **The viewport changes passes live**, so that has to be right from the start, not only final renders.
- **`ucr` should behave like `usdcc_node render`**: the same options, errors and file names (phase 3).

## 3. What to build

### Phase 1: the pass reaches the scene (small to medium)

- **A scene index plugin**, `hydra/renderPassSceneIndexPlugin.{h,cpp}`, for our renderer. It reads the
  active pass, compiles its collections with `UsdImagingGetCollectionPredicateLibrary` (the plugin then
  links `usdImaging`), and dirties the prims a change of pass affects. It goes after procedurals are
  expanded, as Storm's does. `HdsiUtilsCompileCollection` takes a predicate library only from 26.11 on, so
  the evaluators are made directly, the same way for both versions.
  - `renderVisibility`: visibility becomes false, or the instancer's `mask` for native instances. The
    observer already follows both, lights included.
  - `cameraVisibility` and `matte`: a flag on the prim, or an array with one for each native instance.
  - An empty collection is no rule, as for Storm and RenderMan. "Only These" with nothing listed shows
    everything.
- **The application's lights are left alone.** The camera light and the dome that `UsdImagingGLEngine` adds
  are not the stage's, so no collection can name them. They have no `__usdPrimInfo`, which stage prims
  do.
- **Fix E**: lights the pass hides count as not there, so a pass that leaves none gets the default dome,
  as pruning them all does already. An application's own dome comes first: there are never two.
  `HdUcrRenderPassPrunesLights`, written for the opposite, goes.
- **Pruning on 26.08**: the plugin puts `HdsiRenderPassPruneSceneIndex` before its own below 26.11. It
  knows only Hydra's predicates there; paths work. usdcc has 26.11, so this is for other hosts. It is a
  line behind a `PXR_VERSION` check, and stays untested unless a 26.08 is built for it.

### Phase 2: the kernels (small to medium)

- **`cameraVisibility`**: instances get a camera bit in `linkMask`, and camera rays trace with that bit
  alone. All three backends already take a mask for each ray, so shadows, reflections and light from the
  object stay. Without hidden objects camera rays keep `UCR_LINK_ALL`, as now.
  - Link collections go from 31 to 30. On OptiX, with 8 mask bits, such a scene falls back to the slower
    any-hit test one category sooner.
  - Volumes are not in the acceleration structure: `ucr_volume_track` needs the mask as well.
  - Domes need a flag each, beside `domeLightCameraVisibility`. Other lights are never seen by the camera
    here, so there is nothing to do for them.
- **`matte`**: a flag in the instance's unused `pad2`. When a camera ray's first surface (after cut-outs)
  is matte, the path ends with no colour and alpha 0. Seen in a mirror or by a shadow ray, the object is
  as ever. This covers edges, motion blur and depth of field, as each sample decides for itself.
  - Colour, light path AOVs and denoiser guides are 0 there. Depth, ids, normals and positions stay, as
    compositing wants them. Cryptomatte leaves the object out.
  - Volumes need the same: absorption without colour or alpha.
- Interactive frames run the same path code; check their history across a matte's edge.

### Phase 3: `ucr` (medium)

As `usdcc_node render` does it, so that a stage gives the same files and errors with either:

- `--pass PATH`, several times, or `--all-passes`, not both. `--list` shows passes with their type,
  settings and inputs. Without either option nothing changes.
- **Settings**: the ones given, the pass's `renderSource`, the stage's default. Then their products render
  with the pass active.
- **File names**: a `<pass>` token. A name without it gets `_<pass>` before the frame, whenever there is a
  pass: `beauty.####.exr` becomes `beauty_characters.####.exr`.
- **Errors, before anything renders**: the prim isn't there or isn't a `RenderPass`, its `renderSource`
  isn't a `RenderSettings`, it has a `fileName`, or it prunes the render camera.
- `fileName`: another program's pass, so `--all-passes` leaves it out. Reading settings from a USD file it
  names is dropped: usdcc doesn't, and the two would differ.
- `hydra:rendererName` for another renderer: `--all-passes` skips the pass and says so. `--pass` renders it,
  as whoever runs `ucr` has picked the renderer.
- `inputPasses`: with `--all-passes`, passes that others need come first; a cycle is an error. usdcc doesn't
  order by it yet.

### Phase 4: the rest of UsdRender (small)

Problems A to D: read `materialBindingPurposes` in its order (the default being `full`, then all
purposes); warn about `deepRaster`; apply a product's `ucr:` settings, which also keeps products with
different ones from being rendered together; one code path for settings with and without products.

A changes how existing scenes look where both bindings exist, so it belongs in the release notes.

### Phase 5: usdcc

PR 353 has what was planned here: the pickers, the active pass and one job per pass. Left, in
olihey/usdcc, once it is merged and we have a release with phases 1 and 2:

- **The pack**: `deps/usd-plugins/usdcc-render.json` pins 80f128c (26.12.4), which ignores three of the four
  collections. Move it to that release.
- **Its docs**: our row in `RENDER_PASSES.md` §3.2, the predicates in §3.3, and "real support in usdcc
  Render" off the list in §7.
- **A look in the app**: each list of the Pass tab in a final render and in the viewport, switching passes
  live, two viewports with a pass each, and "Only These" without a light.
- **Mixed versions**: a node says `passes: true` whatever renderer pack it has. One with an older pack
  renders the frame without the pass's collections, and nothing says so. Worth a line in the release
  notes.

### Tests

`render_pass_test`, on 26.11, on the CPU and the GPU:

- An object hidden from the camera leaves the same shadow and reflection, pixel for pixel elsewhere.
- Matte passes add up: foreground with background matte, plus the reverse, is the whole image.
- `prune`, `renderVisibility` and really deleting the prim give the same image.
- Collections as usdcc's panel writes them (`includes`, `excludes`, `includeRoot`), from the live stage and
  from a flattened copy like a job's snapshot.
- A pass without lights has the default lighting, pruned or left out. With an application's dome the image
  has that one, and "Only These" doesn't hide it.
- Native instances, point instancers, curves, points, volumes, domes, and expressions with predicates.
- `ucr` file names and errors match the ones above.
- Changing the pass in a live view gives the image of a fresh start.
- Matte and hidden objects join `parity_test`; a scene without a pass stays bit for bit the same.

## 4. What it costs

| | Without a pass | With one |
|---|---|---|
| `prune`, `renderVisibility` | Nothing | Faster: less to trace. Prune also saves memory and load time |
| `cameraVisibility` | One value picked for each ray, too small to expect to measure | The mask test is done by the ray tracing hardware |
| `matte` | One flag test at the first hit | Faster: those paths end at once |
| Changing the pass live | - | A scene rebuild. Meshes that stay are cached, pruned ones are read again |
| Several passes | - | Each is a whole render |

These are expectations from the design, not measurements. Phase 2 is done when the Kitchen Set without a
pass is within 1% of its present speed on Metal and OptiX. The baseline for that, and for the images, has
to be made with 26.11 before the kernels change: the one there is was built with 26.08.

## 5. What not to build

| Feature | Why |
|---|---|
| `command` | **Never.** It is a shell command inside a scene file: opening someone's stage must not run it. It is meant for farm submission tools. `--list` may print it |
| Deep images (`deepRaster`) | **Not now: the only one that is both complicated and slow.** A list of samples at different depths for each pixel does not suit a fixed GPU film. Even 8 entries a pixel of 24 bytes take about 400 MB at 1920x1080 and 1.6 GB at 3840x2160, before every AOV, and each sample has to be merged into its pixel's list. Denoising, tiles and usdcc's readback would need deep versions. It would be compiled in only when asked for, so ordinary renders would not slow down. Matte passes and Cryptomatte cover most of what it is used for |
| Scheduling across machines | The queue's work (usdcc's), not the renderer's. `ucr` only orders passes within one run |
| Rendering the file in `fileName` | Another program's work, as in usdcc |
| Sharing samples between passes | One trace for several passes would save time only where they differ in `matte` alone, and complicates every AOV. Look again if someone renders many matte variants |
| Collections that reach inside a native instance | Hydra tests an instance's own path, not prims within it. hdPrman has the same limit. Turn off `instanceable` on that prim |
| Single points of a point instancer | The collections name prims; use `invisibleIds` |
| Shadow catchers | Not in the schema; a matte object is a plain hole. A useful `ucr:` extension later |

## 6. Order

1. **Phases 1 and 2, together in the next release.** Once PR 353 ships, usdcc's users have controls that do
   nothing with this renderer. They don't need to wait for the merge: `usdrecord -rp` tests them.
2. **The pack in usdcc** (phase 5), after the merge and that release.
3. **Phase 3**, now less pressing: `usdcc_node render --pass` covers the command line where usdcc is
   installed.
4. **Phase 4** depends on none of them.
