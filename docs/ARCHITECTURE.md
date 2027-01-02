# usdcc-render: architecture and research

A Hydra render delegate for OpenUSD: a path tracer with several backends, Metal first. It is
meant to be faster than other renderers in the viewport (time to first pixel, time to a clean
image, latency after an edit) and still able to make final frames.

Compiled 2026-12-18. Sources are at the end; **[unverified]** marks points no primary source
confirmed.

---

## 0. Decisions in one page

| Topic | Decision | Why |
|---|---|---|
| Kernel language | **One source** in a C++ subset, compiled as MSL, as C++ for the CPU, and as CUDA, through thin compatibility headers | Cycles and Adobe's OpenPBR BSDF both do this. No extra toolchain, and the CPU build is a debuggable reference |
| Hydra | A Hydra 1 `HdRenderDelegate` that keeps its Rprims thin and **observes the terminal scene index** (`SetTerminalSceneIndex` + `Update`), plus an `HdRendererPlugin` and our own scene index plugins | Works in usdview, Houdini, Maya and usdcc today. Ready for `HdRenderer` when that gets a real API |
| Metal API | **Metal 4** (`MTL4CommandQueue`, argument tables, residency sets, `MTL4Compiler`). The fast path needs Apple9+ (M3 and later) | Hardware RT, intersection function buffers, MetalFX denoiser. M1/M2 are served by a slower path or not at all (open question §14) |
| Execution | **Wavefront with sorting by material** as the default. The same stage functions also build a megakernel for previews; both are measured on the M5 in milestone 1 | Metal has no shader execution reordering for our shading code; many USD materials make coherence matter |
| Materials | **Our own compiler**: Hydra network → flattened MaterialX → our IR → (a) bytecode at once, (b) specialised MSL compiled in the background and swapped in | No compile wait on the first pixel or on an edit; full speed once compiled |
| BSDF | **OpenPBR 1.1** for every surface model, through Adobe's open-source implementation (already in our deps) | UsdPreviewSurface, standard_surface and glTF PBR map onto it; one closure to optimise |
| Sampling | Owen-scrambled Sobol and blue-noise variants from **OpenQMC** (already in our deps) | Progressive, low-discrepancy, a known library |
| Lights | Light tree (Conty-Kulla) everywhere, ordered environment sampling (§12), ReSTIR DI in interactive frames | Unbiased for final frames; ReSTIR only where its correlation is acceptable |
| Denoisers | Viewport: **MetalFX temporal denoised upscaler** while moving, **OIDN** when still (§11.5). Final frame: **OIDN 2.5+** (Metal device) | 2.5.0 fixed wrong output on the M5 Pro/Max |
| AOVs | Light path expressions compiled to a small automaton; Cryptomatte as Cycles accumulates it; multi-part EXR | Production compatibility |
| Colour | Render in the RenderSettings' `renderingColorSpace` (ACEScg by default, lin_rec709 fallback); textures converted once at load; display transform left to the host | Hydra expects scene-linear AOVs; usdcc already applies OCIO |

---

## 1. Where we start from

**Machine:** Apple M5 Pro (GPU family Apple10), macOS 27.3, Xcode 27.3, CMake 4.5.

- The **Metal toolchain** (27C47) is installed (`xcodebuild -downloadComponent MetalToolchain`,
  a separate download from Xcode). Kernels compile at build time into a metallib; without the
  toolchain the build falls back to compiling them from embedded source at start-up.
- **OpenUSD 26.11** (`HD_API_VERSION 107`; 26.11.0 released 2026-10-20, 26.11.1 on 2026-10-21) at
  `~/deps/usd-26.11` is what we build and test with. It follows VFX Reference Platform 2025: oneTBB
  by default, OpenSubdiv 3.6 at least, no Python 3.9/3.10. 27.02 deprecates classic TBB.
  Users may still build against their own **OpenUSD 26.08** (`HD_API_VERSION 103`), so any
  26.11-only call (§4.3) sits behind a `PXR_VERSION` check. We no longer test 26.08 ourselves.

| Library at `~/deps/usd-26.11` | Version | Use |
|---|---|---|
| MaterialX | 1.39.5 | Document handling, stdlib definitions, reference renders for tests |
| OpenColorIO | 2.4.2 | Colour conversion. **ACES 2.0 built-in configs need 2.5** (§10) |
| OpenImageIO | 3.1.8 | Texture loading, tiling, mip maps |
| OpenEXR | 3.3.6 | Multi-part and deep output, Cryptomatte metadata |
| OpenSubdiv | 3.6.1 | Subdivision surfaces |
| Embree | 4.3.3 | CPU backend traversal |
| oneTBB | 2021.12 | Threading on the host. Our earlier 26.08 checks used oneTBB as well; classic TBB is untested |
| OpenPBR BSDF (ours, `src/third_party/openpbr`) | OpenPBR 1.1 | Adobe's BSDF: evaluate, sample, pdf; targets C++, MSL, CUDA, GLSL, Slang |
| OpenQMC (ours, `src/third_party/oqmc`) | | Sobol, PMJ, lattice samplers and their blue-noise variants |
| OpenVDB, OSL | OpenVDB in the installs used here, without NanoVDB; no OSL | Volumes use our own bricks (§4.7) |
| OIDN | absent | Must be added (2.5.x or later) |

**Host:** usdcc on macOS runs Hydra on **HgiMetal** and composites into OpenGL
(usdcc `docs/MACOS.md`). It applies OCIO through `HdxColorCorrectionTask` to the `color` AOV
(usdcc `docs/COLOR_MANAGEMENT.md`). Final renders come from the stage's `UsdRenderSettings` prim
(usdcc `docs/FINAL_RENDER.md`). Our settings live in that prim, in our namespace.

---

## 2. How we beat other renderers

Ray traversal is only about 20% of a production renderer's time; most goes to light sampling,
shading and textures. Hardware RT helps, but the gains come from the rest. These are the levers,
roughly in order of impact for the viewport:

1. **No compile on the critical path.** Karma XPU users still wait 15-20 s for the first pixel;
   the first Cycles Metal render waits on kernel compiles. We start on a precompiled generic
   kernel with materials as bytecode, compile specialised pipelines in the background, swap them
   in, and keep them in Metal binary archives.
2. **Fewer, cleaner pixels.** Trace at 50-67% resolution, about 1 sample per pixel, and let the
   MetalFX denoised upscaler rebuild the frame. Feed it correct inputs: separate diffuse and
   specular albedo, signed world normals, roughness, dejittered motion, specular hit distance,
   and primary surface replacement for glass and mirrors.
3. **Less noise per sample.** Light tree, Hilbert-ordered environment sampling, deal light
   candidates across light types, Owen-Sobol, ReSTIR DI in the
   viewport.
4. **Coherence without SER.** Sort paths by material between stages; shade each material bucket
   with its own specialised kernel.
5. **Edits cost what they change.** A transform edit refits or updates one instance; a
   parameter edit rewrites a few bytes of material data; nothing rebuilds the whole scene.
6. **No copies.** Unified memory: CPU-written scene data is shared storage. The `color` AOV is
   an `MTLTexture` handed to Hydra through `HdRenderBuffer::GetResource()` as an
   `HgiTextureHandle`, so presenting needs no read-back (usdcc's Hgi is Metal).
7. **Neural caches.** An NRC-style radiance cache that ends paths early in the viewport: tried, and
   kept as an option that is off (§11.4).

For final frames: unbiased light tree and MIS, adaptive sampling that does not darken (§7.3), OIDN with clean auxiliary
AOVs, full specialisation, compacted acceleration structures, and later GPU path guiding.

**How we prove it** (§13): equal-noise render time and time to first pixel, against Cycles
Metal (Blender and its Hydra delegate), hdEmbree, RenderMan RIS and Redshift on the same Mac.

---

## 3. Code layout

```
usdcc-render/
  CMakeLists.txt
  src/
    core/          host side, no GPU API: scene model, material IR, LPE compiler, settings
    kernel/        single-source device code (.h only), compiled per backend
      compat/      metal.h, cpu.h, cuda.h: address spaces, math, atomics, textures
      integrator/  stages: camera, intersect, shade_surface, shade_volume, shadow, film
      closure/     OpenPBR wrapper (Adobe lib), emission, volume phase
      material/    bytecode interpreter, MaterialX noise (shared with codegen)
      light/       light tree, environment, area, point/spot/distant, IES
      film/        AOV writes, LPE automaton, cryptomatte, adaptive sampling
    device/
      device.h     the backend interface (§5)
      metal/       Metal 4 backend (.mm), acceleration structures, pipelines, MetalFX
      cpu/         Embree 4 + TBB, runs the same kernel headers as C++
      optix/       CUDA driver API + OptiX 9.1, runs the same kernel headers as CUDA
    hydra/         render delegate, Rprims/Sprims/Bprims, scene index observer, render buffers
    output/        EXR writer, cryptomatte manifest, OCIO display pass for standalone use
  tools/           ucr (command line render of a .usd), bench harness, material checker
  tests/           unit tests, image tests against references
  docs/
```

`core/` and `kernel/` must not include Hydra headers, so the renderer is usable and testable
without USD.

---

## 4. Hydra integration

### 4.1 What Hydra 2.0 looks like in 26.08 and 26.11

- Scene index emulation is **always on** (`hd/version.h`, step 98→99). UsdImaging produces
  scene indices; Hydra 1 delegates get emulated `HdSceneDelegate` calls on top.
- `HdRenderer` (`hd/renderer.h`) is "the Hydra 2.0 replacement of the HdRenderDelegate", but its
  only virtual today is `GetLegacyRenderControl()`. The Hydra guide says there is **no pure Hydra
  2.0 renderer yet**; hdPrman's pure observer path is experimental.
- `HdRenderDelegate` has the migration hooks we need: `SetTerminalSceneIndex()` and `Update()`,
  "to directly process change notices from observing the terminal scene index".
- `HdsiPrimManagingSceneIndexObserver` is the Hydra 2 counterpart of the prim index.
- **26.11 changes none of this.** `HdRenderer` is still a stub; the changelog lists no
  `HdRenderDelegate` deprecation, no `HdSceneDelegate` removal and no move of hdPrman or hdEmbree
  to a pure observer. Its Hydra changes all point the way our design already goes (§4.3).

### 4.2 Our structure

1. **`HdUcrRendererPlugin`** (working name; `HdRendererPlugin`) creates the delegate and answers
   `GetSceneIndexCreateArgs()` with motion blur support on and, on 26.11, our render settings
   descriptors (§4.3).
2. **`HdUcrRenderDelegate`** declares mesh, basisCurves, points, volume; light Sprims; camera;
   material; renderSettings, renderBuffer Bprims. The Prim classes stay thin.
3. **Scene index observer.** In `SetTerminalSceneIndex()` we attach our observer. In `Update()`
   we read `HdMeshSchema`, `HdPrimvarsSchema`, `HdMaterialSchema`, `HdInstancerTopologySchema`,
   light, camera and `HdRenderSettingsSchema` data sources directly, and gather every change of
   the frame into one **scene delta**. The renderer applies the delta in one step: upload,
   acceleration structure builds and refits, material compiles queued.
4. **Scene index plugins** (`loadWithRenderer` in plugInfo), modelled on Storm's set:
   implicit surface (sphere, cylinder, cone, capsule kept native as procedural primitives where
   it pays), material binding resolving (purposes full, preview), node identifier resolving,
   material primvar transfer, unbound material pruning, velocity motion resolving, light linking,
   render settings filtering (namespace `ucr`), tet mesh conversion, NURBS approximating, and our
   own material filter that flattens MaterialX node graphs. Render pass pruning is our own plugin on 26.08 only: 26.11
   registers one for every renderer (and removed Storm's and hdPrman's own).
   - **Tet meshes and NURBS** (`hydra/convertedGeometrySceneIndexPlugin.h`) are OpenUSD's own
     conversions, with their limits. A tet mesh is drawn where its `surfaceFaceVertexIndices` are
     authored, in flat triangles: OpenUSD calls that surface a subdivision surface, which we would
     refine into something round, so we say it is none. A NURBS patch is the subdivision surface of
     its control points and NURBS curves the lines through theirs, whatever their knots and
     weights. `shapes_test` checks each against the mesh or curve it stands for.
   - **Skinned meshes** (`hydra/extComputationSceneIndexPlugin.h`) get their points from an ext
     computation, which `HdSiExtComputationPrimvarPruningSceneIndex` presents as a primvar.
     UsdSkelImaging takes their authored normals away and skins them only where
     `USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS` is set, which it is not by default: a polygon mesh
     then shades flat. It reads the setting once, as its library loads, which is when a process
     makes its first engine. `ucr` sets it as it starts, and so does `shapes_test`, which checks
     the normals against a mesh posed by hand. Our plugin sets it as it loads, unless the user has
     set it: that is in time only where the first engine is made with this renderer
     (`usdrecord --renderer`). An application has to set it itself as it starts.
5. **Instancing.** We get `instancer` prims with prototypes and instance indices, not flattened
   copies. This maps directly onto Metal: one primitive acceleration structure per prototype,
   instance acceleration structures above, nested for point instancers. A light under an
   instancer, of a point instancer's prototype or of a native instance, is a light for each
   instance, placed and sized by it; they share the prim's links, group and IES profile, and go
   with the instancer when it moves (`light_test`).
6. **Materials per face** (`hydra/faceParts.h`). A mesh whose `GeomSubset`s bind materials is traced as
   one mesh for each material, its parts. It is refined, displaced and given its normals whole and cut up
   last, so no border shows, and a part is an instance like any other: the kernels know nothing of it.
   Prim and face ids are those of the whole mesh. Faces in no subset keep the mesh's material, the first
   subset that names a face has it, and faces of an invisible subset are left out. Copies share their
   parts when their subsets have the same faces, whatever they are bound to. `face_groups_test` checks it.
7. **Prims without a material** are the default surface in their `displayColor` and `displayOpacity`
   (`_DisplayMaterial`). One colour, all there: a material of nothing but values. One for each face,
   point, curve or corner: a network made here, `geompropvalue` into `base_color` and
   `geometry_opacity`, which reads them from the mesh's primvars as an authored material would. One
   for each instance, of a point instancer or of native instances: each instance has the material of
   its own colour and opacity, those of the same colour the same one. What the prim says itself goes
   before what its instancer says, and the innermost instancer before those around it. An instancer
   whose colours are edited has the scene read again. `display_color_test` checks it.
   **Colour spaces.** A primvar whose role is colour is in the colour space it says, or its prim, or
   the nearest prim above that says one (`UsdColorSpaceAPI`; `HdPrimvarSchema` has it since 26.03),
   and in linear Rec.709 where none does (`PrimvarColorSpace`). Display colours are converted to the
   rendering colour space where they are read, for a prim, an instancer's instances and a volume
   without a material. Every other primvar of colours is converted in the geometry once it is made
   and before it is displaced (`PrimvarsToWorking`), also in what a viewport keeps of a mesh that
   deforms (`MakeDeformer`), so a surface or a displacement that reads one has it as the display
   material does; what the rendering colour space cannot hold is cut at 0. A geometry's key has the colour spaces of its
   primvars and the rendering colour space, and a change of the latter makes all geometry again.
8. **Mesh lights.** A mesh with UsdLux's `MeshLightAPI` stays a mesh, and what it emits is in the
   material of each of its instances (`_LightMaterial`): its radiance is the light's colour, intensity and
   exposure, over the mesh's area in the scene where it is normalized. Hydra has the light's inputs as
   a network of the mesh prim's own that ends in a light. The compiler folds the radiance into the
   surface's emission (`NetworkDesc::light`), by `materialSyncMode`: in the colour of what the material
   emits (`materialGlowTintsLight`; alone where it emits nothing), beside it (`independent`), or on a
   surface that reflects nothing (`noMaterialResponse`). From there on it is an emissive mesh like
   any other, in the light tree and seen by the camera as it lights. A scene whose only light is such a
   mesh has no default dome. `light_test` checks it against rect lights' irradiance.
9. **Render passes and settings.** `HdRenderSettings` and its products and vars drive final
   renders; usdcc's Final Render reads them. Interactive passes use `HdRenderPassAovBinding`s.
10. **Rendering on another thread.** A render pass reads the scene where it is executed, and OpenUSD's scene
   indices may not be read while they change: `HdFlatteningSceneIndex` moves the prims it has just read into
   its table without a lock at every notice. An application that executes its pass on a thread of its own, as
   usdcc NPR does for its base render, invokes the delegate's command `ucr:readScene` where the scene changes
   and executes the pass there once, which only reads. The passes after that render what was read and touch no
   scene index, until the next command (`HdUcrSceneObserver::Hold`). `read_ahead_test` checks it.

When `HdRenderer` gains a real API, the observer and scene delta become the renderer and the
Rprim classes go.

### 4.3 What 26.11 adds, and how we use it

From the 26.11.0 changelog (dev branch); the headers were not yet read, so check names when
building against it.

- **Render settings travel through scene indices.** 26.11 prepares for this:
  `HdRenderDelegateAdapterRenderer` turns render settings in the terminal scene index into
  `HdRenderDelegate::SetRenderSettings` calls. We read `HdRenderSettingsSchema` from the scene
  index in `Update()` anyway (§4.2 step 3), and treat `SetRenderSettings` as a second way in for
  the same values, so both arrive at one settings object.
- **Renderers advertise their settings**: `HdSceneIndexCreateArgsSchema::GetRenderSettingsDescriptors()`,
  returned from `HdRendererPlugin::GetSceneIndexCreateArgs()`. Our settings (samples, bounces,
  denoiser, clamps, ...) are declared once in `core/` and published here, and through
  `GetRenderSettingDescriptors()` on 26.08. usdcc can then list them without a schema of its own
  (usdcc `FINAL_RENDER.md` §2.2).
- **Scene index plugins get the create args.** Applications pass them to
  `HdSceneIndexPluginRegistry::AppendSceneIndicesForRenderer`, so our plugins can see what the
  renderer was created with (motion blur, purposes) instead of guessing.
- **Prim ids come from a filtering scene index**, `HdsiPrimIdSceneIndex`, not from the render
  index. The `primId` AOV and picking read the id from there on 26.11, from the Rprim on 26.08.
- **Non-colour AOVs must not be colour transformed.** hdPrman fixed exactly this bug in 26.11.
  Only `color` and LPE colour AOVs are in the working colour space; `depth`, normals, positions,
  ids and Cryptomatte are data (§10).
- **Scene index constructors** in UsdImaging move to `New([input scene,] container data source)`.
  Our own filtering scene indices follow the same form.
- `HdxTaskController` and other Hydra 1.0 classes were marked deprecated in 26.08. We do not use
  them; the host does, and tasks are the host's business.

### 4.4 Subdivision surfaces and displacement

A mesh with the `catmullClark` or `loop` scheme is refined as often as its display style's
`refineLevel` says, which is what an application's complexity sets (`hydra/subdivision.h`):

- **Refinement** is OpenSubdiv's uniform one. The points then go to the limit surface and get its
  normals, so every level is of the same surface, with a fourth of the error each time. Authored
  normals are the cage's and are left out. Level 0 is the cage with smooth normals.
- **Creases, corners and holes** are read from the mesh's subdivision tags, which `HdMeshTopology`
  leaves out. At an infinitely hard edge each side has its own normal.
- **Primvars** follow their kind's rules. Face-varying ones keep their authored seams; without
  indices, corners of a point with equal values count as one. Ids and uniform values are the
  cage's faces.
- **By size on screen:** with `ucr:edgePixels` above 0, surfaces are cut so that their edges are about
  that many pixels long, whatever the complexity. Each edge of the cage gets a number of parts that
  both its faces use, so there are no cracks, and OpenSubdiv's Bfr evaluates the limit surface there.
  The distance is that of the nearest copy, in steps of half an octave, so that copies still share a
  mesh. What is outside the view is cut four times coarser. A single prim nearer than its own size
  is cut finer where it is nearer. The view is followed once it rests, not while navigating.
- **Displacement** (`hydra/displacement.h`): the material's `displacement` terminal (MaterialX, scalar
  or vector, or UsdPreviewSurface's) is compiled to the same bytecode as a surface and run on the CPU
  for every point of the refined mesh, which then gets the normals of its new shape. Where texture
  coordinates have a seam, one side decides, so the surface stays closed. The same goes for the border
  between faces of different materials (§4.2), each of which displaces its own. Without `ucr:edgePixels`,
  displaced meshes share 16 million triangles, each getting between 16 thousand and 1 million.
- **Playing the timeline:** a mesh that is cut by size, which every displaced one is, and gets other
  points alone keeps how it was cut and how far its displacement goes (`HdUcrDicer`,
  `HdUcrDisplacer`). Only its points and normals are made anew, in a block of their own, and the rest
  is a frame that all its shapes share (`MeshDesc::frame`). It is cut anew when an edge has got 1.5
  times too long for its parts. Displacement that reads the shape (positions, normals, tangents) runs
  every time, and so does one along tangents. This is for viewports, from the second change of a mesh
  on: with `enableInteractive` off, as `ucr` sets it, every frame is made from the start, so that a
  final frame does not depend on those before it. Meshes whose faces have several materials, and
  polygons with authored normals, are always made from the start. The render stat `reshapedMeshes`
  counts the meshes this was done for. The lengths edges had count for later cuts too, or a tyre that
  rolls would be cut anew in every frame.
- **Evaluating** the surface is most of what is left of a frame. A regular face is one bicubic patch, and
  so is most of an irregular one, in a few squares. Their Bezier points come from the cage by weights
  that only depend on how it is connected; a cut that is kept keeps those (`Dicer::_FindSquares`).
  OpenSubdiv evaluates the rest, next to irregular vertices.
- **The scene** stays as it was when meshes got other points or normals and nothing else: they are put in
  the place of those before (`HdUcrSceneObserver::_PatchMeshes`), and no material, light or texture is
  read again.
- **Measured:** a stage with 53 displaced meshes of 9 million triangles together plays at 72 ms a frame on
  an M5 Pro, where it took 355 ms (`latency_test --play`, 1280×720, in turn, with other programs taking much
  of the processor; 49 ms when they took less). About 12 ms each of that are the refits and the image.
- **Limits:** a mesh is refined to 16 million triangles at most, with a warning. Displacement is in
  the mesh's own space, as copies share it. Implicit spheres are refined from Hydra's coarse cage, as
  Storm's are, so they end a little smaller than the true sphere.
- **Speed:** distinct meshes are built in parallel. Kitchen Set (1788 meshes, all subdivision
  surfaces) at 1280×934 and 64 spp through `ucr`, whole process:

  | Level | Time | Per sample | Memory |
  |---|---|---|---|
  | 0 | 1.5 s | 15 ms | 0.9 GB |
  | 1 | 1.5 s | 15 ms | 1.0 GB |
  | 2 | 1.8 s | 16 ms | 1.9 GB |
  | 3 | 3.0 s | 22 ms | 5.0 GB |

  By size, against level 2 on the same build (17.4 ms, 1.04 GB): edges of 8 pixels take 17.0 ms and
  0.46 GB, edges of 2 pixels 34.1 ms and 2.06 GB.

### 4.5 Curves and points

Curves are Metal's own round curves (`hydra/curves.h`): linear ones stay straight segments, and cubic
ones of every basis USD has become Bezier segments, which is exact. Curves with authored normals are
ribbons of triangles that face along them. The tangent runs along the curve from its first point to its
last on both, whatever "st" says: it is the fibre of the hair BSDF. Points are spheres. Widths and other
primvars follow their interpolation along a curve. Scenes without curves or points run a kernel without
the code for them.

The normal is that of the surface the moving circle sweeps, so it is right where a curve widens or
bends. On an M5 Pro at 1280×934: 2 million points 35-48 ms per sample, fur of straight segments 50 ms,
the same fur of cubic ones 101 ms. Straight segments are worth it where hair is short on screen.

### 4.6 Motion blur

The shutter is the camera's (`shutter:open`, `shutter:close`); `ucr:motionBlur` turns it off, as does
the RenderSettings prim's `disableMotionBlur`. Transforms, instances, points and the camera are read at
even times of it and traced through Metal's motion acceleration structures, each path at one time.
Points and instances with authored velocities and accelerations are moved along them by OpenUSD's
velocity motion scene index. Interactive frames and the guides show the frame's own time.

`MotionAPI` reaches Hydra as two constant primvars, which a prim has from the nearest prim above it
that says them:

- **`motion:blurScale`** (`blurScale`): the prim moves as if the shutter were open that many times as
  long round the frame. What it is at a time of the shutter is what it is at `blurScale` times that
  time, and its samples are looked for in the longer time (`BlurScale`, `PrimShutter`,
  `AddSampleTimes`). That holds for each prim by itself: a mesh's shape, its transform, an instancer's
  instances and the instancers round it, and the camera. 0 keeps a prim still. A native instance's
  own arrives as a value for each instance of its instancer, which then reads each at its own time.
- **`motion:nonlinearSampleCount`** (`nonlinearSampleCount`): the velocity motion scene index gives
  points and instances that move by a velocity and an acceleration that many samples, 3 where nothing
  is said, and they become the keys (`KeyCount`), 9 at most.

- **Cost:** Kitchen Set with everything in it moving takes 30 ms per sample against 13.5 ms still.
  Where nothing moves the kernel has none of the code for it.
- **Limits:** lights and volumes do not blur, primvars other than points and normals are the frame's,
  and a mesh whose topology changes within the shutter stands still.

### 4.7 Volumes

A `Volume` prim's OpenVDB fields and the `volume` terminal of its MaterialX material (`volume` over
`anisotropic_vdf`, `absorption_vdf` and `uniform_edf`, their mixes, sums and products, with the fields
read by `geompropvalue`). Without a material, the field `density` scatters in the prim's displayColor.

- **Baked on the CPU** (`hydra/volume.h`): the material runs once for every voxel, and the result is
  stored, not the fields. Extinction, scattering and emission each take no channel, one or three,
  as few as the medium needs: most are one colour times a density.
- **Our own bricks, not NanoVDB.** Neither OpenUSD install has NanoVDB's headers. A dense grid of
  bricks of 8³ voxels, kept only where there is something, with 9³ half floats each, gives what lies
  between voxels in one lookup, and each brick carries its own majorant. NanoVDB would need a second
  structure for that. Files are read by the OpenVDB that OpenUSD was built with. Where there
  is none, volumes are left out and configuring says so.
- **Tracking** (`kernel/volume/volume.h`): delta tracking brick by brick against the sum of the
  majorants of the volumes that overlap, so empty bricks cost a step. Colours with different
  extinction follow one of them, weighted over all (one-sample MIS). Towards lights ratio tracking
  estimates what gets through. Scattering is Henyey-Greenstein, with light sampling and MIS.
- **Density is per unit of the world**, so a volume scaled to half its size is half as thick to look
  through.
- **Edits** of a volume, its fields or its material, and playback, read only the volumes again, and
  only files not in use already. While the timeline plays, Hydra calls fields that may change dirty in
  every frame; one whose volumes come out the same keeps its image. Playing a cloud of 13 files in
  Kitchen Set at 1280×720 takes 12 ms a frame, where reading the whole scene took 24
  (`latency_test --play 1:96`). Likewise a mesh whose visibility changes over time has the scene read
  again only in the frames where it appears or goes.
- **AOVs:** a sample that scatters in a volume has its ids and depth, and counts for alpha.
- **Limits:** four volumes may overlap at one place, more are left out there. A glow lights other
  things only by paths that happen to meet it. One anisotropy serves a whole volume, that of its
  thickest voxel. A volume over 4 GB is read at half the resolution, with a warning. Volumes
  inside a transmissive object are not traced.

Two clouds of 113 and 79 bricks on their stands take 12 ms per sample at 1280×934.

### 4.8 Depth of field

A thin lens of radius focalLength / (2 fStop), in focus at the camera's `focusDistance`; without either,
for an orthographic camera, or with `ucr:depthOfField` off or `disableDepthOfField` on the render settings
or product, the camera is a pinhole as before. At a distance d a ray through the lens's edge is
r (1 − d/f) from the one through its centre, which is a fixed shift in NDC on the near and on the far
plane. So a lens sample only moves the two points a camera ray is made from (`ucr_camera_ray`), and
moving cameras, offset apertures and tiles need nothing of their own.

- **AOVs:** depth, ids and positions are those of the pinhole. With an open lens a path is traced for them
  alone, once a pixel, since in the image it would be a sharp copy over the blurred one. Averages (normals,
  albedo, Cryptomatte, light path expressions) are of the image's samples.
- **While navigating** frames are a pinhole's, and the blur comes with the film. With one lens sample a
  pixel MetalFX left dark speckle (0.67 to 0.94 of the converged brightness), though its error against
  the blurred image was lower (0.0016 against 0.0030 for `m1_features` at a moderate blur).
- **Limits:** the aperture is a circle: USD has no blades, and Hydra's `dofAspect`, `focusOn` and split
  diopters are not read. An application has to give Hydra the camera prim: view and projection matrices
  alone carry no lens. usdcc's Final Render gives the prim, and its viewport lays the stage camera's lens
  over the camera it makes from matrices (usdcc branch `viewport-lens`, not merged yet).

`dof_test` compares how far a card out of focus spreads with what the lens gives: within 1% on both sides of
the focus, on Metal and on the CPU.

### 4.9 Exposure

A `UsdGeomCamera` says how much of the light that reaches it becomes image: `exposure` in stops, and
`exposure:time`, `exposure:iso`, `exposure:fStop` and `exposure:responsivity` as a camera has them.
Hydra has the result, time · iso · 2^exposure · responsivity / (100 · fStop²), as
`HdCamera::GetLinearExposureScale()`. The render pass gives it to the frame (`FrameRequest::exposure`,
`UcrFrameParams::exposure`); `ucr:exposureCompensation` off, a debug view, or a view given as matrices
make it 1.

- **Where:** a path is traced in the light of the scene, and what it brings back is scaled as it goes
  to the film (`ucr_film_pixel`, `ucr_interactive_pixel`). Light path expressions start with the scale
  as their weight (`UcrAovPixel::beginPath`). Coverage, depth, ids and what a surface is are not light
  and stay.
- **What is judged is the image.** The film holds exposed values, so the noise that stops a pixel and
  the firefly cascades are of what is seen. `ucr:clampIndirect` is a limit on the image too: the
  kernels clamp what a path carries, so they are given the limit over the scale. Path guiding's
  Russian roulette compares a path with the pixel so far, and has the pixel's value over the scale.
- **Nothing else changes** with the scale: paths, their random numbers and their lengths are the
  same. Lights four times as bright through a camera two stops down give the same image to the
  value, and pixels stop after the same samples.
- **Limits:** an application has to give Hydra the camera prim, as for the lens (§4.8). The f-stop
  of the exposure is not the lens's `fStop`: USD keeps the two apart, and so one does not darken
  the image as it blurs.

`exposure_test` checks each attribute against its scale, the AOVs, an edit, and the same image at
another exposure with the clamp, with adaptive sampling and with path guiding.

### 4.10 Back plates

`UsdGeomBackPlateAPI` (26.08) puts images on cards that go with a camera: for footage a scene is
matched to, and for looking through a camera at what it was pointed at. Each plate is at the camera's
focus distance and as large as the camera's aperture is there, so it fills a frame of the aperture's
shape and stays sharp; its tweaks scale it, turn it about its middle and move it from there. Hydra has
them on the camera prim (`HdCameraSchema::GetBackPlate()`).

They are put behind the image, not traced (`hydra/backPlate.h`):

- **Read** by the scene observer for the camera a view is through (`HdUcrReadBackPlates`): the
  camera's own plates unless `plateVisibility` is `mute`, and those of every other camera that are
  for `all`. A card is placed as OpenUSD's `HdsiBackPlateSceneIndex` places the mesh it makes of a
  plate for Storm, which `back_plate_test` compares it with.
- **An image of them** for the frame (`HdUcrBackdrop`): each pixel takes 16 samples of the cards,
  the furthest first, through the projection, so a card that is turned or moved is where a mesh
  would be. The image is read through Hio as a texture is (8 bits are sRGB, all of it in the
  rendering colour space) and kept with halved copies of itself, of which a sample reads the one
  as fine as it is. `alpha:image` gives the alpha (its one channel, the second of two, the fourth
  of four), `luma:slope`, `:offset` and `:power` grade the colour as (c · slope + offset)^power.
  A plate whose image cannot be read is black, as UsdGeom says. The image is made again only when
  a plate, the projection or the frame changes: a camera's own plate is the same wherever the
  camera goes.
- **Behind the colour buffer:** where the render pass writes the `color` AOV, each pixel goes over
  the plates by its alpha (`HdUcrRenderBuffer::WriteFloats`), after exposure and after denoising.
  Alpha is 1 where a plate is. The other AOVs have no plate, and no kernel knows of one: every
  backend shows the same.
- **No dome behind the scene** for a camera that shows a plate: where a dome is seen the alpha is
  1 (§7.2) and nothing could show through. The dome lights the scene as before.
- **`ucr:backPlates`** is on; `ucr` turns it off unless `--back-plates` or a setting says
  otherwise, since a final frame's background belongs to compositing.

What this is not: a card in the scene. A plate is behind everything, also what is further away than
its card, where Storm's mesh hides it; it is in no reflection and behind no glass; it is not blurred
by the lens or by motion when it is moved out of focus; `depth:image` and its offsets are not read.
A plate lights nothing in either renderer.

---

## 5. Backends

```cpp
// device/device.h, shape only
class Device {
  virtual Caps caps() const = 0;                 // RT hardware, MetalFX, tensor units, memory
  virtual void applySceneDelta(const SceneDelta&) = 0;   // buffers, BLAS/TLAS, textures
  virtual void updateMaterials(const MaterialSet&) = 0;  // bytecode now, pipelines later
  virtual void render(const FrameRequest&) = 0;  // samples into film, async
  virtual void resolve(const ResolveRequest&) = 0;       // denoise, AOV outputs
  virtual GpuImage outputImage(AovId) = 0;       // MTLTexture / host buffer / CUDA ptr
};
```

- **Metal** (first): Metal 4, `MTL4CommandQueue` and `MTL4CommandAllocator`, one bindless
  argument table, queue residency sets updated off the main thread, `MTL4Compiler` on background
  QoS threads.
- **CPU**: the same kernel headers compiled as C++, Embree 4 for traversal, TBB over tiles.
  It is the correctness reference for tests and runs on CI machines without a GPU. §5.1.
- **OptiX**: the same kernels as CUDA, OptiX for traversal; final and interactive frames. §5.2.

The single-source rule: kernel code uses only what the three targets share (no virtual
functions, no exceptions, no dynamic allocation, explicit address-space macros). The Adobe
OpenPBR library is written this way already.

### 5.1 The CPU backend

`device/cpu/cpu_device.cpp` runs the kernels over 16×16 tiles with TBB and fills the same film: guiding,
adaptive sampling, AOVs, Cryptomatte and motion blur included. What a backend makes of a scene before
that (tables of meshes, instances, volumes and textures, a frame's parameters) is shared in
`device/scene_tables.cpp`, and a pixel's samples in `kernel/film/film.h`. `kernel/compat/vec.h` has the
vector types, so that neither our kernels nor OpenPBR's need GLM, which not every OpenUSD install has.
Rays go through the Embree of the OpenUSD install (`device/cpu/embree_scene.cpp`): a scene for each mesh,
kept while it is in use. Round Bezier curves are open at their ends in Embree, so discs close them.
Embree's part of a sample is 8 to 19%, the kernels' the rest, so how `cpu_device.cpp` is compiled matters
more than Embree's settings: on x64 it is compiled for AVX2, which the plugin then needs (`UCR_CPU_AVX2=OFF`
builds without), and on Windows by `clang-cl` where CMake finds one that works with the Visual Studio of the
build (`cmake/UcrClangCl.cmake`; the rest stays MSVC's), else by MSVC, told to inline more (`/Ob3`).

Two parts of the kernels are written a second time for a CPU with AVX2 (`UCR_CPU_SIMD` in
`kernel/compat/cpu.h`): bilinear filtering (`kernel/scene/texture_sample_sse.h`) and the weights of the light
tree's nodes, four at a time (`kernel/light/light_tree_sse.h`). They do the same operations in the same order
as the code every target has, so the images are the same to the bit; `cpu_simd_test` compares them. And
the large structs that kernel functions only read are parameters of the type `ucr_in(T)`: a reference on the
CPU, where most functions are called and would copy them, and a value on the GPUs, as before.

With the same random numbers the test scenes differ from Metal in at most 0.13% of the pixels
(`metal_parity_test`; how parity is checked is in [PARITY.md](PARITY.md)). In Kitchen Set rounding sends more paths another way (18% of the pixels are over 5% apart at
32 samples), but the difference falls as noise does, fourfold for 16 times the samples, and the averages
are the same to four digits. It takes 200 ms per sample there (1280×934, 18 threads) to Metal's 15-18.

Known limits: no denoised frames while navigating, only the film in blocks of pixels (§11.1; it
traces interactive frames only for the parity test, as they were traced); a ray that runs exactly in
the plane between two segments of a curve can pass between them.

### 5.2 The OptiX backend

`device/optix/` is the CPU backend's twin on NVIDIA GPUs (Turing and later, OptiX 9.1, a driver of the
R590 series or newer). It uses the CUDA driver API only, and the plugin loads `nvcuda.dll` when the
backend starts (`device/optix/cuda_api.h`), so one build runs on machines with and without NVIDIA GPUs.

- **Kernels.** `kernels.cu` holds ray generation programs: one runs `ucr_film_pixel` for a pixel, as the
  CPU's tiles do; the others are the plain passes of a frame (guide clear and refit, firefly re-weighting,
  adaptive error and stop). The launch parameters (`launch.h`) carry the same frame parameters, scene
  view, film and AOV frame as the other backends. NVRTC compiles them rather than `nvcc`, for its
  `--device-as-default-execution-space`: the kernels and the vendored OpenPBR and OpenQMC have no
  `__device__` on their functions, and so stay unchanged. Two PTX files, each with one copy of the
  path tracer: the film's programs and those of interactive frames (`UCR_OPTIX_INTERACTIVE_PROGRAMS`).
  The film's are there a third time as OptiX-IR, `ucr_kernels.optixir`, for a scene's features to be
  bound in. OptiX 9.1 links a pipeline of NVRTC's OptiX-IR only with every function inline
  (`UCR_CUDA_FORCE_INLINE`): where NVRTC leaves a function as one and a struct of more than 128 bytes
  is copied in it or passed on by value, as the scene view is to the light sampling, a small module
  does not compile or crashes the driver, and the kernels make a module of which no pipeline links
  ("COMPILE ERROR: failed to create pipeline" is all OptiX says). As PTX the same functions are fine.
  All inline, the OptiX-IR takes OptiX 171 s with every feature bound, so the pipelines for every
  scene stay PTX; for one scene's features it takes 15 to 30 s.
  OptiX compiles each on first use (32-36 s) and keeps it in its disk cache; together
  they took 66 s, which a first image would have waited for. The interactive one compiles on a thread
  of its own when frames are first wanted, and until it is there changes go to the film. No fused multiply-adds, no fast math (`UCR_CUDA_FMAD`,
  `UCR_CUDA_FAST_MATH` turn them on), but approximate division and square roots (`UCR_CUDA_EXACT_DIVISION`
  for exact ones), and denormal numbers are zero (`UCR_CUDA_DENORMALS` keeps them). A scene's kernels keep
  nothing on a thread's stack, but for closures that are called and materials' own sines, which
  `kernel_stack_test` checks: no array indexed by what is known at run
  time only, no choice between two arrays, and `sin` and `cos` without the reduction of huge angles
  (`kernel/compat/cuda.h`).
- **Launches.** A launch is a thread for each of up to 16 samples of each pixel, and each thread traces one
  path. The samples are added to the film by a launch after it, in their order, so the film is the same to the
  bit however many went together. The path of the pixel's centre through an open lens, for depth and ids, is a
  launch of its own before the first. With AOVs, path guiding or firefly re-weighting it is a launch a sample.
- **Rays.** `OptixTracer` is `optixTraverse` on a hit object, read with the hit object getters; there
  are no closest-hit or miss programs, since the kernels reconstruct the surface themselves. Two of
  OptiX's getters (triangle barycentrics, curve parameter) are not `volatile` in its headers, which let
  the compiler reuse one traversal's barycentrics for the next; the kernels have volatile ones.
- **Geometry** (`optix_accel.cpp`). A compacted GAS per mesh, cached by `MeshDesc` like the CPU's
  Embree scenes, and one flat IAS whose instance ids are the kernels' instance table indices.
  Triangles as they are; Bezier curves as `ROUND_CUBIC_BEZIER` with caps; straight curves as the Bezier
  curves the kernels' surface code makes of them (control points at a third and two thirds, as Embree's
  are); points as OptiX spheres at the middle of their segment, as Embree's. Moving meshes get motion
  GAS with their keys, moving instances an `OptixMatrixMotionTransform`; a second pipeline with motion
  is made the first time a scene moves.
- **Light linking.** OptiX instance masks have 8 bits. When the scene's link categories fit, shadow rays
  select instances by mask; otherwise masked shadow rays run one any-hit program that reads the
  instance's link mask, and every other ray turns any-hit off.
- **Film.** Device buffers; `film(parts)` copies the parts asked for (colour, depth and ids, AOVs,
  Cryptomatte) to host mirrors when they have changed. The render pass leaves that to the render buffers,
  which ask when they are mapped or resolved, so the frames on the way to a finished image that nobody
  reads are not copied. Interactive frames are copied at once.
- **Samples.** The render pass asks for as many samples a call as the rest of `ucr:frameBudgetMs` has room
  for, going by the last ones (`Device::samplesAtOnce`). Each is a launch of its own. The launches of a call
  are handed over together, with their parameters and a counter for each look through the film for noise,
  and waited for once. The image and the samples taken are to the bit what one call a sample gives (`tests/batch_test.cpp`). Metal and the CPU take one a call.
- **Primitive types.** The pipelines for a scene without points and curves declare triangles alone.

- **Points and curves from inside.** Embree's spheres and tubes are solid: a ray that starts inside
  one hits its wall on the way out. OptiX's built-in ones report no hit from inside, so the points and
  curves whose material is not hair are in a second instance acceleration structure as well, and a
  ray that starts inside the sphere around them searches it backwards, from no further than the
  longest way through one of them: the first wall it leaves through is one that a ray coming the
  other way enters. Hair needs none of it (its BSDF has the inside of the fibre).
- **Interactive frames** (`optix_interactive.cpp`, §11.1). The frame is Metal's: one sample a pixel
  from `kernel/integrator/interactive.h`, with light sample reuse and the radiance cache when asked
  for. OptiX's temporal denoiser takes MetalFX's place: `TEMPORAL_UPSCALE2X` from
  `ucr:interactivePixelSize` 2 on, `TEMPORAL_AOV` at 1, and the present program scales the rest
  bilinearly. It is given colour, albedo (diffuse plus specular), normals in camera space, flow from
  the frame before to this one and its trustworthiness (one minus the reactive mask), its layers
  top-down. It is told no jitter, so its frames take a random point in each pixel, Metal's a Halton
  sequence. It leaves the noise of a last block of 32 pixels that is not whole, so the layers are
  whole blocks, the frame mirrored beyond its edge (repeating the last row made the band worse).
  Making it takes 13 ms, on the render thread. The film fades in over the last frame as on Metal.

`optix_parity_test` renders every test scene and feature on OptiX and the CPU with the same random
numbers: depth, ids, normals, AOVs, Cryptomatte and colour agree to within rounding (at most 0.01% of
the pixels over 5% apart; 0.2–0.3% for the ends of straight curves and for deforming points and
curves), except under path guiding, whose atomic training sums arrive in another order, so paths go
other ways (the mean is 0.0–0.3% apart). Converged, with different seeds, OptiX is as far from the
CPU as the CPU is from itself (`optix_converged_test`). [PARITY.md](PARITY.md) has the method and
figures.
`m1_features` at 1280×720 takes 21.9 ms per sample on an RTX 4090 with the kernels for every scene,
against 182 ms on the CPU with 32 threads, and 5.8 ms with kernels compiled for what the scene uses
(`src/device/optix/kernel_compiler.h`): NVRTC compiles the sources for the scene's features in the
background, with every function inlined, and the film moves to their pipeline when it is there, as on
Metal. Over the test scenes that is 1.4 to 6 times as fast (m2_materials, which uses nearly every
feature, gains least). It takes the headers of OptiX on the machine (`OPTIX_ROOT`), which its licence
keeps out of a package; NVRTC is installed with the plugin, and `kernel/compat/cuda_std` stands in for
the CUDA toolkit's `vector_types.h` and `cuda_fp16.h`, which OpenPBR's interop and OptiX's headers
include (NVRTC has the vector types itself; the PTX is the same byte for byte). Without the headers
the features are a bound value of the kernels for every scene, which OptiX then compiles for
them: 1.4 to 2.2 times as fast from the OptiX-IR kernels (m1_features 11.3 ms), of which OptiX takes
more than from the PTX ones (1.3 to 1.7 times, 13.8 ms; `UCR_OPTIX_IR=0`), but not what NVRTC takes
when it is told the features as it compiles. What it takes for OptiX-IR to link is in
`cmake/UcrCuda.cmake`.
Shader execution reordering after each traversal, by hit and material, was 16 to 140% slower in the
kernels for every scene, which have none. Of the kernels compiled for a scene there are two sets, one
that reorders threads after each ray of a path, by the material it hit (three bits of its number) or
that it hit nothing: the device times both on the film's own samples, once the GPU is up to speed, and keeps the faster (`OptixDevice::timedPipeline`).
Reordering moves all that a
thread has in memory, so little may be there while a ray is traced: the path between two hits is one
struct (`UcrPath`), and all that a hit works out, from its surface to its closure, is in one function
(`ucr_shade_hit`, `kernel/integrator/path_trace.h`). It is inline, but where a scene has more than six
kinds of material with a coat, fuzz or transmission (`bsdfKindsCalled`, §8.1), which take too long to
compile inlined: there it is called, and its memory is gone when it returns. What a bounce works
out is set on every way through it, needed or not: what is set on some ways alone, the compiler keeps from
the bounce before and a thread carries it, and 12 bytes are 2 to 3% of a sample (docs/PERFORMANCE_PLAN.md, phase 6).
Those kernels also have a
function for each material program of the scene, made of the
interpreter's own steps (`src/device/optix/material_programs.h`, §8.1; `UCR_OPTIX_MATERIALS=0` interprets).
Textures are filtered by the GPU's texture units (`src/device/optix/texture_objects.h`), in steps of 1/256
where the CPU blends exactly.

Interactive frames at 1280×720 (`latency_test`, RTX 4090 shared with another program): 16–19 ms while
the camera moves, 16–18 ms while a prim moves or a colour changes; they have 16–21 dB less error than
one plain sample (`interactive_test`). The first image of a scene takes 460–520 ms, of which starting
CUDA and OptiX takes 0.2–0.3 s; `optix_latency_test` holds it to 750 ms, the rest to Metal's
budgets. Nothing of this is tuned yet.

Known limits: the first start compiles for about 35 s.

---

## 6. Metal backend specifics

**Acceleration structures**
- One primitive acceleration structure per prototype; instance acceleration structures for the
  scene and per point instancer. Static content built with `PreferFastIntersection` and
  compacted; animated content built for fast refit. On M5, keep small dynamic objects as
  separate instances rather than merging them (Apple, 2025).
- Deforming meshes whose cut is kept (§4.4) refit in place. After 48 refits a mesh is due to be built
  again, the most refitted first, up to half a million triangles a frame, at least one mesh. That is
  in the same submission as the refits, and the mesh is compacted with the next frame's. Other
  meshes that deform, and those with several shapes while the shutter is open, are built every frame.
  Many builds batched in one encoder with rotating scratch buffers.
- **Per-primitive data** in the acceleration structure (material id, index of the triangle's
  attributes): Apple measured 10-16% from removing those dependent loads.
- Motion blur: primitive and instance motion acceleration structures (Metal keyframes), §4.6.
- Curves: native Metal curves, round, of straight or Bezier segments, §4.5.

**Traversal**
- The `intersector` object, never `intersection_query` on the hot path: the query path turns off
  the hardware's reordering of intersection-function calls.
- `intersection_result_ref` inside the `intersect()` lambda to avoid copying hits.
- Alpha cut-outs and curves as separate intersection functions addressed through an
  **intersection function buffer** (Apple9+), geometry multiplier = number of ray types
  (camera/indirect and shadow). M5 indexes these buffers in hardware.
- Opaque geometry flagged so no intersection function runs.

**Kernels and occupancy**
- Threadgroups of 64 on M3+ (what Cycles uses; Dynamic Caching handles occupancy), tuned with
  Xcode's occupancy target and per-line live-register counters.
- FP16 where precision allows (FP16, FP32 and integer pipes co-issue on M3+).
- Path state in structure-of-arrays, private storage; scene data shared storage.
- A record read by a function that may change it is copied whole on every hit, even with the change
  compiled out: an instance that could have moved cost a still Kitchen Set 7% (14.5 against 13.5 ms).
  Read records in place and change them only where the feature is on.
- Function constants for specialisation, three levels as in Cycles: generic, scene-specialised
  (feature flags off for what the scene lacks), and material-specialised.

**Textures**
- One bindless table (1M textures per stage on Apple9+). Mip-mapped, tiled from OIIO.
- Turn off lossless compression for randomly sampled material textures
  (`allowGPUOptimizedContents = false`, as Cycles does); measure with the compression counters.
- UDIMs and large sets streamed with placement sparse textures (Metal 4) at the mip level the
  rays ask for.

### 6.1 Geometry memory

A LEGO model in usdcc showed what copies cost: 9,729 bricks, none of them USD instances, 206
million triangles, but only 258 distinct meshes of 9.6 million. The renderer kept each brick
several times over: 114 bytes per triangle in main memory, the same again in GPU buffers, 95 for
the acceleration structure. Samples of up to 5% of the bricks grew by 338 bytes per placed
triangle, so the model would have taken about 70 GB. Now:

- **Prims with the same geometry share one mesh** (`hydra/sceneObserver.cpp`). A 128-bit hash of
  the topology, double-sidedness and every numeric primvar finds it, computed in parallel; only new
  meshes are converted. Place, material, ids and light linking belong to the instance. Meshes never
  change, so an edited copy gets a mesh of its own, and shares again once it is like the others.
- **A mesh is in memory once** (`ucr::makeMesh`): one page-aligned block that Metal reads in place
  (`newBufferWithBytesNoCopy`) and the CPU still reads, for the light tree.
- **Acceleration structures are compacted**, 95 to 47 bytes per triangle, in batches of 256 MB of
  structures and scratch memory. `MTLAccelerationStructureUsageMinimizeMemory` and half-float
  positions make them no smaller (macOS 27.3, M5 Pro).

| Whole process, 1280×720 | Before | Now |
|---|---|---|
| The LEGO model's meshes, all 9,729 | about 70 GB (projected) | **2.8 GB** at its peak |
| 5% of its bricks | 4.6 GB | **1.5 GB** |
| The same as USD instances | 4.3 GB | **2.7 GB** at its peak |
| Kitchen Set (instanced) | 1.13 GB | 1.09 GB |

The whole model's first image takes 1.3 s. Final frames of four scenes are the same to the bit,
and as fast. `mesh_sharing_test` checks sharing, edits and the image; the render stats carry
`meshes` (distinct ones) and `geometryBytes`.

Not done: a primvar that differs between copies, such as a constant `displayColor`, keeps them
apart (constant primvars could move to the instance); normals take 12 bytes per corner and every
texture coordinate set is kept, used or not; nothing is streamed.

---

## 7. Integrator

### 7.1 Stages (wavefront)

```
camera rays ─► intersect ─► sort by material ─► shade_surface[material bucket] ─┐
                    ▲            └► shade_volume, shade_background                │
                    └──────────── continue/shadow queues ◄──────────────────────┘
                                   shadow ─► film (AOVs, LPEs, cryptomatte)
```

- Each stage is a function in `kernel/integrator/`. The wavefront driver dispatches them as
  separate kernels over compacted queues. A megakernel driver calls them in a loop per pixel.
- **"Paths travel light"** applies to both: sample the next direction before the shadow
  ray, write denoiser inputs at the first hit, keep live state small.
- Measure both drivers on the M5 in milestone 1 and keep both if each wins somewhere
  (megakernel for simple scenes and previews, wavefront for many materials).
- **Measured in M2:** with the full OpenPBR BSDF in the megakernel, register pressure made
  `m1_features` 30-40 times slower than M1's Lambert. Specialising the pipeline on the scene's
  OpenPBR features and tracing the shadow ray after BSDF sampling (so the prepared BSDF is not
  live across a ray query) brought it to 3.2-3.5 ms per sample, against M1's 1.06. The wavefront
  split, which keeps the BSDF and the ray queries in different kernels, is the next step for
  this.

- **The deep bounces' own dispatch, as built** (`kernel/integrator/survivors.h`, `ucr:deepPass`, on
  by default, Metal). In the megakernel the threads of paths that ended wait for the few that go
  on. So a sample's first dispatch stops each path before the ray of bounce 3 and puts it in a list
  (128 bytes), a kernel of one thread makes an indirect dispatch of the list's length, and the
  second dispatch has one thread for each path in it. Both are the path tracer's kernel, as two
  function constant variants, and the image is that of one dispatch to the bit
  (`deep_pass_test`).
  - Not listed, and finished in the first dispatch: paths inside a medium, in a cut-out, with
    wavelengths of their own, or whose denoising guides follow a mirror or clear glass. With path
    guiding, light path expressions, a debug view or a bounce limit of 3 or less a sample is one
    dispatch.
  - A render never waits for the two variants: they are asked for once the scene's own pipeline is
    there, and samples are one dispatch until they are compiled.
  - The list has 2^20 places (134 MB). A larger image is traced in bands of at most as many pixels,
    one after the other with the one list; with compacted tiles the bands are of tiles. A path is
    listed once at most, so the list is never full and the kernel has no code for that case, which
    cost 2 to 7%.
  - When a sample had fewer than 4096 paths in the second dispatch, the image's others are one.

### 7.2 Light transport

- Unidirectional path tracing, next event estimation (one shadow ray per vertex), MIS with the power
  heuristic. Where there is a choice of lights, or a dome with an image, the light is the better of two on
  surfaces that let nothing through (`ucr_better_light`): drawn from the light tree and taken in proportion to
  what the surface would reflect of them without shadows. A rough opaque surface without a coat (roughness less
  its anisotropy's part 0.5 or more, no path guiding) leaves the light of lamps to next event estimation alone, at
  its full weight, and the ray it scatters does not look for those it passes (`ucr_lamps_sampled_alone`); emissive
  triangles, domes and distant lights are weighed against BSDF rays as ever. Volumetric surfaces (transmission or subsurface, not
  thin-walled) run OpenPBR's homogeneous random walk inside, in a loop of its own (`ucr_walk_medium`): from the
  first scattering to the surface the light leaves through is one bounce, however often it is scattered.
  Lights inside the material are met by the walk, dimmed by the way there. Shadow rays take an any-hit
  query first; in scenes with cut-outs a blocked one is traced again through them, multiplying their transparencies.
- **Nested dielectrics** (`UcrPathMedia` in `kernel/integrator/path_trace.h`). Water is modelled into the
  glass it is in, ice into the water, and a priority says which of them is there where they overlap (Schmidt
  and Budge 2002). No standard says where a priority is written: MaterialX's and OpenPBR's surfaces have no
  input for it (OpenPBR leaves it to the renderer, and tells of the index of the medium a surface is in). So
  it is read from where renderers have theirs: an input of the material's MaterialX surface node (or, of a
  mix of surfaces, of the nearest node upstream that has it), `karma:dielectricpriority` as Karma has it or
  `ucr:dielectricPriority`, or a primvar of the prim, which goes
  before the material's: `ucr:dielectricPriority`, RenderMan's `ri:attributes:trace:intersectpriority` or
  Karma's `karma:object:dielectricpriority`. Ours and RenderMan's are more for what wins; Karma's count down
  from 0, which wins over all, and are negated. A prim that says none has 0, which is what each of those
  renderers gives it. Inputs of other renderers' own shaders (Arnold's `dielectric_priority`) are not read:
  their networks are not ours.
  A scene in which nothing says a priority is rendered as before, and its kernels have no code for this
  (`UCR_FEATURE_NESTED`, `UCR_FRAME_NESTED`). In one where something does, a path keeps the up to
  `UCR_MEDIA` things it is inside of, in the order it entered them, each with its priority, the index of
  refraction of its inside and what light meets there. The one that is there is the one of the highest
  priority, and among equals the one entered last, so that a thing wholly inside another of its priority is
  there. A surface with the same thing on both of its sides is no surface: the path passes it as it does a
  cut-out, without a bounce, and is in one thing more or less from there on. Any other surface is shaded
  against the index of what is on its far side (OpenPBR's `exterior_ior`), and one that lets no light in
  against that of what it is in. Leaving a thing, the path is in what is left, and its light fades by that
  again. The camera is taken to be in none; shadow rays are stopped by glass as before.
- **Lights, as built in M3** (`kernel/light/`, `hydra/sceneObserver.cpp`). UsdLux rect, disk,
  sphere (radius 0: a point light), cylinder (radius 0: a line light), distant and dome lights, and
  emissive triangles. UsdLux's hints `treatAsPoint` and `treatAsLine` make a sphere a point and a
  cylinder a line as a radius of 0 does, whatever their radius and `normalize`: a point's intensity
  is its radiant intensity, a line's that of all its length seen from its side, and at an angle from
  its axis the line has the sine of that, as the side of a thin cylinder has. Neither is met by a
  ray, so a small thing in the way hides all of it. The line is sampled at an even angle as the
  shaded point sees it.
  Lights are not geometry: camera rays do not see them, other rays add their emission weighted
  against next event estimation. Radiance is intensity · 2^exposure · colour · blackbody
  (`UsdLuxBlackbodyTemperatureAsRgb`), over the surface's area with `normalize`; a distant
  light's intensity is the radiance of its disc (with `normalize` over UsdLux's size factor,
  π sin² of the half angle up to a hemisphere and π (2 − sin²) past it; a delta direction at angle 0; Hydra's fallback intensity for it is 50000). Sampling: rects by
  solid angle (Ureña et al. 2013), over their area below 1e-4 sr, spheres by the cone they subtend, disks and cylinders by
  area, distant lights in their cone. Shaping: focus, a cone (UsdLux's fallback of 90°
  included, which halves a sphere light that has `ShapingAPI`) and IES profiles (LM-63 type C, resampled to a θ×φ grid in the light
  data, `angleScale` as UsdLux defines it; `normalize` divides by the mean intensity over the
  sphere, or over a hemisphere for a profile that spans no more than one, as hdEmbree does: UsdLux
  leaves the divisor open). A light's power for picking accounts for its shaping. `inputs:diffuse` and
  `inputs:specular` scale a light's part in the diffuse lobes and in the others, alike where the
  light is sampled and where a BSDF ray reaches it (`UcrLightResponse` keeps the split of the last
  scattering); subsurface scattering counts as diffuse, hair as specular, and volumes ignore both.
- **Colour spaces of lights.** A light's colour is in the colour space its attribute says, or its
  prim, or the nearest prim above that says one (`UsdColorSpaceAPI`), and in linear Rec.709 where
  none does. Hydra has no colour space in a light's data source; it has one for each parameter of
  the prim's network that ends in a light, which is where `ReadLightColors` takes it from, for light
  prims and mesh lights alike. `LightEmission` converts the colour to the rendering colour space
  and cuts at 0 what that cannot hold. The colour of a temperature is one of linear Rec.709
  whatever the light's colour is in, converted as well, and the two are multiplied in the rendering
  colour space, as UsdLux says. The textures of domes and rect lights are read in the colour space
  of `texture:file`, and by the file's own guess (8 bits as sRGB, floats as linear Rec.709) where
  it says none. With linear Rec.709 as rendering colour space a light that says nothing is as it
  was.
- **A rect light's texture** (`texture:file`) scales its radiance at each point of it
  (`ucr_light_texture`), where the light is sampled and where a ray passes it. The image's first
  texel, its top left one, is at the light's (+X, +Y) and its last at (−X, −Y), as UsdLux says of a
  texture file's min and max coordinates: it reads from where the light shines to, with the
  light's +Y up. RenderMan 28 renders it so; hdEmbree 26.11 has it mirrored in X. The texture is
  one of the scene's, read at its finest level; a light flagged `UCR_LIGHT_TEXTURED` counts with
  shaping among a scene's features, so scenes without either have no code for it. The light is
  sampled as one without a texture is, and weighed among lights by the texture's mean. `normalize`
  divides by the light's area, not by what the texture leaves of it. Camera rays do not see it, as
  they see no light.
- **Dome**: a lat-long texture (OpenEXR convention: +Y up, +Z in the middle of the image, +X a quarter
  to its left). An image in another of UsdLux's formats (`texture:format`) is made into a lat-long of
  about as many texels along the equator once it is read (`HdUcrDomeAsLatLong`, `TextureDesc::layout`),
  so the kernels have one mapping and the importance map is of what they read: each texel is the mean of
  four directions in it, each read between the four texels round it, none from outside a cube's face or
  a ball's rim. UsdLux says what the formats are and not which way round. Here +Z is in the middle
  of the image as in a lat-long, +X to its right and +Y up: `mirroredBall` as a camera on +Z sees the
  ball, by an orthographic projection; `angular` with the angle from +Z as the radius, -Z at the rim;
  `cubeMapVerticalCross` a cube unfolded round its +Z face, with +Y above it, -X and +X beside it, -Y
  below it and -Z, upside down, below that. `automatic`, and no format, is such a cross where the image
  is 3 wide and 4 high and a lat-long otherwise. The pole axis of `DomeLight_1` is a turn UsdImaging
  gives (`domeOffset`): it is of the dome itself, before the light's transform. The lat-long is importance
  sampled through a map of at most 1024×512 texels of luminance × cos(latitude) laid out along
  a generalised Hilbert curve, so one random number walks it in order and the next jitters in
  the texel. An index over the map finds a number's step in a read or two (`core/dome_map.h`). Constant
  domes are left to BSDF sampling. HDR values above the half-float range
  keep 32-bit textures (a sun in an HDRI otherwise becomes infinite). Where a camera ray sees a dome,
  alpha is 1, as Storm, PrismRT, Cycles and Arnold have it: with 0, blending the premultiplied image
  would add the dome to the background. Domes the camera does not see (`domeLightCameraVisibility`, a
  render pass's `cameraVisibility`, the default dome) leave 0. So alpha is Cryptomatte's coverage only
  where no dome is seen.
- **Light tree** (`core/light_tree.cpp`, `kernel/light/light_tree.h`): one emitter per leaf —
  each local light, each triangle of a constant-emission material (emissive triangles of
  one-sided meshes emit from their front only; two-sided meshes from both) — split at the
  median of the widest centroid axis. Nodes bound position, the emission cone (θo, θe) and
  power; importance is Estevez and Kulla's, with approximate square roots. Distant lights and textured domes compete with the
  tree's root by an importance of their own; the pick pdf is recomputed at BSDF hits for MIS.
  Three to eight emitters are weighed one by one, by their leaves (`ucr_few_emitters`): an inner node is judged by a
  sphere round all it holds, by which a long tube close to a surface is hardly ever picked.
  Scenes specialise the path tracer by function constants for the light kinds they have (local
  lights, dome texture, emissive triangles, cut-outs), so scenes without them pay nothing.
  BSDF rays find the local lights they pass through the same tree where a scene has more than
  eight of them: the spheres round its nodes' bounds, walked without a stack (each node says where to go on when it
  is missed or done), passing over subtrees that hold only triangles. Up to eight are tested in
  turn, which costs less than the walk, and their kernel is built without it
  (`UCR_FEATURE_LIGHT_WALK`). With 1024 lights the walk took a sample from 195 ms to 23 ms
  (docs/BENCHMARKS.md).
  Not yet: emissive triangles of textured emission, several emitters per leaf, automatic on/off.
- **Light linking** through Hydra's `HdsiLightLinkingSceneIndex` (`hydra/lightLinkingSceneIndexPlugin.cpp`):
  each light or shadow link collection gets a bit (up to 31, on every backend); instances carry the
  bits of their categories. A collection names instances as they are in the stage: a native instance has
  the categories of its own prim (`HdInstanceCategoriesSchema`), those of a point instancer its, and what is
  nested in them those of the outermost. A light reaches a surface when the masks share a bit, which the kernel
  compares; shadow rays of a shadow-linked light only see its collection, and such a light is left to
  next event estimation alone (BSDF rays would see other occluders). Emissive triangles are not linked.
  Metal's instance masks have 8 bits, one of them for everyone, and only shadow rays need the others. So
  the Metal device renumbers the categories with those of shadow links first (`LinkOrder` in
  `metal_device.mm`). A scene with up to 7 of them has one instance acceleration structure and the kernel
  it would have without linking. One with more has the structure once for every 7, at most 5, which
  differ in the instances' masks alone, and a kernel variant whose shadow rays take the one with their
  light's collection (`UCR_FEATURE_SHADOW_GROUPS`, `device/metal/link_masks.h`): memory and build time of
  the instances, not the meshes, grow with it, tracing stays with the hardware's masks. OptiX filters in
  an any-hit program instead (§5.2); Embree compares all 32 bits.
- **Shadow controls** (UsdLux's `ShadowAPI`, which are not physical; `SetLightShadows`,
  `UCR_LIGHT_SHADOW_CONTROLS`). `shadow:enable` off: nothing shadows the light. `shadow:distance`: nothing
  further from the surface than that does; the shadow ray ends there. `shadow:falloff`: over the last
  part of that distance a shadow fades out, by the power of `shadow:falloffGamma`; the ray then looks
  for the nearest surface, which is the one that shadows most, and ends at the first that lets nothing
  through (`ucr_fading_shadow_transmittance`). `shadow:color`: the share of the light that still arrives
  where it is shadowed, in the rendering colour space as the light's colour is. A light says its
  controls to the shadow ray by its index, which the hit carries (`UcrNext::shadowLight`). Such a light
  is left to next event estimation alone, as a shadow-linked one is: the rays that pass it stop at
  all that is in the way. A constant dome is otherwise found by those rays only; one whose shadows are
  linked or have controls is sampled as a textured dome is. The kernels have the controls with the links
  (`UCR_FEATURE_LIGHT_LINKS`). A volume on the way dims the light as before, whatever the controls say;
  mesh lights have none.
- **Render passes** (`hydra/renderPassSceneIndexPlugin.cpp`, docs/RENDER_PASS_PLAN.md): the scene index
  makes prims outside `renderVisibility` invisible, and marks those outside `cameraVisibility` or in
  `matte`. A prim hidden from the camera gives up `UCR_LINK_EVERYONE` in its `linkMask`, for the first bit
  no link collection has (on Metal that is numbered before those of shadow links, so that the first
  acceleration structure, which rays for everything take, has it). Only when there is such a prim do camera rays trace with
  `UCR_LINK_EVERYONE` as their mask
  (`UCR_FRAME_CAMERA_MASK`); all others keep `UCR_LINK_ALL`. A path whose first surface or
  medium is matte (`UCR_INSTANCE_MATTE`) ends there with alpha 0: depth, ids, positions and normals are
  written, colour, albedo and Cryptomatte are not.
- **ReSTIR DI, as built** (`kernel/integrator/reuse.h`, `ucr:interactiveReuse`, on): the first surface of
  interactive frames chooses its light sample among 4 new ones from the light tree and what the last
  frame kept for the same point and one near it (16 pixels, similar normal, plane and roughness), in one
  pass. A sample is a light and two random numbers rather than a point on the light: that space is the
  same for every pixel and kind of light, so there is no Jacobian, and the weight against BSDF rays stays
  as it was. Pairwise balance weights (Lin et al. 2022) with counts capped at 20. The mean of 2048 frames
  is as bright as without reuse to 0.1%. Not used on transmissive surfaces, nor for a frame after
  materials or lights change. Dropped: forgetting shadowed samples (13% too dark). Numbers in §11.3.
  **ReSTIR PT Enhanced** and reservoir splatting are a later real-time GI mode; they are kept out
  of final frames because their noise is correlated across pixels and frames.
- Russian roulette relative to throughput, no upper cap.
- **Against fireflies, as built** (biased, on by default as in Cycles, 0 turns them off):
  `ucr:clampIndirect` (10) scales each indirect contribution (light reaching the path after its
  first bounce) down to that largest channel; `ucr:glossyFilter` (1) makes glossy surfaces
  after a bounce at least as rough as that share of the roughest bounce before them (diffuse
  and volume events count as 1, delta lobes as 0), so light sampling finds small bright
  lights in them. On the MaterialX shaderballs under an HDRI with a sun, the sun's reflection
  in the brass seen in the brushed metal is a firefly field still visible at 4096 samples
  without them; the filter keeps the energy and removes some, the clamp the rest, at 8% of
  that view's brightness (4% at a clamp of 30). Not yet: a separate direct clamp.
- **Path guiding, as built** (`kernel/integrator/guiding.h`, `ucr:pathGuiding`, off by
  default; see §13.2): a world-space hash grid of 2^15 cells, each about 0.12 × its distance
  from the camera (rounded down to a power of two, so cells grow with distance as pixels do),
  claimed by compare-and-swap with linear probing. A cell models incident luminance × cosine
  to the shading normal as a mixture of 8 von Mises–Fisher lobes plus 10% uniform (Vorba et
  al. 2014; Ruppert et al. 2020 without the parallax and splitting). Each path records up to
  4 rough, non-transmissive vertices and, when it ends, splats what came back through each
  over its pdf; next event estimation splats its MIS-weighted light directly. A splat adds w
  and w·direction to each lobe that takes at least 2% of it (its responsibility under the
  current mixture). Before each of the first 32 samples, then every eighth, a pass refits
  every cell, one step of weighted EM: a lobe's weight is its share (at least 1%), its axis
  the normalised sum of directions, its κ from their mean length r̄ by Banerjee's
  r̄(3 − r̄²)/(1 − r̄²), at most 400; the statistics then decay by 0.75. Cells start as eight
  broad lobes towards a cube's corners and guide once they have 256 vertices, 16 of which
  brought light. Training stops after 256 samples of an image; later samples use the
  mixtures as they are (no atomics, no refits). 13 MB in all. Sampling is one-sample MIS:
  at such vertices half the directions come from the guide, half from the BSDF, weighted by
  the mixture of both pdfs (delta lobes by 1/(1 − 0.5)); light sampling's MIS uses the same
  mixture, and the choice between them reuses the bounce's first random number (one more,
  drawn only at guided vertices, would shift the path's later sampler dimensions). Each
  sample uses one set of mixtures throughout, so the estimate stays unbiased while they
  change. Scenes without it pay nothing (function constant 8). The first version, 16×16
  equal-area histograms per cell, was replaced: from most of the slit room the lit patch is
  smaller than a bin (§13.2). Tried and dropped: 70% of directions from the guide, 2 guided
  vertices, alternating guide and BSDF over a pixel's samples (biased). Not yet: parallax compensation and lobe splitting (Open PGL), product with the
  BSDF, guided Russian roulette, guiding in volumes.
- **Volumes**: null-scattering (delta and ratio tracking) with a majorant for each brick, §4.7.
- Transport carries 4-component spectra (RGB plus a free lane) so a hero-wavelength mode can be
  added later without rewriting the integrator. Not the default.

### 7.3 Sampling

- OpenQMC Owen-scrambled Sobol per pixel (`kernel/util/random.h`, the sampler's headers
  vendored in `third_party/oqmc` with the changes MSL needs; the sequence itself is computed by our own
  code with the same numbers, which `random_test` checks). Each draw takes a new domain;
  the parts of one decision (pixel position, light pick and position, BSDF sample) come from
  one draw, so they are stratified together. Against PCG on `m2_materials` it lowers RMSE by
  14% at 1024 spp (as many samples again would take 35% more), 25% at 16 spp. The
  sequences depend on pixel and sample index alone; `ucr:seed` moves to another run of them
  (OpenQMC's frame index, 2^16 frames apart), for references and animation frames.
- Blue-noise error distribution (OpenQMC blue-noise variants or the Z-sampler) for low sample
  counts in the viewport. **Check against MetalFX**, which asks for decorrelated random numbers.
- **Adaptive sampling**, settings `ucr:noiseThreshold` (default 0.01, 0 = off) and
  `ucr:minSamples` (default 16), for the viewport and final frames alike. As built
  (`kernel/film/adaptive.h`): every second sample also goes, doubled, into a half buffer; a
  pixel's relative error is |full − half| / √|full| per sample (Cycles' measure, after Dammertz
  et al.). It is checked every fourth sample from `minSamples` on, in two passes over the film:
  each pixel's own error, then a pixel stops when the others of its 5×5 neighbourhood are all
  below the threshold. Each pixel keeps its own sample count and is divided by it, and stopped
  pixels return at the top of the path tracer. The image is converged at `maxSamples` or when every
  pixel has stopped. Render stats report `samples`/`maxSamples`, `percentDone`, `activePixels`.
- **The stopping rule must not ask the pixel itself.** Samples that miss a bright light make a
  pixel dark and its error small together, so a pixel that decides by its own samples stops more
  often while too dark. Measured over 8 seeds at 320×234 and at most 1024 spp, on `m2_materials`
  (relative error against 16384 spp; uniform sampling's own offset there is −0.003%):

  | Rule | t=0.05: samples, MSE × samples, bias | t=0.02: the same |
  |---|---|---|
  | Uniform | 384, 0.150, −0.003% | 1024, 0.147, −0.004% |
  | 3×3 with the pixel itself (until M5) | 277, 0.130, −0.048% | 642, 0.106, −0.017% |
  | 3×3 without it | 203, 0.153, −0.025% | 562, 0.110, −0.012% |
  | 5×5 with it | 421, 0.112, −0.020% | 770, 0.114, −0.007% |
  | **5×5 without it** | 359, 0.126, −0.011% | 738, 0.112, −0.005% |
  | The same, checked at counts 1.5× apart | 491, 0.122, −0.007% | 804, 0.118, −0.004% |

  So it needs 16-24% fewer samples than uniform sampling for the same error there, 1-4% fewer on
  `m3_lights` and `guiding_room`, where noise is even, and is no more biased than uniform sampling
  at 0.02. The checks cost no measurable time.
- **In time it gains less:** at 640×467 and 1024 spp `m2_materials` takes 4.2 s at 0.05 against 7.7 s
  uniform, 55% of the time for about a third of the samples, as stopped pixels still occupy SIMD
  lanes. At equal time uniform sampling is therefore still ahead at that threshold. To do:
  compact stopped pixels out of the dispatch, and a threshold on the denoised image for the
  viewport.

---

## 8. Materials

### 8.1 Pipeline

```
HdMaterialNetwork2
  └► material filter scene index: resolve node ids, flatten MaterialX node graphs
       (HdMtlx → MaterialX document → flatten to stdlib leaf nodes)
  └► recognise the surface terminal:
       open_pbr_surface ─────────────────┐
       standard_surface ─► translation ──┤
       UsdPreviewSurface (2.6) ─► mapping┼─► one OpenPBR closure (+ displacement, volume)
       gltf_pbr ─► mapping ──────────────┘
  └► pattern graph (textures, math, noise, UV, colour) ─► our IR (SSA, typed)
       ├► bytecode: runs at once in a generic interpreter kernel
       └► MSL: one function per material, compiled in the background, swapped in
```

- **Our own implementations** of the MaterialX stdlib and pbrlib pattern nodes, written once in
  the single-source kernel language and used by both the interpreter and the code generator.
  MaterialX's own MSL generator is for rasterisers: its closures evaluate only and have no
  sampling or pdf. We only take its node definitions and use its reference renders as tests.
- **OpenPBR closure** from Adobe's library (evaluate, sample, pdf, homogeneous volume, coated
  emission). Specialised by function constants on which lobes are active.
- **UsdPreviewSurface 2.6** rules followed exactly, including `opacityMode` and
  `opacityThreshold`, `UsdUVTexture.sourceColorSpace` (raw, sRGB, auto) and `UsdTransform2d`.
- Parameter edits change only the material's constant block: no recompile, no restart beyond
  accumulation.
- Displacement (as built it runs on the CPU, §4.4): tessellated on the GPU, diced by screen size, cached and re-diced only when the
  camera moves far.

**As built in M2** (`src/material/compiler.cpp`, `src/kernel/material/`):

- A material compiles to the inputs of `open_pbr_surface`: 67 float **slots**. Everything that
  does not vary over the surface is folded to a constant slot on the host. Only inputs that vary
  get a **bytecode program** (`UcrInstr`: opcode, width, destination, four register arguments,
  an immediate) that writes their slots at each hit.
- Folding runs the ops through the **same interpreter** the kernels run (`material_eval.h`,
  templated on the environment), so a folded value and a per-hit value cannot differ.
- The compiler walks the network on MaterialX nodedefs (HdMtlx's standard libraries). A node is
  either **native** (an opcode or a few) or **expanded** through its nodedef's node graph, so
  stdlib graphs (contrast, hsvadjust, the colour-space transforms, ...) need no code of ours.
  Constants are reused, common subexpressions shared, identities (`x * 1`, `x + 0`) dropped,
  dead code removed, and 48 registers allocated by linear scan.
- Surfaces: `open_pbr_surface` directly; `standard_surface` through MaterialX's
  `ND_standard_surface_to_open_pbr_surface` translation graph; UsdPreviewSurface by our own
  mapping (specular workflow to IOR and specular colour, `opacityThreshold` as a cut-out,
  tangent-space normals).
- **Noise** (`mx_noise.h`): MaterialX's Perlin, fractal, cell and Worley noise ported from its
  `mx_noise.glsl` (itself from OSL, BSD licence, notice kept), so patterns match MaterialX and
  OSL bit for bit.
- **Textures**: read with Hio. 8-bit images stay 8-bit, sRGB ones decoded by the GPU
  (`RGBA8Unorm_sRGB`); everything else becomes half float. Grey and grey-alpha images keep one or
  two channels, a Metal swizzle reading them as (g, g, g, 1) and (g, g, g, a). Once on the GPU the
  CPU copy is freed and read from the file again only if needed. One bindless table of Metal textures;
  MaterialX address modes (periodic, clamp, mirror, constant). UDIM sets (`<UDIM>` in the path):
  the tiles 1001-1100 that exist, as table entries after the scene's textures; the kernel picks
  the tile from the integer part of the coordinates. Nodedef names from MaterialX 1.38 without
  their type (`ND_normalmap`) resolve to the 1.39 nodedef of that node with the authored inputs. UsdUVTexture's
  `sourceColorSpace` and MaterialX `colorspace` attributes decide the decoding.
- Primvars: every numeric primvar of a mesh is uploaded (constant, uniform, vertex, face-varying)
  and found by a name id, for `geompropvalue`, `texcoord` and `UsdPrimvarReader`. Tangents come
  from `st` derivatives.
- **View direction** (`viewdirection`, and through it `facingratio` and `gooch_shade`): the direction of
  the ray that met the surface, which is from the eye on camera rays. In a mirror it is that of the
  reflected ray, and for a cut-out's shadow that of the shadow ray. Displacement and volumes have no
  such ray: there it goes straight into the surface, and along -z.
- **OpenPBR BSDF**: Adobe's library (Apache 2.0), vendored unmodified in
  `src/third_party/openpbr` with MSL shims in `kernel/closure/openpbr.h`. Its four feature
  toggles (coat and fuzz, dispersion, translucency, metallic) are Metal function constants; the
  path-trace pipeline is specialised for the features the scene's materials use and cached.
  So are what else a scene may be without, as on OptiX (`UCR_FEATURE_*` from the light types on:
  shaping, linking and camera visibility, a light's diffuse and specular multipliers, points and
  curves as solids, hair, media, a choice between lights, few emitters, debug views; one constant holds them as
  bits), and the kinds of its
  materials, for which the scene's pipeline has the fast BSDF (`kernel/closure/bsdf.h`). The pipeline
  for every scene, which renders until the scene's own is compiled, has all of the features and the
  reference BSDF, so an image that began on it differs from one that did not in the odd path, as on
  OptiX; `UCR_BENCH_EXACT=1` waits for the scene's own. The lens is in every pipeline
  (`MetalDevice::uses` says why).
  Whether any material has a program is such a feature too (`UCR_FEATURE_MATERIAL_CODE`): the
  interpreter's registers are an array indexed at run time, and a kernel that holds it is a fifth
  to a third slower on Apple GPUs even where no path runs a program.
  On Metal every OpenPBR function is inlined (a pragma around the include): the compiler keeps a
  function with two call sites out of line, and a call costs an Apple GPU far more than the code
  it saves. Path guiding, which evaluates the BSDF a second time, was twice as slow in a scene of
  glass for it. The compiled kernels are two to three times the size. There the path tracer calls OpenPBR through
  `ucr_openpbr_eval`, `_pdf` and `_sample`, which take a surface with neither coat nor fuzz
  straight to the base lobes: OpenPBR nests fuzz over coat over the base and evaluates each layer
  whatever its weight. The other backends have the fast BSDF below for such surfaces.
- **Two BSDFs** behind the render setting `ucr:bsdf`, which the path tracer reaches through
  `kernel/closure/bsdf.h`. `reference` is Adobe's code as it comes and what is correct. `fast`,
  the default, is the reference's layers from the prepared BSDF up (prepare, coat, fuzz), compiled
  again around `kernel/closure/openpbr_fast_aggregate.h`: the reference's six base lobes, of which a hit
  sets up and walks only those its material has. That is done for each kind of material, a set of parts
  (`UCR_PART_*`: coat, metal, transmission, ...), in a namespace of its own and without code for the
  other parts (`kernel/closure/bsdf_kind.h`); a hit goes to the first kind that has every part it needs. What
  is left out adds nothing in the reference, so `fast` gives its numbers but for rounding. It also samples
  in another order (`kernel/closure/openpbr_fast_sample.h`): the lobe and the direction by the reference's
  functions, and then the value and pdf of all lobes once, where the reference has that code
  behind every lobe it can pick, which is most of what a GPU pays for. `bsdf_test`
  and `bsdf_kinds_test` compare the two value for value and image for image. The OptiX kernels
  compiled for a scene hold the one that was asked for, `fast` for the kinds of the scene's materials;
  the CPU's hold both, with seven fixed kinds, and branch per hit; Metal's and the OptiX kernels for every
  scene hold the reference alone (`docs/PERFORMANCE_PLAN.md`, phase 3).
- On OptiX a scene's own kernels have a function for each program, which calls the interpreter's step
  (`ucr_material_step`) with each instruction known when it is compiled. Programs that differ only in
  constants, textures and primvars share one, so a changed value needs no new kernel.
- **Closures** (`surface`, `mix_surfaceshader`, the BSDFs and what `add`, `mix`, `layer` and `multiply` make of
  them). The compiler takes a tree of them apart into a sum of stacks of lobes, each with a weight, and puts
  each stack into an OpenPBR surface: a dielectric over something is its interface or coat, sheen its fuzz, a
  volume below a BSDF what its transmission goes through. Surfaces that OpenPBR can mix itself become one
  (two diffuse colours, diffuse and subsurface, more or less of the same coat). `tests/closure_sum_test.cpp`
  holds the light of what comes out to MaterialX's definitions, by numbers.
- **Composites:** what is left is a material of up to eight surfaces (`UCR_MATERIAL_COMPOSITE`). Its entry in the
  table has their weights, which its program may write, its opacity and its emission; the surfaces follow it.
  A hit runs the composite's program, picks one surface by weight and shades that as if it were the only one,
  so a scene pays for a second program at such a hit and no other does (`UCR_FEATURE_COMPOSITES`). A path
  inside a solid leaves it through one of the surfaces that let light in. The guides of the denoiser are those
  of the surface that was picked. `tests/composite_test.cpp` compares images of mixes with the mix of images.
- **Where OpenPBR's layers are not MaterialX's:** a coat or fuzz takes its share of the base's light on the way
  in and on the way out, MaterialX once, by the view: a metal under a coat is up to 0.12 darker in albedo at
  low angles. For a sheen the colour below makes up for the way in (`underFuzz`), so only bright metals are
  darker. Emission is below the coat, not beside it.
- **Lobes OpenPBR has no formula for** (Conty and Kulla's sheen, Burley's diffuse, Oren-Nayar without
  compensation) are its own with the parameters that reflect as much light (`charlieToFuzz`, `diffuseColor`).
  They spread it differently: `docs/MATERIALX_COVERAGE_PLAN.md`, phase 6, has the numbers.
- **Matrices** that vary are their columns in the compiler, and every node of them is made of the instructions
  for vectors.
- **Strings and file names from primvars** (`geompropvalueuniform`, `UsdPrimvarReader_string`) are known when a
  material is compiled, so it is compiled once for each value its prims have (`_StringsKey` of
  `hydra/sceneObserver.cpp`), and so are its displacements.
- **Directional emission** is a program of the angle to the viewer. An IES profile is a texture like any other to
  it: the loader (`hydra/textureLoader.cpp`) makes an image of the hemisphere from a `.ies` file.
  `tests/edf_test.cpp` has the values by hand.
- **Retroreflective** lobes are surfaces with a flag, which shades them as seen from the mirrored direction.
- An emitter is sampled as a light with its opacity's part of its emission; one whose emission or opacity a
  program writes is found by the paths that hit it.
- Not done yet: MSL generation per material (the interpreter is fast enough so far), `bump` and
  `heighttonormal` (need derivatives), hex tiling, flakes, hair nodes, texture filtering by ray
  footprint (the finest level is sampled and pixel samples filter it).

### 8.2 Checking it

- `tests/material_tests.cpp` (CTest): folded node values against hand-computed ones, and every
  stdlib nodedef compiled to find the ones without an implementation.
- `tests/scenes/m2_patterns.usda`: patterns as emission, rendered by us and by Storm (which runs
  MaterialX's GLSL) and compared per patch by `compare_patterns.py`. On 2026-12-18 noise3d,
  fractal3d, worleynoise2d, noise2d and rotate3d differ by 0.03-0.23 / 255 on average;
  cellnoise3d by 1.1 / 255, all at cell edges, where we antialias and Storm does not.
- Later: the MaterialX example materials and its stdlib test suite, compared node by node with
  MaterialXView's reference renders.

---

## 9. AOVs, LPEs, Cryptomatte

As built in M5. All of it is behind one specialisation (`UCR_FEATURE_AOVS`), so an image of colour,
depth and ids alone runs the same code as before: on the three milestone scenes the images are the
earlier build's, two of them bit for bit, at the same speed.

- **Hydra AOVs** (`core/aov.h`): `color` (premultiplied), `depth`, `primId`, `instanceId`,
  `elementId`, `cameraDepth`, `normal`, `Neye`, `Peye`, `albedo`, `primvars:<name>`, `lpe:<expr>`
  and the Cryptomatte ranks, up to 32 an image. Each channel is four floats a pixel in one shared
  buffer. Averages are over the pixel's samples; positions, depths and primvars are the first
  sample's, which goes through the pixel centre, as their averages would mean nothing at an edge.
- **LPEs** (`core/lpe.h`): OSL's syntax. An image's expressions, at most 16, are compiled on the
  host to one deterministic automaton over seven events (reflected or transmitted, each diffuse,
  glossy or specular; volume). What ends a path, a light, a dome or glowing geometry, each of a
  light group, is a bit mask per state. The kernel keeps a state per expression and steps it at
  each vertex. Next event estimation asks for the state after both the diffuse and the glossy part
  of the BSDF and splits its light between them, so passes add up to the image: to 1e-6 of it in
  `aov_test`. Four passes cost 20% on `m2_materials`.
- **Light groups:** `inputs:ucr:lightGroup` or `inputs:ri:light:lightGroup`, at most 14 and the
  lights without one.
- **Cryptomatte** (object, material, asset): MurmurHash3 of the path or name, changed where its
  bits are no ordinary float, as the specification says. Each pixel keeps 8 ids with the samples
  that hit each (a ninth is left out), sorted when read; three AOVs of two ranks are written. The sample counts are
  exact, as the film is the only writer of its pixel, so no atomics are needed. Manifests go in
  the render stats (`aovMetadata`), as Hydra has no place for an AOV's header.
- **Denoising** (`output/denoiser.h`, `ucr:denoise`): Open Image Denoise 2 on the finished image,
  guided by the first surface's albedo and normal, or those of what a mirror or clear glass shows
  (`ucr_follow_guides`; internal channels, so the AOVs `albedo` and `normal` stay the first surface's).
  That gives 2-6% less error at 4 samples where there are mirrors. The library is loaded
  at run time, as it is large and optional. On
  `aov_test`'s scene 16-19% of the squared error is left after 1.5 s.
- **Regions:** a data window smaller than the image (a product's `dataWindowNDC`, an
  application's tiles) is all the film holds and traces. Samples depend on a pixel's place in the
  whole image, so tiles join without a seam.
- **Output** (`output/exr_writer.h`, `tools/ucr`): a multi-part EXR file for each product, a part
  for each render var and one for each Cryptomatte layer, whose ids stay 32 bit floats. The
  manifest is in its part's header and the first part's, the only one some programs read. Light
  passes and `half` types are written as half.

Not built: motion vectors as an AOV, deep output, and Cryptomatte's manifest as a sidecar file.

---

## 10. Colour management

- **Working space**: `RenderSettings.renderingColorSpace` (in `HdRenderSettingsSchema`).
  Default ACEScg (`lin_ap1_scene`); USD's own default is lin_rec709, so the host must say what it
  wants. usdcc currently assumes lin_rec709 (usdcc `COLOR_MANAGEMENT.md`), so we agree on it with
  usdcc before changing the default.
- **Inputs**: colour spaces come through `UsdColorSpaceAPI` (resolved per attribute, prim,
  ancestors) and reach Hydra as `colorSpace` on material parameters and primvars (§4.2); a light's are
  on the parameters of its network (§7.2). Textures are
  converted once into the working space at load (OIIO/OCIO), cached per (file, colour space);
  constants with `GfColorSpace`.
- **Outputs**: AOVs stay scene-linear. The host applies display and view (`HdxColorCorrectionTask`
  or the app's own OCIO). For the standalone tool and final-frame previews we generate the OCIO
  display transform as MSL (`GPU_LANGUAGE_MSL_2_0`) and run it on the GPU.
- **Data AOVs are never converted**: only colour AOVs are in the working space (§4.3).
- **OCIO 2.5** is needed for the ACES 2.0 built-in configs (`ocio://cg-config-latest`) and is
  in VFX Reference Platform CY2026. Our deps have 2.4.2; upgrading is a deps change in usdcc.

---

## 11. Interactive versus final frame

| | Interactive | Final frame |
|---|---|---|
| Resolution | One pixel for each block of 1 to 16 (`ucr:interactivePixelSize`) while navigating, full when still | Full |
| Samples | 1 spp per frame, accumulating when still; adaptive (`ucr:noiseThreshold`) | Adaptive, to a noise threshold (`ucr:noiseThreshold`, `ucr:minSamples`) |
| Denoiser | MetalFX denoised upscaler (Metal) or OptiX's temporal denoiser (OptiX) while moving, OIDN when still | OIDN 2.5+, per lobe optionally |
| Lights | Light tree + ReSTIR DI | Light tree, MIS |
| Kernels | Generic → scene-specialised, hot-swapped | Fully specialised before the first sample |
| Acceleration structures | Fast build and refit | Compacted, fast intersection |
| Later | ReSTIR PT | GPU path guiding, spectral |

Interactive budgets on the M5 Pro, to be checked in milestone 1 and turned into regression tests:
first pixel of a loaded scene under 0.5 s with no kernel compiled; a parameter edit visible in the
next frame; a transform edit under 5 ms of scene update. `latency_test` checks them in `ctest`.

### 11.1 How it works now

**Pipelines** (`device/metal/pipelines.h`). Everything compiles on Metal's compiler threads. A
frame uses the ready variant with the fewest features beyond those the scene needs, and waits
only when there is none. The generic variants and the small kernels come from a binary archive
that `ucr_archive_tool` makes during the build, for that machine's GPU and macOS; elsewhere they
miss it and compile on first use. An archive lookup of the generic path tracer takes 0.17 s, its
compile 2.2 s. The system's own cache serves later starts.

**Interactive frames** (`device/metal/interactive.h`). When the view or the scene of an image on
screen changes, the pass shows one sample for each block of `ucr:interactivePixelSize` pixels
through `MTL4FXTemporalDenoisedScaler` (made for the largest ratio MetalFX supports, if that is
less), and 8 more such frames once nothing moves. Then the film starts at full resolution and fades
in over the last interactive frame during its first 32 samples (fewer if pixels may stop earlier),
so nothing pops and the finished image is the film's alone. The scaler compiles pipelines of its
own, over a second the first time, so it is made in the background; until it is there, changes go
to the film.

**Blocks of pixels** (`hydra/renderPass.cpp`). Where a change has no interactive frame (they are
off, the backend is the CPU, the scaler is not there yet, or an AOV is asked for that they do not
have), the film shows it at the same pixel size: one sample of a film that many times smaller in
width and height, each of its pixels written to a block of the buffers, every AOV with it. A block
frame costs a share of a sample, 1/256 at 16, so the pass halves the blocks within the same call
for as long as the next, at four times the last one's time, fits in `ucr:frameBudgetMs`: a scene
that renders fast shows small blocks or none, a heavy one stays responsive. Once nothing changes
the blocks halve from call to call, and after the last the film starts at its own size from sample
0, so the finished image is that of a fresh render. No backend knows of it: a block frame is a
film of another size and `ndcScale`.

An interactive frame has colour, depth and ids. Where an application asks for more, changes go to the
film too, so that its AOVs are never of another view. With `ucr:interactiveLightPaths` it says that
light paths can wait: they are empty, alpha included, until the film's colour is on screen. usdcc's
viewport takes reflected light away under lines in mirrors that way, and must stay quick meanwhile.

What the scaler is given, each convention checked by error against converged images:
- Colour, clip depth (0 near), motion in traced pixels from this frame to the last one (camera and
  instance transforms), rows top-down. Wrong signs of the jitter cost 1.5-2.5 dB, of the motion 4 dB.
- World-space signed normals. Encoding them to [0, 1] costs 5-10 dB.
- Diffuse albedo, specular albedo (Karis' fit of the GGX albedo), roughness, the distance to what a
  glossy first bounce hit.
- For a mirror (smooth, next to no diffuse colour, not glass) the albedos, normal and roughness of what is seen
  in it, dimmed as the mirror does, and the motion of its image behind the mirror's plane
  (`ucr_mirror_guides`). With its own the scaler takes what it shows for noise and mixes it over frames. On
  `mirror_motion` that is 12 times the error while things move over the floor, and 5 times while the camera does.
  Most of it is due to the albedos and the normal. The motion matters when the camera moves, and distrusting
  earlier frames there (the reactive mask) does next to nothing.
- A denoise mask for what has no noise: the dome as the camera sees it, surfaces that only glow.
  Without it a pattern in emission is smoothed away (5.7 times the error on `m2_patterns`).
- A reactive mask after edits: 0.3 when prims moved, 0.9 when materials or lights changed. Without
  it a changed colour lags (twice the error during a drag).

**Edits** (`hydra/sceneObserver.cpp`). Dirty notices are sorted by what the scene was read from.
Moved meshes and instancers, edited materials and edited lights are patched into a copy of the
scene; anything else the renderer reads (geometry, visibility, bindings, instancer topology, new
textures) reads it again, with unchanged meshes kept. Prims and locators it does not read, such as
cameras and selections, change nothing and no longer restart the image.

### 11.2 Measured

`latency_test` at 1280×720 on an M5 Pro, medians of 20 frames, before M4 and
after. "Nothing compiled yet" is a kernel library no process has seen; without the archive such a
first image of `m1_features` takes 1626 ms.

| | `m1_features` | `m3_lights` | Shaderballs | Kitchen Set (instanced) |
|---|---|---|---|---|
| First image, nothing compiled yet | 1413 → **254 ms** | 1159 → **209 ms** | 2465 → **321 ms** | – → 361 ms |
| First image, pipelines cached | 127 → 160 ms | 130 → 153 ms | 268 → 260 ms | 280 → 294 ms |
| Frame while the camera moves | 46 → **5.8 ms** | 47 → **7.8 ms** | 53 → **8.1 ms** | 64 → **5.8 ms** |
| Frame while a prim moves | 46 → 6.8 ms | 49 → 7.4 ms | 57 → 10.4 ms | – → 9.1 ms |
| Scene update of that move | 1.1 → 0.5 ms | 0.6 → 0.4 ms | 6.1 → 1.0 ms | 18.7 → **3.3 ms** |
| Frame while a colour changes | 44 → 6.5 ms | 45 → 6.8 ms | – | – |

"Before" frames fill the 33 ms of `ucr:frameBudgetMs` with samples, so they are not the fastest the
old build could show one. At 2560×1440 camera frames take 20-25 ms at half resolution, 29-37 ms at
0.67 and 51-70 ms at 1. Interactive frames have 12-16 dB less error than one plain sample per
pixel at full resolution (5.5-7 dB on the shaderballs). Final frames give the same pixels as
before, at the same speed within 1.3%.

In usdcc's viewport (1476×1304, `m3_lights`) an orbit shows denoised frames; its HUD gave 29.8 ms for
one, of which the renderer takes 14 ms at that size (`latency_test`).

### 11.3 Light sample reuse, measured

The error of frames of an orbit against converged images (1280×720 at half resolution, mean squared
after a tone curve, × 10⁻³; `interactive_test --measure 32`), and the least time of a frame:

| | Error without | With | Frame without | With |
|---|---|---|---|---|
| `m3_lights` | 1.200 | **0.394** | 7.5 ms | 8.6 ms |
| A room with 400 sphere lights | 1.255 | **0.685** | 23.6 ms | 22.6 ms (noisy) |
| `m1_features` | 0.332 | **0.167** | 6.7 ms | 7.6 ms |
| `m5_products` | 0.577 | **0.425** | 9.2 ms | 9.1 ms (one run) |
| `m2_materials` | 0.252 | 0.251 | | |
| Kitchen Set (a dome of one colour: nothing to reuse) | 0.226 | 0.226 | 7.1 ms | 7.2 ms |

1, 2 or 8 new samples, 3 or 5 neighbours, 8 or 32 pixels, and counts of 8 or 40 changed the error by a few
percent either way.

### 11.4 The neural radiance cache experiment

`ucr:interactiveCache` (`kernel/integrator/cache.h`), off. Paths of interactive frames end at their second
surface, where both it and the first scatter widely, with what a network says leaves it; one pixel of
every 4×4 block goes on to the end, and the network learns from those each frame. Inputs are a hashed grid
of 2^16 cells with 8 features at three sizes, normal, view and roughness; two hidden layers of 32; trained
with Adam on squared relative error, so that it is right on average. It runs in ordinary compute
kernels, not on the Neural Accelerators. After 300 frames of training, with light reuse on in both:

| | Error without | With | Frame without | With |
|---|---|---|---|---|
| `m3_lights` | 0.394 | **0.291** | 8.6 ms | 8.6 ms |
| `m1_features` | 0.174 | 0.158 | 7.6 ms | 7.7 ms |
| Kitchen Set | **0.222** | 0.244 | 7.2 ms | 7.7 ms |

It does not make frames faster. Paths cut at two bounces save 1.7 ms of 10 in Kitchen Set and 3.5 of 12 in
`m3_lights` and so bound what a cache can save; reading and training use that up. It starts poorly (with
only 32 frames of training `m1_features` is worse, 0.237), and it loses light in small detail. Worth
another look when interactive frames trace more than one sample, or on the Neural Accelerators.

### 11.5 The still image, denoised

`ucr:viewportDenoise`, on (`output/viewport_denoiser.h`, `HdUcrRenderPass::_DenoiseViewport`). OIDN denoises the
film from its first sample on, on a thread of its own, and the viewport shows the last image that came out
until the next one. It takes over from the last interactive frame, so nothing fades in over noise.

- **No copies beyond one:** the pass writes colour and guides straight into memory the denoiser reads.
  Filters are kept, as preparing one costs more than running it. Two outputs: one is shown, one written.
- **When:** at 1.5 times the samples of the last one, or after a second. Alone it takes 14 ms at 1280×934 on
  an M5 Pro, but 90 beside the path tracer, whose commands it queues behind, so it may take half the time
  early on and a fifth later. The first and the last image are worth a wait of 30 ms a frame.
- **Guides:** with a lens, things that move or a volume they are noisy and leave grain. They are then denoised
  first, from 8 samples on: that takes three times as long, so earlier more images gain more. The last
  image always has them cleaned, and OIDN's best quality.
- **Not final frames.** Hydra does not say what a render is for. Applications that show frames hand the
  delegate a graphics device (`SetDrivers`); usdrecord, `ucr` and usdcc's Final Render do not.
- An image of an earlier view is dropped when it comes out late.
- **On an NVIDIA GPU** OIDN's default device is its CUDA one, whose buffers are managed memory: on
  Windows the CPU must not touch that while the GPU works, and the pass writes it while OIDN denoises
  the image before (with the CPU backend the process died of an in-page error). So for OIDN's CUDA, HIP and SYCL devices the buffers are
  pinned memory of the host, which both may use at any time.

The error of what is shown, after an orbit stops (as §11.3, × 10⁻⁴, 1280×934, 256 samples at most):

| | 0.4 s: raw | Denoised | 1.6 s: raw | Denoised | Finished: raw | Denoised |
|---|---|---|---|---|---|---|
| `guiding_room` | 4.756 | **0.049** | 0.994 | **0.015** | 0.258 in 5.5 s | **0.009** in 6.6 s |
| `m3_lights` | 30.716 | **0.315** | 4.502 | **0.116** | 1.232 in 4.4 s | **0.059** in 5.4 s |
| `m2_materials` | 1.987 | **0.406** | 0.531 | **0.105** | 0.125 in 6.4 s | **0.041** in 7.3 s |
| Shaderballs | 1.564 | **0.275** | 0.462 | **0.125** | 0.156 in 5.0 s | **0.060** in 5.6 s |
| Kitchen Set (instanced) | 2.478 | **0.249** | 0.490 | **0.103** | 0.343 in 2.2 s | **0.057** in 2.8 s |
| `denoise_hard` and a volume | 1.104 | **0.293** | 0.203 | **0.095** | 0.064 in 4.5 s | **0.019** in 5.7 s |

The price: all samples take 11-29% longer, and the longest frame is 11-45 ms longer, once or twice an
image. `denoise_hard`'s first image, of one sample with noisy guides, is the weakest.

### 11.6 Known limits

One sample per pixel leaves noise where normals turn within a pixel or two (the bevels of Kitchen
Set). What is seen through glass, or in a mirror by way of another, is blurred while moving: a mirror
gives the upscaler only what it shows itself. Deforming meshes rebuild their acceleration structure
rather than refit it, but for those cut by size on Metal (§4.4, §6).

---

## 12. Techniques to measure on Metal

Each has paid off elsewhere and is to be measured again on Metal:

- Scene-specialised kernels: features the scene lacks are compile-time constants (16-25%).
- "Paths travel light": small live state across traces (21-37%).
- Environment sampled in order along a Hilbert curve, with a two-level table (2-45% less noise).
- Light candidates dealt across light types; one candidate for sky-only scenes.
- Light tree with automatic on/off by a short measurement at start-up.
- Adaptive sampling whose stopping rule does not darken the image.
- Per-hit precomputation of everything the BSDF needs per view direction.
- Refit every frame, rebuilding the oldest structure in turn.

---

## 13. Benchmarks

The harness is `tools/bench` with `ucr --bench` (docs/BENCHMARKS.md): the time of every sample on the
GPU and on the host, what each part of the path tracer costs by leaving it out, and counts of what
the paths do. What it is to grow into:

- **Scenes**: the Khronos glTF sample models converted to USD, ALab, Kitchen Set, the MaterialX example
  materials, a large instancing scene, a many-lights scene, a volume scene.
- **Metrics**: time to first pixel (cold and warm), equal-noise render time (relMSE against each
  renderer's own converged reference), edit latency, memory. FLIP for denoised comparisons.
- **Against**: Cycles Metal (Blender and hdCycles), hdEmbree, Storm for latency, RenderMan RIS,
  Redshift if a licence is available. Rules: matched bounces and clamps, linear EXR, denoised and raw reported separately.

---

### 13.1 First comparison with Cycles (M3)

`tests/scenes/m3_lights.usda` with its spheres and cube as meshes and without the cylinder
light (Blender binds materials to meshes only and imports cylinder lights as points;
`tests/compare/to_meshes.py`), 640×467, 8 bounces, rendered by usdcc Render through
`usdrecord --colorCorrectionMode disabled` (the default writes sRGB-encoded values even to
EXR, and `ucr:clampIndirect` and `ucr:glossyFilter` at 0 on a UsdRenderSettings prim) and
by Cycles 5.2 on Metal through `tests/compare/cycles_render.py`: no clamping, no
denoising, no glossy filter (Cycles' default 1.0 blurs caustics), light tree on, lights hidden
from the camera as ours are. Each against its own 4096-sample reference, relative to its mean
(`tests/compare/noise.py`; Blender's importer converts UsdLux units its own way, Cycles' image
is about 30% brighter). Cycles' time is that of the render less that of a 1-sample render. On
an M5 Pro:

| | usdcc Render | Cycles |
|---|---|---|
| 64 spp: time, relative mean abs. error | 0.38 s, 0.076 | 0.33 s, 0.060 |
| 256 spp | 1.44 s, 0.044 | 1.38 s, 0.039 |
| Time to equal mean abs. error (256 spp) | 1.3× Cycles | 1 |
| Direct light only, 256 spp | 0.50 s, 0.013 | 1.19 s, 0.010 |

So: per sample about as fast; direct lighting 1.4× more efficient than Cycles; overall 1.3×
(256 spp) to 1.8× (64 spp) behind, from the indirect light and the caustics around the
mirror, where our error is 4-5× Cycles'. RMSE swings with single fireflies and favours us
(Cycles keeps more of them), so it is not the measure. Next: indirect sampling (guiding, the
Russian roulette, which a square-root survival did not improve; path guiding,
§13.2, helps where light arrives through small openings).

### 13.2 Path guiding against the build before it

Three stages at 640×467, 8 bounces, on an M5 Pro, at the default firefly settings
(`ucr:clampIndirect` 10, `ucr:glossyFilter` 1), with `tests/compare/convergence.py` (relMSE:
mean of (x − ref)² / (ref² + 0.01), corrected for the reference's own noise; time without
the 1-sample overhead): `tests/scenes/guiding_room.usda` (sun and sky through a 2 × 1.2 m
window), the same room with a 0.8 × 0.3 m slit and a brighter sun (its light reaches most of
the room after two bounces), and the MaterialX shaderballs (`Usd-Mtlx-Example`, an HDRI
with a sun). References: 16384 samples unguided with `ucr:seed` 1. (A first round used
seed-0 references, which hold the first 4096 samples of every unguided run: unguided error
seemed to fall 6× from 1024 to 4096 samples, as if the Sobol sampler beat 1/n, and guiding
seemed to lose that. Against independent references it falls 4.3×, as guided error does.)
Guiding off gives the same pixels as the build before it (b38250b) at the same speed.

| relMSE (time) | samples | guiding off | vMF guiding |
|---|---|---|---|
| Slit room | 256 | 0.01819 (1.7 s) | **0.00944** (2.2 s) |
| | 1024 | 0.00407 (7.5 s) | **0.00233** (8.8 s) |
| | 4096 | 0.00095 (29.4 s) | **0.00064** (35.8 s) |
| Room | 256 | 0.00275 (1.8 s) | 0.00216 (2.1 s) |
| | 1024 | 0.00064 (7.2 s) | 0.00052 (8.7 s) |
| | 4096 | 0.00016 (28.8 s) | 0.00013 (34.9 s) |
| Shaderballs | 256 | 0.00147 (2.0 s) | 0.00161 (3.3 s) |
| | 1024 | 0.00030 (8.4 s) | 0.00041 (13.3 s) |

Error × time at 1024 / 4096 samples (lower is better): slit room 0.0304 / 0.0278 off,
**0.0206 / 0.0228** guided (32% / 18% less: as fast to a given noise in two thirds to four
fifths of the time); room 0.0046 / 0.0045 both; shaderballs 0.0025 off, 0.0054 guided. At
4096 samples single fireflies of the sun caustic under the glass ball decide the shaderballs'
relMSE in either run (0.0030 / 0.0031); their relMAE is 0.0155 off, 0.0186 guided.

- **Gain**: per sample, guiding halves the slit room's error up to 256 samples and takes
  a third off later (the mixtures stop learning at 256); 20% in the window room. The
  first version, 16×16 equal-area histograms per cell, took 15-30% off in the slit room:
  from most of it the lit patch is smaller than a bin.
- **Cost**: 20% per sample in the rooms (mixture pdfs for light sampling's MIS, the guided
  samples, training until sample 256), 60% on the shaderballs, whose many small curved
  surfaces fill more cells with more rough vertices and gain nothing from it. Spacing the
  refits out and stopping training after 256 samples took the slit room from 31% to 12-20%.
- **Tried and dropped**: 70% of directions from the guide (worse), guiding only 2 vertices
  per path (worse), alternating guide and BSDF over a pixel's samples instead of choosing by
  the first random number (biased by ±1%: past the first bounce even and odd samples reach
  different vertices).
- **Clamping**: with the clamp on, guiding converges to a slightly different image (up to
  −0.3%), as clamping depends on the sampling. Unbiased (clamp and filter at 0) histogram
  guiding gave the shaderballs 10× the error: it sends the cloth under the glass ball through
  the glass to the sun more often, a caustic that 16384 unguided samples do not resolve either.

So `ucr:pathGuiding` stays off by default: it pays in interiors and costs on objects under an
environment. Next: guiding only cells whose mixture is far from the BSDF's (most shaderball
cells), and a cheaper light-sampling MIS (the BSDF pdf alone where the guide is near uniform).

**Update 2026-12-20 (cosine-product vMF, ADRRS, blue noise, tile compaction, firefly re-weighting):**
See `docs/CONVERGENCE_PLAN.md` Phases 1–3 for the full tables. Analytical vMF × clamped-cosine
product guiding with indirect-only training, adaptive per-cell `guideProb`, spaced refits and
adjoint-driven Russian roulette cuts 256-spp `t × relMSE` by **35%** on `slit_room`, **30%** on
`guiding_room` and **11%** on `m3_lights` (while `m2_materials` drops from +198% to +9.5% warm).
Progressive and final frames now use OpenQMC 256×256 `SobolBn` blue noise with fixed per-bounce
domains, Metal adaptive sampling compacts active 8×8 tiles (`UCR_FRAME_COMPACT_TILES`), denoised
viewports stop early when consecutive 16×16-tile denoised frames agree within `ucr:noiseThreshold`,
and `ucr:fireflyReweight` adds asymptotically unbiased 5-cascade Zirr et al. firefly re-weighting
(20–641× lower unclamped `relMSE` at ~3–4% cost).

## 14. Milestones

| # | Content | Done when |
|---|---|---|
| M0 | CMake project that builds against OpenUSD 26.08 and 26.11, plugin loads in usdview and usdcc, Metal toolchain installed, CI build | Delegate is listed and renders a constant colour |
| | **State 2026-12-18:** builds against 26.08 (with oneTBB) and 26.11 with no warnings; listed and rendering through `usdrecord`, Metal and CPU giving identical pixels. Kernels compiled offline into `ucr_kernels.metallib`. `ucr:` settings from the active RenderSettings prim. Open: load in usdcc, CI | |
| M1 | Meshes, instancing, camera, dome + distant lights, UsdPreviewSurface constants, `color`/`depth`/`primId` AOVs, GPU render buffer, progressive accumulation. Megakernel and wavefront drivers measured | Kitchen Set renders interactively in usdcc; driver choice made with numbers |
| | **State 2026-12-18:** path-traced megakernel on Metal hardware ray tracing (one primitive acceleration structure per mesh, kept while the mesh is unchanged; instance acceleration structure rebuilt per scene change). Scene read from the terminal scene index by an observer (`src/hydra/sceneObserver.cpp`): meshes (triangulated, authored vertex/uniform/face-varying normals, smooth normals for subdivision surfaces), implicit surfaces via a scene index plugin, point instancers and native instances including nesting, invisible ids, visibility and guide/proxy purpose. UsdPreviewSurface, `ND_standard_surface` and `ND_open_pbr_surface` constants (a connected input takes its texture's fallback), displayColor otherwise. Dome (constant colour) and distant lights with UsdLux units. `color` (alpha is coverage), `depth`, `primId`, `instanceId`, `elementId`; progressive accumulation within a per-call time budget; `domeLightCameraVisibility`. Matches Storm's geometry, camera and instancing on `tests/scenes/m1_features.usda`; 40 000 instances of an 8 192-triangle mesh at 1920×1401: 3.97 ms per sample at up to 8 bounces on an M5 Pro. Kitchen Set through `usdrecord`: 1788 meshes (1462 unique in `Kitchen_set_instanced.usd`), 1280×934 at 2.2 ms per sample, same pixels on 26.08 and 26.11. Builds against 26.11 with no warnings. `ucr:` settings now come from the active RenderSettings prim via the scene globals (works on both versions; the Bprim alone did not). Open: Kitchen Set interactively in usdcc, GPU render buffer handoff, wavefront driver for the comparison, AOVs other than colour checked only through debug views (usdrecord writes colour alone), CPU backend shows the dome colour only (tracing is M7) | |
| M2 | Material compiler: IR, bytecode, MSL generation, OpenPBR closure, textures with colour spaces, MaterialX stdlib nodes | MaterialX examples match the reference renders |
| | **State 2026-12-18:** material compiler to OpenPBR slots and bytecode with host folding through the kernel's own interpreter (§8.1); open_pbr, standard_surface (MaterialX translation graph) and UsdPreviewSurface; 668 of the 678 stdlib/pbrlib/cmlib nodedefs with value outputs compile (missing: bump, heighttonormal, hextiled image and normal map, flake2d/3d, hair helpers); MaterialX noise ported from its GLSL and matching Storm to 0.2 / 255; textures through Hio with sRGB/raw/auto and MaterialX address modes, bindless on Metal; all mesh primvars; Adobe's OpenPBR BSDF with function-constant specialisation, volumes, thin walls and stochastic cut-outs. `m1_features` 3.2-3.5 ms per sample (M1: 1.06), Kitchen Set 6.5 ms at 1280×934. Open: MSL generation per material, MaterialX example suite against MaterialXView, texture filtering by ray footprint, the wavefront driver for the BSDF's register pressure | |
| M3 | All lights (rect, disk, sphere, cylinder, IES, emissive meshes), light tree, light linking, ordered environment sampling, OpenQMC | Equal-noise comparison with Cycles Metal on the benchmark scenes. **Done, §13.1** |
| M4 | Interactive: MetalFX denoised upscaler, resolution scaling, background specialisation, binary archives, edit latency budgets | Budgets in §11 met and in tests |
| | **State 2026-12-19:** done as §11.1 describes, numbers in §11.2, checked by `latency_test` and `interactive_test`. Open: primary surface replacement, refitting deforming meshes that are not cut by size (§4.4) and on OptiX, GPU handoff of the colour buffer (it is still copied) | |
| M5 | Final frame: adaptive sampling with a stopping rule that does not darken the image, OIDN, LPE AOVs, Cryptomatte, multi-part EXR, RenderSettings/products, `ucr` CLI | usdcc Final Render writes a full multi-part EXR |
| | **State 2026-12-19:** done as §7.3 and §9 describe: light path expressions, light groups, Cryptomatte, OIDN, regions, the `ucr` command and multi-part EXR, checked by `lpe_test`, `aov_test` and `exr_test`. usdcc Final Render writes the same file through its own queue, whole or in tiles, with changes to usdcc that are not merged yet: its depth, normals and ids match `ucr`'s bit for bit. Open: compacting stopped pixels, denoising guides through mirrors, one denoise over a tiled image (each tile is denoised alone), a product's `dataWindowNDC` in usdcc | |
| M6 | Curves, points, displacement (subdivision is in, §4.4) and adaptive refinement, motion blur, volumes | Feature parity with hdCycles for common production scenes |
| | **State 2026-12-19:** done as §4.4 to §4.8 describe, checked by `curves_test`, `displacement_test`, `motion_test`, `dof_test` and `volume_test` on 26.08 and 26.11. Kitchen Set is as fast as before it (13.5 ms per sample). Not compared with hdCycles side by side. Open: blur of lights and volumes, sampling glowing volumes as lights, displacement on the GPU | |
| M7 | CPU backend complete as reference; ReSTIR DI; neural radiance cache experiment | CPU and Metal images agree in tests; the other two measured |
| | **State 2026-12-19:** done: §5.1, §7.2 and §11.3, §11.4, checked by `cpu_test`, the geometry, light, AOV and volume tests on the CPU backend, and `interactive_test` with reuse and with the cache. Reuse is on, the cache off | |
| M8 | OptiX backend | OptiX and CPU images agree in tests |
| | **State 2026-12-21:** Windows build and CPU backend (MSVC), the kernels as CUDA checked against the CPU function by function (`cuda_parity_test`), and the OptiX device for final and interactive frames, §5.2, checked by `optix_parity_test` and `optix_converged_test`; golden images tie the CPU of each platform to Windows' (`golden_test`, [PARITY.md](PARITY.md)); interactive frames as traced and their guides are compared on all three backends. CI builds the Windows plugin with the OptiX kernels on a hosted runner and runs the CPU tests and usdcc's check scene through it (`release.yml`); the tests labelled `gpu` run on a developer's RTX machine. Open: speed | |
| M9 | Linux x64, Linux arm64, Windows on Arm | The CPU images of every platform agree with Windows' in tests; OptiX on Linux x64 |
| | **State 2026-12-22:** the CPU backend on all three and OptiX on Linux x64, checked by the same tests, golden images and thresholds ([PARITY.md](PARITY.md)). The plugin loads the CUDA driver at run time, so it needs none to load. Windows on Arm has the OptiX kernels of Windows x64, and nobody has run them there; Linux arm64 has none. CI builds, tests and renders usdcc's check scene on all five platforms (`release.yml`). Open: OptiX on a machine that runs Linux itself, and on Windows on Arm | |

---

## 15. Open questions

1. **Minimum hardware.** Apple9+ only (M3 and later), or a Metal 3 path for M1/M2 without
   intersection function buffers and MetalFX denoising?
2. **Name.** Working names: plugin `HdUcrRendererPlugin`, settings namespace `ucr`.
3. **OpenColorIO 2.5**, which ACES 2.0 needs: the OpenUSD 26.11 install has 2.4.2. OIDN has to be
   added too. usdcc owns the OpenUSD build.
4. **Working colour space default** (ACEScg vs lin_rec709), agreed with usdcc.
5. **Repository**: public like usdcc, or private? Licence?

---

## Sources

**Metal**
- Discover Metal 4, WWDC25 205: https://developer.apple.com/videos/play/wwdc2025/205/
- Go further with Metal 4 games (ray tracing, MetalFX denoiser), WWDC25 211: https://developer.apple.com/videos/play/wwdc2025/211/
- Real-time neural rendering pipelines with Metal, WWDC26 359: https://developer.apple.com/videos/play/wwdc2026/359/
- Metal tensors / ML, WWDC26 330: https://developer.apple.com/videos/play/wwdc2026/330/
- Your guide to Metal ray tracing, WWDC23 10128: https://developer.apple.com/videos/play/wwdc2023/10128/
- Maximize Metal ray tracing performance, WWDC22 10105: https://developer.apple.com/videos/play/wwdc2022/10105/
- M3 GPU / Dynamic Caching, Tech Talk 111375: https://developer.apple.com/videos/play/tech-talks/111375
- M5 GPU, Tech Talks 111431 and 111432: https://developer.apple.com/videos/play/tech-talks/111431/ , https://developer.apple.com/videos/play/tech-talks/111432/
- Metal Feature Set Tables (Oct 2026): https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- MSL specification 4.1: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
- Cycles Metal device: https://github.com/blender/blender/tree/main/intern/cycles/device/metal
- OIDN releases (2.5.0 M5 Pro/Max fix): https://github.com/RenderKit/oidn/releases
- Metal 4 acceleration-structure usage enum names from generated bindings **[unverified against Apple docs]**: https://searchfox.org/firefox-main/source/third_party/rust/objc2-metal/src/generated/MTLAccelerationStructure.rs

**Rendering methods**
- ReSTIR PT Enhanced (I3D 2026): https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/
- Reservoir Splatting (SIGGRAPH 2025): https://research.nvidia.com/labs/rtr/publication/liu2025splatting
- Multi-Layer Reservoir Splatting (SIGGRAPH 2026): https://research.nvidia.com/labs/rtr/publication/hong2026multilayer/
- ReSTIR BDPT: https://research.nvidia.com/labs/rtr/publication/hedstrom2025restir/
- ReSTIR PG: https://research.nvidia.com/labs/rtr/publication/zeng2025restirpg
- Many-lights light tree, Conty & Kulla 2018: https://fpsunflower.github.io/ckulla/data/many-lights-hpg2018.pdf
- Neural importance sampling of many lights: https://arxiv.org/abs/2505.11729
- Online neural path guiding: https://arxiv.org/abs/2303.08064
- Open PGL 0.7: https://phoronix.com/news/Intel-Open-PGL-0.7
- Octane 2027.1 NRC: https://www.cgchannel.com/2026/11/otoy-releases-octanerender-2027-1-2/
- OIDN 3 temporal: https://www.cgchannel.com/2026/01/open-image-denoise-3-will-support-temporal-denoising/
- Owen-Sobol blue noise (Heitz et al. 2019): https://hal.archives-ouvertes.fr/hal-02150657
- Megakernel vs wavefront (2026): https://arxiv.org/abs/2605.27323
- RenderMan XPU (CGF 2025): https://diglib7.eg.org/handle/10.1111/cgf70218
- Volume space skipping: https://arxiv.org/abs/2504.04564
- Karma precompile: https://www.sidefx.com/docs/houdini/solaris/support/karma_precompile.html
- RenderMan 28: https://www.cgchannel.com/2026/12/pixar-releases-renderman-28/

**Hydra, materials, output, colour**
- OpenUSD 26.11 changelog (dev branch): https://raw.githubusercontent.com/PixarAnimationStudios/OpenUSD/dev/CHANGELOG.md
- Hydra getting started guide: https://openusd.org/dev/api/_page__hydra__getting__started__guide.html
- OpenUSD changelog: https://raw.githubusercontent.com/PixarAnimationStudios/OpenUSD/release/CHANGELOG.md
- hdPrman Riley scene index observer (experimental): https://openusd.org/dev/api/class_hd_prman___riley_conversion_scene_index_plugin.html
- Local headers: `~/deps/usd-26.11/include/pxr/imaging/hd/{renderer,rendererPlugin,renderDelegate,sceneIndexPluginRegistry,aov,renderBuffer,renderSettingsSchema,materialNetworkInterface}.h`, `hdsi/*`, `hdMtlx/hdMtlx.h`, `hdx/colorCorrectionTask.h`, `usd/usd/colorSpaceAPI.h`, `base/gf/colorSpace.h`
- UsdPreviewSurface spec: https://openusd.org/release/spec_usdpreviewsurface.html
- Cryptomatte: https://github.com/Psyop/Cryptomatte ; Cycles accumulation: https://github.com/blender/cycles/blob/main/src/kernel/film/cryptomatte_passes.h
- OCIO 2.5: https://opencolorio.readthedocs.io/en/latest/releases/ocio_2_5.html
- Adobe OpenPBR BSDF: `src/third_party/openpbr/README.md`, https://github.com/adobe/openpbr-bsdf
