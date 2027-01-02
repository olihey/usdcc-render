# OpenUSD coverage plan

What OpenUSD 26.11 can describe that usdcc Render does not render yet, or renders wrongly, how each
gap can be closed with what OpenUSD already ships, and in which order. Written 2026-12-24 against
commit 1a55be5, checked again 2026-12-28 against main at 6ae8033, and brought up to date with the
fixes made after that check.

**How the gaps were found**

- **Read:** `src/hydra` (the scene observer, the render pass, the scene index plugins) and
  `tools/ucr`, against the headers and `plugInfo.json` files of the OpenUSD 26.11.1 install, and the
  OpenUSD changelog from 25.05 to 26.11.1.
- **Rendered:** 21 small probe stages through `usdrecord` on the CPU backend, most with one feature
  each and one with fourteen prims side by side, and for skinning also through hdEmbree and `ucr`.
- Each gap below says which of the two it rests on. **Not verified** marks what neither settled.

**The second check.** All probes were rendered again with a build of 95ea12a, which is main less its
last commit (#39). That commit changes the CPU kernels and nothing in `src/hydra` or `src/core`, and
its images are byte for byte the ones before it. The 24 commits since the first check closed two
gaps and left the others as they were. The check found one more, and that and thirteen others were
closed right after it:

| Was | Now | By |
|---|---|---|
| Skinned meshes and blend shapes were not there | Rendered as hdEmbree renders them, and blurred | #17, `HdUcr_ExtComputationSceneIndexPlugin`, `motion_test` |
| `GeomSubset` materials were ignored | Each face has its subset's material | #24, `hydra/faceParts.h`, `face_groups_test` |
| `TetMesh`, `NurbsPatch` and `NurbsCurves` were not there | Rendered as OpenUSD converts them | `HdUcr_ConvertedGeometrySceneIndexPlugin`, `shapes_test` |
| A skinned polygon mesh lost its authored normals and shaded flat (found by the second check) | Its normals turn with its joints in `ucr` and `usdrecord`; an application has to ask for it (§5) | `ucr` and the plugin set OpenUSD's switch, `shapes_test` |
| Lights under a point instancer or a native instance were one light at the prototype's place | A light for each instance, moved with it | `_ReadLight` through `_Placements`, `light_test` |
| A prim without a material had its first `displayColor` all over, an instancer's colours were not found, and `displayOpacity` was not read | Colours and opacities by face, point, curve, corner and instance | `_DisplayMaterial`, `display_color_test` |
| A mesh with `MeshLightAPI` neither glowed nor lit | It emits the light's radiance, by its `materialSyncMode` | `_LightMaterial`, `NetworkDesc::light`, `light_test` |
| A camera's exposure was ignored | The image and its light path AOVs are scaled by it | `UcrFrameParams::exposure`, `ucr:exposureCompensation`, `exposure_test` |
| A rect light's `texture:file` was ignored: a plain light | Its radiance is its colour times the texture, the way round RenderMan has it | `ucr_light_texture`, `UCR_LIGHT_TEXTURED`, `light_test` |
| A light's colour, the colour of its temperature and its texture were taken as values of the rendering colour space | Converted from the colour space the attribute, its prim or a prim above says, and from linear Rec.709 where none does | `ReadLightColors`, `LightEmission`, `light_test` |
| `displayColor` and other primvars of colours were taken as values of the rendering colour space | Converted from the colour space the primvar, its prim or a prim above says, and from linear Rec.709 where none does | `PrimvarColorSpace`, `HdUcrConvertColors`, `display_color_test` |
| A light's shadow controls (`ShadowAPI`) were ignored | `shadow:enable`, `:distance`, `:falloff`, `:falloffGamma` and `:color` are rendered; such a light is sampled at surfaces and not found by the rays that pass it | `SetLightShadows`, `ucr_shadow_transmittance`, `light_test` |
| A dome's image in a format other than lat-long was read as a lat-long, and the pole axis of `DomeLight_1` was not read | `mirroredBall`, `angular` and `cubeMapVerticalCross` are made into a lat-long once read, `automatic` looks at the image's shape, and the pole axis turns the dome | `HdUcrDomeAsLatLong`, `TextureDesc::layout`, `domeOffset`, `light_test` |
| `MotionAPI`'s `motion:blurScale` was not read | A prim moves as if the shutter were open that many times as long: shapes, transforms, instancers, native instances and the camera | `BlurScale`, `PrimShutter`, `AddSampleTimes`, `motion_test` |
| `treatAsPoint` and `treatAsLine` were not read, and a cylinder light of radius 0 was black | A sphere with the hint is a point and a cylinder with it, or of radius 0, a line | `MakeLight`, `ucr_light_sample`, `light_test` |
| A camera's back plates (`BackPlateAPI`) were not there | Behind the image where the scene is not, placed as OpenUSD's card of a plate is, with alpha image, grade and visibility | `hydra/backPlate.h`, `ucr:backPlates`, `back_plate_test` |

What they left open is in §3.1, §3.2, §3.3 and §5. The probes are not in the repository yet. Phase 0 puts
them there as a test.

---

## 1. The gaps, ranked

Size: S is a day or less, M a few days, L a week or more.

| # | Gap | What happens now | Evidence | Size |
|---|---|---|---|---|
| 1 | Particle fields and Gaussian splats (`ParticleField3DGaussianSplat`, new in 26.03) | Not there | Rendered | S, then L |
| 2 | Semantic labels (`SemanticsLabelsAPI`) | Not used | Read | M |
| 3 | Hydra 2 hooks of 26.11 (create args, prim ids, `dropCaches`) | Not used | Read | S |

1 and 2 are things OpenUSD gained in 26.x. 3 is housekeeping.
Nothing known is missing or misplaced any more.

## 2. What was checked and works

So that nobody checks it again:

- **Skinned meshes and blend shapes**, still and blurred: rendered, and in `motion_test`. Their
  authored normals: rendered through `usdrecord` and `ucr`, and in `shapes_test`.
- **`TetMesh`, `NurbsPatch`, `NurbsCurves`**: rendered, and in `shapes_test`.
- **Lights under a point instancer or a native instance**, also once the instancer or an instance
  has moved: rendered, and in `light_test`.
- **`displayColor` and `displayOpacity`** of prims without a material, by face, point, curve,
  corner and instance: rendered, and in `display_color_test`.
- **Mesh lights** in the three `materialSyncMode`s, normalized, instanced and edited: rendered,
  and in `light_test`.
- **The colour spaces of display colours and of a material's primvar of colours**: the primvar's
  own, its prim's and that of a prim above, an encoded colour, for a prim, each face, vertex, point
  and instance, with linear Rec.709 and with ACEScg as rendering colour space, also once either is
  said later: in `display_color_test`. Of a mesh that is displaced by its colours, also while it
  deforms: in `displacement_test`.
- **Points and lines**: a sphere with `treatAsPoint` and a cylinder with `treatAsLine`, with another
  radius, normalized, with a radius of 0 and with the hint off; the line from its side, from near its
  end, from below and long and near, against the integral over its length; each behind a small thing
  that hides a part of the sphere and the cylinder and all of the point and the line; on a rough
  plane; said later with an input; a line and a sphere together: in `light_test`.
- **`MotionAPI`**: a blur scale of a half, of two and of nothing on a mesh that slides, a parent's on
  a mesh that changes shape, on one of two meshes, on points and instances that move by velocities,
  on two native instances and on the camera, each against the average of stills at the scaled times;
  one said later. And the count of samples, on a mesh and an instance thrown by a velocity and an
  acceleration, its own and its parent's, against the same points said at that many keys: in
  `motion_test`.
- **The formats of a dome's image**: a lat-long, a mirrored ball, an angular map and a vertical cross
  of the same skies, lit on the side of each axis, within a cap and by a small bright disc; with no
  format and `automatic`; said later. And the pole axis of `DomeLight_1`, with a transform after it:
  in `light_test`.
- **A light's shadow controls**: shadows off, a distance, a falloff with and without a gamma, a
  colour in its colour space, behind a cut-out, with shadow linking, said later, for point, distant,
  rect, sphere and dome lights, with path guiding and on a rough surface: in `light_test`.
- **The colour spaces of lights**: a colour's own, its prim's and that of a prim above, an encoded
  colour, the colour of a temperature, and textures of rect lights and domes, with linear Rec.709
  and with ACEScg as rendering colour space, also once said later: in `light_test`.
- **A rect light's `texture:file`**, the way round RenderMan has it, with the light's colour,
  normalized, instanced and set later: rendered, and in `light_test`.
- **A camera's back plates**: where a plate is against OpenUSD's card of it, as it is, scaled, moved,
  turned about each axis and all three, with another focus distance, through an orthographic camera
  and through another camera for a plate that all see; which way up and round; muted, another
  camera's own, a focus distance of 0, no image; its grade, an image of 8 bits, ACEScg, an image
  finer than the frame, alpha images of one to four channels; before and behind a square, with a
  dome, two plates, through a camera two stops up; an image, a scale, a focus distance and the
  camera's place said later: in `back_plate_test`. And `ucr` with and without `--back-plates`: in
  `exr_test`.
- **A camera's exposure**, by `exposure` and by `exposure:iso`, `:time`, `:fStop` and
  `:responsivity`, in the image and its light path AOVs, also once it is edited: rendered, and in
  `exposure_test`.
- **`GeomSubset` material bindings**: rendered, and in `face_groups_test`.
- **Collection-based material bindings**, by relationship and by `membershipExpression`: rendered.
- **A `.mtlx` file referenced into the stage** (`open_pbr_carpaint.mtlx` through usdMtlx): rendered.
- **`Plane`, `Cylinder_1` and `Capsule_1`** with two radii: rendered.
- **Left-handed meshes**: a single-sided emissive quad faces the right way. Rendered.
- **`purpose = "render"`**, **`model:drawMode = "cards"`**, **`invisibleIds`** of a point instancer:
  rendered.
- **Dome light with a lat-long texture**: rendered.
- `UsdRenderSettings`, products, vars and passes: [RENDER_PASS_PLAN.md](RENDER_PASS_PLAN.md).

What USD itself resolves reaches us with no work: splines and animation blocks, value clips,
variable expressions, relocates, array edits, and the file formats of the install (Alembic, Draco,
glTF, OBJ, PLY, STL, SPZ; 26.11 adds Polygonal Mesh Coding where it was built in).

---

## 3. The gaps one by one

### 3.1 Geometry

**Skinning: what is left.** Points come through `HdSiExtComputationPrimvarPruningSceneIndex`, and
motion blur with them. Three things are open:

- **Normals in an application.** UsdSkelImaging takes the authored normals of a skinned mesh away
  and skins them only where `USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS` is set, which it is not by
  default: a polygon mesh (`subdivisionScheme = "none"`) then shades flat. It reads the setting
  once, as its library loads, which is when a process makes its first engine, and does not export
  it. `ucr` sets it as it starts. Our plugin sets it as it loads, which is in time only where the
  first engine is made with this renderer, as `usdrecord --renderer` makes it. A viewport made
  with another renderer, or with none named, has loaded UsdSkelImaging before us: there the
  application has to set it as it starts (§5). The other way, smooth normals for skinned polygon
  meshes that arrive without any, needs nobody's help but loses authored creases and smooths
  meshes that never had normals. Not built.
- **Cost while playing.** A skinned mesh changes every frame, and a deforming mesh rebuilds its
  acceleration structure (ARCHITECTURE.md §11.6), but for those cut by size on Metal, which are
  refitted (§4.4). The others are the follow-up.
- **Deferred skinning** (26.03): `HD_ENABLE_DEFERRED_SKINNING=1` hands the skinning inputs over as
  primvars (`hd/skinningSettings.h`). That is the way to skinning on the GPU and to crowds that share
  a rest mesh. A project of its own.

**Geometry subsets: what #24 left.** A mesh is cut into a mesh for each material after refinement
and displacement. Open:

- **A primvar on a subset** does not override the mesh's (hdPrman does since 25.08).
- **Many subsets.** Each part is an acceleration structure of its own with its own copy of the
  vertices at the seams. A material index per triangle would keep one mesh, at the price of a kernel
  change on all three backends. Only if a character with a dozen subsets shows a cost.

**Tet meshes and NURBS: what is left.** They come through `HdsiTetMeshConversionSceneIndex` and
`HdsiNurbsApproximatingSceneIndex`, as in Storm, with OpenUSD's limits:

- **A tet mesh without `surfaceFaceVertexIndices`** is not drawn, here as in Storm: Hydra works no
  surface out. `UsdGeomTetMesh::ComputeSurfaceFaces` does, and a scene index of ours could for
  stages that leave the attribute out. Only if such stages turn up.
- **NURBS are their control points:** a patch is the subdivision surface of its control mesh and a
  curve the line through its points. Knots, weights and trim curves are not looked at. A real
  evaluation would be ours to write.

`HermiteCurves` is not ours to fix: UsdImaging warns "Datasource support not yet added for adapter
'UsdImagingHermiteCurvesAdapter'" and delivers nothing.

**`displayColor` and `displayOpacity`: what is left.** A prim without a material is the default
surface in its display colour and opacity (`_DisplayMaterial`, ARCHITECTURE.md §4.2). Where there is
one for each face, point, curve or corner, the material is a small network that reads the primvars;
where an instancer has one for each instance, each instance has the material of its colour. Open:

- **Authored materials do not see an instancer's primvars.** `geompropvalue` reads the primvars of
  the mesh that is hit. An instancer's primvars reach display colours only. A table of primvars by
  instance, found by the same name id as a mesh's and looked at first, would serve both: a kernel
  change on all three backends. 26.11 adds `elementSize` to `HdPrimvarDescriptor` for primvars
  with several values per element; read it there.
- **A material for each colour.** A million instances in a million colours are a million
  materials. The same table would make them one.
- **An instancer whose colours are edited** has the scene read again, where one that moves is
  patched.
- **A volume** without a material still scatters in its prim's first `displayColor`.

### 3.2 Lights

**Instanced lights: what is left.** A light prim is read for each place `_Placements` gives it, as
a mesh is, so a street of lamp posts has all its lamps, and they go with their instancer when it
moves. The instances share what the prim says: its light and shadow links, its light group and its
IES profile. Open:

- **Many lights.** Each instance is a `UcrLightGpu` of its own in the light tree. A hundred thousand
  of them are a hundred thousand entries; nothing is shared but the profile.
- **Lights do not blur.** A light under a moving instancer is where the frame has it, as any light
  is: no light is read at more than one time.

**Mesh lights: what is left.** A mesh with `MeshLightAPI` emits the light's radiance from its
material (`_LightMaterial`, ARCHITECTURE.md §4.2), and is an emissive mesh from there on. Open:

- **What a light has and a glowing triangle has not.** Light linking, shadow linking, light groups,
  the `diffuse` and `specular` multipliers, shaping and light filters do not apply: an emitter
  that is a triangle has its radiance and nothing else (`UcrEmitterGpu`). Giving it the rest is a
  kernel change on all three backends.
- **The camera sees what lights.** RenderMan shows the material's own glow to the camera and gives
  the light's to the scene. Here a surface emits one radiance, to both.
- **`materialGlowTintsLight` takes the colour of the glow**, as UsdLux words it, not how bright it
  is: `emission_luminance` is the light's then. A material that emits nothing leaves the light its
  own colour, as hdPrman does.
- **A glow from a texture** is tinted or added to, but a mesh whose emission varies is not in the
  light tree, with or without the API: rays find it by hitting it.
- **A material for each radiance.** Normalized lights of different sizes have a material each.
- **A normalized light that changes size** has the scene read again; one that only moves is patched.
- **`VolumeLightAPI`** is left out (§6).

**Textured rect lights: what is left.** A rect light's radiance is its colour times its
`texture:file` at each point of it (`ucr_light_texture`, ARCHITECTURE.md §7.2). The image's top
left texel is at the light's (+X, +Y), as UsdLux says and RenderMan 28 renders it. hdEmbree 26.11
has the image mirrored in X: it is not the reference for this. Open:

- **Sampling is that of a plain rect light.** A texture that is dark but for a small bright part
  is noisy. The dome's importance map (`core/dome_map.h`) fits a rectangle as well.
- **The finest level of the texture** is read wherever the light is: a fine pattern far away is
  noise that a coarser level would not have.
- **A UDIM set** is not read for a light: it keeps its colour.

**Shadow controls: what is left.** All five inputs of `ShadowAPI` are rendered (ARCHITECTURE.md
§7.2): `shadow:enable`, `shadow:distance`, `shadow:falloff` with `shadow:falloffGamma`, and
`shadow:color`. They are not physical. A light that has one is sampled at a surface and gets no
weight from a path that happens to reach it, or what is in the way would count on one side and not
the other. Open:

- **More noise.** Such a light has next event estimation alone, so a large one close to a glossy
  surface is noisier than without the controls.
- **Behind glass and in mirrors** the light is met by a ray, which stops at all that is in the way:
  there its shadows are as without the controls.
- **Mesh lights** have no controls: their triangles are emitters, not lights.
- **A volume on the way** dims the light whatever the controls say. Light scattered inside a volume
  has the controls by the same code as a surface; no test renders it.
- **The falloff** is by the nearest surface on the shadow ray. The words of UsdLux and of RenderMan's
  lights were followed; no image of another renderer was compared.
- **OptiX and Metal** have the change in the kernels they share with the CPU, and two lines each
  that turn it on for a scene. Neither was built or run with it.

Found on the way and fixed with it: a constant dome with a shadow link was black wherever a surface
scattered, as only the rays that escape found it and those leave a shadow-linked light alone. It is
sampled now.

**Dome lights: what is left.** `mirroredBall`, `angular` and `cubeMapVerticalCross` are made into a
lat-long once the image is read, so the kernels keep one mapping (ARCHITECTURE.md §7.2). The pole
axis of `DomeLight_1` (`scene`, `Y`, `Z`) is a turn UsdImaging puts in the light's data source
(`domeOffset`), which was not read; it is now. Open:

- **Which way round the three formats are** UsdLux does not say, and no renderer of OpenUSD's own
  reads them. Here +Z is in the middle of the image, as in a lat-long, +X to its right and +Y up: a
  mirrored ball as a camera sees it, and the formulas light probes are given with. No image of another
  renderer was compared. If one is mirrored, this is where.
- **`automatic`** looks at the image's shape alone: 3 wide and 4 high is a cross, all else a lat-long.
  A square image is not taken for a ball.
- **A cross of another shape** than 3 by 4 is read with faces that are not square.
- **The pole axis `scene` on a Z-up stage** is UsdImaging's as the others are; the tests have a Y-up
  stage.
- **The lat-long that is made** has at most 8192 by 4096 texels.
- **Portals** (`light:portals`): UsdLux calls them guides for sampling, so a converged image does not
  change. They belong with path guiding, not here.
- **OptiX and Metal** have the change from the scene observer they share with the CPU, which gives
  them a lat-long as before. Neither was run with it.

**Points and lines: what is left.** `treatAsPoint` makes a sphere light a point and `treatAsLine` a
cylinder light a line, as a radius of 0 does (ARCHITECTURE.md §7.2). A cylinder of radius 0 was
black before. Open:

- **How bright they are** UsdLux does not say. Here the radius and `normalize` no longer count: a
  point's intensity is its radiant intensity, which is what Arnold's and Gaffer's translators, the
  Hydra delegate of standalone Cycles and, by what is reported of it, Karma make of the hint. Blender
  and the Cycles in it agree where `normalize` is off and give a quarter of that where it is on, the
  limit of a small normalized sphere. For the line there is next to nothing to go by: its intensity
  is that of all its length seen from its side, by analogy with the point.
- **An edit of the hint alone** is not seen: UsdImaging tells of a light's `inputs:` and not of
  `treatAsPoint` or `treatAsLine`. Said with an input, or at load, it is.
- **A line seen end on**, from a point on its axis, sends nothing.
- **OptiX and Metal**: the line is in the kernels they share with the CPU. Neither was built or run
  with it.

### 3.3 Camera

**Exposure: what is left.** The image and its light path AOVs are scaled by Hydra's
`HdCamera::GetLinearExposureScale()`, which has `exposure` and the physical controls of 25.05
(ARCHITECTURE.md §4.9). `ucr:exposureCompensation` turns it off, as Storm's
`enableExposureCompensation` does. The clamp of indirect light and the noise that stops a pixel are
of the exposed image. Open:

- **The camera prim.** An application has to give it to Hydra. usdcc's free camera has no exposure,
  so its viewport does not change (§5).
- **Frames while navigating** are scaled as each is traced. Not run: this machine's build has no
  such frames, so what the first frames after an edit of the exposure look like is not known either.

**Back plates: what is left.** `BackPlateAPI` is a multiple-apply schema on a camera (26.08; 26.11
renamed its grade to `luma:slope`, `luma:offset`, `luma:power`). A camera's plates are behind the
image now, where the scene's alpha lets them through (ARCHITECTURE.md §4.10): nothing is traced, a
plate lights nothing, and its alpha is 1 as a dome's is. On in viewports, off for `ucr` unless
`--back-plates` (compositing owns plates). The camera's exposure is not for a plate, which is an
image already. Where a plate is in the frame is compared with the card OpenUSD's
`HdsiBackPlateSceneIndex` makes of it, which only Storm registers. Open:

- **A plate is behind everything**, also what is further from the camera than its card. OpenUSD's
  proposal has a plate rendered as any object, and Storm's card hides what is behind it: with the
  card at the focus distance that is most of a scene that is in focus. `depth:image`, which is there
  to say what of the footage is in front, and its three offsets are not read.
- **A camera that shows a plate shows no dome** behind the scene, also where the plate is clear or
  ends: a dome the camera sees has alpha 1 (#19), which nothing shows through.
- **No reflection or glass** has a plate in it, and a plate moved out of focus is not blurred, nor
  one that moves while the shutter is open.
- **What a plate says for the first time once there is an image, and `plateVisibility` said later,**
  are not seen: the last of UsdImaging's scene indices (26.11) goes on giving the camera's plates
  as they were, where its first gives the new ones. An attribute the stage has already, the focus
  distance and the camera's place are followed.
- **The camera prim**, as for exposure: usdcc's free camera has no plates (§5). Whether usdcc's
  viewport takes the alpha of 1 as it takes a dome's was not tried.
- **Frames while navigating and denoised viewport frames** go over the plates by the same write.
  Neither was run.
- **OptiX and Metal**: no kernel changed. Neither was built or run with it.

Not planned: `clippingPlanes`, lens distortion (`HdLensDistortionSchema`), `dofAspect`, `focusOn` and
split diopters. ARCHITECTURE.md §4.8 names the last three.

### 3.4 Colour

**Colour primvars: what is left.** `displayColor` and every other primvar whose role is colour are
in the rendering colour space now, as material inputs, textures and the colours of lights are
(`PrimvarColorSpace`, ARCHITECTURE.md §4.2). Since 26.03 `HdPrimvarSchema` carries the colour space
and UsdImaging fills it from `UsdColorSpaceAPI`; one that says nothing is of linear Rec.709. Open:

- **A refined mesh** has its colours converted once it is made: between its points they are of
  values not converted yet. For a linear colour space that is the same; for an encoded one, such as
  sRGB, it is close and not the same.
- **A primvar of three floats that is not of role colour** is left as it is, whatever a material
  takes it for.
- **A volume without a material** has its display colour converted; no test renders one.
- **Curves** go the way points do, which a test renders; no test of this renders curves.
- **`ColorSpaceDefinitionAPI`**, a stage's own colour spaces, is not covered. `HdUcrResolveColorSpace`
  knows `GfColorSpace`'s names only.

**Light colours: what is left.** A light's colour, the colour of its temperature and the textures of
domes and rect lights are in the rendering colour space now (`ReadLightColors`, `LightEmission`,
ARCHITECTURE.md §7.2). Hydra has a light's colour spaces on the parameters of the prim's network
that ends in a light, not in its light data source. hdPrman's rendering colour space scene index
plugin (26.08) was read for what a colour that says nothing is: linear Rec.709. Open:

- **A material's colour that says nothing** is taken as one of the rendering colour space
  (`ReadNetwork`), a light's as one of linear Rec.709. With another rendering colour space the two
  disagree; hdPrman takes both as linear Rec.709.
- **A temperature and a tinted colour of another colour space** are multiplied in the rendering
  colour space, as UsdLux says. hdPrman multiplies them in the colour's own.
- **Luminance** is by Rec.709's weights whatever the rendering colour space: it weighs a light
  among others and judges noise, and is not in the image.
- **A colour space said on a prim above** after the first image was not tried; one said on the
  colour itself is followed.
- **Not compared by image** with RenderMan: `usdrecord`'s images of the two differ in brightness
  and clip. The cases of `light_test` are against the published matrices between Rec.709 and ACEScg.

### 3.5 Motion

**`MotionAPI`: what is left.** Both attributes reach Hydra as constant primvars (`blurScale`,
`nonlinearSampleCount`), inherited down the namespace. `motion:blurScale` was not read and is now
(ARCHITECTURE.md §4.6). `motion:nonlinearSampleCount` was read all along, which this plan had wrong:
`HdsiVelocityMotionResolvingSceneIndex` gives that many samples and the scene observer makes keys of
them; the image of a mesh thrown by a velocity and an acceleration is, texel for texel, that of the
same points said at those keys. Open:

- **Inside a native instance's prototype**, what moves there by itself was not tested. UsdImaging
  gives an instance's blur scale as a value for each instance of the instancer, which covers the
  instance's own transform; the prototype's prims very likely keep their own.
- **More than 9 samples** are 9 keys.
- **Instances that turn by an angular velocity** get their keys from how far they turn, as every
  transform does; the count of samples adds to those only where it asks for more.
- **Lights and volumes** do not blur, with or without a blur scale.
- **OptiX and Metal** have the change from the scene observer they share with the CPU. Neither was
  run with it.

### 3.6 New in 26.x

**Particle fields (1).** `UsdVolParticleField` and `ParticleField3DGaussianSplat` (26.03), the
Hydra prim type `particleField` with `HdParticleFieldSchema` (26.11), and the `usdSpz` file format
for `.spz` files.

- **First step, S:** register `HdsiParticleFieldConversionSceneIndex`, which turns a field into
  `points`. Splats then show as spheres: enough to see where they are and to frame a shot.
- **Real splats, L:** ellipsoids traced in order along the ray with their opacity and spherical
  harmonics. OpenUSD ships a reference renderer, `extras/imaging/examples/hdParticleField`, and the
  schema's `sortingModeHint` has `rayHitDistance` for ray tracers. A project of its own; decide after
  the first step whether anybody wants it.

**Semantic labels (2).** `SemanticsLabelsAPI` puts labels of a taxonomy on prims, inherited down the
hierarchy. They would make a Cryptomatte layer by label, beside object, material and asset.

UsdImaging has no adapter for it, and a render delegate cannot see the stage. The way in is an
adapter of our own (`UsdImagingAPISchemaAdapter`) that adds the labels to the prim's data source.
Worth it only if usdcc wants mattes by label.

**Level of detail.** `usdLod` (26.08) has the schemas. The changelog says "Support for LOD must be
implemented in the renderer. Hydra support is under development", and 26.11 has no adapter. Wait for
Hydra to carry it.

### 3.7 Hydra 2 housekeeping (3)

ARCHITECTURE.md §4.3 planned these; none is in the code:

- **Settings through the create args:** `HdRendererPlugin::GetSceneIndexCreateArgs()` with
  `GetRenderSettingsDescriptors()`, so that an application can list our settings without a render
  delegate.
- **Prim ids from the scene index:** `HdPrimIdSchema`, filled by `HdsiPrimIdSceneIndex`. We ask the
  render index (`renderIndex->GetRprim(path)->GetPrimId()`), which works as long as there is one.
- **`dropCaches`:** the system message after a scene was populated. A place to free what was only
  needed to build.

Nothing breaks today. All three are needed the day the render index goes.

---

## 4. Phases

Each phase can be merged alone. Every item gets its probe as a test before the fix.

**Phase 0: the probes become a test.** `tests/scenes/coverage/` with one small stage per feature and
`usd_coverage_test`, which renders each on the CPU and checks patches of the image: a colour, a
brightness ratio, something being there. Gaps not closed yet are listed as expected failures, so the
test says at any time what is covered. Skinning and subsets keep their own tests; their probes go in
as two more that pass.
*Done when* the test runs in CI on all five platforms and fails exactly on the open gaps.

**Phase 1: nothing missing, nothing misplaced.** Done: display colours and opacities, instanced
lights, tet meshes, NURBS and the normals of skinned meshes. Not measured: whether Kitchen Set is
as fast as before.

**Phase 2: UsdLux and the camera.** Done: the camera's exposure, textured rect lights and the colour
spaces of lights and of primvars of colours. Their tests (`exposure_test`, `light_test`,
`display_color_test`) pass on OptiX too, on an RTX 4090. Done after that, and on the CPU only so
far: a light's shadow controls, the formats of a dome's image, the pole axis of `DomeLight_1`,
`MotionAPI`'s blur scale, and point and line lights by `treatAsPoint` and `treatAsLine`. Nothing of
this phase is left.

*Done when* the light probes agree with hdEmbree's UsdLux reference (`enableLighting`) where it has
the feature, and with the formulas of the UsdLux documentation where it has not. Which way round a
rect light's texture is was taken from RenderMan, which hdEmbree does not agree with.

**Phase 3: new in 26.x.** Done, and on the CPU only so far: back plates behind the image.

| Item | Gap | Size |
|---|---|---|
| Particle fields as points | 1 | S |
| Create args, prim ids, `dropCaches` | 3 | S |
| Semantic labels as a Cryptomatte layer | 2 | M, if wanted |

**Later, each a project of its own:** refitting the deforming meshes that are not cut by size; skinning on the GPU by deferred
skinning; traced Gaussian splats; a material index per triangle and primvars on subsets; level of
detail once Hydra has it. And what ARCHITECTURE.md §9 lists as not built: motion vectors as an AOV
and deep output, which is why a `deepRaster` product is written flat.

---

## 5. What needs usdcc

- **Phase 1: nothing.** Everything arrives through the scene index.
- **Normals of skinned meshes.** usdcc has to set `USDSKELIMAGING_ENABLE_NORMAL_COMPUTATIONS=1` in
  its own environment as it starts, before it makes a viewport (§3.1). Storm then skins normals
  too. Without it skinned polygon meshes shade flat in usdcc, as they do in Storm today.
- **The camera prim.** Exposure and back plates need Hydra to have the camera prim, not matrices
  alone. Final Render gives it. The viewport does so with the `viewport-lens` branch, which
  ARCHITECTURE.md §4.8 names as not merged.
- **Settings.** `ucr:exposureCompensation` and `ucr:backPlates` are there, and in the settings' groups
  under Camera.
- **Generative procedurals.** Since 25.11 the application has to resolve them
  (`HDGP_INCLUDE_DEFAULT_RESOLVER=1` gives OpenUSD's own resolver). Not verified whether usdcc does.
- **OpenExec** is off in UsdImaging since 26.11 unless
  `USDIMAGINGGL_ENGINE_ENABLE_EXEC_SCENE_INDEX=1`. Computed transforms then reach every renderer the
  same way; nothing for us to do.
- **Two things OpenUSD offers the host, not us:** `HdsiMaterialOverrideResolvingSceneIndex`
  (parameter overrides by material or by prim, 25.11 and 26.03) for look development without editing
  the stage, and `UsdProfiles` (26.08) to say what a stage needs of its consumer.

## 6. Left out, and why

- **Light filters.** `LightFilter` has no behaviour of its own, and `PluginLightFilter` is each
  renderer's own.
- **`GeometryLight`** is deprecated for `MeshLightAPI`. **`PluginLight`** is each renderer's own.
  **`VolumeLightAPI`** waits for glowing volumes sampled as lights (ARCHITECTURE.md §14, M6).
- **`Field3DAsset`.** The install reads OpenVDB only.
- **`HermiteCurves`**, until UsdImaging delivers them.
- **`CoordSysAPI`.** MaterialX's `object`, `world` and `model` spaces are covered; named coordinate
  systems for projections are rare outside RenderMan stages.
- **UsdPhysics, UsdMedia, UsdUI**: nothing to render.

## 7. To verify before starting

1. What a `DomeLight_1` with `poleAxis` looks like in its data source (§3.2).
2. Answered: a light's parameters carry a colour space in its network, not in its light data
   source (§3.4).
3. Our UsdPreviewSurface opacity against the specification as revised in 26.05 and 26.08 (`opacity`,
   `opacityMode`, "presence"). MaterialX 1.39.5 changed its own definition for the same reason.
4. OpenPBR 1.1.1 in MaterialX 1.39.5 against the BSDF we ship: metal edge tint without
   `specular_weight`, and `geometry_thin_walled`.
5. Our scene index plugins against the rule of 26.05 that data sources hold scene indices by weak
   pointer only.

---

## Sources

- OpenUSD changelog at tag v26.11.1, sections 25.05 to 26.11.1:
  https://github.com/PixarAnimationStudios/OpenUSD/blob/v26.11.1/CHANGELOG.md
- Headers of the 26.11.1 install: `imaging/hd/{tokens,light,camera,geomSubsetSchema,backPlateSchema,
  particleFieldSchema,primIdSchema,skinningSettings}.h`, `imaging/hdsi/*`,
  `usdImaging/usdSkelImaging/pointsResolvingSceneIndex.h`, and the `plugInfo.json` of usdImaging,
  hdSt and hdEmbree for what they register.
- The schema registry of the install, for the list of schemas (`Usd.SchemaRegistry`).
- Back plate proposal:
  https://github.com/PixarAnimationStudios/OpenUSD-proposals/tree/main/proposals/back-plates
