# MaterialX coverage plan

What it takes to render every MaterialX node a USD material can hold: which ones are missing or lose
something today, how each gets there, and in which order. Written 2026-12-30 against commit fd6489e and the
MaterialX 1.39.5 libraries of OpenUSD 26.11.

**Built:** all phases. Every nodedef of the libraries compiles. What the phases found is written with them below,
and `docs/ARCHITECTURE.md` §8 says how it works now.

**How the gaps were found**

- **Compiled:** every nodedef of `stdlib`, `pbrlib`, `bxdf`, `cmlib`, `nprlib` and `lights` through
  `MaterialCompiler`, by a throwaway probe. `material_tests` does this for nodes with value outputs only, and
  skips shaders, closures, matrices and strings by type. That is why it reports 100% (681 of 681).
- **Varied:** each input of each supported shader and closure, to see whether the compiled material changes.
  And each pair of BSDFs under `add`, `layer` and `mix`, to see whether both sides count.
- **Read:** the kernels, Adobe's OpenPBR, and MaterialX's GLSL for what the nodes mean.
- Nothing was rendered. **To verify** marks what none of these settled.

---

## 1. The gaps

### 1.1 Nodes that do not work: 41 nodedefs

| Group | Nodedefs | Count | Phase |
|---|---|---|---|
| Passing a shader on | `ND_dot_surfaceshader`, `_displacementshader`, `_volumeshader` | 3 | 1 |
| A value as a surface | `ND_convert_*_surfaceshader` | 8 | 1 |
| Mixing displacements and volumes | `ND_mix_displacementshader`, `ND_mix_volumeshader` | 2 | 1 |
| Strings and file names | `ND_constant_*`, `ND_dot_*` of `string` and `filename` | 4 | 1 |
| A BSDF over a medium | `ND_layer_vdf` | 1 | 1 |
| Lama: 11 BSDFs, 3 EDFs | `ND_lama_*` without `ND_lama_surface` | 14 | 1, exact after 2 and 3 |
| Mixing surfaces | `ND_mix_surfaceshader` | 1 | 2 |
| Lama's two-sided surface | `ND_lama_surface` | 1 | 2 |
| Directional emission | `ND_conical_edf`, `ND_measured_edf`, `ND_generalized_schlick_edf` | 3 | 4 |
| Strings from the geometry | `ND_geompropvalueuniform_*`, `ND_UsdPrimvarReader_*` of `string` and `filename` | 4 | 5 |

A surface with one of these loses its whole material: the prim gets its display colour on the default
surface, with a warning. A diffuse surface with a `conical_edf` loses its diffuse too.

Matrix nodes work with constant inputs only. With a varying one they fail in the same way (phase 5).

### 1.2 Nodes that lose something without a warning

| Node | What is lost | Phase |
|---|---|---|
| `add` of BSDFs | A conductor or subsurface in `in2`; a `generalized_schlick_bsdf` taken for metal; hair | 2 |
| `layer` | A top that is not sheen or a dielectric-like specular. MaterialX shows only the top where it is opaque, we show only the base | 2 |
| `mix` of BSDFs | Hair in `fg`; and what both sides have is blended input by input, which is not a mix of the two | 2 |
| `dielectric_bsdf`, `conductor_bsdf`, `generalized_schlick_bsdf` | `thinfilm_thickness`, `thinfilm_ior`, `retroreflective` | 3 |
| `conductor_bsdf` | The edge colour of `ior` and `extinction`: only the colour head-on is used | 3 |
| `generalized_schlick_bsdf` | `color90`, `exponent`; transmission with `scatter_mode="RT"` | 3 |
| `translucent_bsdf` | It is rough specular transmission, not diffuse | 3 |
| `multiply` of BSDFs | MaterialX clamps the factor to 0..1, we do not | 3 |
| `standard_surface` | `specular_rotation`, `coat_rotation`, `coat_affect_color`, `transmission_extra_roughness`: missing from MaterialX's own translation to OpenPBR, which we use | 3 |
| `sheen_bsdf` | `mode`: always Zeltner's, but the default is Conty and Kulla's | 6 |
| `oren_nayar_diffuse_bsdf`, `burley_diffuse_bsdf` | `energy_compensation`: always compensated, but the default is off. Burley's is taken for Oren-Nayar's | 6 |

### 1.3 Not gaps

- **`distribution`** has one value, `ggx`.
- **`occlusion`** of UsdPreviewSurface and glTF is for renderers that do not trace it.
- **Light shaders** (`light`, `point_light`, `directional_light`, `spot_light`, `dot` of them): a USD material
  has no terminal for them. USD's lights are UsdLux's.
- **`surfacematerial`, `volumematerial`** become USD's Material prim and its terminals before we see them.
- **`osl_set_ci`** is internal to MaterialX's OSL generator.

These go on a list in the test, each with its reason, so that "all nodes" means all but those.

---

## 2. The design

### 2.1 Why one set of slots is not enough

A material is the inputs of one OpenPBR surface (67 slots). `surfaceClosure` squeezes a tree of BSDFs into it,
and what has no place is dropped. Two arbitrary surfaces have no place in one: a mix of red metal and blue
glass is not a surface halfway between them.

Blending the inputs instead would be cheap, and wrong for all but a few cases (§2.3).

### 2.2 Composites

**MaterialX's closures are sums.** `mix`, `add` and `multiply` scale and add responses, and `layer` is the top
plus what it lets through of the base. So any tree can be written as a sum of simple stacks with weights:

- `mix(A, B, m)` is `m A + (1 - m) B`, and `add(A, B)` is `A + B`.
- `layer(mix(A, B, m), C)` is `mix(layer(A, C), layer(B, C), m)`, and the same for a mix as the base.
- An `add` of lobes with constant or varying weights is a `mix` of them times the sum of the weights, so the
  rule above holds for it as a base too.

A stack is what one OpenPBR surface or one hair BSDF can hold. The compiler brings a network into this form and
emits a **composite**: an entry of the material table with children.

| Part | What it is |
|---|---|
| Composite entry | `UcrMaterialGpu` with a new flag, `UCR_MATERIAL_COMPOSITE` (bits 13 to 15 are free). Its slots hold the children's weights, the opacity of the whole, the index of the first child and their number |
| Its program | Works out the weights and the opacity, by the interpreter there is |
| Children | Ordinary entries, one after the other: OpenPBR or hair, each with a program of its own |

**At a hit** the kernel runs the composite's program, picks one child with a probability proportional to its
weight, runs the child's program and shades as today. The path's throughput takes the sum of the weights, which
is 1 for a mix. This is right on average and costs noise.

**Why this way:**

- The closure code stays as it is: no new BSDF, and no second set of slots carried by a thread.
- Only the picked child's textures are read.
- What goes over the material table (`bsdfKinds`, the features, OptiX's program functions, cut-outs) sees the
  children as the ordinary materials they are.
- Nested mixes become one flat list, so a hit picks once.

**Rules the kernel needs:**

- **Opacity.** MaterialX mixes transparencies, so the whole is `sum(w * opacity)`. The composite's program writes
  it, which leaves shadow rays with one program as today. A path that stays picks by `w * opacity`.
- **Inside a medium** a path picks only among the children that let light through. Otherwise light in a mix of
  subsurface and diffuse is caught by the diffuse from within, and the mix is darker than its parts. With two
  different media in one mix the choice is an approximation: remembering the child costs path state, which is 2
  to 3% of a sample for 12 bytes on OptiX (docs/PERFORMANCE_PLAN.md, phase 6).
- **One call site.** The two programs run in a loop around one call of `ucr_material_inputs`. A second call would
  compile the interpreter in twice, and the kernels are sensitive to that (docs/ARCHITECTURE.md §8.1).
- **A scene feature**, `UCR_FEATURE_COMPOSITES`, so that scenes without composites do not have the code.
- **Emission.** The composite holds the sum where it is constant and nothing covers it. That is what
  `_BuildLightTree` reads, and it keeps one emitter for each triangle. Paths that hit it see the child's.
- **A random number of its own** for the pick. Those of a bounce in use are 0 to 6.

**Limit:** 8 children. A network with more merges the lightest ones where their weights are constant, else the
last ones, by blending inputs, and says so in a warning.

### 2.3 What still goes into one surface

Picking costs noise, so the compiler keeps one surface wherever OpenPBR has the same mix itself:

| Mix of | Goes into | Exact? |
|---|---|---|
| Two of the same kind that differ in colour or weight | The blended colour | Yes; nearly for rough diffuse, whose colour is not quite linear |
| Diffuse and subsurface | `subsurface_weight` | Yes, with the same normal and specular |
| Dielectric and conductor | `base_metalness` | Yes, with the same roughness and normal, and one colour for the metal and the diffuse: OpenPBR has one `base_color` and one `specular_color` for both |
| Opaque and transmitting | `transmission_weight` | Yes, with the same specular |
| Anything, by a mix that is constantly 0 or 1 | The one side | Yes |

All else is a composite. So a mix of two `standard_surface`s that differ in base colour stays as cheap as today.
A closure graph that mixes metal and plastic by a metalness does too if both have the same colour, which the
compiler sees when the metal's `ior` and `extinction` come from an `artistic_ior` with that colour. With two
colours it becomes a composite: noisier than now, and right where it was not.

### 2.4 Node graphs of closures

Every Lama node and every `convert` to a surface is a node graph in the libraries, and so are nodes a studio
defines itself. The compiler expands graphs for values only.

A pass before the translation replaces each shader or closure node that we do not know ourselves by the nodes
of its graph, as further nodes of `NetworkDesc`:

- An input connected to the interface takes the outer node's value or connection.
- One not authored takes the nodedef's default, and a `defaultgeomprop` becomes the node that reads it.
- It repeats until all nodes are known. The depth limit is there already.

`surfaceClosure`, `medium` and the rest then work on what they know, without a second way to read a node.

---

## 3. Phases

Size: S is a day or less, M a few days, L a week or more. Each phase is a pull request that can be merged by
itself, with its tests and with `docs/ARCHITECTURE.md` §8 brought up to date.

### Phase 0: the test that shows the gaps (S)

- `material_tests` compiles every nodedef, shaders, closures, matrices and strings included. It fails on one
  that is neither supported, nor on the list of known gaps, nor on that of §1.3. A known gap that works fails
  too, so the list only gets shorter.
- It varies every input of the shaders and closures and fails on one that changes nothing and is not listed.
- It puts every pair of BSDFs under `add`, `layer` and `mix` and fails where a side does not count.
- The compiler warns about whatever it drops. An unsupported EDF no longer costs a surface its BSDF.

**Done when** the lists in the test are §1.1 and §1.2, and no gap is silent.

### Phase 1: graphs, and nodes that pass things on (M)

Only the compiler changes. No kernel does.

- The pass of §2.4: Lama, `convert` to a surface, and nodes defined by a user's own graph.
- `dot` of shaders, strings and file names, and the `constant` strings: the node before, or the value.
- `mix` of displacements: a blend of the two offsets. A scalar one becomes a vector along the normal where the
  other is a vector.
- `mix` of volumes: their coefficients, as `mix` of VDFs has it.
- `layer_vdf`: the medium behind a transmitting BSDF, as `transmission_color`, `_scatter` and `_depth`. These
  are computed so that OpenPBR's volume has the absorption and scattering given, with a depth that keeps the
  colour above the 0.001 OpenPBR clamps it to. Behind an opaque BSDF it is nothing.

**Done when** the 32 nodedefs of phase 1 in §1.1 compile. Lama's are as good as the BSDFs under them until
phases 2 and 3.

### Phase 2: composites (L)

The one that changes how materials work. In this order:

1. **Kernel:** the flag, the feature, the pick and the rules of §2.2, on the CPU first, then Metal and OptiX.
   Tested with composites made by hand.
2. **Compiler:** `compile` returns a material and its children. A tree becomes a sum of stacks, and those become
   one surface where §2.3 allows.
3. **`mix_surfaceshader`:** its sides are any surfaces, translated as they are today.
4. **`add`, `mix`, `layer`** of BSDFs through the same form, hair included. The code that blends and drops goes.
5. **`LamaSurface`:** front and back are two children whose weights are 1 or 0 by the side that was hit. This
   needs an opcode for the side.
6. **Hydra:** children are in the table next to their composite. An edit in place works if their number stays
   the same. Otherwise the scene is built again, as it is when a material appears.

**To verify first:**

- **Noise in the viewport.** Interactive frames have one sample and denoise by the first hit's albedo, normal
  and roughness, which now depend on the pick. If that shows, the guides take the weighted mean, which runs
  every child's program at the first hit.
- **Reused light samples** (`kernel/integrator/reuse.h`) weigh a neighbour's sample by the surface here. That
  must be the picked child's in all steps of a frame.
- **`LamaSurface` from a `.mtlx` file:** `usdcat` on MaterialX's own example gives an empty stage. It may only
  reach us from USD files.

**Done when** §1.2 has no `add`, `layer` or `mix`, and the tests of §4 hold.

**Built.** What came up:

- A dielectric's `weight` is how much of it is there. OpenPBR's `specular_weight` scales the reflection at normal
  incidence alone and leaves grazing angles white, so a dielectric there in part over something is a coat, whose
  weight means the same, or two surfaces where it is tinted.
- OpenPBR's base sees its coat as the medium around it. The compiler gives the base an index against the coat,
  or a coat over plastic would hide the plastic's own reflection.
- Emitters were sampled as lights at full strength whatever their opacity, which was so before composites.

### Phase 3: the inputs OpenPBR has a place for (M)

- **Thin film** of the three microfacet BSDFs: `thin_film_*`, from nanometres to micrometres.
- **Conductor:** the reflectance at 82 degrees from `ior` and `extinction` too, as OpenPBR's edge colour.
- **`translucent_bsdf`:** thin-walled subsurface with `subsurface_scatter_anisotropy` 1, which OpenPBR makes a
  diffuse lobe that only transmits.
- **`generalized_schlick_bsdf`:** `RT` as reflection and transmission. `color90` and `exponent` as the closest
  OpenPBR has, exact in phase 6.
- **`retroreflective`:** the view direction mirrored about the normal, as MaterialX does it. A flag of the
  material, as it applies to all of a surface, so such a lobe is a child of its own.
- **`standard_surface`:** the two rotations turn the tangents, as glTF's does. `coat_affect_color` is the power
  of the base and subsurface colour that MaterialX's own graph has. `transmission_extra_roughness` needs a
  roughness for transmission alone, so it is a child of its own where it is not 0.
- **`multiply`** clamps.

**Done when** the list of ignored inputs holds only what phase 6 is for.

**Built.** What came up:

- A Schlick curve that is no dielectric's becomes OpenPBR's metal: exact at an exponent of 5 with any grey
  `color90`, and right at both ends but up to 0.07 off between them with another exponent.
- MaterialX turns the reflection of a retroreflective lobe around, and not what it transmits, so `RT` is two
  surfaces.
- What is seen through a lobe that got a surface of its own goes by the angle it is seen at.
- `transmission_extra_roughness`: the clear part has its reflection as a coat. Where the material has a coat,
  that place is taken, and it reflects as roughly as it transmits.
- Nine inputs of Lama nodes (`sssMode`, `topThickness`, ...) are not used by the graphs in MaterialX's own
  libraries, so there is nothing to do for them.

### Phase 4: directional emission (M)

- **`generalized_schlick_edf`** is the base times a Fresnel curve of the angle to the viewer, and
  **`conical_edf`** is a smooth step over it. Both are programs of opcodes there are. **To verify:** whether
  `conical_edf` means the whole angle of the cone or half of it. The libraries here define it for MDL only.
- **`measured_edf`** reads the profile by `core/ies.h`, baked into a texture the program looks up.
- **As lights:** emission written by a program is found only by the paths that hit it, which is noisy for small
  bright emitters. The table of emitters gets a cone or a Fresnel curve, so that those with a constant colour
  are sampled. This part can wait, and is worth it only if scenes need it.

**Done when** the three nodedefs compile, and an emitting quad has the brightness by angle that is computed by
hand.

**Built**, but for the last point: emission by angle is found by the paths that hit it, not sampled. What came up:

- `conical_edf` means whole cones: MDL, the one implementation there is, gives the angle to `spot_edf` as its
  spread. Its default (60 inside, 0 outside) is a cone with a hard edge 30 degrees from the normal.
- `measured_edf` sends out as much light as a `uniform_edf` of its colour, spread by the profile, as MDL has it.

### Phase 5: matrices that vary, and strings of the geometry (M)

- **Matrices:** the compiler keeps a varying one as its columns, and does `add`, `multiply`, `transpose`,
  `invertmatrix`, `determinant` and `transformmatrix` with the opcodes there are. An inverse of a 4x4 is some
  hundred instructions, which is what such a material costs.
- **Strings and file names from a primvar** differ by prim, not by point. The compiler asks the scene for the
  value, and the material is compiled once for each value its prims have. Mesh lights have their materials by
  such keys already (`LightKey`).

**Done when** both groups are off the list.

**Built.** What came up:

- All 49 nodedefs of matrices work with columns, those that compare and `switch` too. The inverse is by cross
  products, which is some 80 instructions for a 4x4 one. `material_tests` holds each to what constant matrices
  give.
- A material is compiled once for each set of values its prims have, displacements and volumes too. An edit of
  such a material reads the scene again, where another one's is patched. `tests/primvar_string_test.cpp` has
  pictures, displacements and edits.
- Primvars of an instancer's instances are not asked for strings, only those of the prim.

### Phase 6: MaterialX's own lobes (decided: no new lobes)

After phase 5 every node renders. What is left are formulas that OpenPBR does not have:

- Conty and Kulla's sheen, which is the default of `sheen_bsdf`
- Burley's diffuse, and Oren-Nayar without compensation
- Schlick's curve with any `color90` and `exponent`

They would be a third kind of closure beside OpenPBR and hair: one lobe with these formulas, as a child of a
composite. That is new code to evaluate and sample, on three backends, behind a feature.

**Measured** (white of 0.8, light from everywhere, over the angles it is seen at), as they were:

| Lobe | Roughness | Off, of its light | What was seen |
|---|---|---|---|
| Conty-Kulla sheen | 0.1 / 0.3 / 0.6 / 1 | 98 / 83 / 41 / 70% | At 0.1 there was none. At 1 there was twice as much |
| Oren-Nayar, not compensated | 0.3 / 0.6 / 1 | 8 / 23 / 44% | Too bright |
| Burley | 0 / 0.3 / 1 | 13 / 11 / 30% | Too dark at low angles where rough |

The sheen was visibly wrong, but not for want of a formula: Zeltner's sheen, which is OpenPBR's fuzz, has the
reflectance of Conty and Kulla's at another roughness and weight.

**Decided:** no lobe in the kernels. The compiler gives OpenPBR's lobes the parameters with which they reflect as
much light.

- **Sheen** (`charlieToFuzz`): a line in the logarithm of the roughness, and one for the weight. From a roughness
  of 0.3 on, the reflectance is within 0.025 at angles up to 73 degrees. Below 0.2 it is too weak at the very
  edge and too strong in the middle: the weight stops at 1, or a surface would make light.
- **Diffuse** (`diffuseColor`): the colour that gives the same light over all angles, within 0.01.
- **Below a sheen** (`underFuzz`): OpenPBR's fuzz takes its share of the base's light on its way in too, a fifth of
  it for the default sheen. The colour below makes up for that. It cannot for a metal that reflects nearly all
  there is, which stays up to 0.17 darker.
- **glTF's sheen** takes the same way, with its roughness squared as in its graph.
- `closure_sum_test` holds all of this to MaterialX's formulas.

**What stays different** is how the reflected light is spread over directions. Under one small light the sheen is
off by 37% of its own light at a roughness of 0.3 (it was 83%) and by 17% at 1. Oren-Nayar at a roughness of 1 is
off by 21%, Burley by 11 to 31%, as it was. A lobe of its own would remove that. It would cost a second surface at
each hit, and its noise, for every cloth. Schlick's curve is fitted at both ends and at 82 degrees (phase 3).

### Order

0 comes first. 1 comes before 2, which has its graphs to test with. 3 needs 2 for the inputs that become
children. 4 and 5 need only 1 and can be done beside 2. **`mix_surfaceshader` works after phase 2.**

If it has to work sooner, steps 1 to 3 of phase 2 can come right after phase 0: they need nothing of phase 1.

---

## 4. Tests

| Test | What it shows | Phase |
|---|---|---|
| Coverage, inputs, pairs in `material_tests` | Nothing is missing or silent | 0 |
| **Linearity:** the image of `mix(A, B, m)` of a convex object is the mix of the images of A and B; the same for `add` | Composites are right. It needs no reference renderer and holds for any pair but two with different media, metal, glass, hair and subsurface among them | 2 |
| White furnace of composites, with opacity and with media | No energy lost or made | 2 |
| Each merge of §2.3 against the same mix as a composite | The merges are exact | 2 |
| Emission and opacity of mixes, hit by paths and sampled as lights | Same mean both ways | 2 |
| **Against MaterialX:** single lobes and stacks for given directions, by the MSL that MaterialX generates, on the harness of `material_testsuite_test` | How far each lobe is, by number. Not equal: OpenPBR's layers are another model. The limits are set from what is measured | 3 |
| MaterialX's `TestSuite/pbrlib`, Lama included, all compiled | Real networks work | 1 to 4 |
| CPU, Metal and OptiX | `parity_test` gets a scene of composites | 2 |

`shader_ops.mtlx` of that suite is the case that started this: two surfaces mixed, with opacity and with
emission. Its materials sit in a node graph, where USD finds no Material, so our copy is a USD file:
`tests/scenes/m6_closures.usda`, which `parity_test` renders on every backend and against a golden image.

**Against MaterialX** the lobes are held to its formulas, written again in `closure_sum_test`, and not to the MSL
it generates.

## 5. What it costs

| | Scenes without composites | With them |
|---|---|---|
| A hit | Nothing: the code is not in their kernels | A pick and a second, short program |
| Memory | Nothing | 288 bytes for each child |
| Noise | None | That of picking. The merges of §2.3 keep it from the common cases |
| The kernel for every scene | The code is in it | The same |

**Measured** after phase 6 (Metal, M5 Pro, 1920 x 1080, best sample time, old and new builds in turn):

| Scene | Before | After |
|---|---|---|
| `room` | 13.21 ms | 13.23 ms |
| `materials` | 26.7 ms | 27.0 ms |
| `glass` | 48.6 ms | 48.1 ms |
| `patterns` | 34.8 ms | 33.9 ms |

- **Without composites** the images of six scenes of `tests/scenes` are the same bit for bit, and so are the
  times within the noise. A virtual machine was running beside them, so differences below 3% say nothing; `room`,
  which had 12 runs of each build, is the surest. `tools/bench/run.py` refuses a machine that busy and has yet to
  be run.
- **With them:** `m6_closures.usda` takes 16.5 ms, and 15.8 ms with one surface in the place of two on its three
  panels.
- **On OptiX** (RTX 4090) `composite_test` passes, and `parity_test` has the CPU's image of `m6_closures.usda`.
- **Not measured:** the noise that picking adds to the guides of the denoised viewport, and the times on OptiX.

## 6. What not to build

- **All children at each hit.** Less noise, but the work of every BSDF at every hit, and registers that Apple
  GPUs do not have.
- **MaterialX's generated shaders.** They evaluate for rasterisers, and have no sampling and no pdf
  (docs/ARCHITECTURE.md §8.1).
- **A general tree of closures in the kernel.** The sum of stacks says the same, and the compiler does the work
  once.
- **Changes to Adobe's OpenPBR.** It stays as it comes, so that `reference` means that.
