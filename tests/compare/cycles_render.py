# Blender: import a USD scene and render it with Cycles on Metal, unclamped and without denoising.
# Arguments after --: scene.usda out.exr samples width height
# blender -b --factory-startup --python cycles_render.py -- scene.usda out.exr 256 640 467
import bpy, sys, time
scene_path, out, samples, width, height = sys.argv[sys.argv.index("--") + 1:][:5]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=scene_path)
sc = bpy.context.scene
for o in sc.objects:
    if o.type == 'CAMERA':
        sc.camera = o
print("objects:", [(o.name, o.type, o.data.type if o.type == 'LIGHT' else '') for o in sc.objects])
# Lights are not seen by the camera in usdcc Render (UsdLux camera visibility is off unless asked).
for o in sc.objects:
    if o.type == 'LIGHT':
        o.visible_camera = False
sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'METAL'
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == 'METAL'
print("devices:", [(d.name, d.type, d.use) for d in prefs.devices])
c = sc.cycles
c.device = 'GPU'
c.samples = int(samples)
c.use_adaptive_sampling = False
c.use_denoising = False
c.max_bounces = c.diffuse_bounces = c.glossy_bounces = c.transmission_bounces = 8  # usdcc's default
c.sample_clamp_direct = c.sample_clamp_indirect = 0.0
c.use_light_tree = True
c.blur_glossy = 0.0  # no glossy filtering (biased)
c.light_sampling_threshold = 0.0
c.seed = 0
sc.render.filter_size = 1.0
world = bpy.data.worlds.new("Black"); world.use_nodes = True
world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
sc.world = world
cam = sc.camera.data
sc.render.resolution_x = int(width)
sc.render.resolution_y = int(height)
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = 'Standard'
sc.render.image_settings.file_format = 'OPEN_EXR'
sc.render.image_settings.color_depth = '32'
sc.render.filepath = out
t = time.time()
bpy.ops.render.render(write_still=True)
print(f"CYCLES_TIME {time.time() - t:.3f} s for {samples} samples at {sc.render.resolution_x}x{sc.render.resolution_y}")
