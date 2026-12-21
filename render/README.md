# render: Render Studio

Path-traced images of Part Studios and assemblies. Physically based materials (metals, plastics, glass; GGX
microfacet model), studio or sky lighting, sun with soft shadows, ground plane, filmic tone mapping.

```python
from render import Scene, RenderJob

scene = Scene.from_studio(result, {"plate": "anodized_blue", "pin": "chrome"})      # or Scene.from_assembly(asm)
scene.camera("iso", fov=32).environment("studio")
image = scene.render(1280, 960, samples=128)
image.save("plate.png")                       # image.png(transparent=True) for a cut-out

job = RenderJob(scene, width=1920, height=1080, samples=256).start()                # background render
job.status(); job.result.png(); job.cancel()                                         # progress, preview, stop
```

Materials are presets (`render.MATERIALS`: steel, aluminium, anodized colours, chrome, gold, brass, plastics, rubber,
glass, ...) or `{"color", "metallic", "roughness", "transmission", "ior", "emission"}`.

The tracer is pure numpy on the CPU: a 640 x 480 image at 48 samples takes minutes, not seconds. It is progressive
(one sample per pixel per pass), so a render service can stream previews. No textures, depth of field or denoiser yet.
