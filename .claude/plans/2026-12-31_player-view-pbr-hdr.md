# Plan — PBR materials and HDR lighting in the player's view

## Goal

In the player's view, each object has a metalness and a roughness on its flat, single-colour
facets; the scene is rendered in HDR and feeds a wide bloom, a 3D volumetric light cut by the cast
shadows, and a recalibrated grading. The agents' vision keeps the same pixels.

## Decided

| piece | the developer's answer | gate |
|---|---|---|
| material | metalness and roughness per object, flat facets, no image, no UV | behaviour |
| factory | new `make_pbr`; `make_diffuse` and `make_hatched` unchanged, used by the agents | shared surface |
| values | by nature: tanks and shells metallic, terrain and scenery matte; the colour stays random | behaviour |
| volumetric light | the 3D effect replaces the 2D sun rays, under the same menu switch (`sun_rays`) | behaviour |
| bloom | multi-scale halo replaces the current blur, under the same menu switch (`bloom`) | behaviour |
| grading | one palette, recalibrated for HDR, no menu setting | behaviour |
| budget | at most 2 ms more per frame, all effects on, developer's machine and resolution | behaviour |

Validated signature, `arenai_view/include/arenai_view/drawable.h`:

```cpp
struct PbrMaterial {
    glm::vec4 color;
    float metalness; // [0, 1]
    float roughness; // [0, 1]
};

virtual std::unique_ptr<AbstractDrawable>
make_pbr(const std::shared_ptr<AbstractMesh> &mesh, const PbrMaterial &material) = 0;
```

Implemented by `VulkanDrawableFactory` and the stub factory of `arenai_agent/probe/idle_duel.cpp`;
called by `DesktopGameEnvironment` (shells, items, wrecks).

## Open

| piece | gate | options | before step |
|---|---|---|---|
| shadowed variant of `VulkanDiffuse` (`draw_with_shadow`, `diffuse_shadowed` pipeline, `diffuse_shadow_*.glsl`), without a product caller once the player uses `make_pbr` | shared surface | remove it and move `test_shadow`, `test_vk_offscreen` to the PBR drawable (recommended); keep it | 3 |
| how the volumetric effect receives the shadow map, the light matrix and the inverse view (`VulkanPostEffect::FrameContext`, `VulkanPostProcess::run_effects`) | shared surface | exact signatures to draw with skill `design-gate` | 5 |
| the sun of the sky image, capped at 1 by its 8-bit PNG: it glows no more than a white cloud | behaviour | brighten the sky around the sun's direction; leave it, only the glints exceed 1 | 4 |

## Steps left

1. **← current. Reference.** Save screenshots of the player's view at fixed poses (sun in frame, sun
   behind, tank close, valley) and the GPU time per frame. No GPU timer exists in the code: use an
   external tool, or a timestamp query kept out of the product.
   Verified by: the same pose gives the same image twice, grain aside.
2. **HDR scene.** `player_renderer.cpp`: scene format `R16G16B16A16_SFLOAT`. The player's shaders
   write linear light; `post_fs.glsl` and `bloom_bright_fs.glsl` drop their `pow(2.2)` decoding.
   `cube_fs.glsl` and `diffuse_fs.glsl` are shared with the agents: the player's sky, and its
   objects when shadows are off, need their own linear output.
   Verified by: screenshots close to the reference, agent goldens unchanged.
3. **PBR material.** `drawable.h`, `drawable_factory`, a new drawable, its pipelines with and
   without shadows (the menu can turn them off), its shaders, `game_environment.cpp`.
   Facet normal from the screen derivatives, as today; GGX specular, Schlick Fresnel, Lambert
   diffuse in linear space. Metal reflects an analytic sky/ground gradient, or it would be black
   away from the glint. Keep: height fog, shadow filtering, cool/warm tint of the unlit facets.
   Verified by: tests below, screenshots.
4. **Bloom.** Replace `bloom_bright` and `bloom_blur` with a chain of successive half-size
   reductions, then enlargements added back, in a floating-point format.
   Verified by: tests below, screenshots.
5. **Volumetric light.** Replace `god_rays`. Half-resolution march along the view ray, shadow map
   read at each step, start offset per pixel to hide the banding, then a depth-aware enlargement.
   It adds only the sunlight scattered by the fog, with the fog density of the facet shader: the
   facet shader already applies the extinction. The shadow map covers 500 units around the camera:
   beyond, or with shadows off, the fog is lit uniformly.
   Verified by: tests below; the effect remains with the sun out of frame.
6. **Grading.** Recalibrate exposure, saturation, tints and bloom strength in `post_fs.glsl`; the
   brightness setting keeps 0 as neutral.
   Verified by: the developer, in game.
7. **Cleanup and docs.** Delete `normal_map_vs.glsl` and `normal_map_fs.glsl`, loaded by no code.
   `docs/ARCHITECTURE.md`: `make_pbr`, the player's HDR scene, the effects. One row in
   `docs/decisions.md`. Skill `final-check`.

Each of steps 2 to 6 is one commit and leaves the game playable.

## Tests

| evaluator | rule |
|---|---|
| goldens of `arenai_view`, `arenai_core`, `arenai_agent`, `arenai_desktop` (all agent vision) | pass without regeneration at every step; a difference is a bug, never a new golden |
| new test, PBR | same mesh and light: a low roughness gives a brighter glint than a high one; a metal's glint takes its colour, a matte object's stays white |
| new test, bloom | a pixel above 1 spreads light around it; a uniform scene below the threshold gives none |
| new test, volumetric | a fully shadowed ray receives less light than a lit one; the result is not zero with the sun behind the camera |
| `test_post_process` | passes in HDR, including the resize, and with each effect turned off |
| GPU time per frame against step 1, same poses, all effects on | ≤ 2 ms more; above, lower the resolution of the volumetric light first, then its number of steps |
| the developer playing | final verdict on the look: still low poly, tanks readable against the terrain |
