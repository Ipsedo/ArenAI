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
| sun on the player's facets | the true sun, the one of the sky, shadows and volumetric light; `FrameGlobals.light_pos` stays as is for the agents (world position read as view space) | behaviour |
| shadowed variant of `VulkanDiffuse` | removed; `test_shadow` and `test_vk_offscreen` use the PBR drawable | shared surface |
| lighting handed to the effects | a `SceneLighting` value held by `VulkanRenderer` | shared surface |
| sun of the sky image | the player's sky shader raises the bright pixels near the light direction above 1 | behaviour |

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
called by `DesktopGameEnvironment` (shells, items, wrecks). `headless_windowed_backend.h` of the
desktop tests implements it too.

Validated signatures, `arenai_view/src/vulkan`:

```cpp
// scene/scene_pipelines.h, ScenePipelines: diffuse_shadowed() and diffuse_depth() removed;
// a floating-point SceneFormat::color selects the linear sky shader
const ScenePipeline &pbr() const;
const ScenePipeline &pbr_shadowed() const;
const ScenePipeline &depth() const;

// scene/drawables/pbr.h; VulkanDiffuse becomes a VulkanDrawable without draw_depth, draw_with_shadow
class VulkanPbr final : public VulkanShadowDrawable;
VulkanPbr(std::shared_ptr<const VulkanMesh> mesh, const PbrMaterial &material);

// scene/scene_lighting.h
struct SceneLighting {
    glm::vec3 sun_dir_view;     // unit, toward the sun
    glm::vec4 world_up;         // view space, camera height (w)
    glm::mat4 shadow_from_view; // view space -> map uv, depth
    const Target *shadow_map;   // nullptr: shadows off
};

// scene/renderers/renderer.h, VulkanRenderer, protected; replaces light_position()
const SceneLighting &lighting() const;

// post/post_process.h, VulkanPostProcess
void run_effects(
    const VkCommandBuffer &cmd, const glm::mat4 &proj_matrix, const SceneLighting &lighting);

// post/effect.h: FrameContext holds SceneLighting lighting, without sun_dir_view and scalars;
// PostScalar removed; PostTexture: god_rays replaced by volumetric_raw, volumetric

const Target &target() const; // VulkanShadowMap
const Target &map() const;    // ShadowPass
```

## Open

Nothing.

## Steps left

4. **← current. Bloom.** Replace `bloom_bright` and `bloom_blur` with `BloomReduceEffect` and
   `BloomEnlargeEffect`, exchanging `FrameContext::bloom_levels` (validated, shared surface): a chain of
   successive half-size reductions, then enlargements added back, in a floating-point format.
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

Each step is one commit and leaves the game playable.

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
