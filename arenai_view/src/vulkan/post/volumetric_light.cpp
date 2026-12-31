#include "./volumetric_light.h"

namespace arenai::view {

    namespace {
        struct VolumetricLightPush {
            glm::mat4 shadow_from_view;
            glm::vec4 proj_info;
            glm::vec4 world_up;
            glm::vec4 sun_dir_view;
        };
        static_assert(sizeof(VolumetricLightPush) <= 128);
    }// namespace

    VolumetricLightEffect::VolumetricLightEffect(
        const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors,
        const int width, const int height)
        : VulkanPostEffect(
              device, descriptors, "volumetric_light_fs.glsl", 2, sizeof(VolumetricLightPush),
              {{.format = VK_FORMAT_R16G16_SFLOAT, .size_divisor = 4}}, width, height) {}

    void VolumetricLightEffect::render(FrameContext &context) {
        const VolumetricLightPush push{
            .shadow_from_view = context.lighting.shadow_from_view,
            .proj_info = context.proj_info,
            .world_up = context.lighting.world_up,
            .sun_dir_view = glm::vec4(context.lighting.sun_dir_view, 0.f)};
        run_pass(context, 0, {context.depth, context.lighting.shadow_map}, &push);

        context.textures[PostTexture::volumetric_raw] = target(0);
    }

}// namespace arenai::view
