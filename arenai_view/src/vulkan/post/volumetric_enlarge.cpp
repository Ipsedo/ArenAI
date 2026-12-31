#include "./volumetric_enlarge.h"

namespace arenai::view {

    VolumetricEnlargeEffect::VolumetricEnlargeEffect(
        const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors,
        const int width, const int height)
        : VulkanPostEffect(
              device, descriptors, "volumetric_enlarge_fs.glsl", 2, sizeof(glm::vec4),
              {{.format = VK_FORMAT_R16_SFLOAT, .size_divisor = 1}}, width, height) {}

    void VolumetricEnlargeEffect::render(FrameContext &context) {
        run_pass(
            context, 0, {context.textures.at(PostTexture::volumetric_raw), context.depth},
            &context.proj_info);

        context.textures[PostTexture::volumetric] = target(0);
    }

}// namespace arenai::view
