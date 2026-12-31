#include "./bloom_enlarge.h"

namespace arenai::view {

    BloomEnlargeEffect::BloomEnlargeEffect(
        const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors,
        const int width, const int height)
        : VulkanPostEffect(
              device, descriptors, "bloom_enlarge_fs.glsl", 2, 0,
              {{.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 2},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 4},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 8},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 16},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 32}},
              width, height) {}

    void BloomEnlargeEffect::render(FrameContext &context) {
        const auto &levels = context.bloom_levels;

        const Target *coarse = levels.back();
        for (size_t level = levels.size() - 1; level-- > 0;) {
            run_pass(context, level, {coarse, levels[level]}, nullptr);
            coarse = target(level);
        }

        context.textures[PostTexture::bloom] = coarse;
    }

}// namespace arenai::view
