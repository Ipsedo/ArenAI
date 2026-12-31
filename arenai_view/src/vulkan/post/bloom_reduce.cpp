#include "./bloom_reduce.h"

namespace arenai::view {

    constexpr size_t NB_LEVELS = 6;

    BloomReduceEffect::BloomReduceEffect(
        const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors,
        const int width, const int height)
        : VulkanPostEffect(
              device, descriptors, "bloom_reduce_fs.glsl", 1, sizeof(float),
              {{.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 2},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 4},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 8},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 16},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 32},
               {.format = VK_FORMAT_R16G16B16A16_SFLOAT, .size_divisor = 64}},
              width, height) {}

    void BloomReduceEffect::render(FrameContext &context) {
        const Target *source = context.scene;
        float threshold = GLOW_THRESHOLD;

        for (size_t level = 0; level < NB_LEVELS; level++) {
            run_pass(context, level, {source}, &threshold);

            source = target(level);
            threshold = 0.f;
            context.bloom_levels.push_back(source);
        }
    }

}// namespace arenai::view
