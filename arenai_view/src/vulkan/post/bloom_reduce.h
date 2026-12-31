#ifndef ARENAI_VK_BLOOM_REDUCE_H
#define ARENAI_VK_BLOOM_REDUCE_H

#include "./effect.h"

namespace arenai::view {

    class BloomReduceEffect final : public VulkanPostEffect {
    public:
        BloomReduceEffect(
            const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors,
            int width, int height);

        void render(FrameContext &context) override;

    private:
        // scene luminance above which a pixel glows
        static constexpr float GLOW_THRESHOLD = 1.f;
    };

}// namespace arenai::view

#endif// ARENAI_VK_BLOOM_REDUCE_H
