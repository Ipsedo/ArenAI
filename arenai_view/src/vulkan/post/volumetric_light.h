#ifndef ARENAI_VK_VOLUMETRIC_LIGHT_H
#define ARENAI_VK_VOLUMETRIC_LIGHT_H

#include "./effect.h"

namespace arenai::view {

    class VolumetricLightEffect final : public VulkanPostEffect {
    public:
        VolumetricLightEffect(
            const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors,
            int width, int height);

        void render(FrameContext &context) override;
    };

}// namespace arenai::view

#endif// ARENAI_VK_VOLUMETRIC_LIGHT_H
