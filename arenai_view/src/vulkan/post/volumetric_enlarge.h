#ifndef ARENAI_VK_VOLUMETRIC_ENLARGE_H
#define ARENAI_VK_VOLUMETRIC_ENLARGE_H

#include "./effect.h"

namespace arenai::view {

    class VolumetricEnlargeEffect final : public VulkanPostEffect {
    public:
        VolumetricEnlargeEffect(
            const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors,
            int width, int height);

        void render(FrameContext &context) override;
    };

}// namespace arenai::view

#endif// ARENAI_VK_VOLUMETRIC_ENLARGE_H
