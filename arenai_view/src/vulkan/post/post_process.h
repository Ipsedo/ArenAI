#ifndef ARENAI_VK_POST_PROCESS_H
#define ARENAI_VK_POST_PROCESS_H

#include <memory>
#include <vector>

#include <glm/glm.hpp>

#include "../core/descriptors.h"
#include "../core/device.h"
#include "../core/render_target.h"
#include "../scene/scene_lighting.h"
#include "../scene/scene_pipelines.h"
#include "./effect.h"

namespace arenai::view {

    struct PostProcessSettings {
        bool ambient_occlusion = true;
        bool bloom = true;
        bool sun_rays = true;
        // in [-1, 1], 0 = neutral
        float brightness = 0.f;
    };

    class VulkanPostProcess {
    public:
        VulkanPostProcess(
            std::shared_ptr<VulkanDevice> device, DescriptorAllocator *descriptors, int width,
            int height, std::vector<std::shared_ptr<VulkanPostEffect>> ordered_effects,
            const SceneFormat &format);

        VulkanPostProcess(const VulkanPostProcess &) = delete;
        VulkanPostProcess &operator=(const VulkanPostProcess &) = delete;

        void resize(int new_width, int new_height);

        void begin_scene_pass(const VkCommandBuffer &cmd) const;

        void run_effects(
            const VkCommandBuffer &cmd, const glm::mat4 &proj_matrix,
            const SceneLighting &lighting);

        void composite_within(
            const VkCommandBuffer &cmd, VkFormat output_format, int output_width, int output_height,
            VkSampleCountFlagBits output_samples = VK_SAMPLE_COUNT_1_BIT);

        ~VulkanPostProcess() = default;

    private:
        void create_scene_targets();
        void clear_neutral_targets(const VkCommandBuffer &cmd);
        // stand-ins sampled by the composite for the effects left out
        void provide_missing_inputs();

        std::shared_ptr<VulkanDevice> device_;
        DescriptorAllocator *descriptors_;

        int width_;
        int height_;

        int frame_;

        SceneFormat format_;

        std::unique_ptr<Target> msaa_color_;
        std::unique_ptr<Target> msaa_depth_;
        std::unique_ptr<Target> resolve_color_;
        std::unique_ptr<Target> resolve_depth_;

        std::vector<std::shared_ptr<VulkanPostEffect>> ordered_effects_;

        std::unique_ptr<Target> neutral_white_;
        std::unique_ptr<Target> neutral_black_;
        bool neutral_cleared_;

        VulkanPostEffect::FrameContext context_{};
    };

    std::vector<std::shared_ptr<VulkanPostEffect>> make_default_post_processing_effects(
        const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors, int width,
        int height, const PostProcessSettings &settings = {});

}// namespace arenai::view

#endif// ARENAI_VK_POST_PROCESS_H
