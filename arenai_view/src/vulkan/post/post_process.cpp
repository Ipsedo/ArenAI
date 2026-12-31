#include "./post_process.h"

#include <cmath>
#include <utility>

#include "./ao_blur.h"
#include "./bloom_enlarge.h"
#include "./bloom_reduce.h"
#include "./composite.h"
#include "./ssao.h"
#include "./volumetric_enlarge.h"
#include "./volumetric_light.h"

namespace arenai::view {

    std::vector<std::shared_ptr<VulkanPostEffect>> make_default_post_processing_effects(
        const std::shared_ptr<VulkanDevice> &device, DescriptorAllocator *descriptors,
        const int width, const int height, const PostProcessSettings &settings) {
        std::vector<std::shared_ptr<VulkanPostEffect>> effects;
        if (settings.ambient_occlusion) {
            effects.push_back(std::make_shared<SsaoEffect>(device, descriptors, width, height));
            effects.push_back(std::make_shared<AoBlurEffect>(device, descriptors, width, height));
        }
        if (settings.bloom) {
            effects.push_back(
                std::make_shared<BloomReduceEffect>(device, descriptors, width, height));
            effects.push_back(
                std::make_shared<BloomEnlargeEffect>(device, descriptors, width, height));
        }
        if (settings.sun_rays) {
            effects.push_back(
                std::make_shared<VolumetricLightEffect>(device, descriptors, width, height));
            effects.push_back(
                std::make_shared<VolumetricEnlargeEffect>(device, descriptors, width, height));
        }
        effects.push_back(
            std::make_shared<CompositeEffect>(
                device, descriptors, width, height, std::exp2(-0.5f * settings.brightness)));
        return effects;
    }

    VulkanPostProcess::VulkanPostProcess(
        std::shared_ptr<VulkanDevice> device, DescriptorAllocator *descriptors, const int width,
        const int height, std::vector<std::shared_ptr<VulkanPostEffect>> ordered_effects,
        const SceneFormat &format)
        : device_(std::move(device)), descriptors_(descriptors), width_(width), height_(height),
          frame_(0), format_(format), ordered_effects_(std::move(ordered_effects)),
          neutral_white_(
              std::make_unique<Target>(
                  device_, 1, 1, VK_FORMAT_R8G8B8A8_UNORM,
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  VK_IMAGE_ASPECT_COLOR_BIT)),
          neutral_black_(
              std::make_unique<Target>(
                  device_, 1, 1, VK_FORMAT_R8G8B8A8_UNORM,
                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                  VK_IMAGE_ASPECT_COLOR_BIT)),
          neutral_cleared_(false) {
        create_scene_targets();
    }

    void VulkanPostProcess::clear_neutral_targets(const VkCommandBuffer &cmd) {
        if (neutral_cleared_) return;

        const VkImageSubresourceRange range{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1};
        const auto clear = [&](const Target &target, const float value) {
            record_image_barrier(
                cmd, target.image(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            const VkClearColorValue color{{value, value, value, 1.f}};
            vkCmdClearColorImage(
                cmd, target.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
            record_image_barrier(
                cmd, target.image(), VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        };
        clear(*neutral_white_, 1.f);
        clear(*neutral_black_, 0.f);
        neutral_cleared_ = true;
    }

    void VulkanPostProcess::provide_missing_inputs() {
        context_.textures.try_emplace(PostTexture::ao, neutral_white_.get());
        context_.textures.try_emplace(PostTexture::bloom, neutral_black_.get());
        context_.textures.try_emplace(PostTexture::volumetric, neutral_black_.get());
    }

    void VulkanPostProcess::create_scene_targets() {

        resolve_color_ = std::make_unique<Target>(
            device_, width_, height_, format_.color,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);

        resolve_depth_ = std::make_unique<Target>(
            device_, width_, height_, format_.depth,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT);

        if (format_.samples != VK_SAMPLE_COUNT_1_BIT) {
            msaa_color_ = std::make_unique<Target>(
                device_, width_, height_, format_.color, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, format_.samples);
            msaa_depth_ = std::make_unique<Target>(
                device_, width_, height_, format_.depth,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
                format_.samples);
        } else {
            msaa_color_.reset();
            msaa_depth_.reset();
        }
    }

    void VulkanPostProcess::resize(const int new_width, const int new_height) {
        if (new_width == width_ && new_height == height_) return;

        width_ = new_width;
        height_ = new_height;

        device_->wait_idle();
        create_scene_targets();

        for (const auto &effect: ordered_effects_) effect->resize(width_, height_);
    }

    void VulkanPostProcess::begin_scene_pass(const VkCommandBuffer &cmd) const {
        const bool msaa = format_.samples != VK_SAMPLE_COUNT_1_BIT;
        const Target &color = msaa ? *msaa_color_ : *resolve_color_;
        const Target &depth = msaa ? *msaa_depth_ : *resolve_depth_;

        record_image_barrier(
            cmd, color.image(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);

        record_image_barrier(
            cmd, depth.image(), VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);

        if (msaa) {
            record_image_barrier(
                cmd, resolve_color_->image(), VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);

            record_image_barrier(
                cmd, resolve_depth_->image(), VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 0,
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT
                    | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
        }

        VkRenderingAttachmentInfo color_attachment{};
        color_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color_attachment.imageView = color.view();
        color_attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color_attachment.storeOp =
            msaa ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;

        color_attachment.clearValue.color = {{1.f, 0.f, 0.f, 0.f}};
        if (msaa) {
            color_attachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
            color_attachment.resolveImageView = resolve_color_->view();
            color_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }

        VkRenderingAttachmentInfo depth_attachment{};
        depth_attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depth_attachment.imageView = depth.view();
        depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_attachment.storeOp =
            msaa ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        depth_attachment.clearValue.depthStencil = {.depth = 1.f, .stencil = 0};

        if (msaa) {
            depth_attachment.resolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
            depth_attachment.resolveImageView = resolve_depth_->view();
            depth_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        }

        VkRenderingInfo rendering_info{};
        rendering_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rendering_info.renderArea = {
            .offset = {.x = 0, .y = 0},
            .extent = {
                .width = static_cast<uint32_t>(width_), .height = static_cast<uint32_t>(height_)}};
        rendering_info.layerCount = 1;
        rendering_info.colorAttachmentCount = 1;
        rendering_info.pColorAttachments = &color_attachment;
        rendering_info.pDepthAttachment = &depth_attachment;

        vkCmdBeginRendering(cmd, &rendering_info);

        // negative height: the scene keeps the GL orientation conventions
        const VkViewport viewport{
            .x = 0.f,
            .y = static_cast<float>(height_),
            .width = static_cast<float>(width_),
            .height = -static_cast<float>(height_),
            .minDepth = 0.f,
            .maxDepth = 1.f};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        const VkRect2D scissor{
            .offset = {.x = 0, .y = 0},
            .extent = {
                .width = static_cast<uint32_t>(width_), .height = static_cast<uint32_t>(height_)}};
        vkCmdSetScissor(cmd, 0, 1, &scissor);
    }

    void VulkanPostProcess::run_effects(
        const VkCommandBuffer &cmd, const glm::mat4 &proj_matrix, const SceneLighting &lighting) {
        vkCmdEndRendering(cmd);

        record_image_barrier(
            cmd, resolve_color_->image(), VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        record_image_barrier(
            cmd, resolve_depth_->image(), VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

        frame_ = (frame_ + 1) % 1024;

        context_ = VulkanPostEffect::FrameContext{
            .cmd = cmd,
            .scene = resolve_color_.get(),
            .depth = resolve_depth_.get(),
            .screen_width = width_,
            .screen_height = height_,
            .proj_matrix = proj_matrix,
            .proj_info = glm::vec4(
                proj_matrix[0][0], proj_matrix[1][1], proj_matrix[2][2], proj_matrix[3][2]),
            .lighting = lighting,
            .frame = frame_,
            .textures = {},

            .bloom_levels = {},
            .output_format = VK_FORMAT_UNDEFINED,
            .output_samples = VK_SAMPLE_COUNT_1_BIT,
            .output_width = 0,
            .output_height = 0};

        clear_neutral_targets(cmd);
        // the farthest depth everywhere: nothing casts a shadow
        if (!context_.lighting.shadow_map) context_.lighting.shadow_map = neutral_white_.get();

        for (size_t i = 0; i + 1 < ordered_effects_.size(); i++)
            ordered_effects_[i]->render(context_);

        provide_missing_inputs();
    }

    void VulkanPostProcess::composite_within(
        const VkCommandBuffer &cmd, const VkFormat output_format, const int output_width,
        const int output_height, const VkSampleCountFlagBits output_samples) {
        context_.cmd = cmd;
        context_.output_format = output_format;
        context_.output_samples = output_samples;
        context_.output_width = output_width;
        context_.output_height = output_height;
        ordered_effects_.back()->render(context_);
    }

}// namespace arenai::view
