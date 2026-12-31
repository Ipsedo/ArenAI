#include "./pbr.h"

#include <cstring>
#include <utility>

#include "../../core/descriptors.h"

using namespace arenai;

namespace arenai::view {

    namespace {
        struct ScenePush {
            glm::mat4 mvp_matrix;
            glm::mat4 mv_matrix;
        };

        // std140 layout of the Material block of the pbr shaders
        struct MaterialBlock {
            glm::vec4 color;
            // metalness, roughness
            glm::vec4 surface;
        };
    }// namespace

    VulkanPbr::VulkanPbr(std::shared_ptr<const VulkanMesh> mesh, const PbrMaterial &material)
        : mesh_(std::move(mesh)), surface_(material) {}

    void VulkanPbr::ensure_material() {
        if (material_) return;

        material_ = std::make_unique<HostVisibleBuffer>(
            context_->device(), sizeof(MaterialBlock), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        const MaterialBlock block{
            .color = surface_.color,
            .surface = glm::vec4(surface_.metalness, surface_.roughness, 0.f, 0.f)};
        std::memcpy(material_->data(), &block, sizeof(MaterialBlock));
        material_->flush();

        material_set_ = context_->descriptors().allocate(context_->pipelines().material_layout());
        write_buffer_descriptor(
            context_->device()->handle(), material_set_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            material_->handle(), 0, sizeof(MaterialBlock));
    }

    void VulkanPbr::record_draw(
        const ScenePipeline &pipeline, const VkDescriptorSet frame_set,
        const std::span<const uint32_t> dynamic_offsets, const glm::mat4 &mvp_matrix,
        const glm::mat4 &mv_matrix) {
        ensure_material();
        const auto &frame = context_->scene_frame();

        const VkDescriptorSet sets[2] = {frame_set, material_set_};
        pipeline.bind(frame.cmd, sets, dynamic_offsets);

        const ScenePush push{.mvp_matrix = mvp_matrix, .mv_matrix = mv_matrix};
        pipeline.push(frame.cmd, std::as_bytes(std::span(&push, 1)));

        mesh_->record_draw(frame.cmd);
    }

    void
    VulkanPbr::draw(const glm::mat4 mvp_matrix, const glm::mat4 mv_matrix, glm::vec3, glm::vec3) {
        record_draw(
            context_->pipelines().pbr(), context_->scene_frame().set0_plain, {}, mvp_matrix,
            mv_matrix);
    }

    void VulkanPbr::draw_depth(const glm::mat4 &light_mvp_matrix) {
        const auto &frame = context_->scene_frame();
        const auto &pipeline = context_->pipelines().depth();

        pipeline.bind(frame.cmd, {}, {});
        pipeline.push(frame.cmd, std::as_bytes(std::span(&light_mvp_matrix, 1)));

        mesh_->record_draw(frame.cmd);
    }

    void VulkanPbr::draw_with_shadow(
        const glm::mat4 mvp_matrix, const glm::mat4 mv_matrix, glm::vec3, glm::vec3, glm::vec4) {
        const auto &frame = context_->scene_frame();
        record_draw(
            context_->pipelines().pbr_shadowed(), frame.set0_shadow,
            std::span(&frame.shadow_dynamic_offset, 1), mvp_matrix, mv_matrix);
    }

}// namespace arenai::view
