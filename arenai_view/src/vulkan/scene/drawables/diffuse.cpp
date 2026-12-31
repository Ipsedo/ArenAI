#include "./diffuse.h"

#include <cstring>
#include <span>
#include <utility>

#include "../../core/descriptors.h"

using namespace arenai;

namespace arenai::view {

    namespace {
        struct ScenePush {
            glm::mat4 mvp_matrix;
            glm::mat4 mv_matrix;
        };
    }// namespace

    VulkanDiffuse::VulkanDiffuse(
        std::shared_ptr<const VulkanMesh> mesh, const DiffuseMaterial &material)
        : mesh_(std::move(mesh)), material_data_(material) {}

    void VulkanDiffuse::ensure_material() {
        if (material_) return;

        material_ = std::make_unique<HostVisibleBuffer>(
            context_->device(), sizeof(DiffuseMaterial), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        std::memcpy(material_->data(), &material_data_, sizeof(DiffuseMaterial));
        material_->flush();

        material_set_ = context_->descriptors().allocate(context_->pipelines().material_layout());
        write_buffer_descriptor(
            context_->device()->handle(), material_set_, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            material_->handle(), 0, sizeof(DiffuseMaterial));
    }

    void VulkanDiffuse::draw(
        const glm::mat4 mvp_matrix, const glm::mat4 mv_matrix, glm::vec3, glm::vec3) {
        ensure_material();
        const auto &frame = context_->scene_frame();
        const auto &pipeline = context_->pipelines().diffuse();

        const VkDescriptorSet sets[2] = {frame.set0_plain, material_set_};
        pipeline.bind(frame.cmd, sets, {});

        const ScenePush push{.mvp_matrix = mvp_matrix, .mv_matrix = mv_matrix};
        pipeline.push(frame.cmd, std::as_bytes(std::span(&push, 1)));

        mesh_->record_draw(frame.cmd);
    }

}// namespace arenai::view
