#ifndef ARENAI_VK_DIFFUSE_H
#define ARENAI_VK_DIFFUSE_H

#include <memory>

#include <glm/glm.hpp>

#include "../../core/buffer.h"
#include "../../core/vk.h"
#include "./mesh.h"
#include "./vulkan_drawable.h"

namespace arenai::view {

    // std140 layout of the Material block of the diffuse shaders
    struct DiffuseMaterial {
        glm::vec4 color;
        // light kept in a hatch band (1 = no hatching), hatch period in pixels
        glm::vec4 hatch;
    };

    class VulkanDiffuse final : public VulkanDrawable {
    public:
        VulkanDiffuse(std::shared_ptr<const VulkanMesh> mesh, const DiffuseMaterial &material);

        void draw(
            glm::mat4 mvp_matrix, glm::mat4 mv_matrix, glm::vec3 light_pos_from_camera,
            glm::vec3 camera_pos) override;

    private:
        void ensure_material();

        std::shared_ptr<const VulkanMesh> mesh_;
        DiffuseMaterial material_data_;

        std::unique_ptr<HostVisibleBuffer> material_;
        VkDescriptorSet material_set_ = VK_NULL_HANDLE;
    };

}// namespace arenai::view

#endif// ARENAI_VK_DIFFUSE_H
