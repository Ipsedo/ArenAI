#include "./renderer.h"

#include <cmath>
#include <cstring>
#include <utility>

#include <glm/gtc/matrix_transform.hpp>

#include "../drawables/shadow_drawable.h"
#include "../drawables/vulkan_drawable.h"

using namespace arenai;

namespace arenai::view {

    constexpr glm::vec3 FOG_COLOR(0.53f, 0.57f, 0.65f);

    namespace {
        struct FrameGlobals {
            glm::vec4 light_pos;
            glm::vec4 world_up;
            glm::vec4 fog_color;
            glm::vec4 sun_dir_view;
        };
    }// namespace

    VulkanRenderer::VulkanRenderer(
        std::shared_ptr<VulkanDevice> device, std::shared_ptr<const ScenePipelines> pipelines,
        const glm::vec3 light_pos, std::shared_ptr<AbstractCamera> camera, const bool with_shadows,
        const ShadowSettings &shadow_settings)
        : device_(std::move(device)), pipelines_(std::move(pipelines)), light_pos_(light_pos),
          with_shadows_(with_shadows), retired_(FRAME_SLOTS), camera_(std::move(camera)),
          upload_pool_(device_->make_command_pool()),
          descriptors_(std::make_unique<DescriptorAllocator>(device_)) {
        if (with_shadows_)
            shadow_pass_ =
                std::make_unique<ShadowPass>(device_, light_pos_, FRAME_SLOTS, shadow_settings);
    }

    void VulkanRenderer::add_drawable(
        const std::string &name, std::unique_ptr<AbstractDrawable> drawable) {
        if (auto *vulkan_drawable = dynamic_cast<VulkanDrawable *>(drawable.get()))
            vulkan_drawable->attach(this);

        auto *shadow = dynamic_cast<VulkanShadowDrawable *>(drawable.get());
        drawables_.insert({name, DrawableEntry{.drawable = std::move(drawable), .shadow = shadow}});
    }

    void VulkanRenderer::remove_drawable(const std::string &name) {
        const auto entry = drawables_.find(name);
        if (entry == drawables_.end()) return;

        retired_.retire(std::move(entry->second.drawable));
        drawables_.erase(entry);
    }

    void VulkanRenderer::ensure_slot_resources(const int slot, const size_t draw_count) {
        auto &[globals, set0_plain, set0_shadow] = slots_[slot];

        if (!globals) {
            globals = std::make_unique<HostVisibleBuffer>(
                device_, sizeof(FrameGlobals), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
            set0_plain = descriptors_->allocate(pipelines_->frame_layout());
            write_buffer_descriptor(
                device_->handle(), set0_plain, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                globals->handle(), 0, sizeof(FrameGlobals));
        }

        if (!with_shadows_) return;

        if (shadow_pass_->ensure_ring(slot, draw_count)) {
            if (set0_shadow == VK_NULL_HANDLE) {
                set0_shadow = descriptors_->allocate(pipelines_->shadowed_frame_layout());

                write_buffer_descriptor(
                    device_->handle(), set0_shadow, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    globals->handle(), 0, sizeof(FrameGlobals));
                write_image_descriptor(
                    device_->handle(), set0_shadow, 2, shadow_pass_->sampler(),
                    shadow_pass_->view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }

            write_buffer_descriptor(
                device_->handle(), set0_shadow, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                shadow_pass_->ring(slot).handle(), 0, sizeof(glm::mat4));
        }
    }

    void
    VulkanRenderer::draw(const std::vector<std::tuple<std::string, glm::mat4>> &model_matrices) {
        const auto [cmd, slot] = on_begin_frame();
        // minimized window: the whole frame is skipped
        if (cmd == VK_NULL_HANDLE) return;
        frame_.cmd = cmd;
        frame_.slot = slot;
        retired_.tick();

        if (with_shadows_) shadow_pass_->ensure_ready();

        ensure_slot_resources(slot, model_matrices.size());
        frame_.set0_plain = slots_[slot].set0_plain;
        frame_.set0_shadow = slots_[slot].set0_shadow;

        glm::mat4 light_vp_matrix(1.f);
        bool shadow_pass_done = false;

        if (with_shadows_) {
            light_vp_matrix = shadow_pass_->light_view_projection(camera_->pos());

            shadow_pass_->begin_depth_pass(cmd);
            for (const auto &[name, m_matrix]: model_matrices)
                if (auto *shadow_drawable = drawables_.at(name).shadow)
                    shadow_drawable->draw_depth(light_vp_matrix * m_matrix);
            shadow_pass_->end_depth_pass(cmd);

            shadow_pass_done = true;
        }

        // on_draw
        const auto camera_pos = camera_->pos();
        const glm::mat4 view_matrix = glm::lookAt(camera_pos, camera_->look(), camera_->up());

        const glm::mat4 proj_matrix = glm::perspectiveRH_ZO(
            camera_->fov(), static_cast<float>(get_width()) / static_cast<float>(get_height()), 1.f,
            10000.f * std::sqrt(3.f));
        last_view_proj_matrix_ = proj_matrix * view_matrix;

        const glm::mat4 biased_light_vp_matrix = ShadowPass::biased(light_vp_matrix);

        lighting_ = SceneLighting{
            .sun_dir_view = glm::mat3(view_matrix) * glm::normalize(light_pos_),
            .world_up = glm::vec4(glm::mat3(view_matrix) * glm::vec3(0.f, 1.f, 0.f), camera_pos.y),
            .shadow_from_view = biased_light_vp_matrix * glm::inverse(view_matrix),
            .shadow_map = with_shadows_ ? &shadow_pass_->map() : nullptr};

        const FrameGlobals globals{
            .light_pos = glm::vec4(light_pos_, 0.f),
            .world_up = lighting_.world_up,
            .fog_color = glm::vec4(FOG_COLOR, 0.f),
            .sun_dir_view = glm::vec4(lighting_.sun_dir_view, 0.f)};
        std::memcpy(slots_[slot].globals->data(), &globals, sizeof(FrameGlobals));

        on_begin_scene_pass();

        uint32_t shadow_index = 0;
        for (const auto &[name, m_matrix]: model_matrices) {
            auto mv_matrix = view_matrix * m_matrix;
            const auto mvp_matrix = proj_matrix * mv_matrix;

            const auto &[drawable, shadow] = drawables_.at(name);

            if (auto *shadow_drawable = shadow_pass_done ? shadow : nullptr) {
                const glm::mat4 shadow_mvp_matrix = biased_light_vp_matrix * m_matrix;
                frame_.shadow_dynamic_offset =
                    shadow_pass_->push_matrix(slot, shadow_index, shadow_mvp_matrix);
                shadow_index++;

                shadow_drawable->draw_with_shadow(
                    mvp_matrix, mv_matrix, light_pos_, camera_pos, lighting_.world_up);
            } else drawable->draw(mvp_matrix, mv_matrix, light_pos_, camera_pos);
        }

        slots_[slot].globals->flush();
        if (with_shadows_) shadow_pass_->flush(slot);

        on_end_frame(view_matrix, proj_matrix);
    }

    void VulkanRenderer::make_current() const {}

    void VulkanRenderer::release_current() const {}

    const SceneFrame &VulkanRenderer::scene_frame() const { return frame_; }

    const std::shared_ptr<VulkanDevice> &VulkanRenderer::device() const { return device_; }

    VkCommandPool VulkanRenderer::upload_pool() const { return upload_pool_; }

    DescriptorAllocator &VulkanRenderer::descriptors() { return *descriptors_; }

    const ScenePipelines &VulkanRenderer::pipelines() const { return *pipelines_; }

    const SceneLighting &VulkanRenderer::lighting() const { return lighting_; }

    const std::shared_ptr<AbstractCamera> &VulkanRenderer::camera() const { return camera_; }

    const glm::mat4 &VulkanRenderer::last_view_proj_matrix() const {
        return last_view_proj_matrix_;
    }

    VulkanRenderer::~VulkanRenderer() {
        // the subclass destructor has already waited its frame fences
        retired_.drain_all();
        drawables_.clear();
        shadow_pass_.reset();
        for (auto &resources: slots_) resources.globals.reset();
        descriptors_.reset();
        vkDestroyCommandPool(device_->handle(), upload_pool_, nullptr);
    }

}// namespace arenai::view
