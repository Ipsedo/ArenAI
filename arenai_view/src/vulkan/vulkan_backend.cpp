#include "./vulkan_backend.h"

#include <utility>

#include "./scene/drawables/drawable_factory.h"
#include "./scene/renderers/offscreen_renderer.h"

namespace arenai::view {

    VulkanBackend::VulkanBackend(const std::string &gpu_name)
        : VulkanBackend(
              std::make_shared<VulkanInstance>(), DeviceCriteria{
                                                      .prefer_integrated = true,
                                                      .surface = VK_NULL_HANDLE,
                                                      .device_env_var = "ARENAI_VK_DEVICE",
                                                      .preferred_device = gpu_name}) {}

    VulkanBackend::VulkanBackend(
        const std::shared_ptr<VulkanInstance> &instance, const DeviceCriteria &criteria)
        : context_(
              std::make_shared<VulkanRenderContext>(
                  instance, std::make_shared<VulkanDevice>(instance, criteria))),
          drawable_factory_(std::make_shared<VulkanDrawableFactory>(context_->device())),
          offscreen_pipelines_(
              std::make_shared<const ScenePipelines>(
                  context_->device(), SceneFormat{
                                          .color = VK_FORMAT_R8G8B8A8_UNORM,
                                          .depth = context_->device()->find_depth_format(false),
                                          .samples = VK_SAMPLE_COUNT_1_BIT})) {}

    std::shared_ptr<AbstractRenderContext> VulkanBackend::render_context() { return context_; }

    std::unique_ptr<AbstractOffscreenRenderer> VulkanBackend::make_offscreen_renderer(
        const int width, const int height, const glm::vec3 light_pos,
        const std::shared_ptr<AbstractCamera> &camera) {
        return std::make_unique<VulkanOffscreenRenderer>(
            context_->device(), offscreen_pipelines_, width, height, light_pos, camera);
    }

    std::shared_ptr<AbstractDrawableFactory> VulkanBackend::drawable_factory() {
        return drawable_factory_;
    }

    std::string VulkanBackend::renderer_info() { return context_->device()->renderer_info(); }

    void VulkanBackend::release_thread() {
        // no thread-bound state in Vulkan
    }

    const std::shared_ptr<VulkanRenderContext> &VulkanBackend::context() const { return context_; }

    std::unique_ptr<AbstractGraphicBackend> make_vulkan_backend(const std::string &gpu_name) {
        return std::make_unique<VulkanBackend>(gpu_name);
    }

    std::vector<std::string> list_vulkan_gpus() {
        const VulkanInstance instance;
        return list_device_names(instance.handle());
    }

}// namespace arenai::view
