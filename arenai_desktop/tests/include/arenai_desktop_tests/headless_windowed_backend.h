#ifndef ARENAI_DESKTOP_TESTS_HEADLESS_WINDOWED_BACKEND_H
#define ARENAI_DESKTOP_TESTS_HEADLESS_WINDOWED_BACKEND_H

#include <memory>
#include <stdexcept>
#include <string>

#include <arenai_view/backend.h>

// test code: the arenai sub-namespaces are used unqualified
using namespace arenai;

class NoopDrawable final : public view::AbstractDrawable {
public:
    void draw(
        glm::mat4 mvp_matrix, glm::mat4 mv_matrix, glm::vec3 light_pos_from_camera,
        glm::vec3 camera_pos) override {}
};

class NoopMesh final : public view::AbstractMesh {};

class NoopCubeTexture final : public view::AbstractCubeTexture {};

class NoopDrawableFactory final : public view::AbstractDrawableFactory {
public:
    std::shared_ptr<view::AbstractMesh>
    make_mesh(const std::vector<std::tuple<float, float, float>> &vertices) override {
        return std::make_shared<NoopMesh>();
    }

    std::shared_ptr<view::AbstractCubeTexture> make_cube_texture(
        const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader,
        const std::filesystem::path &pngs_root_path) override {
        return std::make_shared<NoopCubeTexture>();
    }

    std::unique_ptr<view::AbstractDrawable>
    make_cube_map(const std::shared_ptr<view::AbstractCubeTexture> &texture) override {
        return std::make_unique<NoopDrawable>();
    }

    std::unique_ptr<view::AbstractDrawable>
    make_diffuse(const std::shared_ptr<view::AbstractMesh> &mesh, glm::vec4 color) override {
        return std::make_unique<NoopDrawable>();
    }

    std::unique_ptr<view::AbstractDrawable>
    make_hatched(const std::shared_ptr<view::AbstractMesh> &mesh, glm::vec4 color) override {
        return std::make_unique<NoopDrawable>();
    }

    std::unique_ptr<view::AbstractDrawable> make_pbr(
        const std::shared_ptr<view::AbstractMesh> &mesh,
        const view::PbrMaterial &material) override {
        return std::make_unique<NoopDrawable>();
    }
};

class NoopPlayerRenderer final : public view::AbstractPlayerRenderer {
public:
    void add_drawable(
        const std::string &name, std::unique_ptr<view::AbstractDrawable> drawable) override {}
    void remove_drawable(const std::string &name) override {}

    void draw(const std::vector<std::tuple<std::string, glm::mat4>> &model_matrices) override {}

    int get_width() const override { return 1; }
    int get_height() const override { return 1; }

    void make_current() const override {}
    void release_current() const override {}

    void set_window_size(int new_width, int new_height) override {}
    glm::mat4 last_view_projection() const override { return glm::mat4(1.f); }
};

class HeadlessWindowedBackend final : public view::AbstractWindowedGraphicBackend {
public:
    std::shared_ptr<view::AbstractRenderContext> render_context() override { return nullptr; }

    std::unique_ptr<view::AbstractOffscreenRenderer> make_offscreen_renderer(
        int width, int height, glm::vec3 light_pos,
        const std::shared_ptr<view::AbstractCamera> &camera) override {
        return nullptr;
    }

    std::shared_ptr<view::AbstractDrawableFactory> drawable_factory() override {
        return std::make_shared<NoopDrawableFactory>();
    }

    std::string renderer_info() override { return "headless test backend"; }

    void release_thread() override {}

    std::shared_ptr<view::AbstractWindow> get_window() override { return nullptr; }

    std::unique_ptr<view::AbstractPlayerRenderer> make_player_renderer(
        glm::vec3 light_pos, const std::shared_ptr<view::AbstractCamera> &camera,
        const view::PlayerRendererSettings &settings) override {
        return std::make_unique<NoopPlayerRenderer>();
    }

    Rml::RenderInterface &ui_render_interface() override {
        throw std::logic_error("no UI in the headless test backend");
    }
    void begin_ui_pass(view::UiPass pass, int width, int height) override {}
    void end_ui_pass() override {}
    void present() override {}

    void set_vsync(bool vsync) override {}
};

#endif// ARENAI_DESKTOP_TESTS_HEADLESS_WINDOWED_BACKEND_H
