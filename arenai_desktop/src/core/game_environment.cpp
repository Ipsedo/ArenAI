#include "./game_environment.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>

#include <arenai_agent/file_reader.h>
#include <arenai_model/constants.h>
#include <arenai_model/engine.h>
#include <arenai_model/tank.h>
#include <arenai_model/tank_factory.h>

using namespace arenai;

namespace arenai::desktop {

    namespace {

        // the renderer-side reading of the player's graphics choices
        view::PlayerRendererSettings player_renderer_settings(const GameSettings &settings) {
            return {
                .shadows = settings.shadow_quality != ShadowQuality::Off,
                .shadow_map_size = shadow_map_size(settings.shadow_quality),
                .msaa_samples = settings.msaa_samples,
                .render_scale = static_cast<float>(settings.render_scale) / 100.f,
                .ambient_occlusion = settings.ambient_occlusion,
                .bloom = settings.bloom,
                .sun_rays = settings.sun_rays,
                .brightness = static_cast<float>(settings.brightness) / 10.f};
        }

        // tanks and shells
        view::PbrMaterial metallic(const glm::vec4 color) {
            return {.color = color, .metalness = 0.75f, .roughness = 0.4f};
        }

        // terrain and scenery
        view::PbrMaterial matte(const glm::vec4 color) {
            return {.color = color, .metalness = 0.f, .roughness = 0.85f};
        }

    }// namespace

    DesktopGameEnvironment::DesktopGameEnvironment(
        const std::filesystem::path &asset_folder_path,
        const std::shared_ptr<view::AbstractWindowedGraphicBackend> &graphics_backend,
        const GameSettings &settings, const float wanted_frequency)
        : BaseTanksEnvironment(
              std::make_shared<agent::DesktopAssetFileReader>(asset_folder_path),
              view::make_vulkan_backend(settings.vision_gpu), settings.nb_tanks, wanted_frequency,
              8, true),
          windowed_backend(graphics_backend),
          asset_file_reader(std::make_shared<agent::DesktopAssetFileReader>(asset_folder_path)),
          player_tank(std::nullptr_t()), player_renderer(std::nullptr_t()),
          wanted_frequency(wanted_frequency), settings(settings) {}

    void DesktopGameEnvironment::on_draw(
        const std::vector<std::tuple<std::string, glm::mat4>> &model_matrices) {
        last_model_matrices_ = model_matrices;

        if (!player_renderer) return;

        player_renderer->make_current();
        player_renderer->draw(model_matrices);
    }

    std::optional<std::vector<core::State>> DesktopGameEnvironment::play_frame(
        const float time_delta, const std::vector<core::Action> &actions, const bool observe) {
        advance_frame(time_delta, actions);
        render_frame(observe);
        tick_frame();

        if (!observe) return std::nullopt;
        return read_states();
    }

    void DesktopGameEnvironment::redraw() const {
        if (!player_renderer || last_model_matrices_.empty()) return;

        player_renderer->make_current();
        player_renderer->draw(last_model_matrices_);
    }

    void DesktopGameEnvironment::resize(const int width, const int height) const {
        if (player_renderer) player_renderer->set_window_size(width, height);
    }

    bool DesktopGameEnvironment::is_player_dead() const {
        const bool is_any_item_dead = std::ranges::any_of(
            player_tank->get_items(), [](const std::shared_ptr<model::Item> &item) {
                if (const auto &life_item = std::dynamic_pointer_cast<model::LifeItem>(item);
                    life_item)
                    return life_item->is_dead();
                return false;
            });

        const bool is_out_of_arena =
            !arena_terrain().contains(glm::vec3(player_tank->get_chassis()->get_model_matrix()[3]));

        const bool is_dead = is_any_item_dead || is_out_of_arena;

        if (is_dead) player_tank->destroy();

        return is_dead;
    }

    int DesktopGameEnvironment::get_score() const { return player_tank->get_score(); }

    float DesktopGameEnvironment::player_health_ratio() const {
        float ratio = 1.f;
        for (const auto &item: player_tank->get_items())
            if (const auto &life_item = std::dynamic_pointer_cast<model::LifeItem>(item); life_item)
                ratio = std::min(ratio, life_item->health_ratio());
        return ratio;
    }

    int DesktopGameEnvironment::nb_enemies() {
        return apply_on_enemies<int>(
            [](const auto &tanks) { return static_cast<int>(tanks.size()); });
    }

    int DesktopGameEnvironment::nb_enemies_alive() {
        return apply_on_enemies<int>([](const auto &tanks) {
            return static_cast<int>(
                std::ranges::count_if(tanks, [](const auto &tank) { return !tank->is_dead(); }));
        });
    }

    int DesktopGameEnvironment::enemies_max_score() {
        return apply_on_enemies<int>([](const auto &tanks) {
            int max = 0;
            for (const auto &tank: tanks) max = std::max(tank->get_score(), max);
            return max;
        });
    }

    std::optional<glm::vec2> DesktopGameEnvironment::aim_point_on_screen() const {
        if (!player_tank || !player_renderer) return std::nullopt;

        const glm::mat4 canon_matrix = player_tank->get_canon()->get_model_matrix();
        const glm::vec3 origin = canon_matrix * glm::vec4(0.f, 0.f, 0.f, 1.f);
        const glm::vec3 forward =
            glm::normalize(glm::mat3(canon_matrix) * glm::vec3(0.f, 0.f, 1.f));
        const glm::vec3 aim = origin + forward * model::CANON_AIM_DISTANCE;

        const glm::vec4 clip = player_renderer->last_view_projection() * glm::vec4(aim, 1.f);
        if (clip.w <= 0.f) return std::nullopt;

        const glm::vec2 ndc = glm::vec2(clip) / clip.w;
        if (ndc.x < -1.f || ndc.x > 1.f || ndc.y < -1.f || ndc.y > 1.f) return std::nullopt;

        return glm::vec2((ndc.x + 1.f) * 0.5f, (1.f - ndc.y) * 0.5f);
    }

    namespace {

        TankPose pose_of(const model::Tank &tank, const bool alive) {
            const glm::mat4 chassis = tank.get_chassis()->get_model_matrix();
            return {
                .position = glm::vec3(chassis * glm::vec4(0.f, 0.f, 0.f, 1.f)),
                .forward = glm::vec3(chassis * glm::vec4(0.f, 0.f, 1.f, 0.f)),
                .alive = alive};
        }

    }// namespace

    TankPose DesktopGameEnvironment::player_pose() const { return pose_of(*player_tank, true); }

    glm::vec3 DesktopGameEnvironment::view_direction() const {
        const auto camera = player_tank->get_camera();
        return camera->look() - camera->pos();
    }

    std::vector<TankPose> DesktopGameEnvironment::enemy_poses() {
        return apply_on_enemies<std::vector<TankPose>>([](const auto &tanks) {
            std::vector<TankPose> poses;
            poses.reserve(tanks.size());
            for (const auto &tank: tanks) poses.push_back(pose_of(*tank, !tank->is_dead()));
            return poses;
        });
    }

    model::PlayerHits DesktopGameEnvironment::consume_player_hits() const {
        return player_tank->consume_hits();
    }

    std::vector<float> DesktopGameEnvironment::consume_damage_screen_angles() const {
        std::vector<float> angles;
        if (!player_tank) return angles;

        const auto impacts = player_tank->consume_received_impacts();
        if (impacts.empty()) return angles;

        constexpr float minimal_length = 1e-4f;

        const auto camera = player_tank->get_camera();
        const glm::vec3 up = glm::normalize(camera->up());
        const glm::vec3 view = camera->look() - camera->pos();
        const glm::vec3 forward_flat = view - up * glm::dot(view, up);
        if (glm::length(forward_flat) < minimal_length) return angles;

        const glm::vec3 forward = glm::normalize(forward_flat);
        const glm::vec3 right = glm::normalize(glm::cross(forward, up));

        const glm::vec3 chassis_center =
            player_tank->get_chassis()->get_model_matrix() * glm::vec4(0.f, 0.f, 0.f, 1.f);

        for (const auto &[fire_position, impact_position, damages]: impacts) {
            const glm::vec3 direction = fire_position - chassis_center;
            const glm::vec3 direction_flat = direction - up * glm::dot(direction, up);
            if (glm::length(direction_flat) < minimal_length) continue;

            angles.push_back(
                std::atan2(glm::dot(direction_flat, right), glm::dot(direction_flat, forward)));
        }

        return angles;
    }

    std::shared_ptr<controller::AbstractKeyboardCallback>
    DesktopGameEnvironment::keyboard_handler() const {
        return keyboard_handler_;
    }

    std::shared_ptr<controller::AbstractGamepadCallback>
    DesktopGameEnvironment::gamepad_handler() const {
        return gamepad_handler_;
    }

    void DesktopGameEnvironment::on_reset_physics(
        const std::unique_ptr<model::AbstractPhysicEngine> &engine) {
        player_tank = engine->get_tank_factory()->make_player_tank(
            file_reader, "player", glm::vec3(0., -40., 40));
    }

    void DesktopGameEnvironment::on_reset_drawables(
        const std::unique_ptr<model::AbstractPhysicEngine> &engine) {
        engine_ = engine.get();
    }

    void DesktopGameEnvironment::create_player_renderer() {
        player_renderer = windowed_backend->make_player_renderer(
            glm::vec3(200, 300, 200), player_tank->get_camera(),
            player_renderer_settings(settings));

        if (settings.controller_kind == ControllerKind::Gamepad) {
            const auto player_controller_handler =
                std::make_shared<PlayerGamepadHandler>(settings.bindings.gamepad);

            for (auto &ctrl: player_tank->get_controllers())
                player_controller_handler->add_controller(ctrl);

            gamepad_handler_ = player_controller_handler;
        } else if (settings.controller_kind == ControllerKind::Keyboard) {
            const auto player_controller_handler = std::make_shared<PlayerMouseKeyboardHandler>(
                windowed_backend->get_window(), *player_renderer, settings.bindings.keyboard);

            for (auto &ctrl: player_tank->get_controllers())
                player_controller_handler->add_controller(ctrl);

            keyboard_handler_ = player_controller_handler;
        }

        player_renderer->make_current();

        const auto drawable_factory = windowed_backend->drawable_factory();

        player_renderer->add_drawable(
            "cubemap", drawable_factory->make_cube_map(
                           drawable_factory->make_cube_texture(file_reader, "cubemap/1")));

        std::uniform_real_distribution u_dist(0.f, 1.f);

        for (const auto &[name, shape]: player_tank->load_shell_shapes()) {
            const glm::vec4 color(u_dist(rng) * 0.8f, u_dist(rng) * 0.8f, u_dist(rng) * 0.8f, 1.f);

            player_renderer->add_drawable(
                name, drawable_factory->make_pbr(
                          drawable_factory->make_mesh(shape->get_vertices()), metallic(color)));
        }

        const auto enemy_parts = apply_on_enemies<std::set<std::string>>([](const auto &tanks) {
            std::set<std::string> parts;
            for (const auto &tank: tanks)
                for (const auto &item: tank->get_items()) parts.insert(item->get_name());
            return parts;
        });

        std::set<std::string> tank_parts = enemy_parts;
        for (const auto &item: player_tank->get_items()) tank_parts.insert(item->get_name());

        for (const auto &item: engine_->get_items()) {
            const glm::vec4 color(u_dist(rng) * 0.8f, u_dist(rng) * 0.8f, u_dist(rng) * 0.8f, 1.f);
            const auto mesh = drawable_factory->make_mesh(item->get_shape()->get_vertices());

            const auto material =
                tank_parts.contains(item->get_name()) ? metallic(color) : matte(color);
            player_renderer->add_drawable(
                item->get_name(), drawable_factory->make_pbr(mesh, material));
            // the player sees wrecks unhatched
            if (enemy_parts.contains(item->get_name()))
                player_renderer->add_drawable(
                    core::wreck_drawable_name(item->get_name()),
                    drawable_factory->make_pbr(mesh, material));
        }

        player_renderer->release_current();
    }

    DesktopGameEnvironment::~DesktopGameEnvironment() = default;

}// namespace arenai::desktop
