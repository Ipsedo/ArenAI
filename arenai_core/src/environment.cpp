#include <algorithm>
#include <cmath>
#include <iterator>
#include <set>

#include <glm/gtc/matrix_transform.hpp>

#include <arenai_core/environment.h>
#include <arenai_model/constants.h>
#include <arenai_model/item_factory.h>
#include <arenai_model/tank_factory.h>

using namespace arenai;
using namespace arenai::core;

namespace arenai::core {

    std::string wreck_drawable_name(const std::string &item_name) { return item_name + "_wreck"; }

    BaseTanksEnvironment::BaseTanksEnvironment(
        const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader,
        const std::shared_ptr<view::AbstractGraphicBackend> &graphics_backend, const int nb_tanks,
        float wanted_frequency, const int vision_num_threads, const bool vision_thread_sleep)
        : wanted_frequency(wanted_frequency), nb_tanks(nb_tanks),
          vision_num_threads(vision_num_threads), vision_thread_sleep(vision_thread_sleep),
          vision_pool_(
              std::make_unique<EnemyVisionThreadPool>(
                  nb_tanks, vision_num_threads, wanted_frequency, vision_thread_sleep)),
          physic_engine(model::make_physic_engine(wanted_frequency)),
          nb_reset_frames(static_cast<int>(4.f / wanted_frequency)), drawing_started_(false),
          arena_terrain_{
              "heightmap/heightmap6.png", glm::vec3(0., 40., 0.), glm::vec3(10., 200., 10.),
              2000.f},
          graphics_backend(graphics_backend), gl_context(graphics_backend->render_context()),
          rng(dev()), file_reader(file_reader) {}

    std::vector<std::tuple<State, Reward, IsDone, IsTruncated>>
    BaseTanksEnvironment::step(const float time_delta, const std::vector<Action> &actions) {
        advance_frame(time_delta, actions);
        render_frame(true);

        const auto frame_results = tick_frame();
        auto states = read_states();

        std::vector<std::tuple<State, Reward, IsDone, IsTruncated>> result;
        result.reserve(tanks.size());

        for (int i = 0; i < tanks.size(); i++) {
            const auto &[reward, is_done, is_truncated] = frame_results[i];
            result.emplace_back(std::move(states[i]), reward, is_done, is_truncated);
        }

        return result;
    }

    void BaseTanksEnvironment::advance_frame(
        const float time_delta, const std::vector<Action> &actions) {
        // the parts read the aim axes as a rate, or reach the aim set point when one is given
        for (int i = 0; i < tanks.size(); i++) {
            if (!tanks[i]->is_dead()
                && !arena_terrain_.contains(
                    glm::vec3(tanks[i]->get_chassis()->get_model_matrix()[3])))
                tanks[i]->leave_arena();

            if (tanks[i]->is_dead()) tanks[i]->on_death();
            else
                for (const auto &controller: tanks[i]->get_controllers())
                    controller->apply_input(actions[i]);
        }

        physic_engine->step(time_delta);
    }

    void BaseTanksEnvironment::render_frame(const bool with_visions) {
        const auto curr_model_matrices = get_model_matrices();

        if (with_visions) {
            vision_pool_->set_model_matrices(curr_model_matrices);
            vision_pool_->begin_frame();
        }

        on_draw(curr_model_matrices);

        if (with_visions) vision_pool_->loop_wait();
    }

    std::vector<std::tuple<Reward, IsDone, IsTruncated>> BaseTanksEnvironment::tick_frame() {
        std::vector<std::tuple<Reward, IsDone, IsTruncated>> result;
        result.reserve(tanks.size());

        for (const auto &tank: tanks) {
            tank->tick(tanks);
            result.emplace_back(tank->get_reward(), tank->is_dead(), false);
        }

        return result;
    }

    std::vector<State> BaseTanksEnvironment::read_states() const {
        std::vector<State> states;
        states.reserve(tanks.size());

        for (int i = 0; i < static_cast<int>(tanks.size()); i++)
            states.emplace_back(
                vision_pool_->read_vision(i), vision_pool_->read_panorama(i),
                tanks[i]->get_proprioception(), tanks[i]->get_remaining_shells_ratio(),
                tanks[i]->get_cooldown_ratio(), tanks[i]->get_can_fire());

        return states;
    }

    void BaseTanksEnvironment::reset_physics(
        const AbstractSpawnLayout &layout, const model::ShellEconomy &shell_economy) {
        physic_engine->remove_bodies_and_constraints();
        tanks.clear();

        const auto item_factory = physic_engine->get_item_factory();
        const auto tank_factory = physic_engine->get_tank_factory();

        item_factory->make_height_map_item(
            "height_map", file_reader, arena_terrain_.height_map, arena_terrain_.position,
            arena_terrain_.scale);

        std::uniform_real_distribution<float> mass_u_dist(3, 100);

        // add basic shapes
        constexpr float item_spawn_size = 2000.f;
        std::uniform_real_distribution item_x_pos_u_dist(-item_spawn_size / 2, item_spawn_size / 2);
        std::uniform_real_distribution item_y_pos_u_dist(-item_spawn_size / 2, item_spawn_size / 2);

        std::uniform_real_distribution<float> scale_u_dist(2.5, 10);
        constexpr int nb_shapes = 30;

        // unit meshes scaled by scale.y: spawn the item's half-height (+1 margin) above the ground
        const auto item_pos = [&](const float x, const float z, const glm::vec3 &scale) {
            return glm::vec3(x, ground_height(x, z) + scale.y + 1.f, z);
        };

        for (int i = 0; i < nb_shapes; i++) {
            float x = item_x_pos_u_dist(rng), z = item_y_pos_u_dist(rng);
            glm::vec3 scale(scale_u_dist(rng));
            item_factory->make_sphere_item(
                "sphere_" + std::to_string(i), file_reader, item_pos(x, z, scale), scale,
                mass_u_dist(rng));

            x = item_x_pos_u_dist(rng), z = item_y_pos_u_dist(rng);
            scale = glm::vec3(scale_u_dist(rng));
            item_factory->make_cube_item(
                "cube_" + std::to_string(i), file_reader, item_pos(x, z, scale), scale,
                mass_u_dist(rng));

            x = item_x_pos_u_dist(rng), z = item_y_pos_u_dist(rng);
            scale = glm::vec3(scale_u_dist(rng));
            item_factory->make_tetra_item(
                "tetra_" + std::to_string(i), file_reader, item_pos(x, z, scale), scale,
                mass_u_dist(rng));

            x = item_x_pos_u_dist(rng), z = item_y_pos_u_dist(rng);
            scale = glm::vec3(scale_u_dist(rng));
            item_factory->make_cylinder_item(
                "cylinder_" + std::to_string(i), file_reader, item_pos(x, z, scale), scale,
                mass_u_dist(rng));
        }

        // add tanks, once the decor stands so the layout can test its lines of fire
        const auto positions = layout.positions(nb_tanks, SceneryLineOfFire(*this), rng);
        const float terrain_floor_y = arena_terrain_.position.y - arena_terrain_.scale.y / 2.f;
        for (int i = 0; i < nb_tanks; i++) {
            const float x = positions[i].x, z = positions[i].y;
            tanks.push_back(tank_factory->make_enemy_tank(
                file_reader, "enemy_" + std::to_string(i),
                glm::vec3(x, ground_height(x, z) + 3.f, z), shell_economy, terrain_floor_y));
        }

        on_reset_physics(physic_engine);

        for (int i = 0; i < nb_reset_frames; i++) physic_engine->step(wanted_frequency);
    }

    BaseTanksEnvironment::SceneryLineOfFire::SceneryLineOfFire(
        const BaseTanksEnvironment &environment)
        : environment(environment) {}

    bool BaseTanksEnvironment::SceneryLineOfFire::is_clear(
        const glm::vec2 from, const glm::vec2 to) const {
        constexpr float height = 3.f;
        return environment.clears_scenery(
            glm::vec3(from.x, environment.ground_height(from.x, from.y) + height, from.y),
            glm::vec3(to.x, environment.ground_height(to.x, to.y) + height, to.y));
    }

    float BaseTanksEnvironment::ground_height(const float x, const float z) const {
        const float terrain_max_y = arena_terrain_.position.y + arena_terrain_.scale.y / 2.f;
        constexpr float retry_offset = 0.05f;
        for (const float offset: {0.f, retry_offset})
            if (const auto hit = physic_engine->ray_cast(
                    glm::vec3(x + offset, 300.f, z + offset),
                    glm::vec3(x + offset, -300.f, z + offset), {}))
                return hit->y;
        return terrain_max_y;
    }

    bool BaseTanksEnvironment::clears_scenery(const glm::vec3 from, const glm::vec3 to) const {
        std::vector<std::shared_ptr<model::Item>> living_tanks_items;
        for (const auto &tank: tanks)
            if (!tank->is_dead())
                std::ranges::copy(tank->get_items(), std::back_inserter(living_tanks_items));

        return !physic_engine->ray_cast(from, to, living_tanks_items).has_value();
    }

    std::vector<State> BaseTanksEnvironment::reset(
        const AbstractSpawnLayout &layout, const model::ShellEconomy &shell_economy) {
        if (drawing_started_) stop_drawing();

        reset_physics(layout, shell_economy);
        reset_drawables();
        drawing_started_ = true;

        // warm-up: 2 render loops to prime PBO double-buffering
        const auto model_matrices = get_model_matrices();
        for (int i = 0; i < 2; i++) {
            vision_pool_->set_model_matrices(model_matrices);
            vision_pool_->begin_frame();
            on_draw(model_matrices);
            vision_pool_->loop_wait();
        }

        return read_states();
    }

    void BaseTanksEnvironment::reset_drawables() {
        gl_context->make_current();

        on_reset_drawables(physic_engine);

        gl_context->release_current();

        vision_pool_->start_thread(
            tanks, graphics_backend, file_reader, get_model_matrices(), physic_engine->get_items());

        gl_context->make_current();
    }

    void BaseTanksEnvironment::seed(const unsigned int seed) {
        rng.seed(seed);
        vision_pool_->set_seed(seed);
    }

    void BaseTanksEnvironment::stop_drawing() const { vision_pool_->kill_threads(); }

    std::vector<std::tuple<std::string, glm::mat4>>
    BaseTanksEnvironment::get_model_matrices() const {
        std::vector<std::tuple<std::string, glm::mat4>> curr_model_matrices;

        std::set<std::string> wreck_parts;
        for (const auto &tank: tanks)
            if (tank->is_dead())
                for (const auto &item: tank->get_items()) wreck_parts.insert(item->get_name());

        const auto items = physic_engine->get_items();
        curr_model_matrices.reserve(items.size() + 1);
        for (const auto &item: items)
            curr_model_matrices.emplace_back(
                wreck_parts.contains(item->get_name()) ? wreck_drawable_name(item->get_name())
                                                       : item->get_name(),
                item->get_model_matrix());

        curr_model_matrices.emplace_back(
            "cubemap", glm::scale(glm::mat4(1.f), glm::vec3(arena_terrain_.half_extent)));

        return curr_model_matrices;
    }

    const std::shared_ptr<view::AbstractGraphicBackend> &
    BaseTanksEnvironment::get_graphics_backend() const {
        return graphics_backend;
    }

    const ArenaTerrain &BaseTanksEnvironment::arena_terrain() const { return arena_terrain_; }

    BaseTanksEnvironment::~BaseTanksEnvironment() {
        stop_drawing();
        tanks.clear();
    }

}// namespace arenai::core
