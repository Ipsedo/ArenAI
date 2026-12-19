#ifndef ARENAI_ENVIRONMENT_H
#define ARENAI_ENVIRONMENT_H

#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <arenai_model/engine.h>
#include <arenai_model/shell_economy.h>
#include <arenai_model/tank.h>
#include <arenai_utils/file_reader.h>
#include <arenai_view/backend.h>
#include <arenai_view/renderer.h>

#include "./arena_terrain.h"
#include "./spawn_layout.h"
#include "./thread_pool.h"
#include "./types.h"

namespace arenai::core {
    // drawable name of an item once its tank is dead
    std::string wreck_drawable_name(const std::string &item_name);

    class BaseTanksEnvironment {
    public:
        BaseTanksEnvironment(
            const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader,
            const std::shared_ptr<view::AbstractGraphicBackend> &graphics_backend, int nb_tanks,
            float wanted_frequency, int vision_num_threads, bool vision_thread_sleep);

        virtual std::vector<std::tuple<State, Reward, IsDone, IsTruncated>>
        step(float time_delta, const std::vector<Action> &actions);

        std::vector<State>
        reset(const AbstractSpawnLayout &layout, const model::ShellEconomy &shell_economy);

        void seed(unsigned int seed);
        void stop_drawing() const;

        virtual ~BaseTanksEnvironment();

    private:
        float wanted_frequency;
        int nb_tanks;

        int vision_num_threads;
        bool vision_thread_sleep;

        std::unique_ptr<EnemyVisionThreadPool> vision_pool_;

        std::vector<std::shared_ptr<model::EnemyTank>> tanks;

        std::unique_ptr<model::AbstractPhysicEngine> physic_engine;

        int nb_reset_frames;

        bool drawing_started_;

        ArenaTerrain arena_terrain_;

        std::shared_ptr<view::AbstractGraphicBackend> graphics_backend;
        std::shared_ptr<view::AbstractRenderContext> gl_context;

        void
        reset_physics(const AbstractSpawnLayout &layout, const model::ShellEconomy &shell_economy);
        void reset_drawables();

        float ground_height(float x, float z) const;

        // lines of fire over this environment's relief and decor
        class SceneryLineOfFire final : public AbstractLineOfFire {
        public:
            explicit SceneryLineOfFire(const BaseTanksEnvironment &environment);

            bool is_clear(glm::vec2 from, glm::vec2 to) const override;

        private:
            const BaseTanksEnvironment &environment;
        };

    protected:
        std::random_device dev;
        std::mt19937 rng;
        std::shared_ptr<utils::AbstractResourceFileReader> file_reader;

        virtual void
        on_draw(const std::vector<std::tuple<std::string, glm::mat4>> &model_matrices) = 0;

        virtual void
        on_reset_physics(const std::unique_ptr<model::AbstractPhysicEngine> &engine) = 0;
        virtual void
        on_reset_drawables(const std::unique_ptr<model::AbstractPhysicEngine> &engine) = 0;

        const std::shared_ptr<view::AbstractGraphicBackend> &get_graphics_backend() const;

        const ArenaTerrain &arena_terrain() const;

        // true when [from, to] crosses neither the relief, a decor shape nor a wreck
        bool clears_scenery(glm::vec3 from, glm::vec3 to) const;

        // applies the actions and steps the physics (no rendering)
        void advance_frame(float time_delta, const std::vector<Action> &actions);

        // draws the frame (on_draw, every frame); the agents' visions only when asked
        void render_frame(bool with_visions);

        // ticks the tanks and reads each one's (reward, done, truncated) for this frame
        std::vector<std::tuple<Reward, IsDone, IsTruncated>> tick_frame();

        // the agents' observations: the visions of the last render_frame(true)
        std::vector<State> read_states() const;

        template<typename T>
        T apply_on_enemies(
            std::function<T(const std::vector<std::shared_ptr<model::EnemyTank>> &)>
                apply_function) {
            return apply_function(tanks);
        }

        std::vector<std::tuple<std::string, glm::mat4>> get_model_matrices() const;
    };
}// namespace arenai::core

#endif// ARENAI_ENVIRONMENT_H
