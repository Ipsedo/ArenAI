#ifndef ARENAI_AGENT_HOST_TRAIN_ENVIRONMENT_H
#define ARENAI_AGENT_HOST_TRAIN_ENVIRONMENT_H

#include <numbers>
#include <optional>
#include <vector>

#include <torch/torch.h>

#include <arenai_core/environment.h>

#include "../metrics/metric.h"
#include "./episode_shooting.h"
#include "./shell_pass_reward.h"

namespace arenai::agent {

    struct AimGeometry {
        bool alive;
        float distance;
        float yaw;
        float pitch;
        float best_angle;
        float best_distance;
        float best_yaw;
        float best_pitch;
        int view_count;
        float turret_yaw;
        float view_distance;
        float view_yaw;
        float view_pitch;
        // radians above the horizon (world) and above the chassis plane (relative)
        float canon_elevation;
        float canon_relative_elevation;
        float chassis_pitch;
        float chassis_roll;
        int nearest;
        float position_x;
        float position_z;
        float nearest_x;
        float nearest_z;
        float canon_heading;
        float chassis_heading;
    };

    struct WreckSighting {
        // rad off the canon axis
        float angle;
        // m
        float distance;
    };

    class TrainTankEnvironment final : public core::BaseTanksEnvironment {
    public:
        TrainTankEnvironment(
            const std::shared_ptr<view::AbstractGraphicBackend> &graphics_backend, int nb_tanks,
            const std::filesystem::path &android_assets_path, float wanted_frequency,
            int max_episode_steps, int vision_num_threads, int action_repeat);

        std::vector<std::tuple<core::State, core::Reward, core::IsDone, core::IsTruncated>>
        step(float time_delta, const std::vector<core::Action> &actions) override;

        std::vector<std::shared_ptr<AbstractMetric>> get_metrics() const;
        std::vector<std::shared_ptr<AbstractMetric>> get_csv_only_metrics() const;

        bool is_episode_terminated();

        // view_*: the nearest enemy within view_half_yaw of the canon axis (radians)
        std::vector<AimGeometry> aim_geometry(float view_half_yaw = std::numbers::pi_v<float>);

        // best-aligned dead tank of each tank, nullopt when none
        std::vector<std::optional<WreckSighting>> wreck_sightings();

        std::vector<model::RewardDetail> last_step_reward_details() const;

        // totals across every tank since the last reset, for the spawn curriculum
        EpisodeShooting episode_shooting() const;

        static void reset_singleton();

    protected:
        void
        on_draw(const std::vector<std::tuple<std::string, glm::mat4>> &model_matrices) override;

        void on_reset_physics(const std::unique_ptr<model::AbstractPhysicEngine> &engine) override;

        void
        on_reset_drawables(const std::unique_ptr<model::AbstractPhysicEngine> &engine) override;

    private:
        float wanted_frequency;
        int action_repeat;
        int nb_tanks;

        // physics frames since the reset (max_episode_steps is in frames too)
        int nb_steps;

        std::vector<bool> done;
        std::vector<bool> already_done;

        int max_episode_steps;

        std::vector<int> nb_hits_per_tanks;
        std::vector<int> nb_kills_per_tanks;

        std::shared_ptr<AbstractMetric> reward_metric;

        // the reward terms the policy trades off, split out of reward_metric
        std::shared_ptr<AbstractMetric> reward_hit_metric;
        std::shared_ptr<AbstractMetric> reward_received_metric;

        // miss distance of the shells that landed, one sample per step that resolved a shell
        std::shared_ptr<AbstractMetric> miss_distance_metric;

        std::shared_ptr<AbstractMetric> episode_step_mean_nb_metric;
        // s, one sample per reset
        std::shared_ptr<AbstractMetric> episode_duration_metric;
        // share of the living tanks deciding with an empty reserve, one sample per step
        std::shared_ptr<AbstractMetric> dry_metric;

        std::shared_ptr<AbstractMetric> fire_metric;
        std::shared_ptr<AbstractMetric> hit_metric;
        std::shared_ptr<AbstractMetric> kill_metric;

        int nb_kills_episode;
        int nb_fires_episode;
        int nb_hits_episode;

        std::vector<model::RewardDetail> step_reward_details;

        ShellPassReward shell_pass_reward;

        // engine of the current episode
        const model::AbstractPhysicEngine *physic_engine;

        bool are_all_done();

        // no living tank armed, no shell in flight
        bool are_all_dry();

        void add_dry_share();

        // clear ray from eye to target, out of the eye's own tank
        bool in_sight(const glm::vec3 &eye, const glm::vec3 &target) const;

        // m, per tank: the miss of a shell fired now at the best-laid enemy in sight, infinity when none
        std::vector<float> virtual_shell_misses();
    };

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_TRAIN_ENVIRONMENT_H
