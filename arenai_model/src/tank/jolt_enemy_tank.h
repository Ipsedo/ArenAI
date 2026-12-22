#ifndef ARENAI_JOLT_ENEMY_TANK_H
#define ARENAI_JOLT_ENEMY_TANK_H

#include <memory>

#include <arenai_model/shell_economy.h>
#include <arenai_model/tank.h>

#include "./jolt_tank.h"

namespace arenai::model {

    struct TrackedShell {
        std::weak_ptr<ShellItem> shell;
        int fire_rank;

        glm::vec3 last_shell_pos;
        float min_distance;
        glm::vec3 enemy_pos_at_t;
        glm::vec3 shell_pos_at_t;
        bool has_sample;

        glm::vec3 final_shell_pos;
        bool has_final_pos;
        // health fraction removed from the enemy part touched, 0 on a miss
        float damage_fraction;
        bool has_hit;
        bool has_killed;

        bool need_remove;
    };

    class JoltEnemyTank final : public JoltTank, public EnemyTank {
    public:
        JoltEnemyTank(
            JoltPhysicEngine &engine,
            const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader,
            const std::string &tank_prefix_name, glm::vec3 chassis_pos,
            float wanted_frame_frequency, const ShellEconomy &shell_economy, float terrain_floor_y);

        float get_reward() const override;
        int get_score() const override;

        bool is_dead() const override;
        bool is_first_frame_dead() const override;
        bool is_suicide() const override;

        bool consume_has_hit() override;
        bool consume_has_kill() override;
        bool consume_has_fire() override;

        void on_death() override;
        void leave_arena() override;

        bool is_out_of_shells() const override;
        bool has_shells_in_flight() const override;
        bool can_still_hit(const std::vector<std::shared_ptr<EnemyTank>> &tanks) const override;
        bool may_be_hit_by(const ShellFlight &shell) const override;

        void tick(const std::vector<std::shared_ptr<EnemyTank>> &tanks) override;

        RewardDetail get_last_reward_detail() const override;

        std::vector<float> get_proprioception() const override;
        float get_remaining_shells_ratio() const override;
        float get_cooldown_ratio() const override;
        bool get_can_fire() const override;

        std::vector<std::shared_ptr<view::AbstractCamera>> get_panorama_cameras() const override;

        // Tank methods resolved via JoltTank
        using JoltTank::get_camera;
        using JoltTank::get_canon;
        using JoltTank::get_chassis;
        using JoltTank::get_controllers;
        using JoltTank::get_items;
        using JoltTank::load_shell_shapes;

    private:
        std::vector<std::shared_ptr<view::AbstractCamera>> panorama_cameras;

        int max_frames_upside_down;
        int curr_frame_upside_down;
        bool has_left_arena;

        int nb_shells;
        int max_shells;
        int fire_cooldown_frames;
        int curr_cooldown_frame;

        int shells_recharged_per_hit;

        bool is_dead_already_triggered;

        bool has_hit;
        bool has_kill;
        bool has_fired;
        int killed_nb;
        int hit_nb;

        mutable RewardDetail last_reward_detail;
        std::vector<TrackedShell> tracked_shells;
        int next_fire_rank;

        // shells fired since the last get_reward(), reported there once
        mutable int nb_fired_to_pay;

        // m: below it, a falling shell can no longer reach the ground
        float terrain_floor_y;

        int hit_direction_frames;
        mutable int frames_since_hit;
        mutable glm::vec3 last_shooter_pos;

        glm::vec3 get_hit_direction() const;

        void on_shell_fired(const std::shared_ptr<ShellItem> &shell);
        void
        on_shell_contact(const ShellItem *shell, const ShellContactInfo &shell_info, Item *item);

        int get_nearest_enemy_index(
            const std::vector<std::shared_ptr<EnemyTank>> &tanks, const glm::vec3 &pos) const;

        void update_closest_approach(
            TrackedShell &tracked, const glm::vec3 &shell_pos,
            const std::vector<std::shared_ptr<EnemyTank>> &tanks) const;
    };

}// namespace arenai::model

#endif//ARENAI_JOLT_ENEMY_TANK_H
