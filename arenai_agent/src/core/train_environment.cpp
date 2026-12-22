#include "./train_environment.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

#include <arenai_agent/file_reader.h>
#include <arenai_model/constants.h>
#include <arenai_utils/cache.h>
#include <arenai_utils/singleton.h>
#include <arenai_view/backend.h>
#include <arenai_view/camera.h>

#include "../metrics/mean_metric.h"
#include "./aim_error.h"

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr float HIT_REWARD_SCALE = 3.f;
    constexpr float RECEIVED_REWARD_SCALE = 1.f;
    constexpr float AIM_POTENTIAL_SCALE = 1.f;

    constexpr float TWO_PI = 2.f * std::numbers::pi_v<float>;
    // s of aim commands after the drop: half a turn of the turret, then twice as long to settle
    constexpr float LAY_SECONDS = 3.f;
    // share of the remaining angle commanded per frame: the canon shows a command a frame late
    constexpr float LAY_GAIN = 0.25f;

    constexpr glm::vec4 ORIGIN(0.f, 0.f, 0.f, 1.f);
    constexpr glm::vec4 FORWARD(0.f, 0.f, 1.f, 0.f);

    // where the chassis will be when a shell fired now from pivot reaches it
    glm::vec3 led_position(const std::shared_ptr<model::Item> &chassis, const glm::vec3 &pivot) {
        const auto position = glm::vec3(chassis->get_model_matrix() * ORIGIN);
        return position
               + chassis->get_linear_velocity() * glm::distance(position, pivot)
                     / model::SHELL_SPEED;
    }
}// namespace

namespace arenai::agent {

    TrainTankEnvironment::TrainTankEnvironment(
        const std::shared_ptr<view::AbstractGraphicBackend> &graphics_backend, const int nb_tanks,
        const std::filesystem::path &android_assets_path, const float wanted_frequency,
        const int max_episode_steps, const int vision_num_threads, const int action_repeat,
        const float discount_factor)
        : BaseTanksEnvironment(
              std::make_shared<DesktopAssetFileReader>(android_assets_path), graphics_backend,
              nb_tanks, wanted_frequency, vision_num_threads, false),
          wanted_frequency(wanted_frequency), action_repeat(action_repeat), nb_tanks(nb_tanks),
          discount_factor(discount_factor), nb_steps(0), done(nb_tanks, false),
          already_done(nb_tanks, false), max_episode_steps(max_episode_steps),
          nb_hits_per_tanks(nb_tanks, 0), nb_kills_per_tanks(nb_tanks, 0),
          reward_metric(
              std::make_shared<MeanMetric>("r", 4 * nb_tanks * max_episode_steps, 1, true)),
          reward_hit_metric(
              std::make_shared<MeanMetric>("r_hit", 4 * nb_tanks * max_episode_steps, 1, true)),
          reward_received_metric(
              std::make_shared<MeanMetric>("r_rcv", 4 * nb_tanks * max_episode_steps, 1, true)),
          miss_distance_metric(std::make_shared<MeanMetric>("miss", 1024 * nb_tanks, 1)),
          episode_step_mean_nb_metric(std::make_shared<MeanMetric>("s", 32, 1)),
          episode_duration_metric(std::make_shared<MeanMetric>("ep", 16, 1)),
          dry_metric(std::make_shared<MeanMetric>("dry", 256, 2)),
          fire_metric(std::make_shared<MeanMetric>("fire", 256, 2)),
          hit_metric(std::make_shared<MeanMetric>("hit", 16, 2, true)),
          kill_metric(std::make_shared<MeanMetric>("kill", 16, 1)),
          potential_metric(
              std::make_shared<MeanMetric>("phi", 4 * nb_tanks * max_episode_steps, 3)),
          potential_share_metric(
              std::make_shared<VarianceShareMetric>("phi_share", 4 * nb_tanks * max_episode_steps)),
          nb_kills_episode(0), nb_fires_episode(0), nb_hits_episode(0) {}

    std::vector<std::tuple<core::State, core::Reward, core::IsDone, core::IsTruncated>>
    TrainTankEnvironment::step(const float time_delta, const std::vector<core::Action> &actions) {

        already_done = done;

        std::vector rewards(nb_tanks, 0.f);
        std::vector truncated(nb_tanks, false);
        std::vector<model::RewardDetail> reward_details(nb_tanks);
        std::vector nb_fires_per_tank(nb_tanks, 0);
        std::vector nb_hits_per_tank(nb_tanks, 0);

        add_dry_share();

        if (potentials.empty()) potentials = aim_potentials();

        int nb_frames = 0;

        for (int frame = 0; frame < action_repeat && !is_episode_terminated(); frame++) {
            advance_frame(time_delta, frame == 0 ? actions : core::release_fire(actions));

            // the agents' visions are rendered once, after the window
            const auto frame_results = tick_frame();

            nb_frames++;
            nb_steps++;

            // the tanks' events are consumed every frame: tick() reads them
            apply_on_enemies<int>([&](const auto &tanks) {
                for (int i = 0; i < nb_tanks; i++) {
                    const bool has_hit = tanks[i]->consume_has_hit();
                    const bool has_kill = tanks[i]->consume_has_kill();
                    const bool has_fired = tanks[i]->consume_has_fire();

                    // a tank's rewards stop at its death frame
                    if (done[i]) continue;

                    const auto &[reward, is_done, is_truncated] = frame_results[i];

                    rewards[i] += reward;
                    truncated[i] = is_truncated;

                    const auto detail = tanks[i]->get_last_reward_detail();
                    reward_details[i].hit += detail.hit;
                    reward_details[i].kill += detail.kill;
                    reward_details[i].received += detail.received;
                    reward_details[i].death += detail.death;
                    reward_details[i].nb_fired_shells += detail.nb_fired_shells;
                    reward_details[i].landed_shells.insert(
                        reward_details[i].landed_shells.end(), detail.landed_shells.begin(),
                        detail.landed_shells.end());

                    if (has_hit) {
                        nb_hits_per_tanks[i]++;
                        nb_hits_per_tank[i]++;
                    }
                    if (has_kill) nb_kills_per_tanks[i]++;
                    if (has_fired) nb_fires_per_tank[i]++;

                    // detect death (kill or suicide)
                    if (is_done) {
                        if (!tanks[i]->is_suicide()) nb_kills_episode++;
                        done[i] = true;
                    }
                }
                return 0;
            });
        }

        // no hit can happen any more: the living tanks' values are cut
        if (are_all_dry())
            for (int i = 0; i < nb_tanks; i++)
                if (!done[i]) truncated[i] = true;

        for (int i = 0; i < nb_tanks; i++) {
            if (already_done[i]) continue;
            rewards[i] += (HIT_REWARD_SCALE - 1.f) * reward_details[i].hit
                          + (RECEIVED_REWARD_SCALE - 1.f) * reward_details[i].received;
        }

        // c (gamma Phi' (1 - end) - Phi)
        const auto next_potentials = aim_potentials();
        for (int i = 0; i < nb_tanks; i++) {
            if (already_done[i]) continue;
            const float next = done[i] || truncated[i] ? 0.f : next_potentials[i];
            const float shaping = AIM_POTENTIAL_SCALE * (discount_factor * next - potentials[i]);
            rewards[i] += shaping;

            potential_metric->add(potentials[i]);
            potential_share_metric->add(shaping, rewards[i]);
        }
        potentials = next_potentials;

        render_frame(true);
        auto states = read_states();

        // fire frequency (per second, per tank that acted this step)
        int nb_acting = 0, nb_fires = 0, nb_hits = 0;
        for (int i = 0; i < nb_tanks; i++) {
            if (already_done[i]) continue;
            nb_acting++;
            nb_fires += nb_fires_per_tank[i];
            nb_hits += nb_hits_per_tank[i];
        }

        if (nb_acting > 0 && nb_frames > 0)
            fire_metric->add(
                static_cast<float>(nb_fires)
                / (static_cast<float>(nb_acting * nb_frames) * wanted_frequency));

        nb_fires_episode += nb_fires;
        nb_hits_episode += nb_hits;
        step_reward_details = reward_details;

        std::vector<std::tuple<core::State, core::Reward, core::IsDone, core::IsTruncated>> result;
        result.reserve(nb_tanks);

        // log metrics
        for (int i = 0; i < nb_tanks; i++) {
            if (!already_done[i]) {
                reward_metric->add(rewards[i]);

                const auto &detail = reward_details[i];

                reward_hit_metric->add(HIT_REWARD_SCALE * detail.hit);
                reward_received_metric->add(RECEIVED_REWARD_SCALE * detail.received);

                if (!detail.landed_shells.empty()) {
                    float sum_miss_distance = 0.f;
                    for (const auto &landed: detail.landed_shells)
                        sum_miss_distance += landed.miss_distance;
                    miss_distance_metric->add(
                        sum_miss_distance / static_cast<float>(detail.landed_shells.size()));
                }

                if (done[i])
                    episode_step_mean_nb_metric->add(
                        static_cast<float>(nb_steps) * wanted_frequency);
            }

            result.emplace_back(std::move(states[i]), rewards[i], done[i], truncated[i]);
        }

        return result;
    }

    void TrainTankEnvironment::on_draw(
        const std::vector<std::tuple<std::string, glm::mat4>> &model_matrices) {}

    void TrainTankEnvironment::on_reset_physics(
        const std::unique_ptr<model::AbstractPhysicEngine> &engine) {

        // close the previous episode's counters (skip the very first reset)
        if (nb_steps > 0) {
            episode_duration_metric->add(static_cast<float>(nb_steps) * wanted_frequency);
            kill_metric->add(static_cast<float>(nb_kills_episode));

            // hit accuracy is undefined on an episode without a single fire
            if (nb_fires_episode > 0)
                hit_metric->add(
                    static_cast<float>(nb_hits_episode) / static_cast<float>(nb_fires_episode));
        }
        nb_kills_episode = 0;

        nb_steps = 0;

        already_done = std::vector(nb_tanks, false);
        done = std::vector(nb_tanks, false);

        nb_hits_per_tanks = std::vector(nb_tanks, 0);
        nb_kills_per_tanks = std::vector(nb_tanks, 0);

        nb_fires_episode = 0;
        nb_hits_episode = 0;

        potentials.clear();
    }

    std::vector<model::RewardDetail> TrainTankEnvironment::last_step_reward_details() const {
        return step_reward_details;
    }

    std::vector<AimGeometry> TrainTankEnvironment::aim_geometry(const float view_half_yaw) {
        return apply_on_enemies<std::vector<AimGeometry>>(
            [view_half_yaw](const std::vector<std::shared_ptr<model::EnemyTank>> &tanks) {
                const float view_half_pitch = view_half_yaw < std::numbers::pi_v<float>
                                                  ? view::DEFAULT_FOV / 2.f
                                                  : std::numbers::pi_v<float>;

                constexpr glm::vec4 origin(0.f, 0.f, 0.f, 1.f);

                std::vector<glm::vec3> positions;
                positions.reserve(tanks.size());
                for (const auto &tank: tanks)
                    positions.emplace_back(tank->get_chassis()->get_model_matrix() * origin);

                std::vector<AimGeometry> result;
                result.reserve(tanks.size());

                for (int i = 0; i < tanks.size(); i++) {
                    AimGeometry geometry{
                        .alive = !tanks[i]->is_dead(),
                        .distance = -1.f,
                        .yaw = 0.f,
                        .pitch = 0.f,
                        .best_angle = std::numbers::pi_v<float>,
                        .best_distance = -1.f,
                        .best_yaw = 0.f,
                        .best_pitch = 0.f,
                        .view_count = 0,
                        .turret_yaw = 0.f,
                        .view_distance = -1.f,
                        .view_yaw = 0.f,
                        .view_pitch = 0.f,
                        .canon_elevation = 0.f,
                        .canon_relative_elevation = 0.f,
                        .chassis_pitch = 0.f,
                        .chassis_roll = 0.f,
                        .nearest = -1,
                        .position_x = 0.f,
                        .position_z = 0.f,
                        .nearest_x = 0.f,
                        .nearest_z = 0.f,
                        .canon_heading = 0.f,
                        .chassis_heading = 0.f};

                    const auto canon_matrix = tanks[i]->get_canon()->get_model_matrix();
                    const auto chassis_matrix = tanks[i]->get_chassis()->get_model_matrix();
                    const auto canon_forward_in_chassis =
                        glm::inverse(chassis_matrix) * canon_matrix * glm::vec4(0.f, 0.f, 1.f, 0.f);
                    geometry.turret_yaw =
                        std::atan2(canon_forward_in_chassis.x, canon_forward_in_chassis.z);

                    const auto canon_forward =
                        glm::normalize(glm::vec3(canon_matrix * glm::vec4(0.f, 0.f, 1.f, 0.f)));
                    const auto chassis_forward =
                        glm::normalize(glm::vec3(chassis_matrix * glm::vec4(0.f, 0.f, 1.f, 0.f)));
                    const auto chassis_right =
                        glm::normalize(glm::vec3(chassis_matrix * glm::vec4(1.f, 0.f, 0.f, 0.f)));
                    geometry.canon_elevation = std::asin(std::clamp(canon_forward.y, -1.f, 1.f));
                    geometry.canon_relative_elevation = std::asin(
                        std::clamp(
                            glm::normalize(glm::vec3(canon_forward_in_chassis)).y, -1.f, 1.f));
                    geometry.chassis_pitch = std::asin(std::clamp(chassis_forward.y, -1.f, 1.f));
                    geometry.chassis_roll = std::asin(std::clamp(chassis_right.y, -1.f, 1.f));
                    const auto canon_pos = glm::vec3(canon_matrix * origin);
                    geometry.position_x = canon_pos.x;
                    geometry.position_z = canon_pos.z;
                    geometry.canon_heading = std::atan2(canon_forward.x, canon_forward.z);
                    geometry.chassis_heading = std::atan2(chassis_forward.x, chassis_forward.z);
                    const auto canon_inverse = glm::inverse(canon_matrix);

                    int nearest = -1;
                    for (int j = 0; j < tanks.size(); j++) {
                        if (j == i || tanks[j]->is_dead()) continue;
                        const float distance = glm::length(positions[j] - canon_pos);
                        if (nearest == -1 || distance < geometry.distance) {
                            nearest = j;
                            geometry.distance = distance;
                        }

                        const auto relative =
                            glm::normalize(glm::vec3(canon_inverse * glm::vec4(positions[j], 1.f)));
                        if (const float angle = std::acos(std::clamp(relative.z, -1.f, 1.f));
                            angle < geometry.best_angle) {
                            geometry.best_angle = angle;
                            geometry.best_distance = distance;
                            geometry.best_yaw = std::atan2(relative.x, relative.z);
                            geometry.best_pitch = std::asin(std::clamp(relative.y, -1.f, 1.f));
                        }

                        const float yaw = std::atan2(relative.x, relative.z);
                        const float pitch = std::asin(std::clamp(relative.y, -1.f, 1.f));
                        if (std::abs(yaw) <= view_half_yaw && std::abs(pitch) <= view_half_pitch)
                            geometry.view_count++;
                        if (std::abs(yaw) <= view_half_yaw && std::abs(pitch) <= view_half_pitch
                            && (geometry.view_distance < 0.f
                                || distance < geometry.view_distance)) {
                            geometry.view_distance = distance;
                            geometry.view_yaw = yaw;
                            geometry.view_pitch = pitch;
                        }
                    }

                    if (nearest != -1) {
                        geometry.nearest = nearest;
                        geometry.nearest_x = positions[nearest].x;
                        geometry.nearest_z = positions[nearest].z;
                        const auto relative =
                            glm::vec3(canon_inverse * glm::vec4(positions[nearest], 1.f));
                        geometry.yaw = std::atan2(relative.x, relative.z);
                        geometry.pitch = std::atan2(
                            relative.y,
                            std::sqrt(relative.x * relative.x + relative.z * relative.z));
                    }

                    result.push_back(geometry);
                }

                return result;
            });
    }

    std::vector<float> TrainTankEnvironment::aim_potentials() {
        const auto clears = [this](const glm::vec3 from, const glm::vec3 to) {
            return clears_scenery(from, to);
        };

        return apply_on_enemies<std::vector<float>>(
            [&clears](const std::vector<std::shared_ptr<model::EnemyTank>> &tanks) {
                constexpr glm::vec4 origin(0.f, 0.f, 0.f, 1.f);

                std::vector<float> result(tanks.size(), 0.f);

                for (int i = 0; i < tanks.size(); i++) {
                    if (tanks[i]->is_dead()) continue;

                    const auto canon_matrix = tanks[i]->get_canon()->get_model_matrix();
                    const auto pivot = glm::vec3(canon_matrix * origin);

                    std::shared_ptr<model::Item> nearest;
                    float nearest_distance = 0.f;
                    for (int j = 0; j < tanks.size(); j++) {
                        if (j == i || tanks[j]->is_dead()) continue;
                        const auto chassis = tanks[j]->get_chassis();
                        const float distance =
                            glm::distance(glm::vec3(chassis->get_model_matrix() * origin), pivot);
                        if (!nearest || distance < nearest_distance) {
                            nearest = chassis;
                            nearest_distance = distance;
                        }
                    }

                    // no living enemy: nothing to aim at
                    if (!nearest) continue;

                    const auto axis = glm::normalize(glm::vec3(canon_matrix * FORWARD));

                    result[i] = -aim_error(pivot, axis, led_position(nearest, pivot), clears)
                                / std::numbers::pi_v<float>;
                }

                return result;
            });
    }

    std::vector<std::shared_ptr<model::Item>> TrainTankEnvironment::lay_targets() {
        const auto clears = [this](const glm::vec3 from, const glm::vec3 to) {
            return clears_scenery(from, to);
        };

        return apply_on_enemies<std::vector<std::shared_ptr<model::Item>>>(
            [&clears](const std::vector<std::shared_ptr<model::EnemyTank>> &tanks) {
                std::vector<std::shared_ptr<model::Item>> result(tanks.size());

                for (int i = 0; i < tanks.size(); i++) {
                    if (tanks[i]->is_dead()) continue;

                    const auto pivot =
                        glm::vec3(tanks[i]->get_canon()->get_model_matrix() * ORIGIN);

                    std::vector<std::pair<float, std::shared_ptr<model::Item>>> enemies;
                    for (int j = 0; j < tanks.size(); j++) {
                        if (j == i || tanks[j]->is_dead()) continue;
                        const auto chassis = tanks[j]->get_chassis();
                        enemies.emplace_back(
                            glm::distance(glm::vec3(chassis->get_model_matrix() * ORIGIN), pivot),
                            chassis);
                    }
                    std::ranges::sort(enemies, {}, [](const auto &enemy) { return enemy.first; });

                    for (const auto &[distance, chassis]: enemies)
                        if (low_arc_direction(pivot, led_position(chassis, pivot), clears)) {
                            result[i] = chassis;
                            break;
                        }
                }

                return result;
            });
    }

    std::vector<core::Action> TrainTankEnvironment::lay_actions(
        const std::vector<std::shared_ptr<model::Item>> &targets,
        const std::vector<float> &yaw_offsets) {
        const float turret_step = model::ENEMY_TURRET_RADIAL_VELOCITY * wanted_frequency;
        const float canon_step = model::ENEMY_CANON_RADIAL_VELOCITY * wanted_frequency;

        return apply_on_enemies<std::vector<core::Action>>(
            [&](const std::vector<std::shared_ptr<model::EnemyTank>> &tanks) {
                constexpr auto open = [](glm::vec3, glm::vec3) { return true; };

                std::vector<core::Action> actions(
                    tanks.size(), core::Action{
                                      .left_joystick = {.x = 0.f, .y = 0.f},
                                      .right_joystick = {.x = 0.f, .y = 0.f},
                                      .fire_button = {false},
                                      .zoom_button = {false}});

                for (int i = 0; i < tanks.size(); i++) {
                    if (!targets[i] || tanks[i]->is_dead()) continue;

                    // the pivot moves with the turret: the launch direction is read every frame
                    const auto canon_matrix = tanks[i]->get_canon()->get_model_matrix();
                    const auto pivot = glm::vec3(canon_matrix * ORIGIN);
                    const auto launch =
                        low_arc_direction(pivot, led_position(targets[i], pivot), open);
                    if (!launch) continue;

                    const auto axis = glm::normalize(glm::vec3(canon_matrix * FORWARD));
                    const float launch_elevation = std::asin(std::clamp(launch->y, -1.f, 1.f));
                    const float yaw = std::remainder(
                        std::atan2(launch->x, launch->z) + yaw_offsets[i]
                            - std::atan2(axis.x, axis.z),
                        TWO_PI);
                    const float elevation =
                        launch_elevation - std::asin(std::clamp(axis.y, -1.f, 1.f));

                    // the set point turns by -x and -y times the hinge's step per frame
                    actions[i].right_joystick = {
                        .x = std::clamp(-LAY_GAIN * yaw / turret_step, -1.f, 1.f),
                        .y = std::clamp(-LAY_GAIN * elevation / canon_step, -1.f, 1.f)};
                }

                return actions;
            });
    }

    std::vector<core::State> TrainTankEnvironment::reset_laid(
        const float new_spawn_width, const float new_spawn_height,
        const std::vector<model::ShellEconomy> &shell_economies,
        const std::vector<float> &yaw_offsets) {
        reset(new_spawn_width, new_spawn_height, shell_economies);

        // the policy's own aim commands turn the guns, the wheels idle
        const auto targets = lay_targets();
        const int nb_lay_frames = static_cast<int>(LAY_SECONDS / wanted_frequency);
        for (int frame = 0; frame < nb_lay_frames; frame++)
            advance_frame(wanted_frequency, lay_actions(targets, yaw_offsets));

        // two renders, as after a reset: the visions read hold the laid guns
        for (int i = 0; i < 2; i++) render_frame(true);

        return read_states();
    }

    std::vector<std::optional<WreckSighting>> TrainTankEnvironment::wreck_sightings() {
        return apply_on_enemies<std::vector<std::optional<WreckSighting>>>(
            [](const std::vector<std::shared_ptr<model::EnemyTank>> &tanks) {
                constexpr glm::vec4 origin(0.f, 0.f, 0.f, 1.f);

                std::vector<glm::vec3> positions;
                positions.reserve(tanks.size());
                for (const auto &tank: tanks)
                    positions.emplace_back(tank->get_chassis()->get_model_matrix() * origin);

                std::vector<std::optional<WreckSighting>> result(tanks.size());

                for (int i = 0; i < tanks.size(); i++) {
                    if (tanks[i]->is_dead()) continue;

                    const auto canon_matrix = tanks[i]->get_canon()->get_model_matrix();
                    const auto canon_pos = glm::vec3(canon_matrix * origin);
                    const auto canon_inverse = glm::inverse(canon_matrix);

                    for (int j = 0; j < tanks.size(); j++) {
                        if (j == i || !tanks[j]->is_dead()) continue;

                        const auto relative =
                            glm::normalize(glm::vec3(canon_inverse * glm::vec4(positions[j], 1.f)));
                        const float angle = std::acos(std::clamp(relative.z, -1.f, 1.f));
                        if (!result[i] || angle < result[i]->angle)
                            result[i] = WreckSighting{
                                .angle = angle, .distance = glm::length(positions[j] - canon_pos)};
                    }
                }

                return result;
            });
    }

    bool TrainTankEnvironment::are_all_done() {
        return std::accumulate(
            done.begin(), done.end(), true,
            [](const int acc, const bool curr_done) { return acc && curr_done; });
    }

    bool TrainTankEnvironment::are_all_dry() {
        return apply_on_enemies<bool>([](const auto &tanks) {
            return std::ranges::none_of(tanks, [&tanks](const auto &tank) {
                return tank->can_still_hit(tanks)
                       || (!tank->is_dead() && !tank->is_out_of_shells());
            });
        });
    }

    void TrainTankEnvironment::add_dry_share() {
        const auto [nb_living, nb_dry] =
            apply_on_enemies<std::pair<int, int>>([](const auto &tanks) {
                int living = 0, dry = 0;
                for (const auto &tank: tanks) {
                    if (tank->is_dead()) continue;
                    living++;
                    if (tank->is_out_of_shells()) dry++;
                }
                return std::pair{living, dry};
            });

        if (nb_living > 0)
            dry_metric->add(static_cast<float>(nb_dry) / static_cast<float>(nb_living));
    }

    bool TrainTankEnvironment::is_episode_terminated() {
        return are_all_done() || are_all_dry() || nb_steps > max_episode_steps;
    }

    void TrainTankEnvironment::on_reset_drawables(
        const std::unique_ptr<model::AbstractPhysicEngine> &engine) {}

    void TrainTankEnvironment::reset_singleton() {
        utils::Singleton<utils::Cache<std::shared_ptr<model::Shape>>>::get_singleton()->clear();
        utils::Singleton<utils::Cache<std::shared_ptr<model::Shape>>>::reset_singleton();
    }

    std::vector<std::shared_ptr<AbstractMetric>> TrainTankEnvironment::get_metrics() const {
        return {
            reward_metric,
            reward_hit_metric,
            reward_received_metric,
            miss_distance_metric,
            fire_metric,
            hit_metric,
            kill_metric,
            episode_duration_metric,
            dry_metric};
    }

    std::vector<std::shared_ptr<AbstractMetric>>
    TrainTankEnvironment::get_csv_only_metrics() const {
        return {episode_step_mean_nb_metric, potential_metric, potential_share_metric};
    }

}// namespace arenai::agent
