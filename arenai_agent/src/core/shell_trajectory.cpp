#include "./shell_trajectory.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <arenai_model/constants.h>

namespace arenai::agent {

    namespace {
        const glm::vec3 GRAVITY_ACCELERATION(0.f, -model::GRAVITY, 0.f);
        // m, orientation average of the 3.4 m half-width and 4.7 m half-length
        constexpr float TANK_HALF_WIDTH = 4.f;
        // m, wheel bottom -2.24 m to turret top +2.65 m around the chassis origin
        constexpr float TANK_HALF_HEIGHT = 2.4f;
        constexpr int NEWTON_ITERATIONS = 6;
        // s, chord sagitta g dt^2 / 8 below 8 cm
        constexpr float CLEARANCE_SEGMENT_SECONDS = 0.25f;

        float normal_cdf(const float x) {
            return 0.5f * std::erfc(-x / std::numbers::sqrt2_v<float>);
        }

        // probability that a normal miss of mean miss and std scale falls in [-half, half]
        float interval_probability(const float miss, const float half, const float scale) {
            return normal_cdf((half - miss) / scale) - normal_cdf((-half - miss) / scale);
        }
    }// namespace

    ShellTrajectory::ShellTrajectory(const glm::vec3 &muzzle, const glm::vec3 &velocity)
        : muzzle(muzzle), velocity(velocity) {}

    glm::vec3 ShellTrajectory::position(const float time) const {
        return muzzle + velocity * time + 0.5f * GRAVITY_ACCELERATION * time * time;
    }

    glm::vec3 ShellTrajectory::velocity_at(const float time) const {
        return velocity + GRAVITY_ACCELERATION * time;
    }

    float ShellTrajectory::closest_approach_time(const glm::vec3 &target) const {
        // Newton on f(t) = (p(t) - target) . v(t), from the straight-line closest time
        float time =
            std::max(0.f, glm::dot(target - muzzle, velocity) / glm::dot(velocity, velocity));
        for (int i = 0; i < NEWTON_ITERATIONS; i++) {
            const auto offset = position(time) - target;
            const auto speed = velocity_at(time);
            const float slope = glm::dot(speed, speed) + glm::dot(offset, GRAVITY_ACCELERATION);
            time = std::max(0.f, time - glm::dot(offset, speed) / slope);
        }
        return time;
    }

    float ShellTrajectory::hit_probability(const glm::vec3 &target, const float sigma) const {
        const float time = closest_approach_time(target);
        if (time <= 0.f) return 0.f;

        const auto forward = glm::normalize(velocity_at(time));
        const auto horizontal = glm::cross(glm::vec3(0.f, 1.f, 0.f), forward);
        const auto lateral =
            glm::length(horizontal) > 1e-6f ? glm::normalize(horizontal) : glm::vec3(1.f, 0.f, 0.f);
        const auto vertical = glm::cross(forward, lateral);

        const auto miss = position(time) - target;
        const float scale = sigma * glm::length(target - muzzle);

        return interval_probability(glm::dot(miss, lateral), TANK_HALF_WIDTH, scale)
               * interval_probability(glm::dot(miss, vertical), TANK_HALF_HEIGHT, scale);
    }

    bool ShellTrajectory::is_clear(
        const glm::vec3 &target, const model::AbstractPhysicEngine &engine,
        const float tolerance) const {
        const float end = closest_approach_time(target);

        for (float start = 0.f; start < end; start += CLEARANCE_SEGMENT_SECONDS)
            if (const auto hit = engine.ray_cast(
                    position(start), position(std::min(start + CLEARANCE_SEGMENT_SECONDS, end))))
                return glm::length(*hit - target) < tolerance;

        return true;
    }

}// namespace arenai::agent
