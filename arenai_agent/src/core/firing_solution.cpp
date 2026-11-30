#include "./firing_solution.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <arenai_model/constants.h>

namespace arenai::agent {

    namespace {
        constexpr float PI = std::numbers::pi_v<float>;
        // rad, half-width of a tank at 400 m
        constexpr float PROFILE_FLOOR = 0.5f * PI / 180.f;

        // 1 under the floor, 0 at pi, linear in the log of the error
        float profile(const float error) {
            return 1.f
                   - std::log(std::max(error, PROFILE_FLOOR) / PROFILE_FLOOR)
                         / std::log(PI / PROFILE_FLOOR);
        }

        // rad above the horizon, nullopt beyond range or straight above / below
        std::optional<float> low_elevation(const glm::vec3 &offset) {
            constexpr float squared_speed = model::SHELL_SPEED * model::SHELL_SPEED;
            constexpr float g = model::GRAVITY;

            const float x = std::sqrt(offset.x * offset.x + offset.z * offset.z);
            const float y = offset.y;
            const float discriminant =
                squared_speed * squared_speed - g * (g * x * x + 2.f * y * squared_speed);
            if (x <= 0.f || discriminant < 0.f) return std::nullopt;

            // (v^2 - sqrt(D)) / (g x), rationalised against cancellation
            return std::atan(
                (g * x * x + 2.f * y * squared_speed)
                / (x * (squared_speed + std::sqrt(discriminant))));
        }
    }// namespace

    FiringSolution::FiringSolution(const glm::vec3 &pivot, const glm::vec3 &target)
        : heading(std::atan2(target.x - pivot.x, target.z - pivot.z)),
          elevation(low_elevation(target - pivot)) {}

    float FiringSolution::aim_quality(const glm::vec3 &axis) const {
        if (!elevation) return 0.f;

        const float yaw_error = std::remainder(std::atan2(axis.x, axis.z) - heading, 2.f * PI);
        const float elevation_error = std::asin(std::clamp(axis.y, -1.f, 1.f)) - *elevation;

        return 0.5f * (profile(std::abs(yaw_error)) + profile(std::abs(elevation_error)));
    }

}// namespace arenai::agent
