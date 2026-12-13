#include "./firing_solution.h"

#include <cmath>

#include <arenai_model/constants.h>

namespace arenai::agent {

    namespace {
        // m, miss of the gun line at the target's range
        constexpr float MISS_WIDTH = 2.f;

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

        // unit launch direction, nullopt when unreachable
        std::optional<glm::vec3> launch_direction(const glm::vec3 &offset) {
            const auto elevation = low_elevation(offset);
            if (!elevation) return std::nullopt;

            const float heading = std::atan2(offset.x, offset.z);
            return glm::vec3(
                std::cos(*elevation) * std::sin(heading), std::sin(*elevation),
                std::cos(*elevation) * std::cos(heading));
        }
    }// namespace

    FiringSolution::FiringSolution(const glm::vec3 &pivot, const glm::vec3 &target)
        : range(glm::distance(pivot, target)), direction(launch_direction(target - pivot)) {}

    float FiringSolution::aim_quality(const glm::vec3 &axis) const {
        if (!direction) return 0.f;

        const float error =
            std::atan2(glm::length(glm::cross(axis, *direction)), glm::dot(axis, *direction));
        const float miss = range * error;

        return std::exp(-miss * miss / (2.f * MISS_WIDTH * MISS_WIDTH));
    }

}// namespace arenai::agent
