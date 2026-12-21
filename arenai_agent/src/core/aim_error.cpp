#include "./aim_error.h"

#include <cmath>
#include <numbers>

#include <arenai_model/constants.h>

namespace arenai::agent {

    namespace {
        constexpr float SQUARED_SPEED = model::SHELL_SPEED * model::SHELL_SPEED;

        // the arc is checked between 5 % and 95 % of its flight, through 16 points
        constexpr int NB_ARC_POINTS = 16;
        constexpr float FIRST_ARC_FRACTION = 0.05f;
        constexpr float LAST_ARC_FRACTION = 0.95f;

        struct Elevations {
            // rad above the horizon
            float low;
            float high;
        };

        std::optional<Elevations> elevations(const float horizontal, const float height) {
            constexpr float g = model::GRAVITY;
            const float discriminant =
                SQUARED_SPEED * SQUARED_SPEED
                - g * (g * horizontal * horizontal + 2.f * height * SQUARED_SPEED);
            if (horizontal <= 0.f || discriminant < 0.f) return std::nullopt;

            const float root = std::sqrt(discriminant);
            // (v^2 - sqrt(D)) / (g x), rationalised against cancellation
            return Elevations{
                .low = std::atan(
                    (g * horizontal * horizontal + 2.f * height * SQUARED_SPEED)
                    / (horizontal * (SQUARED_SPEED + root))),
                .high = std::atan((SQUARED_SPEED + root) / (g * horizontal))};
        }

        glm::vec3 launch_direction(const float elevation, const float heading) {
            return {
                std::cos(elevation) * std::sin(heading), std::sin(elevation),
                std::cos(elevation) * std::cos(heading)};
        }

        bool arc_clears(
            const glm::vec3 &pivot, const glm::vec3 &direction, const float horizontal,
            const SegmentClearance &clears) {
            const auto velocity = direction * model::SHELL_SPEED;
            const float flight =
                horizontal
                / (model::SHELL_SPEED * glm::length(glm::vec2(direction.x, direction.z)));

            const auto point = [&](const int index) {
                const float t =
                    flight
                    * (FIRST_ARC_FRACTION
                       + (LAST_ARC_FRACTION - FIRST_ARC_FRACTION) * static_cast<float>(index)
                             / static_cast<float>(NB_ARC_POINTS - 1));
                return pivot + velocity * t - glm::vec3(0.f, 0.5f * model::GRAVITY * t * t, 0.f);
            };

            for (int i = 0; i + 1 < NB_ARC_POINTS; i++)
                if (!clears(point(i), point(i + 1))) return false;
            return true;
        }
    }// namespace

    std::optional<glm::vec3> low_arc_direction(
        const glm::vec3 &pivot, const glm::vec3 &target, const SegmentClearance &clears) {
        const auto offset = target - pivot;
        const float horizontal = std::sqrt(offset.x * offset.x + offset.z * offset.z);

        const auto arcs = elevations(horizontal, offset.y);
        if (!arcs) return std::nullopt;

        const auto direction = launch_direction(arcs->low, std::atan2(offset.x, offset.z));
        if (!arc_clears(pivot, direction, horizontal, clears)) return std::nullopt;
        return direction;
    }

    float aim_error(
        const glm::vec3 &pivot, const glm::vec3 &axis, const glm::vec3 &target,
        const SegmentClearance &clears) {
        const auto offset = target - pivot;
        const float horizontal = std::sqrt(offset.x * offset.x + offset.z * offset.z);

        const auto arcs = elevations(horizontal, offset.y);
        if (!arcs) return std::numbers::pi_v<float>;

        const float heading = std::atan2(offset.x, offset.z);
        for (const float elevation: {arcs->low, arcs->high})
            if (const auto direction = launch_direction(elevation, heading);
                arc_clears(pivot, direction, horizontal, clears))
                return std::atan2(
                    glm::length(glm::cross(axis, direction)), glm::dot(axis, direction));

        return std::numbers::pi_v<float>;
    }

}// namespace arenai::agent
