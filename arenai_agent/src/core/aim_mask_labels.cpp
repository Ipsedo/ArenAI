#include "./aim_mask_labels.h"

#include <algorithm>
#include <cmath>

namespace arenai::agent {

    namespace {
        // m, the footprint of a tank seen from the side
        constexpr float FOOTPRINT_HALF_LENGTH = 3.5f;
        constexpr float FOOTPRINT_HALF_HEIGHT = 1.5f;

        int cell_of(const float ndc, const int size) {
            return std::clamp(
                static_cast<int>(std::floor((ndc + 1.f) / 2.f * static_cast<float>(size))), 0,
                size - 1);
        }
    }// namespace

    std::optional<ViewSighting>
    view_sighting(const glm::mat4 &view_projection, const glm::vec3 &centre, const bool in_sight) {
        const auto clip = view_projection * glm::vec4(centre, 1.f);
        if (clip.w <= 0.f) return std::nullopt;

        const float x = clip.x / clip.w, y = clip.y / clip.w;
        if (std::abs(x) >= 1.f || std::abs(y) >= 1.f) return std::nullopt;

        // the view is a rotation: the norm of a row is the projection scale of that axis
        const float half_x = FOOTPRINT_HALF_LENGTH
                             * glm::length(glm::vec3(glm::transpose(view_projection)[0])) / clip.w;
        const float half_y = FOOTPRINT_HALF_HEIGHT
                             * glm::length(glm::vec3(glm::transpose(view_projection)[1])) / clip.w;

        return ViewSighting{
            .left = x - half_x,
            .right = x + half_x,
            .bottom = y - half_y,
            .top = y + half_y,
            .in_sight = in_sight};
    }

    AimMaskLabels aim_mask_labels(
        const std::vector<std::optional<std::vector<ViewSighting>>> &sightings, const int rows,
        const int columns) {
        const auto nb_tanks = static_cast<int64_t>(sightings.size());

        auto labels = torch::zeros({nb_tanks, rows, columns});
        auto ambiguous = torch::zeros({nb_tanks, rows, columns});
        auto alive = torch::zeros({nb_tanks, 1, 1});

        auto label = labels.accessor<float, 3>();
        auto doubt = ambiguous.accessor<float, 3>();
        auto live = alive.accessor<float, 3>();

        for (int64_t tank = 0; tank < nb_tanks; tank++) {
            if (!sightings[tank].has_value()) continue;
            live[tank][0][0] = 1.f;

            for (const auto &sighting: *sightings[tank]) {
                auto &target = sighting.in_sight ? label : doubt;

                // image rows go down
                for (int r = cell_of(-sighting.top, rows); r <= cell_of(-sighting.bottom, rows);
                     r++)
                    for (int c = cell_of(sighting.left, columns);
                         c <= cell_of(sighting.right, columns); c++)
                        target[tank][r][c] = 1.f;
            }
        }

        // a labelled cell is never ambiguous
        return {.labels = labels, .weights = alive * (1.f - ambiguous * (1.f - labels))};
    }

}// namespace arenai::agent
