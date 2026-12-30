#include "./spawn_placement.h"

#include <cmath>

namespace arenai::core {

    std::vector<glm::vec2>
    spaced_positions(const int count, const SpawnArea &area, std::mt19937 &rng) {
        const auto &[center, width, height] = area;
        const float min_distance =
            count > 0 ? SPACING_FRACTION * std::sqrt(width * height / static_cast<float>(count))
                      : 0.f;
        const int max_rejections = 100 * count;

        std::uniform_real_distribution x_dist(-width / 2.f, width / 2.f);
        std::uniform_real_distribution z_dist(-height / 2.f, height / 2.f);

        std::vector<glm::vec2> positions;
        positions.reserve(count);

        int rejections = 0;
        while (static_cast<int>(positions.size()) < count) {
            const glm::vec2 candidate = center + glm::vec2(x_dist(rng), z_dist(rng));

            bool accepted = true;
            for (const auto &position: positions)
                if (glm::distance(candidate, position) < min_distance) {
                    accepted = false;
                    break;
                }

            if (accepted) {
                positions.push_back(candidate);
                rejections = 0;
            } else if (++rejections >= max_rejections) {
                // jammed layout: redraw from scratch
                positions.clear();
                rejections = 0;
            }
        }

        return positions;
    }

}// namespace arenai::core
