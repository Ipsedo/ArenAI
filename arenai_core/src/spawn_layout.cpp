#include <arenai_core/spawn_layout.h>

#include "./spawn_placement.h"

namespace arenai::core {

    SpacedSquareLayout::SpacedSquareLayout(const float width, const float height)
        : width(width), height(height) {}

    std::vector<glm::vec2> SpacedSquareLayout::positions(
        const int nb_tanks, const AbstractLineOfFire &line_of_fire, std::mt19937 &rng) const {
        return spaced_positions(nb_tanks, width, height, rng);
    }

}// namespace arenai::core
