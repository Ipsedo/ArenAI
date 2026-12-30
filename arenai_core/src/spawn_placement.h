#ifndef ARENAI_SPAWN_PLACEMENT_H
#define ARENAI_SPAWN_PLACEMENT_H

#include <random>
#include <vector>

#include <glm/glm.hpp>

#include <arenai_core/spawn_area.h>

namespace arenai::core {
    // kappa: minimal distance between two tanks over sqrt(w * h / count)
    constexpr float SPACING_FRACTION = 0.6f;

    // tank positions (x, z) at least SPACING_FRACTION * sqrt(w * h / count) apart
    std::vector<glm::vec2> spaced_positions(int count, const SpawnArea &area, std::mt19937 &rng);
}// namespace arenai::core

#endif// ARENAI_SPAWN_PLACEMENT_H
