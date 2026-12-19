#ifndef ARENAI_AGENT_HOST_RANGE_PAIR_LAYOUT_H
#define ARENAI_AGENT_HOST_RANGE_PAIR_LAYOUT_H

#include <random>
#include <vector>

#include <arenai_core/spawn_layout.h>

#include "./episode_shooting.h"

namespace arenai::agent {

    // cells of the 4 x 4 grid of 1 km over the arena, one pair per cell
    constexpr int RANGE_PAIR_CELLS = 16;

    // tanks 2p and 2p + 1: pair p, pair_distances[p] apart, in cell p of the grid
    class RangePairLayout final : public core::AbstractSpawnLayout {
    public:
        explicit RangePairLayout(std::vector<float> pair_distances);

        std::vector<glm::vec2> positions(
            int nb_tanks, const core::AbstractLineOfFire &line_of_fire,
            std::mt19937 &rng) const override;

    private:
        std::vector<float> pair_distances;
    };

    std::vector<EpisodeShooting> pair_shootings(const std::vector<EpisodeShooting> &tank_shootings);

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_RANGE_PAIR_LAYOUT_H
