#include "./range_pair_layout.h"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>

namespace arenai::agent {

    namespace {
        constexpr int GRID_COLUMNS = 4;
        // m
        constexpr float CELL_SIZE = 1000.f;
        // axis angles tried around one centre before the centre is redrawn
        constexpr int ANGLES_PER_CENTRE = 32;
    }// namespace

    RangePairLayout::RangePairLayout(std::vector<float> pair_distances)
        : pair_distances(std::move(pair_distances)) {}

    std::vector<glm::vec2> RangePairLayout::positions(
        const int nb_tanks, const core::AbstractLineOfFire &line_of_fire, std::mt19937 &rng) const {
        const int nb_pairs = static_cast<int>(pair_distances.size());
        if (nb_tanks != 2 * nb_pairs || nb_pairs > RANGE_PAIR_CELLS)
            throw std::invalid_argument(
                "range pairs: " + std::to_string(nb_tanks) + " tanks for "
                + std::to_string(nb_pairs) + " pairs on " + std::to_string(RANGE_PAIR_CELLS)
                + " cells");

        std::uniform_real_distribution angle_distribution(0.f, 2.f * std::numbers::pi_v<float>);

        std::vector<glm::vec2> result;
        result.reserve(nb_tanks);

        for (int p = 0; p < nb_pairs; p++) {
            const float half_distance = pair_distances[p] / 2.f;
            const glm::vec2 cell_centre(
                (static_cast<float>(p % GRID_COLUMNS) - (GRID_COLUMNS - 1) / 2.f) * CELL_SIZE,
                (static_cast<float>(p / GRID_COLUMNS) - (GRID_COLUMNS - 1) / 2.f) * CELL_SIZE);

            // a redrawn centre keeps both tanks inside the cell
            std::uniform_real_distribution offset_distribution(
                -CELL_SIZE / 2.f + half_distance, CELL_SIZE / 2.f - half_distance);

            glm::vec2 centre = cell_centre;
            while (true) {
                bool placed = false;
                for (int attempt = 0; attempt < ANGLES_PER_CENTRE && !placed; attempt++) {
                    const float angle = angle_distribution(rng);
                    const glm::vec2 axis(std::cos(angle), std::sin(angle));
                    const glm::vec2 first = centre - half_distance * axis;
                    const glm::vec2 second = centre + half_distance * axis;
                    if (line_of_fire.is_clear(first, second)) {
                        result.push_back(first);
                        result.push_back(second);
                        placed = true;
                    }
                }
                if (placed) break;

                const float offset_x = offset_distribution(rng);
                centre = cell_centre + glm::vec2(offset_x, offset_distribution(rng));
            }
        }

        return result;
    }

    std::vector<EpisodeShooting>
    pair_shootings(const std::vector<EpisodeShooting> &tank_shootings) {
        std::vector<EpisodeShooting> result;
        result.reserve(tank_shootings.size() / 2);
        for (std::size_t p = 0; 2 * p + 1 < tank_shootings.size(); p++)
            result.push_back(
                {.nb_hits = tank_shootings[2 * p].nb_hits + tank_shootings[2 * p + 1].nb_hits,
                 .nb_shells =
                     tank_shootings[2 * p].nb_shells + tank_shootings[2 * p + 1].nb_shells});
        return result;
    }

}// namespace arenai::agent
