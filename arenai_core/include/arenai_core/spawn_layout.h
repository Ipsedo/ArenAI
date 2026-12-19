#ifndef ARENAI_SPAWN_LAYOUT_H
#define ARENAI_SPAWN_LAYOUT_H

#include <random>
#include <vector>

#include <glm/glm.hpp>

namespace arenai::core {

    class AbstractLineOfFire {
    public:
        // nothing of the relief or decor crosses [from, to], both 3 m above ground
        virtual bool is_clear(glm::vec2 from, glm::vec2 to) const = 0;
        virtual ~AbstractLineOfFire() = default;
    };

    class AbstractSpawnLayout {
    public:
        // tank i at result[i] (x, z)
        virtual std::vector<glm::vec2> positions(
            int nb_tanks, const AbstractLineOfFire &line_of_fire, std::mt19937 &rng) const = 0;
        virtual ~AbstractSpawnLayout() = default;
    };

    // tanks over a centred width x height square, 0.6 sqrt(width height / nb_tanks) apart
    class SpacedSquareLayout final : public AbstractSpawnLayout {
    public:
        SpacedSquareLayout(float width, float height);

        std::vector<glm::vec2> positions(
            int nb_tanks, const AbstractLineOfFire &line_of_fire, std::mt19937 &rng) const override;

    private:
        float width;
        float height;
    };

}// namespace arenai::core

#endif// ARENAI_SPAWN_LAYOUT_H
