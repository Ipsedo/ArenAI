#ifndef ARENAI_FIRING_SOLUTION_H
#define ARENAI_FIRING_SOLUTION_H

#include <optional>

#include <glm/glm.hpp>

namespace arenai::agent {

    // low ballistic launch at model::SHELL_SPEED from a gun pivot to a target, without drag
    class FiringSolution {
    public:
        // m, world
        FiringSolution(const glm::vec3 &pivot, const glm::vec3 &target);

        // m, the gun line's miss at the target's range, infinity when unreachable; unit axis, world
        float miss(const glm::vec3 &axis) const;

    private:
        // m
        float range;
        // unit, world
        std::optional<glm::vec3> direction;
    };

}// namespace arenai::agent

#endif//ARENAI_FIRING_SOLUTION_H
