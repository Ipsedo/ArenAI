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

        // in [0, 1]; unit gun axis, world; 0 when the target is out of range
        float aim_quality(const glm::vec3 &axis) const;

    private:
        // rad
        float heading;
        std::optional<float> elevation;
    };

}// namespace arenai::agent

#endif//ARENAI_FIRING_SOLUTION_H
