#ifndef ARENAI_AIM_ERROR_H
#define ARENAI_AIM_ERROR_H

#include <functional>

#include <glm/glm.hpp>

namespace arenai::agent {

    // true when the segment [from, to] (m, world) is open to a shell
    using SegmentClearance = std::function<bool(glm::vec3, glm::vec3)>;

    // rad from the axis to the launch toward target: low arc if it clears, else high, else pi
    float aim_error(
        const glm::vec3 &pivot, const glm::vec3 &axis, const glm::vec3 &target,
        const SegmentClearance &clears);

}// namespace arenai::agent

#endif//ARENAI_AIM_ERROR_H
