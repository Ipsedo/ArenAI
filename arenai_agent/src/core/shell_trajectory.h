#ifndef ARENAI_SHELL_TRAJECTORY_H
#define ARENAI_SHELL_TRAJECTORY_H

#include <glm/glm.hpp>

#include <arenai_model/engine.h>

namespace arenai::agent {

    // ballistic path of a shell leaving the muzzle, under gravity, without drag
    class ShellTrajectory {
    public:
        // m, m/s
        ShellTrajectory(const glm::vec3 &muzzle, const glm::vec3 &velocity);

        // tank centred at target, launch direction dispersed by an isotropic normal of sigma rad
        float hit_probability(const glm::vec3 &target, float sigma) const;

        // nothing but the tank at target (within tolerance m) cuts the path up to its closest approach
        bool is_clear(
            const glm::vec3 &target, const model::AbstractPhysicEngine &engine,
            float tolerance) const;

    private:
        glm::vec3 muzzle;
        glm::vec3 velocity;

        glm::vec3 position(float time) const;
        glm::vec3 velocity_at(float time) const;

        // s, 0 when the target lies behind the muzzle
        float closest_approach_time(const glm::vec3 &target) const;
    };

}// namespace arenai::agent

#endif//ARENAI_SHELL_TRAJECTORY_H
