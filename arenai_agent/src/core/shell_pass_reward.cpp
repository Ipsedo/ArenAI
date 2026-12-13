#include "./shell_pass_reward.h"

#include <cmath>

namespace arenai::agent {

    namespace {
        constexpr float PEAK = 1.f;
        // m
        constexpr float PEAK_WIDTH = 2.f;
        constexpr float WELL_DEPTH = 0.1f;
        // m
        constexpr float WELL_WIDTH = 15.f;

        float bell(const float distance, const float width) {
            return std::exp(-distance * distance / (2.f * width * width));
        }
    }// namespace

    float ShellPassReward::operator()(const float passing_distance) const {
        return PEAK * bell(passing_distance, PEAK_WIDTH)
               - WELL_DEPTH * (1.f - bell(passing_distance, WELL_WIDTH));
    }

}// namespace arenai::agent
