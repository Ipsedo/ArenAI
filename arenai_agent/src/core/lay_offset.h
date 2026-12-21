#ifndef ARENAI_AGENT_HOST_LAY_OFFSET_H
#define ARENAI_AGENT_HOST_LAY_OFFSET_H

#include <random>

namespace arenai::agent {

    // rad, signed: magnitude log-uniform from 0.1 deg to 180 deg, side drawn
    float sample_lay_offset(std::mt19937 &rng);

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_LAY_OFFSET_H
