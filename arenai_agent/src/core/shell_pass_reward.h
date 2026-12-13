#ifndef ARENAI_SHELL_PASS_REWARD_H
#define ARENAI_SHELL_PASS_REWARD_H

namespace arenai::agent {

    // reward of a landed shell: a peak where it passes through an enemy centre, a well far from any
    class ShellPassReward {
    public:
        // m, the shell's line of flight to the nearest enemy centre
        float operator()(float passing_distance) const;
    };

}// namespace arenai::agent

#endif//ARENAI_SHELL_PASS_REWARD_H
