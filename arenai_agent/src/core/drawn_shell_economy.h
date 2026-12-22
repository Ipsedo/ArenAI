#ifndef ARENAI_AGENT_HOST_DRAWN_SHELL_ECONOMY_H
#define ARENAI_AGENT_HOST_DRAWN_SHELL_ECONOMY_H

#include <random>
#include <vector>

#include <arenai_model/shell_economy.h>

namespace arenai::agent {

    // each tank's starting reserve is uniform on the integers of [min, max]
    struct DrawnShellEconomy {
        int min_initial_shells;
        int max_initial_shells;
        int shells_per_hit;
        int max_shells;
    };

    // one economy per tank
    std::vector<model::ShellEconomy>
    sample_shell_economies(const DrawnShellEconomy &economy, int nb_tanks, std::mt19937 &rng);

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_DRAWN_SHELL_ECONOMY_H
