#include "./drawn_shell_economy.h"

namespace arenai::agent {

    std::vector<model::ShellEconomy> sample_shell_economies(
        const DrawnShellEconomy &economy, const int nb_tanks, std::mt19937 &rng) {
        std::uniform_int_distribution initial_shells(
            economy.min_initial_shells, economy.max_initial_shells);

        std::vector<model::ShellEconomy> shell_economies;
        shell_economies.reserve(nb_tanks);
        for (int i = 0; i < nb_tanks; i++)
            shell_economies.push_back(
                {.initial_shells = initial_shells(rng),
                 .shells_per_hit = economy.shells_per_hit,
                 .max_shells = economy.max_shells});

        return shell_economies;
    }

}// namespace arenai::agent
