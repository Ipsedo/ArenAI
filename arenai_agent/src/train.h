#ifndef ARENAI_AGENT_HOST_TRAIN_H
#define ARENAI_AGENT_HOST_TRAIN_H

#include <filesystem>
#include <memory>

#include <arenai_model/shell_economy.h>

#include "./agents/torch_factory.h"

namespace arenai::agent {

    struct TrainOptions {
        std::filesystem::path output_folder;
        std::filesystem::path resources_folder;
        int max_episode_steps;
        int nb_episodes;
        int save_every;
        bool cuda;
    };

    struct EnvironmentOptions {
        float wanted_frequency;
        // even, at most 2 * RANGE_PAIR_CELLS: tanks 2p and 2p + 1 duel
        int nb_tanks;
        model::ShellEconomy shell_economy;
        int curriculum_slope_window;
        int curriculum_plateau_window;
        float curriculum_uniform_proba;
        int num_threads;
        // physics frames per agent decision
        int action_repeat;
    };

    void train_main(
        const EnvironmentOptions &environment_options, const TrainOptions &train_options,
        const std::unique_ptr<AbstractTorchAgentFactory> &agent_factory);

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_TRAIN_H
