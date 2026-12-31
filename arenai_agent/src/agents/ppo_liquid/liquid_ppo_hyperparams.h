#ifndef ARENAI_LIQUID_PPO_HYPERPARAMS_H
#define ARENAI_LIQUID_PPO_HYPERPARAMS_H

#include <tuple>
#include <vector>

#include "../../utils/cli_fields.h"

namespace arenai::agent {

    // Member initializers are the CLI defaults (single source of truth).
    struct LiquidPpoHyperParams {
        float actor_learning_rate = 1e-4f;
        float critic_learning_rate = 3e-4f;
        int hidden_size_sensors = 64;
        std::vector<std::tuple<int, int>> vision_channels = {
            {3, 16}, {16, 32}, {32, 64}, {64, 128}, {128, 128}, {128, 128}, {128, 128}};
        std::vector<int> group_norm_nums = {2, 4, 8, 16, 16, 16, 16};
        std::vector<std::tuple<int, int>> panorama_channels =
            {{3, 16}, {16, 32}, {32, 64}, {64, 64}};
        std::vector<int> panorama_group_norm_nums = {2, 4, 8, 8};
        int panorama_output_channels = 4;
        int neuron_number = 128;
        int unfolding_steps = 6;
        float delta_t = 1.f / 10.f;
        int chunk_size = 30;
        float initial_sigma = 0.3f;
        float initial_fire_proba = 0.5f;
        float initial_zoom_proba = 0.5f;
        int metric_window_size = 256;
        float gamma = 0.998f;
        float gae_lambda = 0.95f;
        float critic_gae_lambda = 0.95f;
        float clip_epsilon = 0.2f;
        float target_kl = 0.05f;
        float grad_norm_max = 0.5f;
        float initial_alpha = 0.001f;
        float alpha_learning_rate = 3e-4f;
        // entropy of the squashed normal per dir_x, dir_y, canon_x, canon_y
        std::vector<float> continuous_target_entropy = {-1.f, -1.f, -1.f, -1.f};
        // share of its previous exploration draw kept by dir_x, dir_y, canon_x, canon_y
        std::vector<float> noise_persistence = {0.f, 0.f, 0.f, 0.f};
        // per discrete action, the Bernoulli whose entropy is the target
        float discrete_target_proba = 0.01f;
        int actor_epochs = 4;
        int critic_epochs = 8;
        int rollout_size = 30 * 10;
        int actor_batch_size = 2400;
        int actor_gpu_batch_size = 512;
        int critic_batch_size = 512;
        int critic_gpu_batch_size = 512;
    };

    std::vector<CliField<LiquidPpoHyperParams>> liquid_ppo_cli_fields();

}// namespace arenai::agent

#endif//ARENAI_LIQUID_PPO_HYPERPARAMS_H
