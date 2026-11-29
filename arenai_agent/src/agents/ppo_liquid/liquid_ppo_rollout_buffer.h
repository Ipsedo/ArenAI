#ifndef ARENAI_LIQUID_PPO_ROLLOUT_BUFFER_H
#define ARENAI_LIQUID_PPO_ROLLOUT_BUFFER_H

#include <optional>
#include <vector>

#include <torch/torch.h>

#include "../torch_types.h"

namespace arenai::agent {

    struct LiquidPpoInputStep {
        TorchState state;
        TorchAction action;
        // pre-tanh draw of the squashed normal, what the log-probabilities are computed on
        torch::Tensor continuous_pre_tanh;
        torch::Tensor continuous_log_prob;
        torch::Tensor discrete_log_prob;
        torch::Tensor reward;
        torch::Tensor done;
        torch::Tensor truncated;
        // [nb_tanks, rows, columns] mask of the enemies in sight of the state, and its weights
        torch::Tensor aim_mask_labels;
        torch::Tensor aim_mask_weights;
        // [nb_tanks, 2 * neuron_number] actor liquid states (aim, drive) opening the step
        torch::Tensor actor_hidden;
        // the step opens a fresh episode (the liquid states were re-drawn)
        bool episode_start;
    };

    // On-policy rollout stacked on the time dimension: every tensor is [T, nb_tanks, ...]
    struct LiquidPpoRollout {
        TorchState states;
        TorchAction actions;
        torch::Tensor continuous_pre_tanhs;
        torch::Tensor continuous_log_probs;
        torch::Tensor discrete_log_probs;
        torch::Tensor rewards;
        torch::Tensor dones;
        torch::Tensor truncateds;
        // [T, nb_tanks, rows, columns]
        torch::Tensor aim_mask_labels;
        torch::Tensor aim_mask_weights;
        // [nb_tanks, ...] observation closing the last step, for the value bootstrap
        TorchState bootstrap_state;
        // [T, nb_tanks, 1] whether the (step, tank) pair is a live transition
        torch::Tensor valids;
        // [T, nb_tanks, 2 * neuron_number] actor liquid states (aim, drive) opening each step
        torch::Tensor actor_hiddens;
        // [T] bool, the step opens a fresh episode
        torch::Tensor episode_starts;
        // [T] bool, the step closes an episode
        torch::Tensor episode_ends;
        // one per episode end, in step order
        std::vector<TorchState> closing_states;
    };

    class LiquidPpoRolloutBuffer {
    public:
        void add(const LiquidPpoInputStep &step);
        void finish_episode(const TorchState &final_state);

        size_t nb_complete_steps() const;

        // stacks and removes every complete step; the pending one (if any) stays
        LiquidPpoRollout get_rollout();

    private:
        struct StoredStep {
            LiquidPpoInputStep step;
            torch::Tensor valid;
            std::optional<TorchState> closing_state;
        };

        std::vector<StoredStep> steps_;

        // observation closing the last stored step, set by finish_episode()
        std::optional<TorchState> final_state_;

        // [nb_tanks] tanks already done in the current episode
        torch::Tensor already_terminated_;
    };

}// namespace arenai::agent

#endif//ARENAI_LIQUID_PPO_ROLLOUT_BUFFER_H
