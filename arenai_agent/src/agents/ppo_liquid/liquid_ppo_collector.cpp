#include "./liquid_ppo_collector.h"

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    LiquidPpoStepCollector::LiquidPpoStepCollector(
        std::shared_ptr<LiquidPpoRolloutBuffer> rollout_buffer,
        std::shared_ptr<LiquidHiddenState> hidden_state, std::shared_ptr<NoiseMemory> noise_memory)
        : rollout_buffer(std::move(rollout_buffer)), hidden_state(std::move(hidden_state)),
          noise_memory(std::move(noise_memory)) {}

    void LiquidPpoStepCollector::on_act(
        const TorchState &state, const TorchAction &action,
        const torch::Tensor &continuous_pre_tanh, const torch::Tensor &continuous_log_prob,
        const torch::Tensor &discrete_log_prob, const torch::Tensor &actor_hidden) {
        last_state = state;
        last_action = action;
        last_continuous_pre_tanh = continuous_pre_tanh;
        last_continuous_log_prob = continuous_log_prob;
        last_discrete_log_prob = discrete_log_prob;
        last_actor_hidden = actor_hidden;
    }

    void LiquidPpoStepCollector::on_transition(
        const torch::Tensor &rewards, const torch::Tensor &done, const torch::Tensor &truncated) {
        rollout_buffer->add(
            {.state = last_state,
             .action = last_action,
             .continuous_pre_tanh = last_continuous_pre_tanh,
             .continuous_log_prob = last_continuous_log_prob,
             .discrete_log_prob = last_discrete_log_prob,
             .reward = rewards,
             .done = done,
             .truncated = truncated,
             .actor_hidden = last_actor_hidden,
             .episode_start = next_episode_start});

        next_episode_start = false;
    }

    void LiquidPpoStepCollector::on_episode_end(const TorchState &final_state) {
        rollout_buffer->finish_episode(final_state);

        // the environment resets every tank: re-draw the liquid states and the exploration draws
        hidden_state->reset();
        noise_memory->reset();
        next_episode_start = true;
    }

}// namespace arenai::agent
