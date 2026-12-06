#include "./ppg_factory.h"

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    PpgTorchAgentFactory::PpgTorchAgentFactory(
        const int nb_sensors, const int nb_continuous_actions, const int nb_discrete_actions,
        const torch::Device device, const PpgHyperParams &params)
        : config(cli_fields_to_json(ppg_cli_fields(), params)),
          actor(
              std::make_shared<DistillationActor>(
                  nb_sensors, nb_continuous_actions, nb_discrete_actions,
                  params.hidden_size_sensors, params.actor_hidden_sizes, params.vision_channels,
                  params.group_norm_nums, params.panorama_channels, params.panorama_group_norm_nums,
                  params.panorama_output_channels, params.initial_sigma,
                  std::vector{params.initial_fire_proba, params.initial_zoom_proba})),
          rollout_buffer(std::make_shared<PpgRolloutBuffer>()),
          collector(std::make_shared<PpgStepCollector>(rollout_buffer)),
          agent(std::make_shared<TorchPpgAgent>(actor, device, collector)),
          trainer(
              std::make_shared<PpgTrainer>(
                  actor, rollout_buffer, nb_continuous_actions, nb_discrete_actions, nb_sensors,
                  params.actor_learning_rate, params.critic_learning_rate,
                  params.hidden_size_sensors, params.critic_hidden_sizes, params.vision_channels,
                  params.group_norm_nums, params.panorama_channels, params.panorama_group_norm_nums,
                  params.panorama_output_channels, device, params.metric_window_size, params.gamma,
                  params.gae_lambda, params.clip_epsilon, params.target_kl, params.grad_norm_max,
                  params.initial_alpha, params.alpha_learning_rate,
                  params.continuous_target_entropy, params.discrete_target_proba,
                  params.actor_epochs, params.critic_epochs, params.rollout_size,
                  params.actor_batch_size, params.actor_gpu_batch_size, params.critic_batch_size,
                  params.critic_gpu_batch_size, params.actor_aux_epochs, params.critic_aux_epochs,
                  params.beta_clone, params.n_pi)),
          aim_potential_shaping(
              std::make_shared<AimPotentialShaping>(params.gamma, params.aim_shaping_scale)) {}

    std::shared_ptr<AbstractTorchAgent> PpgTorchAgentFactory::get_agent() { return agent; }

    std::shared_ptr<AbstractStepCollector> PpgTorchAgentFactory::get_collector() {
        return collector;
    }

    std::shared_ptr<AbstractTrainer> PpgTorchAgentFactory::get_trainer() { return trainer; }

    std::shared_ptr<AimPotentialShaping> PpgTorchAgentFactory::get_aim_potential_shaping() {
        return aim_potential_shaping;
    }

    nlohmann::json PpgTorchAgentFactory::get_config() const { return config; }

}// namespace arenai::agent
