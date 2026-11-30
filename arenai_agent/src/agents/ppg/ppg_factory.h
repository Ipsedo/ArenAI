#ifndef ARENAI_PPG_FACTORY_H
#define ARENAI_PPG_FACTORY_H

#include "../torch_factory.h"
#include "./ppg_agent.h"
#include "./ppg_collector.h"
#include "./ppg_hyperparams.h"
#include "./ppg_rollout_buffer.h"
#include "./ppg_trainer.h"

namespace arenai::agent {

    class PpgTorchAgentFactory final : public AbstractTorchAgentFactory {
    public:
        PpgTorchAgentFactory(
            int nb_sensors, int nb_continuous_actions, int nb_discrete_actions,
            torch::Device device, const PpgHyperParams &params);

        std::shared_ptr<AbstractTorchAgent> get_agent() override;
        std::shared_ptr<AbstractStepCollector> get_collector() override;
        std::shared_ptr<AbstractTrainer> get_trainer() override;
        std::shared_ptr<PanoramaMaskLearner> get_panorama_mask_learner() override;
        std::shared_ptr<AimPotentialShaping> get_aim_potential_shaping() override;

        nlohmann::json get_config() const override;

    private:
        nlohmann::json config;

        std::shared_ptr<PanoramaMaskNetwork> panorama_encoder;
        std::shared_ptr<PanoramaMaskLearner> panorama_mask_learner;

        // triad built once, sharing actor + rollout_buffer
        std::shared_ptr<DistillationActor> actor;

        std::shared_ptr<PpgRolloutBuffer> rollout_buffer;
        std::shared_ptr<PpgStepCollector> collector;
        std::shared_ptr<TorchPpgAgent> agent;
        std::shared_ptr<PpgTrainer> trainer;

        std::shared_ptr<AimPotentialShaping> aim_potential_shaping;
    };

}// namespace arenai::agent

#endif//ARENAI_PPG_FACTORY_H
