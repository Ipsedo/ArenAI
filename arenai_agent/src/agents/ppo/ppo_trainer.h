#ifndef ARENAI_PPO_TRAINER_H
#define ARENAI_PPO_TRAINER_H

#include "../../networks/actor.h"
#include "../../networks/value_function.h"
#include "../entropy_alphas.h"
#include "../panorama_mask_learner.h"
#include "../ppo_objective.h"
#include "../return_scaler.h"
#include "../trainer.h"
#include "./ppo_rollout_buffer.h"

namespace arenai::agent {

    struct CriticPass {
        // [T, nb_tanks, 1]
        torch::Tensor values;
        // [nb_tanks, 1]
        torch::Tensor bootstrap_value;
        // one [nb_tanks, 1] per episode end, in step order
        std::vector<torch::Tensor> closing_values;
    };

    struct GaeResult {
        torch::Tensor advantages;
        torch::Tensor returns;
    };

    class PpoTrainer final : public AbstractTrainer {
    public:
        PpoTrainer(
            const std::shared_ptr<Actor> &actor,
            const std::shared_ptr<PanoramaMaskNetwork> &panorama_encoder,
            const std::shared_ptr<PanoramaMaskLearner> &panorama_mask_learner,
            const std::shared_ptr<PpoRolloutBuffer> &rollout_buffer, int nb_continuous_actions,
            int nb_discrete_actions, int nb_sensors, float actor_learning_rate,
            float critic_learning_rate, int hidden_size_sensors,
            const std::vector<int> &critic_hidden_sizes,
            const std::vector<std::tuple<int, int>> &vision_channels,
            const std::vector<int> &group_norm_nums, torch::Device device, int metric_window_size,
            float gamma, float gae_lambda, float clip_epsilon, float target_kl, float grad_norm_max,
            float initial_alpha, float alpha_learning_rate,
            const std::vector<float> &continuous_target_entropy, float discrete_target_proba,
            int actor_epochs, int critic_epochs, int rollout_size, int actor_batch_size,
            int actor_gpu_batch_size, int critic_batch_size, int critic_gpu_batch_size);

        void step() override;

        std::vector<std::shared_ptr<AbstractMetric>> get_metrics() override;
        std::vector<std::shared_ptr<AbstractMetric>> get_csv_only_metrics() override;

        void save(const std::filesystem::path &output_folder) override;

        int count_parameters() override;

    private:
        std::shared_ptr<Actor> actor;
        std::shared_ptr<PanoramaMaskNetwork> panorama_encoder;
        std::shared_ptr<PanoramaMaskLearner> panorama_mask_learner;
        std::shared_ptr<PpoRolloutBuffer> rollout_buffer;

        // one learned entropy temperature per action
        std::unique_ptr<EntropyAlphas> alphas;

        std::shared_ptr<ValueFunction> critic;

        std::unique_ptr<torch::optim::Adam> actor_optim;
        std::unique_ptr<torch::optim::Adam> critic_optim;

        // rewards scaled by the running std of the discounted return before the GAE
        std::shared_ptr<ReturnScaler> return_scaler;

        std::shared_ptr<AbstractMetric> actor_mean_loss_metric;
        std::shared_ptr<AbstractMetric> critic_mean_loss_metric;

        // BCE of the aim mask of each network (CSV-only metrics)
        std::shared_ptr<AbstractMetric> actor_aim_mask_loss_metric;
        std::shared_ptr<AbstractMetric> critic_aim_mask_loss_metric;

        // share of the return variance the critic explains, per critic minibatch
        std::shared_ptr<AbstractMetric> explained_variance_metric;

        // both regulated by their learned alphas (CSV-only metrics)
        std::shared_ptr<AbstractMetric> continuous_entropy_metric;
        std::shared_ptr<AbstractMetric> discrete_entropy_metric;

        // recorded on every minibatch
        std::shared_ptr<AbstractMetric> clip_fraction_metric;
        // recorded on every actor optimizer step taken or refused
        std::shared_ptr<AbstractMetric> kl_metric;

        // share of the planned actor steps the KL threshold cut, once per rollout
        std::shared_ptr<AbstractMetric> skip_fraction_metric;

        float gamma;
        float gae_lambda;
        float clip_epsilon;
        float target_kl;

        float grad_norm_max;

        int actor_epochs;
        int critic_epochs;
        int rollout_size;
        int actor_batch_size;
        int actor_gpu_batch_size;
        int critic_batch_size;
        int critic_gpu_batch_size;

        // the rollout flattened to [T * nb_tanks, ...] rows, all on the device
        struct FlatRows {
            torch::Tensor vision;
            torch::Tensor panorama;
            torch::Tensor proprioception;
            torch::Tensor continuous_pre_tanh;
            torch::Tensor discrete_actions;
            torch::Tensor fire_masks;
            torch::Tensor old_continuous_log_probs;
            torch::Tensor old_discrete_log_probs;
            torch::Tensor advantages;
            torch::Tensor returns;
            torch::Tensor aim_mask_labels;
            torch::Tensor aim_mask_weights;

            FlatRows select(const torch::Tensor &idx) const;
        };

        void train() const;

        void run_actor_epochs(const FlatRows &rows, const torch::Tensor &valid_idx) const;
        void run_critic_epochs(const FlatRows &rows, const torch::Tensor &valid_idx) const;

        // batch gradient; returns the KL of the policy it starts from
        float accumulate_actor_gradients(
            const FlatRows &rows, const std::vector<torch::Tensor> &blocks) const;

        // accumulates a device block's share of its optimizer batch gradient; returns its row KLs
        torch::Tensor backward_actor(const FlatRows &block, float batch_fraction) const;

        struct CriticBlock {
            torch::Tensor returns;
            torch::Tensor values;
        };

        CriticBlock backward_critic(const FlatRows &block, float batch_fraction) const;

        CriticPass evaluate_critic(const PpoRollout &rollout, torch::Device device) const;
        GaeResult compute_gae(const PpoRollout &rollout, const CriticPass &critic_pass) const;

        void set_train(bool train) const;
        void to(torch::Device device) const;
    };

}// namespace arenai::agent

#endif//ARENAI_PPO_TRAINER_H
