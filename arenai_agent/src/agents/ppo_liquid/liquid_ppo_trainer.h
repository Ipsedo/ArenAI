#ifndef ARENAI_LIQUID_PPO_TRAINER_H
#define ARENAI_LIQUID_PPO_TRAINER_H

#include "../../distributions/lasting_noise.h"
#include "../../networks/entropy.h"
#include "../../networks/recurrent/liquid_actor.h"
#include "../../networks/recurrent/liquid_critic.h"
#include "../entropy_alphas.h"
#include "../ppo_objective.h"
#include "../return_scaler.h"
#include "../trainer.h"
#include "./liquid_ppo_rollout_buffer.h"

namespace arenai::agent {

    struct LiquidCriticPass {
        // [T, nb_tanks, 1]
        torch::Tensor values;
        // [nb_tanks, 1]
        torch::Tensor bootstrap_value;
        // one [nb_tanks, 1] per episode end, in step order
        std::vector<torch::Tensor> closing_values;
        // [T, nb_tanks, neuron_number] critic liquid state opening each step
        torch::Tensor critic_hiddens;
    };

    struct LiquidGaeResult {
        torch::Tensor advantages;
        torch::Tensor returns;
    };

    // per live transition of a rollout, the two first-epoch pushes on log sigma
    struct LiquidSigmaGradients {
        // [N] indices in the rollout
        torch::Tensor steps;
        torch::Tensor tanks;
        // [N, nb_continuous_actions] d(surrogate)/d(log sigma), d(alpha * H)/d(log sigma)
        torch::Tensor surrogate;
        torch::Tensor entropy;
        torch::Tensor mu;
        torch::Tensor sigma;
        torch::Tensor pre_tanh;
        // [N]
        torch::Tensor advantages;
        torch::Tensor fire_masks;
        torch::Tensor fires;
    };

    struct LiquidKlBreakdown {
        // [nb_records]
        torch::Tensor steps;
        torch::Tensor sampled_kl;
        // [nb_records, nb_continuous_actions]
        torch::Tensor continuous_kl;
        torch::Tensor continuous_mean_kl;
        torch::Tensor continuous_mean_shift;
        // [nb_records, nb_discrete_actions]
        torch::Tensor discrete_kl;
    };

    class LiquidPpoTrainer final : public AbstractTrainer {
    public:
        LiquidPpoTrainer(
            const std::shared_ptr<LiquidActor> &actor,
            const std::shared_ptr<LiquidPpoRolloutBuffer> &rollout_buffer,
            const LastingNoise &noise, int nb_continuous_actions, int nb_discrete_actions,
            int nb_sensors, float actor_learning_rate, float critic_learning_rate,
            int hidden_size_sensors, const std::vector<std::tuple<int, int>> &vision_channels,
            const std::vector<int> &group_norm_nums,
            const std::vector<std::tuple<int, int>> &panorama_channels,
            const std::vector<int> &panorama_group_norm_nums, int panorama_output_channels,

            int neuron_number, int unfolding_steps, float delta_t, torch::Device device,
            int metric_window_size, float gamma, const CreditLambdas &credit_lambdas,
            float clip_epsilon, float target_kl, float grad_norm_max, float initial_alpha,
            float alpha_learning_rate, const std::vector<float> &continuous_target_entropy,
            float discrete_target_proba, int actor_epochs, int critic_epochs, int rollout_size,
            int actor_batch_size, int actor_gpu_batch_size, int critic_batch_size,
            int critic_gpu_batch_size, int chunk_size);

        void step() override;

        std::vector<std::shared_ptr<AbstractMetric>> get_metrics() override;
        std::vector<std::shared_ptr<AbstractMetric>> get_csv_only_metrics() override;

        void save(const std::filesystem::path &output_folder) override;
        void load(const std::filesystem::path &input_folder) const;

        // consumes the complete steps of the buffer without any optimizer step
        LiquidSigmaGradients sigma_gradients();

        // replays the actor epochs of the buffered rollout without KL stop, then restores the actor
        LiquidKlBreakdown kl_breakdown(const std::filesystem::path &save_folder, int record_every);

        int count_parameters() override;

    private:
        std::shared_ptr<LiquidActor> actor;
        std::shared_ptr<LiquidPpoRolloutBuffer> rollout_buffer;
        LastingNoise noise;

        // one learned entropy temperature per action
        std::unique_ptr<EntropyAlphas> alphas;

        std::shared_ptr<LiquidCritic> critic;

        std::unique_ptr<torch::optim::Adam> actor_optim;
        std::unique_ptr<torch::optim::Adam> critic_optim;

        // rewards scaled by the running std of the discounted return before the GAE
        std::shared_ptr<ReturnScaler> return_scaler;

        std::shared_ptr<AbstractMetric> actor_mean_loss_metric;
        std::shared_ptr<AbstractMetric> critic_mean_loss_metric;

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

        // mean |ratio - 1| of the first actor minibatch, before any optimizer step, once per
        // rollout: over the rows outside the rollout's first chunk, then over the rows inside it
        std::shared_ptr<AbstractMetric> ratio_gap_metric;
        std::shared_ptr<AbstractMetric> opening_ratio_gap_metric;

        // mean advantage of the rollout's live transitions before normalisation, once per rollout
        std::shared_ptr<AbstractMetric> raw_advantage_mean_metric;

        float gamma;
        CreditLambdas credit_lambdas;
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
        int chunk_size;

        torch::Tensor critic_carry;

        // the kept steps flattened to [T_kept * nb_tanks, ...] rows, all on the device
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
            torch::Tensor valids;
            // liquid states opening each row, and whether the row opens an episode
            torch::Tensor actor_hiddens;
            torch::Tensor critic_hiddens;
            torch::Tensor episode_starts;
            // whether the row sits in the rollout's first chunk
            torch::Tensor rollout_openings;

            FlatRows select_chunks(const torch::Tensor &rows, int64_t chunk_size) const;
        };

        struct ChunkIndex {
            int64_t nb_tanks;
            int64_t chunk_size;
            torch::Device device;
            torch::Tensor step_offsets;
            // live transitions per chunk unit
            torch::Tensor valid_counts;
            // units with at least one live transition: the only ones worth training on
            torch::Tensor valid_units;

            ChunkIndex(
                const torch::Tensor &valids, int64_t nb_tanks, int64_t nb_chunks_per_tank,
                int64_t chunk_size, torch::Device device);

            int64_t units_per_batch(int64_t batch_size) const;

            torch::Tensor rows(const torch::Tensor &units) const;

            // live rows of the units, the weight of a block in its optimizer batch
            float live_rows(const torch::Tensor &units) const;
            float batch_live_rows(const std::vector<torch::Tensor> &blocks) const;
        };

        struct ActorTerms {
            // live rows of the block, in its [units, chunk_size] flattening
            torch::Tensor valid_idx;
            // [units, chunk_size, nb_continuous_actions] policy sigma, dead rows included
            torch::Tensor sequence_sigma;
            torch::Tensor mu;
            torch::Tensor sigma;
            torch::Tensor discrete_mask;
            torch::Tensor ratio;
            torch::Tensor log_ratio;
            // [N]
            torch::Tensor kl;
            torch::Tensor continuous_entropy;
            torch::Tensor discrete_entropy;
            // [N, 1]
            torch::Tensor surrogate;
            // [N, nb_continuous_actions]
            torch::Tensor continuous_bonus;
            torch::Tensor discrete_bonus;
        };

        ActorTerms actor_terms(const FlatRows &block) const;

        struct PolicyRows {
            // law each command is scored under, and whether it is scored
            NormalLaw law;
            torch::Tensor known;
            torch::Tensor discrete_proba;
            torch::Tensor discrete_mask;
        };

        PolicyRows policy_rows(const FlatRows &rows, const ChunkIndex &chunks) const;

        // critic pass and GAE of the rollout, flattened
        FlatRows
        rollout_rows(const LiquidPpoRollout &rollout, int64_t nb_kept_steps, torch::Device device);

        void train();

        void run_actor_epochs(const FlatRows &rows, const ChunkIndex &chunks) const;
        void run_critic_epochs(const FlatRows &rows, const ChunkIndex &chunks) const;

        // per live row of a device block, the policy evaluated against the one that acted
        struct ActorRows {
            // [N]
            torch::Tensor kl;
            // [N] |ratio - 1|
            torch::Tensor ratio_gap;
            // [N] bool, the row sits in the rollout's first chunk
            torch::Tensor rollout_openings;
        };

        // the policy a batch gradient starts from against the one that acted
        struct ActorBatch {
            float kl;
            // [N] over the live rows of the batch, as in ActorRows
            torch::Tensor ratio_gap;
            torch::Tensor rollout_openings;
        };

        ActorBatch accumulate_actor_gradients(
            const FlatRows &rows, const ChunkIndex &chunks,
            const std::vector<torch::Tensor> &blocks) const;

        // accumulates a device block's share of its optimizer batch gradient
        ActorRows backward_actor(const FlatRows &block, float batch_fraction) const;

        struct CriticBlock {
            torch::Tensor returns;
            torch::Tensor values;
        };

        CriticBlock backward_critic(const FlatRows &block, float batch_fraction) const;

        // sequential critic pass over the rollout, advancing critic_carry
        LiquidCriticPass evaluate_critic(const LiquidPpoRollout &rollout, torch::Device device);
        LiquidGaeResult
        compute_gae(const LiquidPpoRollout &rollout, const LiquidCriticPass &critic_pass) const;

        void set_train(bool train) const;
        void to(torch::Device device) const;
    };

}// namespace arenai::agent

#endif//ARENAI_LIQUID_PPO_TRAINER_H
