#include "./sac_replay_buffer.h"

#include <algorithm>
#include <cmath>

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    namespace {
        const auto CPU = torch::TensorOptions().device(torch::kCPU);

        torch::Tensor to_cpu(const torch::Tensor &tensor) { return tensor.detach().cpu(); }
    }// namespace

    SacReplayBuffer::SacReplayBuffer(
        const int64_t capacity, const float armed_fraction, const int n_step, const float gamma)
        : capacity(capacity), armed_fraction(armed_fraction), n_step(n_step), gamma(gamma) {
        TORCH_CHECK(capacity > 0, "SacReplayBuffer: capacity must be positive");
        TORCH_CHECK(
            armed_fraction >= 0.f && armed_fraction <= 1.f,
            "SacReplayBuffer: armed_fraction must be in [0, 1]");
        TORCH_CHECK(n_step >= 1, "SacReplayBuffer: n_step must be at least 1");
    }

    void SacReplayBuffer::allocate(const SacInputStep &step) {
        nb_tanks = step.state.get_vision().size(0);
        // a ring needs a slot and its successor
        slots_per_tank = std::max<int64_t>(2, capacity / nb_tanks);

        const auto shape = [&](const torch::Tensor &per_tank) {
            auto sizes = per_tank.sizes().vec();
            sizes[0] = slots_per_tank;
            sizes.insert(sizes.begin(), nb_tanks);
            return sizes;
        };

        visions = torch::zeros(shape(step.state.get_vision()), CPU.dtype(torch::kUInt8));
        panoramas = torch::zeros(shape(step.state.get_panorama()), CPU.dtype(torch::kUInt8));
        states = torch::zeros(shape(step.state.get_state()), CPU.dtype(torch::kFloat));
        fire_masks = torch::zeros(shape(step.state.get_fire_mask()), CPU.dtype(torch::kFloat));
        continuous_actions =
            torch::zeros(shape(step.action.continuous_action), CPU.dtype(torch::kFloat));
        discrete_actions =
            torch::zeros(shape(step.action.discrete_action), CPU.dtype(torch::kFloat));
        rewards = torch::zeros({nb_tanks, slots_per_tank, 1}, CPU.dtype(torch::kFloat));
        cuts = torch::zeros({nb_tanks, slots_per_tank, 1}, CPU.dtype(torch::kFloat));
        aim_mask_labels = torch::zeros(shape(step.aim_mask_labels), CPU.dtype(torch::kFloat));
        aim_mask_weights = torch::zeros(shape(step.aim_mask_weights), CPU.dtype(torch::kFloat));
        valids = torch::zeros({nb_tanks, slots_per_tank}, CPU.dtype(torch::kBool));
        armed = torch::zeros({nb_tanks, slots_per_tank}, CPU.dtype(torch::kBool));

        already_terminated = torch::zeros({nb_tanks}, CPU.dtype(torch::kBool));
    }

    void SacReplayBuffer::write_observation(const TorchState &state, const torch::Tensor &valid) {
        visions.select(1, write_index).copy_(to_cpu(state.get_vision()));
        panoramas.select(1, write_index).copy_(to_cpu(state.get_panorama()));
        states.select(1, write_index).copy_(to_cpu(state.get_state()));
        fire_masks.select(1, write_index).copy_(to_cpu(state.get_fire_mask()));
        valids.select(1, write_index).copy_(valid);
        armed.select(1, write_index)
            .copy_(
                torch::tensor(state.get_remaining_shells_ratio(), CPU.dtype(torch::kFloat)) > 0.f);

        write_index = (write_index + 1) % slots_per_tank;
        nb_written++;
    }

    void SacReplayBuffer::add(const SacInputStep &step) {
        if (nb_tanks == 0) allocate(step);

        const auto done = to_cpu(step.done).to(torch::kBool).reshape({nb_tanks});
        const auto truncated = to_cpu(step.truncated).to(torch::kBool).reshape({nb_tanks});

        // a tank already dead before this step has no live transition to store
        const auto valid = already_terminated.logical_not();
        already_terminated.logical_or_(done);

        continuous_actions.select(1, write_index).copy_(to_cpu(step.action.continuous_action));
        discrete_actions.select(1, write_index).copy_(to_cpu(step.action.discrete_action));
        rewards.select(1, write_index).copy_(to_cpu(step.reward).reshape({nb_tanks, 1}));
        cuts.select(1, write_index)
            .copy_(done.logical_or(truncated).to(torch::kFloat).reshape({nb_tanks, 1}));
        aim_mask_labels.select(1, write_index).copy_(to_cpu(step.aim_mask_labels));
        aim_mask_weights.select(1, write_index).copy_(to_cpu(step.aim_mask_weights));

        write_observation(step.state, valid);
    }

    void SacReplayBuffer::finish_episode(const TorchState &final_state) {
        if (nb_tanks == 0) return;

        aim_mask_weights.select(1, write_index).zero_();
        write_observation(final_state, torch::zeros({nb_tanks}, CPU.dtype(torch::kBool)));
        already_terminated.fill_(false);
    }

    torch::Tensor SacReplayBuffer::sampleable() const {
        auto mask = valids.clone();
        // the newest slot's successor is not written yet
        const auto newest = (write_index + slots_per_tank - 1) % slots_per_tank;
        mask.select(1, newest).fill_(false);
        return mask;
    }

    int64_t SacReplayBuffer::nb_transitions() const {
        if (nb_tanks == 0) return 0;
        return sampleable().sum().item<int64_t>();
    }

    torch::Tensor SacReplayBuffer::draw(const torch::Tensor &candidates, const int64_t nb) {
        if (nb <= 0 || candidates.size(0) == 0) return torch::empty({0}, CPU.dtype(torch::kLong));

        const auto picks = torch::randint(0, candidates.size(0), {nb}, CPU.dtype(torch::kLong));
        return candidates.index_select(0, picks);
    }

    SacBatch SacReplayBuffer::sample(const int64_t batch_size, const torch::Device device) const {
        const auto mask = sampleable().flatten();
        const auto armed_candidates = torch::nonzero(mask.logical_and(armed.flatten())).squeeze(-1);
        const auto dry_candidates =
            torch::nonzero(mask.logical_and(armed.flatten().logical_not())).squeeze(-1);
        TORCH_CHECK(
            armed_candidates.size(0) + dry_candidates.size(0) > 0,
            "SacReplayBuffer: no transition to sample");

        // an empty stratum hands its share to the other one
        int64_t nb_armed = std::lround(armed_fraction * static_cast<float>(batch_size));
        if (armed_candidates.size(0) == 0) nb_armed = 0;
        if (dry_candidates.size(0) == 0) nb_armed = batch_size;

        const auto flat = torch::cat(
            {draw(armed_candidates, nb_armed), draw(dry_candidates, batch_size - nb_armed)});

        const auto tanks = torch::floor_divide(flat, slots_per_tank);
        const auto slots = flat - tanks * slots_per_tank;
        // [B] slots written after the sampled one
        const auto age = torch::remainder(write_index - 1 - slots, slots_per_tank);

        const auto flat_rewards = rewards.flatten();
        const auto flat_cuts = cuts.flatten().to(torch::kBool);
        const auto flat_valids = valids.flatten();

        auto returns = torch::zeros({flat.size(0)}, CPU.dtype(torch::kFloat));
        auto discounts = torch::ones({flat.size(0)}, CPU.dtype(torch::kFloat));
        auto nb_steps = torch::zeros_like(flat);
        auto running = torch::ones({flat.size(0)}, CPU.dtype(torch::kBool));
        auto cut = torch::zeros({flat.size(0)}, CPU.dtype(torch::kBool));

        // stops at a cut, an episode end or the newest slot, whichever comes first
        for (int k = 0; k < n_step; k++) {
            const auto idx = tanks * slots_per_tank + (slots + k) % slots_per_tank;
            const auto step_taken =
                running.logical_and(flat_valids.index_select(0, idx)).logical_and(age >= k + 1);

            returns += torch::where(
                step_taken, discounts * flat_rewards.index_select(0, idx),
                torch::zeros_like(returns));
            discounts = torch::where(step_taken, discounts * gamma, discounts);
            nb_steps += step_taken.to(torch::kLong);

            const auto step_cut = step_taken.logical_and(flat_cuts.index_select(0, idx));
            cut.logical_or_(step_cut);
            running = step_taken.logical_and(step_cut.logical_not());
        }

        const auto next_flat = tanks * slots_per_tank + (slots + nb_steps) % slots_per_tank;

        const auto gather = [&](const torch::Tensor &store, const torch::Tensor &idx) {
            return store.flatten(0, 1).index_select(0, idx).to(device);
        };

        return {
            .states = TorchState(
                gather(visions, flat), gather(panoramas, flat), gather(states, flat),
                gather(fire_masks, flat)),
            .actions =
                {.continuous_action = gather(continuous_actions, flat),
                 .discrete_action = gather(discrete_actions, flat)},
            .rewards = returns.unsqueeze(-1).to(device),
            .bootstrap_discounts =
                torch::where(cut, torch::zeros_like(discounts), discounts).unsqueeze(-1).to(device),
            .next_states = TorchState(
                gather(visions, next_flat), gather(panoramas, next_flat), gather(states, next_flat),
                gather(fire_masks, next_flat)),
            .aim_mask_labels = gather(aim_mask_labels, flat),
            .aim_mask_weights = gather(aim_mask_weights, flat)};
    }

}// namespace arenai::agent
