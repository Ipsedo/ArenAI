#include "./lasting_noise.h"

#include <algorithm>
#include <stdexcept>

namespace arenai::agent {

    LastingNoise::LastingNoise(const std::vector<float> &persistence)
        : persistence(torch::tensor(persistence)) {
        if (!std::ranges::all_of(
                persistence, [](const float rho) { return 0.f <= rho && rho < 1.f; }))
            throw std::invalid_argument("noise persistence must be in [0, 1[");
    }

    NormalLaw LastingNoise::after(const NormalLaw &law, const torch::Tensor &previous_draw) const {
        const auto rho = persistence.to(law.mu.device());
        return {
            .mu = law.mu + rho * law.sigma * previous_draw,
            .sigma = law.sigma * torch::sqrt(1.f - torch::square(rho))};
    }

    SequenceLaw LastingNoise::along(
        const NormalLaw &laws, const torch::Tensor &commands, const torch::Tensor &births) const {
        const auto draws = (commands - laws.mu) / laws.sigma;
        const auto previous_draws = torch::cat(
            {torch::zeros_like(draws.slice(1, 0, 1)), draws.slice(1, 0, draws.size(1) - 1)}, 1);

        const auto given_previous = after(laws, previous_draws);
        const auto is_birth = births.unsqueeze(-1);

        const auto follows = (torch::arange(draws.size(1), draws.device()) > 0).reshape({1, -1, 1});
        const auto is_independent = persistence.to(draws.device()) == 0.f;

        return {
            .law =
                {.mu = torch::where(is_birth, laws.mu, given_previous.mu),
                 .sigma = torch::where(is_birth, laws.sigma, given_previous.sigma)},
            .known = is_birth.logical_or(follows).logical_or(is_independent)};
    }

}// namespace arenai::agent
