#include "./aim_potential_shaping.h"

#include "../metrics/mean_metric.h"

namespace arenai::agent {

    namespace {
        // decisions
        constexpr int POTENTIAL_WINDOW_SIZE = 16384;
    }// namespace

    AimPotentialShaping::AimPotentialShaping(const float gamma, const float scale)
        : gamma(gamma), scale(scale),
          potential_metric(std::make_shared<MeanMetric>("aim_p", POTENTIAL_WINDOW_SIZE, 2, true)) {}

    void AimPotentialShaping::reset(const torch::Tensor &potentials) {
        previous_potentials = potentials;
    }

    torch::Tensor AimPotentialShaping::shape(
        const torch::Tensor &life_ends, const torch::Tensor &next_potentials) {
        const auto alive = 1.f - life_ends.to(torch::kFloat);
        const auto next = next_potentials.reshape_as(alive);

        const auto shaped = scale * (gamma * next * alive - previous_potentials.reshape_as(alive));

        const auto live_next = next.masked_select(alive > 0.5f);
        for (int64_t i = 0; i < live_next.size(0); i++)
            potential_metric->add(live_next[i].item<float>());

        previous_potentials = next_potentials;
        return shaped;
    }

    std::vector<std::shared_ptr<AbstractMetric>> AimPotentialShaping::get_metrics() const {
        return {potential_metric};
    }

}// namespace arenai::agent
