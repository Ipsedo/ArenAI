#ifndef ARENAI_AIM_POTENTIAL_SHAPING_H
#define ARENAI_AIM_POTENTIAL_SHAPING_H

#include <memory>
#include <vector>

#include <torch/torch.h>

#include "../metrics/metric.h"

namespace arenai::agent {

    // potential-based shaping by the hit probability of the theoretical shell, kept apart from the event reward
    class AimPotentialShaping {
    public:
        AimPotentialShaping(float gamma, float scale);

        // [N] potentials of the episode's first state
        void reset(const torch::Tensor &potentials);

        // [N, 1] life ends, [N] potentials; returns scale * (gamma * next * (1 - end) - previous)
        torch::Tensor shape(const torch::Tensor &life_ends, const torch::Tensor &next_potentials);

        std::vector<std::shared_ptr<AbstractMetric>> get_metrics() const;

    private:
        float gamma;
        float scale;
        torch::Tensor previous_potentials;

        std::shared_ptr<AbstractMetric> potential_metric;
    };

}// namespace arenai::agent

#endif//ARENAI_AIM_POTENTIAL_SHAPING_H
