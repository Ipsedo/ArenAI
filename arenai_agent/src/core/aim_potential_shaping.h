#ifndef ARENAI_AIM_POTENTIAL_SHAPING_H
#define ARENAI_AIM_POTENTIAL_SHAPING_H

#include <memory>
#include <vector>

#include <torch/torch.h>

#include "../metrics/metric.h"

namespace arenai::agent {

    // potential-based shaping of the event reward by the hit probability of the theoretical shell
    class AimPotentialShaping {
    public:
        explicit AimPotentialShaping(float gamma);

        // [N] potentials of the episode's first state
        void reset(const torch::Tensor &potentials);

        // [N, 1] rewards and life ends, [N] potentials; returns rewards + gamma * next * (1 - end) - previous
        torch::Tensor shape(
            const torch::Tensor &rewards, const torch::Tensor &life_ends,
            const torch::Tensor &next_potentials);

        std::vector<std::shared_ptr<AbstractMetric>> get_metrics() const;

    private:
        float gamma;
        torch::Tensor previous_potentials;

        std::shared_ptr<AbstractMetric> potential_metric;
    };

}// namespace arenai::agent

#endif//ARENAI_AIM_POTENTIAL_SHAPING_H
