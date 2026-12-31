#ifndef ARENAI_AGENT_HOST_LASTING_NOISE_H
#define ARENAI_AGENT_HOST_LASTING_NOISE_H

#include <vector>

#include <torch/torch.h>

namespace arenai::agent {

    // pre-tanh normal of each command
    struct NormalLaw {
        torch::Tensor mu;
        torch::Tensor sigma;
    };

    struct SequenceLaw {
        NormalLaw law;
        // bool, false where the draw before the command lies outside the sequence
        torch::Tensor known;
    };

    // exploration draws z = (u - mu) / sigma that last from one decision to the next:
    // z_t = rho z_(t-1) + sqrt(1 - rho^2) e_t, each z_t staying a standard normal
    class LastingNoise {
    public:
        // [nb_actions] rho per action, in [0, 1[
        explicit LastingNoise(const std::vector<float> &persistence);

        // law of the commands once the draws before them are known
        NormalLaw after(const NormalLaw &law, const torch::Tensor &previous_draw) const;

        // [units, T, nb_actions] laws and commands, births [units, T]: each command given the one
        // before it, whose draw is found again from the laws passed, gradient included
        SequenceLaw along(
            const NormalLaw &laws, const torch::Tensor &commands,
            const torch::Tensor &births) const;

    private:
        torch::Tensor persistence;
    };

}// namespace arenai::agent

#endif//ARENAI_AGENT_HOST_LASTING_NOISE_H
