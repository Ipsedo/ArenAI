#ifndef ARENAI_NOISE_MEMORY_H
#define ARENAI_NOISE_MEMORY_H

#include <torch/torch.h>

#include "../../distributions/lasting_noise.h"

namespace arenai::agent {

    // the last draw of every tank while it plays
    class NoiseMemory {
    public:
        explicit NoiseMemory(const LastingNoise &noise);

        // law of the coming commands [nb_tanks, nb_actions]; the one given after a birth
        NormalLaw coming(const NormalLaw &law) const;

        void remember(const NormalLaw &law, const torch::Tensor &command);

        // births: the coming draws follow none
        void reset();

    private:
        LastingNoise noise;
        torch::Tensor last_draw;
    };

}// namespace arenai::agent

#endif//ARENAI_NOISE_MEMORY_H
