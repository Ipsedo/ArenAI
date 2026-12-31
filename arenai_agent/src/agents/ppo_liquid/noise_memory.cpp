#include "./noise_memory.h"

namespace arenai::agent {

    NoiseMemory::NoiseMemory(const LastingNoise &noise) : noise(noise) {}

    NormalLaw NoiseMemory::coming(const NormalLaw &law) const {
        if (!last_draw.defined() || last_draw.sizes() != law.mu.sizes()) return law;
        return noise.after(law, last_draw);
    }

    void NoiseMemory::remember(const NormalLaw &law, const torch::Tensor &command) {
        last_draw = ((command - law.mu) / law.sigma).detach();
    }

    void NoiseMemory::reset() { last_draw = torch::Tensor(); }

}// namespace arenai::agent
