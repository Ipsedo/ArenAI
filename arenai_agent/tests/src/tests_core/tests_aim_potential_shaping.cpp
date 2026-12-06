#include <cmath>
#include <vector>

#include <core/aim_potential_shaping.h>
#include <gtest/gtest.h>

using namespace arenai::agent;

namespace {
    constexpr float GAMMA = 0.998f;
    constexpr float SCALE = 3.f;
    constexpr int NB_STEPS = 6;

    // potentials[t] of the state before step t, potentials[NB_STEPS] the final state
    struct Episode {
        std::vector<std::vector<float>> potentials;
        std::vector<std::vector<bool>> life_ends;
    };

    std::vector<float> discounted_shaping(const Episode &episode) {
        AimPotentialShaping shaping(GAMMA, SCALE);
        shaping.reset(torch::tensor(episode.potentials[0]));

        const auto nb_tanks = static_cast<int64_t>(episode.potentials[0].size());

        std::vector<std::vector<float>> terms;
        for (int t = 0; t < NB_STEPS; t++) {
            std::vector<int> ends(episode.life_ends[t].begin(), episode.life_ends[t].end());
            const auto term = (shaping.shape(
                                   torch::tensor(ends).to(torch::kBool).reshape({nb_tanks, 1}),
                                   torch::tensor(episode.potentials[t + 1]))
                               / SCALE)
                                  .reshape({-1});
            terms.emplace_back(term.data_ptr<float>(), term.data_ptr<float>() + nb_tanks);
        }

        // sum per tank of gamma^k F / scale, k restarting after each life end
        std::vector sums(nb_tanks, 0.f);
        std::vector discounts(nb_tanks, 1.f);
        for (int t = 0; t < NB_STEPS; t++)
            for (int i = 0; i < nb_tanks; i++) {
                sums[i] += discounts[i] * terms[t][i];
                discounts[i] = episode.life_ends[t][i] ? 1.f : discounts[i] * GAMMA;
            }
        return sums;
    }
}// namespace

TEST(AimPotentialShapingTest, CutLivesTelescopeToMinusTheFirstPotential) {
    // tank 0 dies at step 2 (zero potential after), tank 1 is truncated at every step
    const Episode episode{
        .potentials =
            {{0.1f, 0.2f},
             {0.05f, 0.f},
             {0.2f, 0.f},
             {0.f, 0.f},
             {0.f, 0.f},
             {0.f, 0.f},
             {0.f, 0.f}},
        .life_ends = {
            {false, true}, {false, true}, {true, true}, {true, true}, {true, true}, {true, true}}};

    const auto sums = discounted_shaping(episode);

    ASSERT_NEAR(sums[0], -0.1f, 1e-5f);
    ASSERT_NEAR(sums[1], -0.2f, 1e-5f);
}

TEST(AimPotentialShapingTest, TruncatedLifeRestartsFromTheRespawnPotential) {
    // truncated at step 2, respawned with potential 0.25, alive until the time limit
    const Episode episode{
        .potentials = {{0.1f}, {0.15f}, {0.12f}, {0.25f}, {0.3f}, {0.07f}, {0.2f}},
        .life_ends = {{false}, {false}, {true}, {false}, {false}, {false}}};

    const auto sums = discounted_shaping(episode);

    // life 1: -P(s0); life 2 (3 steps to the limit): gamma^3 P(s_T) - P(respawn)
    ASSERT_NEAR(sums[0], -0.1f + std::pow(GAMMA, 3.f) * 0.2f - 0.25f, 1e-5f);
}

TEST(AimPotentialShapingTest, TimeLimitKeepsTheDiscountedLastPotential) {
    const Episode episode{
        .potentials = {{0.3f}, {0.1f}, {0.2f}, {0.f}, {0.05f}, {0.25f}, {0.15f}},
        .life_ends = {{false}, {false}, {false}, {false}, {false}, {false}}};

    const auto sums = discounted_shaping(episode);

    ASSERT_NEAR(sums[0], std::pow(GAMMA, static_cast<float>(NB_STEPS)) * 0.15f - 0.3f, 1e-5f);
}
