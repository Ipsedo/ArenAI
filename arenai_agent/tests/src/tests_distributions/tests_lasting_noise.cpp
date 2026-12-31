#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <agents/ppo_liquid/noise_memory.h>
#include <distributions/gaussian_tanh.h>
#include <distributions/lasting_noise.h>
#include <gtest/gtest.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr float RHO = 0.82f;
    constexpr int NB_STEPS = 6;

    torch::Tensor no_birth(const int nb_units) {
        return torch::zeros({nb_units, NB_STEPS}, torch::kBool);
    }

    torch::Tensor birth_at(const int nb_units, const std::vector<int> &steps) {
        auto births = no_birth(nb_units);
        for (const int step: steps) births.select(1, step).fill_(true);
        return births;
    }

    // log-density of [T] pre-tanh commands whose draws have the covariance rho^|i - j|
    torch::Tensor joint_log_density(
        const torch::Tensor &commands, const torch::Tensor &mu, const torch::Tensor &sigma) {
        const auto steps = torch::arange(commands.size(0), torch::kDouble);
        const auto correlation =
            torch::pow(static_cast<double>(RHO), (steps.unsqueeze(0) - steps.unsqueeze(1)).abs());
        const auto draws = (commands - mu) / sigma;
        const auto quadratic =
            torch::matmul(draws, torch::matmul(torch::linalg_inv(correlation), draws));
        const auto nb_steps = static_cast<double>(commands.size(0));
        return -0.5
                   * (quadratic + torch::logdet(correlation)
                      + nb_steps * std::log(2. * std::numbers::pi))
               - torch::log(sigma).sum();
    }

    torch::Tensor normal_log_density(const torch::Tensor &commands, const NormalLaw &law) {
        return -0.5 * torch::square((commands - law.mu) / law.sigma) - torch::log(law.sigma)
               - 0.5 * std::log(2. * std::numbers::pi);
    }
}// namespace

TEST(LastingNoiseTest, ScoreAndGradientAreThoseOfTheWholeSequence) {
    torch::manual_seed(0);
    const LastingNoise noise({RHO});
    const auto options = torch::TensorOptions(torch::kDouble);
    const auto mu = torch::randn({1, NB_STEPS, 1}, options).requires_grad_(true);
    const auto sigma = (0.1 + torch::rand({1, NB_STEPS, 1}, options)).requires_grad_(true);
    const auto commands = torch::randn({1, NB_STEPS, 1}, options);

    const auto [law, known] = noise.along({.mu = mu, .sigma = sigma}, commands, birth_at(1, {0}));
    const auto score = normal_log_density(commands, law).sum();
    const auto expected = joint_log_density(commands.flatten(), mu.flatten(), sigma.flatten());

    ASSERT_TRUE(known.all().item<bool>());
    ASSERT_NEAR(score.item<double>(), expected.item<double>(), 1e-4);

    const auto gradients = torch::autograd::grad({score}, {mu, sigma});
    const auto expected_gradients = torch::autograd::grad({expected}, {mu, sigma});
    ASSERT_TRUE(torch::allclose(gradients[0], expected_gradients[0], 1e-4, 1e-4));
    ASSERT_TRUE(torch::allclose(gradients[1], expected_gradients[1], 1e-4, 1e-4));
}

TEST(LastingNoiseTest, ZeroPersistenceLeavesTheLaw) {
    const LastingNoise noise({0.f, 0.f});
    const NormalLaw laws{
        .mu = torch::randn({3, NB_STEPS, 2}), .sigma = torch::rand({3, NB_STEPS, 2}) + 0.1f};

    const auto [law, known] = noise.along(laws, torch::randn({3, NB_STEPS, 2}), no_birth(3));

    ASSERT_TRUE(torch::equal(law.mu, laws.mu));
    ASSERT_TRUE(torch::equal(law.sigma, laws.sigma));
    ASSERT_TRUE(known.all().item<bool>());
}

TEST(LastingNoiseTest, BirthFollowsNoDraw) {
    const LastingNoise noise({RHO});
    const NormalLaw laws{
        .mu = torch::randn({2, NB_STEPS, 1}), .sigma = torch::rand({2, NB_STEPS, 1}) + 0.1f};

    const auto [law, known] =
        noise.along(laws, torch::randn({2, NB_STEPS, 1}), birth_at(2, {0, 3}));

    for (const int birth: {0, 3}) {
        ASSERT_TRUE(torch::equal(law.mu.select(1, birth), laws.mu.select(1, birth)));
        ASSERT_TRUE(torch::equal(law.sigma.select(1, birth), laws.sigma.select(1, birth)));
    }
    ASSERT_FALSE(torch::allclose(law.mu.select(1, 4), laws.mu.select(1, 4)));
}

TEST(LastingNoiseTest, OnlyTheLastingActionIsUnknownWhereASequenceIsCut) {
    const LastingNoise noise({0.f, RHO});
    const NormalLaw laws{
        .mu = torch::zeros({2, NB_STEPS, 2}), .sigma = torch::ones({2, NB_STEPS, 2})};

    const auto known = noise.along(laws, torch::randn({2, NB_STEPS, 2}), no_birth(2)).known;

    ASSERT_TRUE(known.select(2, 0).all().item<bool>());
    ASSERT_FALSE(known.select(2, 1).select(1, 0).any().item<bool>());
    ASSERT_TRUE(known.select(2, 1).slice(1, 1).all().item<bool>());
}

TEST(LastingNoiseTest, PersistenceOutOfRangeIsRefused) {
    ASSERT_THROW(LastingNoise({1.f}), std::invalid_argument);
    ASSERT_THROW(LastingNoise({-0.1f}), std::invalid_argument);
}

TEST(NoiseMemoryTest, PlayedDrawsKeepTheirSizeAndLast) {
    torch::manual_seed(0);
    constexpr int nb_tanks = 100000;
    NoiseMemory memory(LastingNoise({RHO}));
    const NormalLaw policy{
        .mu = torch::full({nb_tanks, 1}, 0.3f), .sigma = torch::full({nb_tanks, 1}, 0.15f)};

    const auto next_draw = [&] {
        const auto [mu, sigma] = memory.coming(policy);
        const auto command = gaussian_tanh_sample(mu, sigma).second;
        memory.remember(policy, command);
        return (command - policy.mu) / policy.sigma;
    };

    auto previous = next_draw();
    for (int t = 0; t < NB_STEPS; t++) {
        const auto draw = next_draw();
        ASSERT_NEAR(draw.mean().item<float>(), 0.f, 0.02f);
        ASSERT_NEAR(draw.std().item<float>(), 1.f, 0.02f);
        ASSERT_NEAR((draw * previous).mean().item<float>(), RHO, 0.02f);
        previous = draw;
    }

    memory.reset();
    ASSERT_NEAR((next_draw() * previous).mean().item<float>(), 0.f, 0.02f);
}
