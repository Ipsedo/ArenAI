#include <cmath>
#include <functional>
#include <random>

#include <core/curriculum.h>
#include <gtest/gtest.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr float MIN_SIDE = 250.f;
    constexpr float MAX_SIDE = 1414.f;
    constexpr int NB_BINS = 6;
    constexpr int SLOPE_WINDOW = 32;
    constexpr float UNIFORM_PROBA = 0.2f;
    constexpr std::uint64_t SEED = 42;
    constexpr int NB_SHELLS = 100000;

    LearningProgressCurriculum make_curriculum() {
        return {MIN_SIDE, MAX_SIDE, NB_BINS, SLOPE_WINDOW, UNIFORM_PROBA, SEED};
    }

    int bin_of(const float side) {
        const float width = (MAX_SIDE - MIN_SIDE) / static_cast<float>(NB_BINS);
        return std::min(static_cast<int>((side - MIN_SIDE) / width), NB_BINS - 1);
    }

    EpisodeShooting shooting_of(const float hit_ratio) {
        return {
            .nb_hits = static_cast<int>(std::lround(hit_ratio * static_cast<float>(NB_SHELLS))),
            .nb_shells = NB_SHELLS};
    }

    std::vector<float> probabilities(const LearningProgressCurriculum &curriculum) {
        std::vector<float> result;
        for (const auto &metric: curriculum.get_csv_only_metrics())
            result.push_back(metric->last_value());
        return result;
    }

    // play nb_episodes episodes, hit/shell given by (bin, episode index)
    void play(
        LearningProgressCurriculum &curriculum, const int first_episode, const int nb_episodes,
        const std::function<float(int, int)> &hit_ratio,
        const std::function<void(const std::vector<float> &)> &on_probabilities = {}) {
        for (int e = first_episode; e < first_episode + nb_episodes; e++) {
            const int bin = bin_of(curriculum.sample_side());
            curriculum.on_episode_end(shooting_of(hit_ratio(bin, e)));
            if (on_probabilities) on_probabilities(probabilities(curriculum));
        }
    }
}// namespace

TEST(LearningProgressCurriculumTest, SidesStayInsideRange) {
    auto curriculum = make_curriculum();

    for (int i = 0; i < 2000; i++) {
        const float side = curriculum.sample_side();
        ASSERT_GE(side, MIN_SIDE);
        ASSERT_LE(side, MAX_SIDE);
        curriculum.on_episode_end(shooting_of(0.3f));
    }
}

TEST(LearningProgressCurriculumTest, BootstrapIsUniform) {
    auto curriculum = make_curriculum();
    std::vector visits(NB_BINS, 0);

    for (int i = 0; i < SLOPE_WINDOW; i++) {
        visits[bin_of(curriculum.sample_side())]++;
        curriculum.on_episode_end(shooting_of(0.01f * static_cast<float>(i)));

        for (const float p: probabilities(curriculum))
            ASSERT_FLOAT_EQ(p, 1.f / static_cast<float>(NB_BINS));
    }

    for (const int nb_visits: visits) ASSERT_GT(nb_visits, 0);
}

TEST(LearningProgressCurriculumTest, EpisodeWithoutShellIsIgnored) {
    auto curriculum = make_curriculum();

    for (int i = 0; i < 2000; i++) {
        curriculum.sample_side();
        curriculum.on_episode_end({.nb_hits = 0, .nb_shells = 0});
    }

    for (const float p: probabilities(curriculum))
        ASSERT_FLOAT_EQ(p, 1.f / static_cast<float>(NB_BINS));
}

TEST(LearningProgressCurriculumTest, NoProgressAnywhereStaysUniform) {
    auto curriculum = make_curriculum();

    play(curriculum, 0, 1000, [](int, int) { return 0.3f; });

    for (const float p: probabilities(curriculum))
        ASSERT_FLOAT_EQ(p, 1.f / static_cast<float>(NB_BINS));
}

// E1: one bin progresses at the run 565 rate (4e-4 per episode), five stay flat, noise sd 0.017
TEST(LearningProgressCurriculumTest, ProgressingBinDominates) {
    constexpr int RISING_BIN = 2;
    constexpr int NB_BOOTSTRAP = 400;
    constexpr int NB_MEASURED = 200;

    auto curriculum = make_curriculum();
    std::mt19937 rng(SEED);
    std::normal_distribution noise(0.f, 0.017f);

    const auto hit_ratio = [&](const int bin, const int episode) {
        const float trend = bin == RISING_BIN ? 4e-4f * static_cast<float>(episode) : 0.f;
        return 0.1f + trend + noise(rng);
    };

    play(curriculum, 0, NB_BOOTSTRAP, hit_ratio);

    std::vector mean_probabilities(NB_BINS, 0.f);
    play(curriculum, NB_BOOTSTRAP, NB_MEASURED, hit_ratio, [&](const auto &p) {
        for (int b = 0; b < NB_BINS; b++)
            mean_probabilities[b] += p[b] / static_cast<float>(NB_MEASURED);
    });

    ASSERT_GE(mean_probabilities[RISING_BIN], 0.5f);
    for (int b = 0; b < NB_BINS; b++)
        if (b != RISING_BIN) ASSERT_LT(mean_probabilities[b], 0.15f);
}

TEST(LearningProgressCurriculumTest, SameSeedSameSides) {
    auto first = make_curriculum();
    auto second = make_curriculum();

    for (int i = 0; i < 500; i++) {
        const float side = first.sample_side();
        ASSERT_FLOAT_EQ(side, second.sample_side());

        const auto shooting = shooting_of(0.001f * static_cast<float>(i % 97));
        first.on_episode_end(shooting);
        second.on_episode_end(shooting);
    }
}
