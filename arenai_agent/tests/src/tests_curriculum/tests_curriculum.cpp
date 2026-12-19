#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <random>
#include <ranges>

#include <core/curriculum.h>
#include <gtest/gtest.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    constexpr float MIN_SIDE = 250.f;
    constexpr float MAX_SIDE = 1414.f;
    constexpr int NB_BINS = 6;
    constexpr int SLOPE_WINDOW = 32;
    constexpr int OPENING_WINDOW = 128;
    constexpr float UNIFORM_PROBA = 0.2f;
    constexpr std::uint64_t SEED = 42;
    constexpr int NB_SHELLS = 100000;
    constexpr float PEEK_PROBA = 0.2f;

    LearningProgressCurriculum make_curriculum() {
        return {MIN_SIDE, MAX_SIDE, NB_BINS, SLOPE_WINDOW, OPENING_WINDOW, UNIFORM_PROBA, SEED};
    }

    float edge(const int b) {
        return MIN_SIDE
               * std::pow(MAX_SIDE / MIN_SIDE, static_cast<float>(b) / static_cast<float>(NB_BINS));
    }

    int bin_of(const float side) {
        int b = 0;
        while (b < NB_BINS - 1 && side >= edge(b + 1)) b++;
        return b;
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

    // open bins plus the peeked one
    int nb_drawn_bins(const LearningProgressCurriculum &curriculum) {
        return static_cast<int>(std::ranges::count_if(
            probabilities(curriculum), [](const float p) { return p > 0.f; }));
    }

    // every bin's hit/shell rises with the episode index: each peeked bin opens in turn
    int open_every_bin(LearningProgressCurriculum &curriculum) {
        int e = 0;
        do {
            curriculum.sample_side();
            curriculum.on_episode_end(shooting_of(1e-4f * static_cast<float>(e++)));
        } while (e < 50000
                 && (nb_drawn_bins(curriculum) < NB_BINS
                     || probabilities(curriculum).back() == PEEK_PROBA));
        EXPECT_LT(e, 50000);
        return e;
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

    for (int i = 0; i < 5000; i++) {
        const float side = curriculum.sample_side();
        ASSERT_GE(side, MIN_SIDE);
        ASSERT_LE(side, MAX_SIDE);
        curriculum.on_episode_end(shooting_of(0.3f));
    }
}

TEST(LearningProgressCurriculumTest, FirstBinOpenSecondPeekedAtStart) {
    auto curriculum = make_curriculum();
    curriculum.sample_side();
    curriculum.on_episode_end(shooting_of(0.3f));

    const auto p = probabilities(curriculum);
    ASSERT_FLOAT_EQ(p[0], 1.f - PEEK_PROBA);
    ASSERT_FLOAT_EQ(p[1], PEEK_PROBA);
    for (int b = 2; b < NB_BINS; b++) ASSERT_FLOAT_EQ(p[b], 0.f);

    int nb_peeked = 0;
    for (int i = 0; i < 2000; i++) {
        const int bin = bin_of(curriculum.sample_side());
        ASSERT_LE(bin, 1);
        nb_peeked += bin == 1;
        curriculum.on_episode_end(shooting_of(0.3f));
    }
    ASSERT_NEAR(static_cast<float>(nb_peeked) / 2000.f, PEEK_PROBA, 0.03f);
}

TEST(LearningProgressCurriculumTest, FlatPeekedBinStaysPeeked) {
    auto curriculum = make_curriculum();

    play(curriculum, 0, 20 * OPENING_WINDOW, [](const int bin, const int e) {
        return bin == 0 ? 0.1f + 1e-4f * static_cast<float>(e) : 0.05f;
    });

    ASSERT_EQ(nb_drawn_bins(curriculum), 2);
    ASSERT_FLOAT_EQ(probabilities(curriculum)[1], PEEK_PROBA);
}

TEST(LearningProgressCurriculumTest, FallingPeekedBinStaysPeeked) {
    auto curriculum = make_curriculum();

    play(curriculum, 0, 20 * OPENING_WINDOW, [](const int bin, const int e) {
        return bin == 0 ? 0.3f : 0.5f - 1e-5f * static_cast<float>(e);
    });

    ASSERT_EQ(nb_drawn_bins(curriculum), 2);
}

TEST(LearningProgressCurriculumTest, RisingPeekedBinOpensAtOpeningWindow) {
    auto curriculum = make_curriculum();
    const auto hit_ratio = [](const int bin, const int e) {
        return bin == 0 ? 0.3f : 0.05f + 1e-4f * static_cast<float>(e);
    };

    int nb_peeked = 0;
    int e = 0;
    while (nb_peeked < OPENING_WINDOW - 1) {
        const int bin = bin_of(curriculum.sample_side());
        nb_peeked += bin == 1;
        curriculum.on_episode_end(shooting_of(hit_ratio(bin, e++)));
        ASSERT_EQ(nb_drawn_bins(curriculum), 2);
    }

    int bin;
    do {
        bin = bin_of(curriculum.sample_side());
        curriculum.on_episode_end(shooting_of(hit_ratio(bin, e++)));
    } while (bin != 1);

    ASSERT_EQ(nb_drawn_bins(curriculum), 3);
    const auto p = probabilities(curriculum);
    ASSERT_FLOAT_EQ(p[2], PEEK_PROBA);
    ASSERT_FLOAT_EQ(p[0] + p[1], 1.f - PEEK_PROBA);
}

TEST(LearningProgressCurriculumTest, NoisyFlatPeekedBinRarelyOpensEarly) {
    std::mt19937 rng(SEED);
    std::normal_distribution noise(0.f, 0.017f);

    auto curriculum = make_curriculum();
    play(curriculum, 0, 5 * OPENING_WINDOW, [&](const int bin, int) {
        return (bin == 0 ? 0.3f : 0.05f) + noise(rng);
    });

    ASSERT_EQ(nb_drawn_bins(curriculum), 2);
}

TEST(LearningProgressCurriculumTest, EveryBinOpensThenNothingIsPeeked) {
    auto curriculum = make_curriculum();
    open_every_bin(curriculum);

    const auto p = probabilities(curriculum);
    ASSERT_NEAR(std::accumulate(p.begin(), p.end(), 0.f), 1.f, 1e-5f);
    for (const float bin_p: p) ASSERT_GT(bin_p, 0.f);
}

TEST(LearningProgressCurriculumTest, FlatOpenBinsStayUniform) {
    auto curriculum = make_curriculum();
    open_every_bin(curriculum);

    play(curriculum, 0, 20000, [](int, int) { return 0.3f; });

    for (const float p: probabilities(curriculum))
        ASSERT_FLOAT_EQ(p, 1.f / static_cast<float>(NB_BINS));
}

TEST(LearningProgressCurriculumTest, BinsAreGeometric) {
    auto curriculum = make_curriculum();
    open_every_bin(curriculum);
    play(curriculum, 0, 20000, [](int, int) { return 0.3f; });

    std::vector lowest(NB_BINS, MAX_SIDE);
    std::vector highest(NB_BINS, MIN_SIDE);
    for (int i = 0; i < 20000; i++) {
        const float side = curriculum.sample_side();
        const int b = bin_of(side);
        lowest[b] = std::min(lowest[b], side);
        highest[b] = std::max(highest[b], side);
        curriculum.on_episode_end(shooting_of(0.3f));
    }

    ASSERT_NEAR(edge(1), 333.7f, 0.1f);
    ASSERT_NEAR(edge(NB_BINS - 1), 1059.3f, 0.1f);
    for (int b = 0; b < NB_BINS; b++) {
        ASSERT_NEAR(lowest[b], edge(b), 0.02f * (edge(b + 1) - edge(b)));
        ASSERT_NEAR(highest[b], edge(b + 1), 0.02f * (edge(b + 1) - edge(b)));
    }
}

TEST(LearningProgressCurriculumTest, EpisodeWithoutShellIsIgnored) {
    auto curriculum = make_curriculum();

    for (int i = 0; i < 2000; i++) {
        curriculum.sample_side();
        curriculum.on_episode_end({.nb_hits = 0, .nb_shells = 0});
    }

    ASSERT_EQ(nb_drawn_bins(curriculum), 2);
}

// once every bin is open, one bin progresses at the run 565 rate (4e-4 per episode), five stay
// flat, noise sd 0.017
TEST(LearningProgressCurriculumTest, ProgressingBinDominates) {
    constexpr int RISING_BIN = 2;
    constexpr int NB_BOOTSTRAP = 400;
    constexpr int NB_MEASURED = 200;

    auto curriculum = make_curriculum();
    const int e = open_every_bin(curriculum);

    std::mt19937 rng(SEED);
    std::normal_distribution noise(0.f, 0.017f);
    const auto hit_ratio = [&](const int bin, const int episode) {
        const float trend = bin == RISING_BIN ? 4e-4f * static_cast<float>(episode - e) : 0.f;
        return 0.1f + trend + noise(rng);
    };

    play(curriculum, e, NB_BOOTSTRAP, hit_ratio);

    std::vector mean_probabilities(NB_BINS, 0.f);
    play(curriculum, e + NB_BOOTSTRAP, NB_MEASURED, hit_ratio, [&](const auto &p) {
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

    for (int i = 0; i < 5000; i++) {
        const float side = first.sample_side();
        ASSERT_FLOAT_EQ(side, second.sample_side());

        const auto shooting = shooting_of(0.001f * static_cast<float>(i % 97));
        first.on_episode_end(shooting);
        second.on_episode_end(shooting);
    }
}
