#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <ranges>

#include <core/curriculum.h>
#include <gtest/gtest.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    const std::vector EDGES{30.f, 60.f, 100.f, 150.f, 300.f, 600.f};
    const int NB_BANDS = static_cast<int>(EDGES.size()) - 1;
    constexpr int SLOPE_WINDOW = 32;
    constexpr int PLATEAU_WINDOW = 128;
    constexpr float UNIFORM_PROBA = 0.2f;
    constexpr std::uint64_t SEED = 42;
    constexpr int NB_SHELLS = 100000;

    LearningProgressCurriculum make_curriculum(const int nb_pairs = 1) {
        return {EDGES, nb_pairs, SLOPE_WINDOW, PLATEAU_WINDOW, UNIFORM_PROBA, SEED};
    }

    int band_of(const float distance) {
        int b = 0;
        while (b < NB_BANDS - 1 && distance >= EDGES[b + 1]) b++;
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

    int nb_open_bands(const LearningProgressCurriculum &curriculum) {
        return static_cast<int>(std::ranges::count_if(
            probabilities(curriculum), [](const float p) { return p > 0.f; }));
    }

    int sample_band(LearningProgressCurriculum &curriculum) {
        return band_of(curriculum.sample_pair_distances().front());
    }

    // play nb_episodes one-pair episodes, hit/shell given by (band, episode index)
    void play(
        LearningProgressCurriculum &curriculum, const int first_episode, const int nb_episodes,
        const std::function<float(int, int)> &hit_ratio,
        const std::function<void(const std::vector<float> &)> &on_probabilities = {}) {
        for (int e = first_episode; e < first_episode + nb_episodes; e++) {
            const int band = sample_band(curriculum);
            curriculum.on_episode_end({shooting_of(hit_ratio(band, e))});
            if (on_probabilities) on_probabilities(probabilities(curriculum));
        }
    }
}// namespace

TEST(LearningProgressCurriculumTest, DistancesStayInsideRange) {
    auto curriculum = make_curriculum(16);

    for (int i = 0; i < 2000; i++) {
        const auto distances = curriculum.sample_pair_distances();
        ASSERT_EQ(distances.size(), 16);
        for (const float distance: distances) {
            ASSERT_GE(distance, EDGES.front());
            ASSERT_LE(distance, EDGES.back());
        }
        curriculum.on_episode_end(std::vector(16, shooting_of(0.3f)));
    }
}

TEST(LearningProgressCurriculumTest, RisingFirstBandKeepsFrontierClosed) {
    auto curriculum = make_curriculum();

    for (int i = 0; i < 4 * PLATEAU_WINDOW; i++) {
        ASSERT_EQ(sample_band(curriculum), 0);
        curriculum.on_episode_end({shooting_of(0.1f + 1e-3f * static_cast<float>(i))});

        const auto p = probabilities(curriculum);
        ASSERT_FLOAT_EQ(p[0], 1.f);
        for (int b = 1; b < NB_BANDS; b++) ASSERT_FLOAT_EQ(p[b], 0.f);
    }
}

TEST(LearningProgressCurriculumTest, FlatFirstBandOpensAtPlateauWindow) {
    auto curriculum = make_curriculum();

    for (int i = 0; i < PLATEAU_WINDOW - 1; i++) {
        curriculum.sample_pair_distances();
        curriculum.on_episode_end({shooting_of(0.3f)});
        ASSERT_EQ(nb_open_bands(curriculum), 1);
    }

    curriculum.sample_pair_distances();
    curriculum.on_episode_end({shooting_of(0.3f)});
    ASSERT_EQ(nb_open_bands(curriculum), 2);
}

// the pairs of one band give one value per episode: the window counts episodes, not pairs
TEST(LearningProgressCurriculumTest, PairsOfOneBandPoolIntoOneEpisode) {
    auto curriculum = make_curriculum(16);

    for (int i = 0; i < PLATEAU_WINDOW - 1; i++) {
        curriculum.sample_pair_distances();
        curriculum.on_episode_end(std::vector(16, shooting_of(0.3f)));
        ASSERT_EQ(nb_open_bands(curriculum), 1);
    }

    curriculum.sample_pair_distances();
    curriculum.on_episode_end(std::vector(16, shooting_of(0.3f)));
    ASSERT_EQ(nb_open_bands(curriculum), 2);
}

TEST(LearningProgressCurriculumTest, FallingFirstBandOpens) {
    auto curriculum = make_curriculum();

    play(curriculum, 0, PLATEAU_WINDOW, [](int, const int e) {
        return 0.5f - 1e-3f * static_cast<float>(e);
    });

    ASSERT_EQ(nb_open_bands(curriculum), 2);
}

TEST(LearningProgressCurriculumTest, NewBandDrawnUniformlyUntilSlopeWindow) {
    auto curriculum = make_curriculum();
    const auto hit_ratio = [](const int band, const int e) {
        return band == 0 ? 0.5f - 1e-3f * static_cast<float>(e) : 3e-3f * static_cast<float>(e);
    };

    play(curriculum, 0, PLATEAU_WINDOW, hit_ratio);
    ASSERT_EQ(nb_open_bands(curriculum), 2);

    int nb_new_band = 0;
    int e = PLATEAU_WINDOW;
    while (nb_new_band < SLOPE_WINDOW - 1) {
        const int band = sample_band(curriculum);
        ASSERT_LE(band, 1);
        nb_new_band += band == 1;
        curriculum.on_episode_end({shooting_of(hit_ratio(band, e++))});

        const auto p = probabilities(curriculum);
        ASSERT_FLOAT_EQ(p[0], 0.5f);
        ASSERT_FLOAT_EQ(p[1], 0.5f);
    }

    while (nb_new_band < SLOPE_WINDOW) {
        const int band = sample_band(curriculum);
        nb_new_band += band == 1;
        curriculum.on_episode_end({shooting_of(hit_ratio(band, e++))});
    }
    ASSERT_NE(probabilities(curriculum)[0], 0.5f);
}

TEST(LearningProgressCurriculumTest, FlatEverywhereOpensEveryBandThenStaysUniform) {
    auto curriculum = make_curriculum();

    play(curriculum, 0, 20000, [](int, int) { return 0.3f; });

    for (const float p: probabilities(curriculum))
        ASSERT_FLOAT_EQ(p, 1.f / static_cast<float>(NB_BANDS));
}

TEST(LearningProgressCurriculumTest, BandsSpanTheirEdges) {
    auto curriculum = make_curriculum(16);
    for (int i = 0; i < 4000; i++) {
        curriculum.sample_pair_distances();
        curriculum.on_episode_end(std::vector(16, shooting_of(0.3f)));
    }
    ASSERT_EQ(nb_open_bands(curriculum), NB_BANDS);

    std::vector lowest(NB_BANDS, EDGES.back());
    std::vector highest(NB_BANDS, EDGES.front());
    for (int i = 0; i < 2000; i++) {
        for (const float distance: curriculum.sample_pair_distances()) {
            const int b = band_of(distance);
            lowest[b] = std::min(lowest[b], distance);
            highest[b] = std::max(highest[b], distance);
        }
        curriculum.on_episode_end(std::vector(16, shooting_of(0.3f)));
    }

    for (int b = 0; b < NB_BANDS; b++) {
        ASSERT_NEAR(lowest[b], EDGES[b], 0.02f * (EDGES[b + 1] - EDGES[b]));
        ASSERT_NEAR(highest[b], EDGES[b + 1], 0.02f * (EDGES[b + 1] - EDGES[b]));
    }
}

TEST(LearningProgressCurriculumTest, EpisodeWithoutShellIsIgnored) {
    auto curriculum = make_curriculum(16);

    for (int i = 0; i < 2000; i++) {
        curriculum.sample_pair_distances();
        curriculum.on_episode_end(std::vector(16, EpisodeShooting{.nb_hits = 0, .nb_shells = 0}));
    }

    ASSERT_EQ(nb_open_bands(curriculum), 1);
}

// E1: once every band is open, one band progresses at the run 565 rate (4e-4 per episode), the
// others stay flat, noise sd 0.017
TEST(LearningProgressCurriculumTest, ProgressingBandDominates) {
    constexpr int RISING_BAND = 2;
    constexpr int NB_BOOTSTRAP = 400;
    constexpr int NB_MEASURED = 200;

    auto curriculum = make_curriculum();
    int e = 0;
    do {
        ASSERT_LT(e, 20000);
        play(curriculum, e++, 1, [](int, int) { return 0.1f; });
    } while (nb_open_bands(curriculum) < NB_BANDS);

    std::mt19937 rng(SEED);
    std::normal_distribution noise(0.f, 0.017f);
    const auto hit_ratio = [&](const int band, const int episode) {
        const float trend = band == RISING_BAND ? 4e-4f * static_cast<float>(episode - e) : 0.f;
        return 0.1f + trend + noise(rng);
    };

    play(curriculum, e, NB_BOOTSTRAP, hit_ratio);

    std::vector mean_probabilities(NB_BANDS, 0.f);
    play(curriculum, e + NB_BOOTSTRAP, NB_MEASURED, hit_ratio, [&](const auto &p) {
        for (int b = 0; b < NB_BANDS; b++)
            mean_probabilities[b] += p[b] / static_cast<float>(NB_MEASURED);
    });

    ASSERT_GE(mean_probabilities[RISING_BAND], 0.5f);
    for (int b = 0; b < NB_BANDS; b++)
        if (b != RISING_BAND) ASSERT_LT(mean_probabilities[b], 0.15f);
}

TEST(LearningProgressCurriculumTest, SameSeedSameDistances) {
    auto first = make_curriculum(16);
    auto second = make_curriculum(16);

    for (int i = 0; i < 2000; i++) {
        ASSERT_EQ(first.sample_pair_distances(), second.sample_pair_distances());

        const std::vector shootings(16, shooting_of(0.001f * static_cast<float>(i % 97)));
        first.on_episode_end(shootings);
        second.on_episode_end(shootings);
    }
}
