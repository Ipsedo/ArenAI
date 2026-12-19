#include <cmath>
#include <functional>
#include <random>
#include <stdexcept>

#include <core/range_pair_layout.h>
#include <gtest/gtest.h>

using namespace arenai;
using namespace arenai::agent;

namespace {
    class FakeLineOfFire final : public core::AbstractLineOfFire {
    public:
        explicit FakeLineOfFire(std::function<bool(glm::vec2, glm::vec2)> clear)
            : clear(std::move(clear)) {}

        bool is_clear(const glm::vec2 from, const glm::vec2 to) const override {
            return clear(from, to);
        }

    private:
        std::function<bool(glm::vec2, glm::vec2)> clear;
    };

    glm::vec2 cell_centre(const int p) {
        return {
            (static_cast<float>(p % 4) - 1.5f) * 1000.f,
            (static_cast<float>(p / 4) - 1.5f) * 1000.f};
    }

    std::vector<float> distances_of(const int nb_pairs) {
        std::vector<float> result;
        for (int p = 0; p < nb_pairs; p++) result.push_back(30.f + 35.f * static_cast<float>(p));
        return result;
    }
}// namespace

TEST(RangePairLayoutTest, ClearLinesPairCentredOnItsCell) {
    const auto distances = distances_of(16);
    const RangePairLayout layout(distances);
    const FakeLineOfFire always_clear([](glm::vec2, glm::vec2) { return true; });
    std::mt19937 rng(42);

    const auto positions = layout.positions(32, always_clear, rng);

    ASSERT_EQ(positions.size(), 32);
    for (int p = 0; p < 16; p++) {
        const auto first = positions[2 * p];
        const auto second = positions[2 * p + 1];
        ASSERT_NEAR(glm::distance(first, second), distances[p], 1e-2f);
        const auto centre = (first + second) / 2.f;
        ASSERT_NEAR(centre.x, cell_centre(p).x, 1e-2f);
        ASSERT_NEAR(centre.y, cell_centre(p).y, 1e-2f);
    }
}

TEST(RangePairLayoutTest, BlockedAxesAreRedrawn) {
    const RangePairLayout layout(std::vector(4, 300.f));
    // only axes within 0.2 rad of the x axis are clear
    const FakeLineOfFire narrow([](const glm::vec2 from, const glm::vec2 to) {
        const auto axis = glm::normalize(to - from);
        return std::abs(axis.y) < std::sin(0.2f);
    });
    std::mt19937 rng(42);

    const auto positions = layout.positions(8, narrow, rng);

    for (int p = 0; p < 4; p++) {
        const auto axis = glm::normalize(positions[2 * p + 1] - positions[2 * p]);
        ASSERT_LT(std::abs(axis.y), std::sin(0.2f));
        ASSERT_NEAR(glm::distance(positions[2 * p], positions[2 * p + 1]), 300.f, 1e-2f);
    }
}

TEST(RangePairLayoutTest, BlockedCentreMovesInsideItsCell) {
    const std::vector distances{600.f, 600.f};
    const RangePairLayout layout(distances);
    // every line through a 50 m disc around a cell centre is blocked
    const FakeLineOfFire hill([](const glm::vec2 from, const glm::vec2 to) {
        for (int p = 0; p < 2; p++) {
            const auto c = cell_centre(p);
            const auto d = to - from;
            const float t = glm::clamp(glm::dot(c - from, d) / glm::dot(d, d), 0.f, 1.f);
            if (glm::distance(from + t * d, c) < 50.f) return false;
        }
        return true;
    });
    std::mt19937 rng(42);

    const auto positions = layout.positions(4, hill, rng);

    for (int p = 0; p < 2; p++)
        for (const auto &tank: {positions[2 * p], positions[2 * p + 1]}) {
            ASSERT_LE(std::abs(tank.x - cell_centre(p).x), 500.f + 1e-2f);
            ASSERT_LE(std::abs(tank.y - cell_centre(p).y), 500.f + 1e-2f);
        }
}

TEST(RangePairLayoutTest, RefusesTanksThatDoNotFormThePairs) {
    const RangePairLayout layout(distances_of(3));
    const FakeLineOfFire always_clear([](glm::vec2, glm::vec2) { return true; });
    std::mt19937 rng(42);

    ASSERT_THROW(layout.positions(7, always_clear, rng), std::invalid_argument);
    ASSERT_THROW(
        RangePairLayout(distances_of(17)).positions(34, always_clear, rng), std::invalid_argument);
}

TEST(RangePairLayoutTest, PairShootingsSumBothTanks) {
    const auto pairs = pair_shootings(
        {{.nb_hits = 1, .nb_shells = 3},
         {.nb_hits = 2, .nb_shells = 5},
         {.nb_hits = 0, .nb_shells = 0},
         {.nb_hits = 4, .nb_shells = 4}});

    ASSERT_EQ(pairs.size(), 2);
    ASSERT_EQ(pairs[0].nb_hits, 3);
    ASSERT_EQ(pairs[0].nb_shells, 8);
    ASSERT_EQ(pairs[1].nb_hits, 4);
    ASSERT_EQ(pairs[1].nb_shells, 4);
}
