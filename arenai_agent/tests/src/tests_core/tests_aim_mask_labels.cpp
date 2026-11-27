#include <numbers>

#include <core/aim_mask_labels.h>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>

using namespace arenai::agent;

namespace {
    constexpr int ROWS = 8;
    constexpr int COLUMNS = 16;
    constexpr float DEFAULT_FOV = std::numbers::pi_v<float> / 4.f;

    // camera at the origin looking down +z, aspect of the vision
    glm::mat4 view_projection(const float fov) {
        return glm::perspectiveRH_ZO(fov, 2.f, 1.f, 10000.f)
               * glm::lookAt(glm::vec3(0.f), glm::vec3(0.f, 0.f, 1.f), glm::vec3(0.f, 1.f, 0.f));
    }

    AimMaskLabels labels_of(const std::vector<ViewSighting> &sightings) {
        return aim_mask_labels({sightings}, ROWS, COLUMNS);
    }
}// namespace

TEST(AimMaskLabelsTest, NoEnemyIsAnEmptyFullyWeightedMask) {
    const auto [labels, weights] = labels_of({});

    ASSERT_EQ(labels.sizes().vec(), (std::vector<int64_t>{1, ROWS, COLUMNS}));
    ASSERT_EQ(labels.sum().item<float>(), 0.f);
    ASSERT_EQ(weights.sum().item<float>(), static_cast<float>(ROWS * COLUMNS));
}

TEST(AimMaskLabelsTest, CentredEnemyLabelsTheFourCentreCells) {
    const auto sighting = view_sighting(view_projection(DEFAULT_FOV), {0.f, 0.f, 100.f}, true);
    ASSERT_TRUE(sighting.has_value());

    const auto [labels, weights] = labels_of({*sighting});

    ASSERT_EQ(labels.sum().item<float>(), 4.f);
    for (const int r: {3, 4})
        for (const int c: {7, 8}) ASSERT_EQ(labels[0][r][c].item<float>(), 1.f);
    ASSERT_EQ(weights.sum().item<float>(), static_cast<float>(ROWS * COLUMNS));
}

TEST(AimMaskLabelsTest, EnemyUpRightLabelsTheTopRightCorner) {
    // NDC (0.9, 0.9): right of the camera is -x when looking down +z with +y up
    const float tan_half = std::tan(DEFAULT_FOV / 2.f);
    const glm::vec3 centre(-0.9f * 2.f * tan_half * 400.f, 0.9f * tan_half * 400.f, 400.f);

    const auto sighting = view_sighting(view_projection(DEFAULT_FOV), centre, true);
    ASSERT_TRUE(sighting.has_value());

    const auto [labels, weights] = labels_of({*sighting});

    ASSERT_EQ(labels[0][0][COLUMNS - 1].item<float>(), 1.f);
    ASSERT_EQ(labels.sum().item<float>(), 1.f);
}

TEST(AimMaskLabelsTest, EnemyBehindOrOutsideTheFrameIsNotSighted) {
    ASSERT_FALSE(view_sighting(view_projection(DEFAULT_FOV), {0.f, 0.f, -100.f}, true));
    ASSERT_FALSE(view_sighting(view_projection(DEFAULT_FOV), {500.f, 0.f, 100.f}, true));
}

TEST(AimMaskLabelsTest, OccludedEnemyMasksItsCellsOut) {
    const auto sighting = view_sighting(view_projection(DEFAULT_FOV), {0.f, 0.f, 100.f}, false);
    ASSERT_TRUE(sighting.has_value());

    const auto [labels, weights] = labels_of({*sighting});

    ASSERT_EQ(labels.sum().item<float>(), 0.f);
    ASSERT_EQ(weights.sum().item<float>(), static_cast<float>(ROWS * COLUMNS - 4));
    ASSERT_EQ(weights[0][3][7].item<float>(), 0.f);
}

TEST(AimMaskLabelsTest, LabelledCellIsNeverAmbiguous) {
    const auto visible = view_sighting(view_projection(DEFAULT_FOV), {0.f, 0.f, 100.f}, true);
    const auto hidden = view_sighting(view_projection(DEFAULT_FOV), {0.f, 0.f, 300.f}, false);

    const auto [labels, weights] = labels_of({*hidden, *visible});

    ASSERT_EQ(labels.sum().item<float>(), 4.f);
    ASSERT_EQ(weights.sum().item<float>(), static_cast<float>(ROWS * COLUMNS));
}

TEST(AimMaskLabelsTest, ZoomWidensTheFootprint) {
    const glm::vec3 centre(0.f, 0.f, 30.f);

    const auto wide = labels_of({*view_sighting(view_projection(DEFAULT_FOV), centre, true)});
    const auto zoomed =
        labels_of({*view_sighting(view_projection(DEFAULT_FOV / 4.f), centre, true)});

    ASSERT_GT(zoomed.labels.sum().item<float>(), wide.labels.sum().item<float>());
}

TEST(AimMaskLabelsTest, DeadTankHasZeroWeights) {
    const auto [labels, weights] =
        aim_mask_labels({std::nullopt, std::vector<ViewSighting>()}, ROWS, COLUMNS);

    ASSERT_EQ(weights[0].sum().item<float>(), 0.f);
    ASSERT_EQ(weights[1].sum().item<float>(), static_cast<float>(ROWS * COLUMNS));
}
