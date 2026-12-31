#include <gtest/gtest.h>

#include <arenai_view/backend.h>
#include <arenai_view/camera.h>

using namespace arenai;
using namespace arenai::view;

namespace {

    constexpr int SIZE = 32;

    struct Rgb {
        int r, g, b;
    };

    // the centre pixel of a facet seen face-on, the sun right behind the camera
    Rgb glint(const PbrMaterial &material) {
        const auto backend = make_vulkan_backend();
        const auto factory = backend->drawable_factory();
        const auto renderer = backend->make_offscreen_renderer(
            SIZE, SIZE, {0.f, 0.f, -10.f},
            std::make_shared<StaticCamera>(
                glm::vec3{0.f, 0.f, -5.f}, glm::vec3{0.f}, glm::vec3{0.f, 1.f, 0.f}));

        renderer->add_drawable(
            "facet", factory->make_pbr(
                         factory->make_mesh({{-9.f, -9.f, 0.f}, {0.f, 9.f, 0.f}, {9.f, -9.f, 0.f}}),
                         material));

        const std::vector<std::tuple<std::string, glm::mat4>> matrices{{"facet", glm::mat4(1.f)}};
        // the read-back is one frame late
        renderer->draw_and_get_frame(matrices);
        const auto [pixels] = renderer->draw_and_get_frame(matrices);

        constexpr int centre = SIZE / 2 * SIZE + SIZE / 2, plane = SIZE * SIZE;
        return {pixels[centre], pixels[plane + centre], pixels[2 * plane + centre]};
    }

    constexpr glm::vec4 DARK_RED(0.25f, 0.f, 0.f, 1.f);

}// namespace

TEST(PbrTest, SmoothFacetGlintsBrighterThanRoughOne) {
    const auto smooth = glint({.color = DARK_RED, .metalness = 0.f, .roughness = 0.4f});
    const auto rough = glint({.color = DARK_RED, .metalness = 0.f, .roughness = 0.9f});

    ASSERT_GT(smooth.g, 2 * rough.g);
    ASSERT_GT(smooth.r, rough.r);
}

TEST(PbrTest, MetalGlintTakesItsColour) {
    const auto [r, g, b] = glint({.color = DARK_RED, .metalness = 1.f, .roughness = 0.4f});

    ASSERT_GT(r, 60);
    ASSERT_LT(g, r / 10);
    ASSERT_LT(b, r / 10);
}

TEST(PbrTest, MatteGlintStaysWhite) {
    const auto [r, g, b] = glint({.color = DARK_RED, .metalness = 0.f, .roughness = 0.4f});

    // the sun's own warmth aside, every channel glints
    ASSERT_GT(g, r / 2);
    ASSERT_GT(b, r / 2);
}
