#include <glm/glm.hpp>

#include <arenai_model/item_factory.h>
#include <arenai_model_tests/utils/engine_test_fixture.h>

using namespace arenai;
using namespace arenai::model;

TEST_F(EngineTestFixture, RayCastHitsGroundWithoutStep) {
    add_ground();

    // no engine->step: spawn code casts rays right after adding bodies
    const auto hit =
        engine->ray_cast(glm::vec3(10.f, 100.f, 10.f), glm::vec3(10.f, -100.f, 10.f), {});

    ASSERT_TRUE(hit.has_value());
    EXPECT_NEAR(hit->x, 10.f, 1e-3f);
    EXPECT_NEAR(hit->y, 0.f, 1e-2f);
    EXPECT_NEAR(hit->z, 10.f, 1e-3f);
}

TEST_F(EngineTestFixture, RayCastMissReturnsNullopt) {
    // empty world
    EXPECT_FALSE(
        engine->ray_cast(glm::vec3(0.f, 100.f, 0.f), glm::vec3(0.f, -100.f, 0.f), {}).has_value());

    add_ground();

    // segment ending above the ground
    EXPECT_FALSE(
        engine->ray_cast(glm::vec3(0.f, 100.f, 0.f), glm::vec3(0.f, 50.f, 0.f), {}).has_value());
}

TEST_F(EngineTestFixture, RayCastPassesThroughIgnoredItems) {
    add_ground();
    const auto box = engine->get_item_factory()->make_cube_item(
        "box", file_reader, glm::vec3(0.f, 10.f, 0.f), glm::vec3(2.f), 0.f);

    const glm::vec3 from(0.f, 100.f, 0.f), to(0.f, -100.f, 0.f);

    const auto on_box = engine->ray_cast(from, to, {});
    ASSERT_TRUE(on_box.has_value());
    EXPECT_NEAR(on_box->y, 12.f, 1e-2f);

    const auto on_ground = engine->ray_cast(from, to, std::vector{box});
    ASSERT_TRUE(on_ground.has_value());
    EXPECT_NEAR(on_ground->y, 0.f, 1e-2f);
}
