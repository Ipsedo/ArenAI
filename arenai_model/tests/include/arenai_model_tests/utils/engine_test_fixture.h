#ifndef ARENAI_MODEL_TESTS_ENGINE_TEST_FIXTURE_H
#define ARENAI_MODEL_TESTS_ENGINE_TEST_FIXTURE_H

#include <memory>

#include <gtest/gtest.h>

#include <arenai_model/engine.h>
#include <arenai_model/item.h>
#include <arenai_model/tank_factory.h>
#include <arenai_utils/file_reader.h>

// test code: the arenai sub-namespaces are used unqualified
using namespace arenai;

class EngineTestFixture : public testing::Test {
protected:
    void SetUp() override;

    void add_ground();

    // m: below the bottom of add_ground's cube
    static constexpr float GROUND_FLOOR_Y = -1.f;

    std::unique_ptr<arenai::model::AbstractPhysicEngine> engine;
    std::shared_ptr<arenai::utils::AbstractResourceFileReader> file_reader;
    std::shared_ptr<arenai::model::TankFactory> tank_factory;
    std::shared_ptr<arenai::model::Item> ground;
};

#endif// ARENAI_MODEL_TESTS_ENGINE_TEST_FIXTURE_H
