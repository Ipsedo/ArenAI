#ifndef ARENAI_DRAWABLE_H
#define ARENAI_DRAWABLE_H
#include <filesystem>
#include <memory>
#include <tuple>
#include <vector>

#include <glm/glm.hpp>

#include <arenai_utils/file_reader.h>

namespace arenai::view {

    class AbstractDrawable {
    public:
        virtual void draw(
            glm::mat4 mvp_matrix, glm::mat4 mv_matrix, glm::vec3 light_pos_from_camera,
            glm::vec3 camera_pos) = 0;
        virtual ~AbstractDrawable() = default;
    };

    class AbstractMesh {
    public:
        virtual ~AbstractMesh() = default;
    };

    class AbstractCubeTexture {
    public:
        virtual ~AbstractCubeTexture() = default;
    };

    // a single colour over flat facets
    struct PbrMaterial {
        glm::vec4 color;
        float metalness;// [0, 1]
        float roughness;// [0, 1]
    };

    class AbstractDrawableFactory {
    public:
        virtual ~AbstractDrawableFactory() = default;

        virtual std::shared_ptr<AbstractMesh>
        make_mesh(const std::vector<std::tuple<float, float, float>> &vertices) = 0;

        virtual std::shared_ptr<AbstractCubeTexture> make_cube_texture(
            const std::shared_ptr<utils::AbstractResourceFileReader> &file_reader,
            const std::filesystem::path &pngs_root_path) = 0;

        virtual std::unique_ptr<AbstractDrawable>
        make_cube_map(const std::shared_ptr<AbstractCubeTexture> &texture) = 0;

        virtual std::unique_ptr<AbstractDrawable>
        make_diffuse(const std::shared_ptr<AbstractMesh> &mesh, glm::vec4 color) = 0;

        // diffuse color crossed by dark screen-space hatching
        virtual std::unique_ptr<AbstractDrawable>
        make_hatched(const std::shared_ptr<AbstractMesh> &mesh, glm::vec4 color) = 0;

        // physically based facets, lit by the sun in linear light
        virtual std::unique_ptr<AbstractDrawable>
        make_pbr(const std::shared_ptr<AbstractMesh> &mesh, const PbrMaterial &material) = 0;
    };

}// namespace arenai::view

#endif// ARENAI_DRAWABLE_H
