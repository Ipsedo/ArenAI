#ifndef ARENAI_TESTS_SAVED_PARAMETER_H
#define ARENAI_TESTS_SAVED_PARAMETER_H

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <torch/torch.h>

// parameter `name` of the submodule reached by `path` in a module file written by save_torch
inline torch::Tensor read_saved_parameter(
    const std::filesystem::path &file, const std::vector<std::string> &path,
    const std::string &name) {
    torch::serialize::InputArchive archive;
    archive.load_from(file.string());
    for (const auto &key: path) {
        torch::serialize::InputArchive child;
        archive.read(key, child);
        archive = std::move(child);
    }
    torch::Tensor parameter;
    archive.read(name, parameter);
    return parameter;
}

#endif//ARENAI_TESTS_SAVED_PARAMETER_H
