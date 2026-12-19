#include "./train.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <future>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <indicators/cursor_control.hpp>
#include <indicators/progress_bar.hpp>
#include <nlohmann/json.hpp>

#include <arenai_model/constants.h>

#include "./agents/torch_types.h"
#include "./core/curriculum.h"
#include "./core/range_pair_layout.h"
#include "./core/train_environment.h"
#include "./metrics/last_metric.h"
#include "./metrics/metric_saver.h"
#include "./networks_utils/torch_saver.h"

using namespace arenai;
using namespace arenai::agent;

namespace arenai::agent {

    namespace {
        // distance bands between the two tanks of a pair, m
        const std::vector BAND_EDGES{30.f, 60.f, 100.f, 150.f, 300.f, 600.f};

        void save_run_config(
            const EnvironmentOptions &environment_options, const TrainOptions &train_options,
            const nlohmann::json &agent_config) {

            const nlohmann::json config = {
                {"train",
                 {{"output_folder", train_options.output_folder.string()},
                  {"resources_folder", train_options.resources_folder.string()},
                  {"max_episode_steps", train_options.max_episode_steps},
                  {"nb_episodes", train_options.nb_episodes},
                  {"save_every", train_options.save_every},
                  {"cuda", train_options.cuda}}},
                {"environment",
                 {{"wanted_frequency", environment_options.wanted_frequency},
                  {"nb_tanks", environment_options.nb_tanks},
                  {"shells", environment_options.shell_economy.initial_shells},
                  {"shells_per_hit", environment_options.shell_economy.shells_per_hit},
                  {"max_shells", environment_options.shell_economy.max_shells},
                  {"band_edges", BAND_EDGES},
                  {"curriculum_slope_window", environment_options.curriculum_slope_window},
                  {"curriculum_plateau_window", environment_options.curriculum_plateau_window},
                  {"curriculum_uniform_proba", environment_options.curriculum_uniform_proba},
                  {"vision_num_threads", environment_options.num_threads},
                  {"action_repeat", environment_options.action_repeat}}},
                {"agent", agent_config}};

            std::filesystem::create_directories(train_options.output_folder);

            std::ofstream stream(train_options.output_folder / "config.json");
            stream << config.dump(4) << std::endl;
        }
    }// namespace

    void train_main(
        const EnvironmentOptions &environment_options, const TrainOptions &train_options,
        const std::unique_ptr<AbstractTorchAgentFactory> &agent_factory) {

        auto graphics_backend = view::make_vulkan_backend();

        torch::Device torch_device =
            train_options.cuda ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);

        std::cout << "Vulkan device : " << graphics_backend->renderer_info() << std::endl;
        std::cout << "PyTorch device : " << torch_device.str() << std::endl;

        std::cout << "Vision size : width=" << core::VISION_WIDTH
                  << ", height=" << core::VISION_HEIGHT << std::endl;
        std::cout << "State vector size : " << model::ENEMY_STATE_VECTOR_SIZE << std::endl;
        std::cout << "Action size (continuous) : " << model::ENEMY_NB_CONTINUOUS_ACTION
                  << std::endl;
        std::cout << "Action size (discrete) : " << model::ENEMY_NB_DISCRETE_ACTION << std::endl;

        if (environment_options.nb_tanks % 2 != 0
            || environment_options.nb_tanks > 2 * RANGE_PAIR_CELLS)
            throw std::invalid_argument(
                "--nb_tanks must be even and at most " + std::to_string(2 * RANGE_PAIR_CELLS));

        constexpr std::uint64_t curriculum_seed = 1337;
        const auto curriculum = std::make_shared<LearningProgressCurriculum>(
            BAND_EDGES, environment_options.nb_tanks / 2,
            environment_options.curriculum_slope_window,
            environment_options.curriculum_plateau_window,
            environment_options.curriculum_uniform_proba, curriculum_seed);

        const auto env = std::make_unique<TrainTankEnvironment>(
            std::move(graphics_backend), environment_options.nb_tanks,
            train_options.resources_folder, environment_options.wanted_frequency,
            train_options.max_episode_steps, environment_options.num_threads,
            environment_options.action_repeat, agent_factory->discount_factor());

        const auto agent = agent_factory->get_agent();
        const auto collector = agent_factory->get_collector();
        const auto trainer = agent_factory->get_trainer();

        std::cout << "Parameters : " << trainer->count_parameters() << std::endl;

        save_run_config(environment_options, train_options, agent_factory->get_config());

        AgentSaver saver(trainer, train_options.output_folder, train_options.save_every);

        // metrics

        const auto trainer_metrics = trainer->get_metrics();
        const auto env_metrics = env->get_metrics();

        // curriculum observability: the mean pair distance of this episode, m
        const auto pair_distance_metric = std::make_shared<LastMetric>("dist", 0);

        std::vector<std::shared_ptr<AbstractMetric>> metrics;
        metrics.insert(metrics.end(), env_metrics.begin(), env_metrics.end());
        metrics.insert(metrics.end(), trainer_metrics.begin(), trainer_metrics.end());

        const auto env_csv_only_metrics = env->get_csv_only_metrics();
        const auto trainer_csv_only_metrics = trainer->get_csv_only_metrics();
        const auto curriculum_csv_only_metrics = curriculum->get_csv_only_metrics();
        auto csv_metrics = metrics;
        csv_metrics.push_back(pair_distance_metric);
        csv_metrics.insert(
            csv_metrics.end(), env_csv_only_metrics.begin(), env_csv_only_metrics.end());
        csv_metrics.insert(
            csv_metrics.end(), trainer_csv_only_metrics.begin(), trainer_csv_only_metrics.end());
        csv_metrics.insert(
            csv_metrics.end(), curriculum_csv_only_metrics.begin(),
            curriculum_csv_only_metrics.end());

        MetricCsvSaver metric_csv_saver(
            train_options.output_folder, csv_metrics,
            static_cast<int>(30.f / environment_options.wanted_frequency));

        // progress bar
        indicators::ProgressBar p_bar{
            indicators::option::MinProgress{0},
            indicators::option::MaxProgress{train_options.nb_episodes},
            indicators::option::BarWidth{0},
            indicators::option::Start{"\r"},
            indicators::option::PrefixText{"\r"},
            indicators::option::Fill{""},
            indicators::option::Lead{""},
            indicators::option::Remainder{""},
            indicators::option::End{""},
            indicators::option::ShowPercentage{true},
            indicators::option::ShowElapsedTime{true},
            indicators::option::ShowRemainingTime{true}};

        indicators::show_console_cursor(false);

        const int print_tqdm_bar_every =
            static_cast<int>(1.f / environment_options.wanted_frequency);
        int print_counter = 0;

        for (int episode_index = 0; episode_index < train_options.nb_episodes; episode_index++) {
            const auto pair_distances = curriculum->sample_pair_distances();

            pair_distance_metric->add(
                std::accumulate(pair_distances.begin(), pair_distances.end(), 0.f)
                / static_cast<float>(pair_distances.size()));

            // set variable for episode
            bool is_done = false;

            auto state = TorchState(
                env->reset(RangePairLayout(pair_distances), environment_options.shell_economy));

            while (!is_done) {

                std::vector<core::Action> actions_for_env;

                actions_for_env = agent->act(state.to(torch_device), true).to_actions();

                // step environment
                const auto steps = env->step(environment_options.wanted_frequency, actions_for_env);

                const TorchStep torch_step(steps);

                // complete the pending transition - maybe train
                collector->on_transition(
                    torch_step.get_rewards(), torch_step.get_is_done(),
                    torch_step.get_is_truncated());
                trainer->step();

                // step ending stuff
                is_done = env->is_episode_terminated();

                state = torch_step.get_states();

                print_counter = (print_counter + 1) % print_tqdm_bar_every;

                // attempt to save
                saver.attempt_save();
                metric_csv_saver.attempt_append_to_csv();

                // progress bar metrics display
                if (print_counter == print_tqdm_bar_every - 1) {
                    std::stringstream stream;
                    stream << "- " << episode_index << " : "
                           << AbstractMetric::metrics_to_string(metrics);

                    p_bar.set_option(indicators::option::PostfixText{stream.str()});
                    p_bar.print_progress();
                }
            }

            // close episode
            collector->on_episode_end(state);

            env->stop_drawing();

            curriculum->on_episode_end(pair_shootings(env->tank_shootings()));

            p_bar.tick();
        }
    }

}// namespace arenai::agent
