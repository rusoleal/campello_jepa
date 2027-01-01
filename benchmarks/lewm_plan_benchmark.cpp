// How good a plan is after each iteration, and how long it takes.
//
//     lewm_plan_benchmark <model.safetensors> <reference.safetensors> [cpu|gpu|gpu-generic] [candidates] [goals]
//
// Starts from the first image of the reference (tools/lewm/reference.py). Each goal is
// where the model says that hidden random actions lead, so a plan could reach it: cost 0.
// This measures the search, not whether the model is right about the world.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <campello_jepa/cem_planner.hpp>
#include <campello_jepa/le_world_model.hpp>
#include <campello_weights/safetensors_reader.hpp>

namespace cnn = systems::leal::campello_nn;
using namespace systems::leal::campello_jepa;

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: %s <model> <reference> [cpu|gpu|gpu-generic] [candidates] [goals]\n", argv[0]);
        return 2;
    }
    const std::string device = argc > 3 ? argv[3] : "cpu";
    auto context = cnn::Context::create({device == "gpu"           ? cnn::DeviceType::Gpu
                                         : device == "gpu-generic" ? cnn::DeviceType::GpuGeneric
                                                                   : cnn::DeviceType::Cpu});
    auto model = LeWorldModel::loadFromFile(context, argv[1]);
    auto reference = systems::leal::campello_weights::loadSafetensorsFromFile(argv[2]);
    std::vector<float> now(model->config().embeddingSize);
    std::memcpy(now.data(), reference->find("embeddings")->data, now.size() * sizeof(float));

    CemPlannerConfig config;
    config.actionSize = model->config().actionSize;
    config.candidates = argc > 4 ? std::atoi(argv[4]) : 300;
    config.elites = config.candidates / 10;
    const int goals = argc > 5 ? std::atoi(argv[5]) : 2;
    const std::size_t size = static_cast<std::size_t>(config.horizon * config.actionSize);

    // Of the plan after each iteration, relative to doing nothing (0 actions), over the goals
    std::vector<double> left(static_cast<std::size_t>(config.iterations));
    double seconds = 0;
    std::mt19937_64 random(11);
    std::normal_distribution<float> normal;
    for (int g = 0; g < goals; ++g)
    {
        std::vector<float> hidden(size);
        for (float &value : hidden)
            value = normal(random);
        std::vector<float> goal = model->rollout(now, {}, hidden, config.horizon);
        goal.erase(goal.begin(), goal.end() - static_cast<std::ptrdiff_t>(now.size()));

        config.seed = static_cast<std::uint64_t>(g);
        std::vector<float> ofPlan; // the first candidate is the plan so far
        auto cost = [&](std::span<const float> candidates) {
            std::vector<float> costs = model->goalCosts(now, {}, goal, candidates, config.horizon);
            ofPlan.push_back(costs[0]);
            return costs;
        };
        cost(std::vector<float>(static_cast<std::size_t>(config.candidates) * size)); // compiles the graphs
        ofPlan.clear();
        const auto start = std::chrono::steady_clock::now();
        const CemPlanner::Plan plan = CemPlanner(config).plan(cost);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        ofPlan.push_back(model->goalCosts(now, {}, goal, plan.actions, config.horizon)[0]);
        for (std::size_t i = 0; i < left.size(); ++i)
            left[i] += ofPlan[i + 1] / ofPlan[0] / goals;
    }
    const double each = seconds / goals / static_cast<double>(config.iterations);
    std::printf("%s, %lld candidates, %d goals: %.2f s per iteration\n", device.c_str(),
                static_cast<long long>(config.candidates), goals, each);
    for (std::size_t i : {1, 2, 3, 5, 7, 10, 15, 20, 30})
        std::printf("  %2zu iterations %6.1f s: %5.1f%% of the distance left\n", i, static_cast<double>(i) * each,
                    100 * left[i - 1]);
}
