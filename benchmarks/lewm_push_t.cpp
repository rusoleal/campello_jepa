// The planner of tools/lewm/push_t/evaluate.py, which runs the simulation and this program.
//
//     lewm_push_t <model.safetensors> <cpu|gpu|gpu-generic> <candidates> <iterations> <seed>
//
// For each plan it reads two images, of now and of the goal (RGB, 8 bits), and the number of
// steps of the plan to start from, with their actions. It writes the actions of the new one.
// Everything in the byte order of this computer.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

#include <campello_jepa/cem_planner.hpp>
#include <campello_jepa/le_world_model.hpp>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

namespace cnn = systems::leal::campello_nn;
using namespace systems::leal::campello_jepa;

template <typename T>
static bool read(std::vector<T> &values)
{
    return std::fread(values.data(), sizeof(T), values.size(), stdin) == values.size();
}

int main(int argc, char **argv)
{
    if (argc != 6)
    {
        std::fprintf(stderr, "usage: %s <model> <cpu|gpu|gpu-generic> <candidates> <iterations> <seed>\n", argv[0]);
        return 2;
    }
#if defined(_WIN32)
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    const std::string device = argv[2];
    auto model = LeWorldModel::loadFromFile(
        cnn::Context::create({device == "gpu"           ? cnn::DeviceType::Gpu
                              : device == "gpu-generic" ? cnn::DeviceType::GpuGeneric
                                                        : cnn::DeviceType::Cpu}),
        argv[1]);

    CemPlannerConfig config;
    config.actionSize = model->config().actionSize;
    config.candidates = std::atoi(argv[3]);
    config.elites = config.candidates / 10;
    config.iterations = std::atoi(argv[4]);
    config.seed = std::strtoull(argv[5], nullptr, 10);
    CemPlanner planner(config);

    const auto side = static_cast<std::size_t>(model->config().imageSize);
    std::vector<std::uint8_t> image(side * side * 3), goalImage(image.size());
    std::vector<std::int32_t> steps(1);
    while (read(image) && read(goalImage) && read(steps))
    {
        std::vector<float> start(static_cast<std::size_t>(steps[0] * config.actionSize));
        if (!read(start))
            return 1;
        const std::vector<float> now = model->encode(model->preprocess(image));
        const std::vector<float> goal = model->encode(model->preprocess(goalImage));
        const CemPlanner::Plan plan = planner.plan(
            [&](std::span<const float> candidates) {
                return model->goalCosts(now, {}, goal, candidates, config.horizon);
            },
            start);
        std::fwrite(plan.actions.data(), sizeof(float), plan.actions.size(), stdout);
        std::fflush(stdout);
    }
}
