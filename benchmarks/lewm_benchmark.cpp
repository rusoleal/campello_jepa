// Times what a planner does: embed the current image, and roll out 300 candidates
// of 5 steps, which the paper's planner does up to 30 times per plan.
//
//     lewm_benchmark <model.safetensors> [cpu|gpu|gpu-generic]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include <campello_jepa/le_world_model.hpp>

namespace cnn = systems::leal::campello_nn;
using systems::leal::campello_jepa::LeWorldModel;

template <class F> static void report(const char *name, int repetitions, F &&run)
{
    using Clock = std::chrono::steady_clock;
    auto time = [&] {
        auto start = Clock::now();
        run();
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    const double first = time(); // compiles the graphs
    std::vector<double> times;
    for (int i = 0; i < repetitions; ++i)
        times.push_back(time());
    std::sort(times.begin(), times.end());
    std::printf("%-28s first %8.1f ms, then median %8.1f ms (%.1f to %.1f, %d runs)\n", name, first,
                times[times.size() / 2], times.front(), times.back(), repetitions);
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <model.safetensors> [cpu|gpu|gpu-generic]\n", argv[0]);
        return 2;
    }
    const std::string device = argc > 2 ? argv[2] : "cpu";
    auto context = cnn::Context::create({device == "gpu"           ? cnn::DeviceType::Gpu
                                         : device == "gpu-generic" ? cnn::DeviceType::GpuGeneric
                                                                   : cnn::DeviceType::Cpu});
    auto model = LeWorldModel::loadFromFile(context, argv[1]);
    const auto &config = model->config();
    std::vector<float> pixels(3 * config.imageSize * config.imageSize, 0.5f);
    std::vector<float> history(config.embeddingSize, 0.1f);
    std::vector<float> candidates(300 * 5 * config.actionSize, 0.1f);
    std::printf("%s\n", device.c_str());
    report("encode one image", 10, [&] { model->encode(pixels); });
    report("roll out 300 x 5 steps", 5, [&] { model->rollout(history, {}, candidates, 5); });
}
