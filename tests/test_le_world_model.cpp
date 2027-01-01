// Compares with what the official PyTorch code answers (tools/lewm/reference.py):
// a tiny model with random weights, which is in the repository, and a real
// checkpoint, if CAMPELLO_JEPA_LEWM_DIR is the folder that has it.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <campello_jepa/cem_planner.hpp>
#include <campello_jepa/le_world_model.hpp>
#include <campello_weights/safetensors_reader.hpp>

namespace cnn = systems::leal::campello_nn;
namespace cw = systems::leal::campello_weights;
using systems::leal::campello_jepa::CemPlanner;
using systems::leal::campello_jepa::CemPlannerConfig;
using systems::leal::campello_jepa::LeWorldModel;

namespace
{
    const std::string kTiny = CAMPELLO_JEPA_TEST_FIXTURES_DIR "/lewm_tiny";

    std::vector<float> floats(const cw::WeightsFile &file, const std::string &name)
    {
        const cw::TensorInfo *info = file.find(name);
        if (info == nullptr || info->dtype != cw::WeightDType::F32)
            throw std::runtime_error("no Float32 '" + name + "'");
        std::vector<float> values(info->byteLength / sizeof(float));
        std::memcpy(values.data(), info->data, info->byteLength);
        return values;
    }

    void expectNear(const std::vector<float> &actual, const std::vector<float> &expected, float tolerance)
    {
        ASSERT_EQ(actual.size(), expected.size());
        float worst = 0;
        std::size_t at = 0;
        for (std::size_t i = 0; i < actual.size(); ++i)
        {
            ASSERT_TRUE(std::isfinite(actual[i])) << "at " << i;
            if (std::abs(actual[i] - expected[i]) > worst)
            {
                worst = std::abs(actual[i] - expected[i]);
                at = i;
            }
        }
        ::testing::Test::RecordProperty("worst_difference", std::to_string(worst));
        EXPECT_LE(worst, tolerance) << "at " << at << ": " << actual[at] << ", expected " << expected[at];
    }

    struct Case
    {
        cnn::DeviceType device;
        bool real;
    };

    std::string caseName(const ::testing::TestParamInfo<Case> &info)
    {
        std::string name = info.param.device == cnn::DeviceType::Cpu   ? "Cpu"
                           : info.param.device == cnn::DeviceType::Gpu ? "Gpu"
                                                                       : "GpuGeneric";
        return name + (info.param.real ? "Checkpoint" : "Tiny");
    }

    bool hasBackend(cnn::DeviceType device)
    {
        switch (device)
        {
        case cnn::DeviceType::Gpu:
#if defined(__APPLE__) || defined(_WIN32)
            return true;
#else
            return false;
#endif
        case cnn::DeviceType::GpuGeneric:
#ifdef HAS_GPU_GENERIC
            return true;
#else
            return false;
#endif
        default:
            return true;
        }
    }

    class LeWorldModelTest : public ::testing::TestWithParam<Case>
    {
    protected:
        void SetUp() override
        {
            if (!hasBackend(GetParam().device))
                GTEST_SKIP() << "campello_nn has no such backend here";
            std::string folder = kTiny;
            if (GetParam().real)
            {
                const char *value = std::getenv("CAMPELLO_JEPA_LEWM_DIR");
                if (value == nullptr)
                    GTEST_SKIP() << "CAMPELLO_JEPA_LEWM_DIR isn't set";
                folder = value;
            }
            std::shared_ptr<cnn::Context> context;
            try
            {
                context = cnn::Context::create({GetParam().device});
            }
            catch (const std::exception &e)
            {
                if (GetParam().device == cnn::DeviceType::Cpu)
                    throw;
                GTEST_SKIP() << "no such device here: " << e.what();
            }
            if (context == nullptr)
                GTEST_SKIP() << "no such device here";
            model = LeWorldModel::loadFromFile(context, folder + "/model.safetensors");
            reference = cw::loadSafetensorsFromFile(folder + "/reference.safetensors");
        }

        std::vector<float> expected(const std::string &name) const { return floats(*reference, name); }

        // The embeddings' deviation is about 1 (2 in the tiny model).
        static constexpr float kTolerance = 1e-4f;

        std::unique_ptr<LeWorldModel> model;
        std::shared_ptr<const cw::SafetensorsFile> reference;
    };
} // namespace

TEST_P(LeWorldModelTest, Preprocesses)
{
    const cw::TensorInfo *rgb = reference->find("rgb");
    ASSERT_NE(rgb, nullptr);
    std::vector<float> pixels;
    const std::size_t image = rgb->byteLength / 3;
    for (std::size_t i = 0; i < 3; ++i)
    {
        std::vector<float> one = model->preprocess({rgb->data + i * image, image});
        pixels.insert(pixels.end(), one.begin(), one.end());
    }
    expectNear(pixels, expected("pixels"), 1e-5f);
}

TEST_P(LeWorldModelTest, Encodes)
{
    expectNear(model->encode(expected("pixels")), expected("embeddings"), kTolerance);
}

TEST_P(LeWorldModelTest, EncodesOneImageAsInABatch)
{
    std::vector<float> pixels = expected("pixels");
    std::vector<float> embeddings = expected("embeddings");
    pixels.erase(pixels.begin(), pixels.begin() + pixels.size() / 3 * 2);
    embeddings.erase(embeddings.begin(), embeddings.begin() + embeddings.size() / 3 * 2);
    expectNear(model->encode(pixels), embeddings, kTolerance);
}

TEST_P(LeWorldModelTest, Predicts)
{
    std::vector<float> actions = expected("past_actions");
    const std::vector<float> candidates = expected("candidates");
    actions.insert(actions.end(), candidates.begin(), candidates.begin() + model->config().actionSize);
    expectNear(model->predict(expected("embeddings"), actions, 3), expected("predicted"), kTolerance);
}

TEST_P(LeWorldModelTest, RollsOutFromOneFrame)
{
    const std::vector<float> embeddings = expected("embeddings");
    const std::span<const float> last = std::span(embeddings).last(model->config().embeddingSize);
    expectNear(model->rollout(last, {}, expected("candidates"), 5), expected("rollout_1"), kTolerance);
}

TEST_P(LeWorldModelTest, RollsOutFromThreeFrames)
{
    expectNear(model->rollout(expected("embeddings"), expected("past_actions"), expected("candidates"), 5),
               expected("rollout_3"), kTolerance);
}

// From the first frame to the last one, with the random values that PyTorch used.
TEST_P(LeWorldModelTest, Plans)
{
    const std::size_t size = model->config().embeddingSize;
    const std::vector<float> embeddings = expected("embeddings");
    const std::span<const float> now = std::span(embeddings).first(size), goal = std::span(embeddings).last(size);
    const std::vector<float> noise = expected("plan_noise"); // [iterations, candidates, horizon, actionSize]
    const std::vector<float> expectedCosts = expected("plan_costs"); // [iterations, candidates]

    CemPlannerConfig config;
    config.actionSize = model->config().actionSize;
    config.iterations = reference->find("plan_costs")->shape.at(0);
    config.candidates = reference->find("plan_costs")->shape.at(1);
    config.elites = config.candidates / 8;
    std::size_t used = 0;
    config.noise = [&](std::span<float> values) {
        ASSERT_LE(used + values.size(), noise.size());
        std::copy_n(noise.begin() + used, values.size(), values.begin());
        used += values.size();
    };

    std::vector<float> costs;
    const CemPlanner::Plan plan = CemPlanner(config).plan([&](std::span<const float> candidates) {
        const std::vector<float> some = model->goalCosts(now, {}, goal, candidates, config.horizon);
        costs.insert(costs.end(), some.begin(), some.end());
        return some;
    });
    EXPECT_EQ(used, noise.size());
    // Sums of squares, of up to some thousands: compared relative to their size.
    ASSERT_EQ(costs.size(), expectedCosts.size());
    for (std::size_t i = 0; i < costs.size(); ++i)
        ASSERT_NEAR(costs[i], expectedCosts[i], 1e-4f * expectedCosts[i]) << "at " << i;
    expectNear(plan.deviation, expected("plan_deviation"), kTolerance);
    expectNear(plan.actions, expected("plan_actions"), kTolerance);
}

INSTANTIATE_TEST_SUITE_P(Devices, LeWorldModelTest,
                         ::testing::Values(Case{cnn::DeviceType::Cpu, false}, Case{cnn::DeviceType::Gpu, false},
                                           Case{cnn::DeviceType::GpuGeneric, false}, Case{cnn::DeviceType::Cpu, true},
                                           Case{cnn::DeviceType::Gpu, true}, Case{cnn::DeviceType::GpuGeneric, true}),
                         caseName);

TEST(LeWorldModel, TwoModelsShareAContext)
{
    auto context = cnn::Context::create({cnn::DeviceType::Cpu});
    auto a = LeWorldModel::loadFromFile(context, kTiny + "/model.safetensors");
    auto b = LeWorldModel::loadFromFile(context, kTiny + "/model.safetensors");
    auto reference = cw::loadSafetensorsFromFile(kTiny + "/reference.safetensors");
    const std::vector<float> pixels = floats(*reference, "pixels");
    EXPECT_EQ(a->encode(pixels), b->encode(pixels));
}

TEST(LeWorldModel, RejectsWrongSizes)
{
    auto model = LeWorldModel::loadFromFile(cnn::Context::create({cnn::DeviceType::Cpu}), kTiny + "/model.safetensors");
    const std::size_t size = model->config().embeddingSize, action = model->config().actionSize;
    const std::vector<float> zeros(10000);
    const std::span<const float> z(zeros);
    EXPECT_THROW(model->encode({}), std::invalid_argument);
    EXPECT_THROW(model->encode(z.first(100)), std::invalid_argument);
    EXPECT_THROW(model->preprocess(std::vector<std::uint8_t>(5)), std::invalid_argument);
    EXPECT_THROW(model->predict(z.first(4 * size), z.first(4 * action), 4), std::invalid_argument); // history is 3
    EXPECT_THROW(model->predict(z.first(2 * size), z.first(action), 2), std::invalid_argument);
    EXPECT_THROW(model->rollout(z.first(2 * size), {}, z.first(5 * action), 5), std::invalid_argument);
    EXPECT_THROW(model->rollout(z.first(size), {}, z.first(5 * action + 1), 5), std::invalid_argument);
    EXPECT_THROW(model->rollout({}, {}, z.first(action), 1), std::invalid_argument);
    EXPECT_THROW(model->goalCosts(z.first(size), {}, z.first(2 * size), z.first(action), 1), std::invalid_argument);
}

TEST(LeWorldModel, RejectsOtherFiles)
{
    auto context = cnn::Context::create({cnn::DeviceType::Cpu});
    EXPECT_THROW(LeWorldModel::loadFromFile(context, kTiny + "/reference.safetensors"), std::runtime_error);
    EXPECT_THROW(LeWorldModel::loadFromFile(context, kTiny + "/missing.safetensors"), std::runtime_error);
}
