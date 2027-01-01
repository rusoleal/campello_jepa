#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <campello_nn/context.hpp>
#include <campello_weights/weights_file.hpp>

namespace systems::leal::campello_jepa
{

    /**
     * @brief The sizes of a LeWorldModel. `tools/lewm/convert.py` writes them in the
     * metadata of the file it makes.
     */
    struct LeWorldModelConfig
    {
        // Image encoder: a ViT
        std::int64_t imageSize = 224;
        std::int64_t patchSize = 14;
        std::int64_t encoderLayers = 12;
        std::int64_t encoderHeads = 3;
        std::int64_t encoderMlpSize = 768;

        // Predictor: a causal transformer, conditioned on the actions
        std::int64_t predictorLayers = 6;
        std::int64_t predictorHeads = 16;
        std::int64_t predictorHeadSize = 64;
        std::int64_t predictorMlpSize = 2048;
        std::int64_t historySize = 3; ///< The most frames the predictor looks at.

        std::int64_t embeddingSize = 192;
        std::int64_t projectorSize = 2048;
        std::int64_t actionSize = 10; ///< Of one step: all its frames' actions, one after another.
        std::int64_t actionMlpSize = 768;
    };

    /**
     * @brief LeWorldModel (https://arxiv.org/abs/2603.19312): turns images into
     * embeddings, and predicts the embedding that follows each action.
     *
     * Embeddings, actions and images are passed as flat arrays, in row-major order.
     *
     * The first call with a new batch size (or number of frames) compiles a graph for
     * it, which is then kept: use few different ones. Not thread-safe.
     */
    class LeWorldModel
    {
    public:
        /**
         * @brief Loads a file made with `tools/lewm/convert.py`.
         * @throws std::runtime_error if it can't be read, or isn't a LeWorldModel.
         */
        static std::unique_ptr<LeWorldModel> loadFromFile(std::shared_ptr<campello_nn::Context> context,
                                                          const std::string &path);

        /**
         * @brief Makes the model from weights with the names of the official PyTorch
         * code. They're read when a graph is compiled, so they're kept.
         */
        LeWorldModel(std::shared_ptr<campello_nn::Context> context,
                     std::shared_ptr<const campello_weights::WeightsFile> weights, const LeWorldModelConfig &config);
        ~LeWorldModel();

        LeWorldModel(const LeWorldModel &) = delete;
        LeWorldModel &operator=(const LeWorldModel &) = delete;

        const LeWorldModelConfig &config() const;

        /**
         * @brief Converts 8-bit RGB pixels (rows from the top, no padding) of an
         * `imageSize` x `imageSize` image into what `encode()` takes: planar, with
         * ImageNet's mean and deviation.
         */
        std::vector<float> preprocess(std::span<const std::uint8_t> rgb) const;

        /**
         * @brief Embeds images.
         * @param pixels [count, 3, imageSize, imageSize], from `preprocess()`.
         * @return [count, embeddingSize]
         */
        std::vector<float> encode(std::span<const float> pixels);

        /**
         * @brief For each frame, predicts the embedding of the next one.
         * @param embeddings [batch, frames, embeddingSize], with `frames` up to
         * `historySize`.
         * @param actions [batch, frames, actionSize]: the action taken at each frame,
         * normalized as in training.
         * @return [batch, frames, embeddingSize]
         */
        std::vector<float> predict(std::span<const float> embeddings, std::span<const float> actions,
                                   std::int64_t frames);

        /**
         * @brief Imagines what follows from several candidate action sequences.
         * @param history [frames, embeddingSize]: embeddings of the last frames seen,
         * the current one last. At least one.
         * @param pastActions [frames - 1, actionSize]: the actions between them.
         * @param candidates [count, steps, actionSize]
         * @return [count, steps, embeddingSize]: the embedding after each action.
         */
        std::vector<float> rollout(std::span<const float> history, std::span<const float> pastActions,
                                   std::span<const float> candidates, std::int64_t steps);

        /**
         * @brief How far from a goal each of several candidate action sequences ends: the
         * cost for a `CemPlanner`.
         * @param goal [embeddingSize]: the embedding of an image of it.
         * The other parameters are `rollout()`'s.
         * @return [count]: the squared distance between the last embedding and the goal.
         */
        std::vector<float> goalCosts(std::span<const float> history, std::span<const float> pastActions,
                                     std::span<const float> goal, std::span<const float> candidates,
                                     std::int64_t steps);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace systems::leal::campello_jepa
