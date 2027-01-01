#include <campello_jepa/le_world_model.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <campello_nn/graph_builder.hpp>
#include <campello_weights/safetensors_reader.hpp>

namespace cnn = systems::leal::campello_nn;
namespace cw = systems::leal::campello_weights;

namespace
{
    using Shape = std::vector<std::int64_t>;

    // PyTorch's defaults differ per layer, and the official code mixes them.
    constexpr float kVitEps = 1e-12f;         // transformers' ViTConfig
    constexpr float kLayerNormEps = 1e-5f;    // nn.LayerNorm
    constexpr float kConditionedEps = 1e-6f;  // the norms that AdaLN scales and shifts
    constexpr float kBatchNormEps = 1e-5f;    // nn.BatchNorm1d

    std::int64_t elementCount(const Shape &shape)
    {
        std::int64_t n = 1;
        for (std::int64_t d : shape)
            n *= d;
        return n;
    }

    [[noreturn]] void fail(const std::string &message)
    {
        throw std::runtime_error("campello_jepa: " + message);
    }

    std::vector<float> readWeight(const cw::WeightsFile &weights, const std::string &name, const Shape &shape)
    {
        const cw::TensorInfo *info = weights.find(name);
        if (info == nullptr)
            fail("missing weight '" + name + "'");
        if (info->dtype != cw::WeightDType::F32)
            fail("weight '" + name + "' isn't Float32");
        if (info->shape != shape)
            fail("weight '" + name + "' has an unexpected shape");
        std::vector<float> values(static_cast<std::size_t>(elementCount(shape)));
        std::memcpy(values.data(), info->data, values.size() * sizeof(float));
        return values;
    }

    /// The layers that the encoder and the predictor have in common.
    class Layers
    {
    public:
        Layers(const std::shared_ptr<cnn::Context> &context, const cw::WeightsFile &weights, std::string keyPrefix)
            : b(context), weights_(weights), keyPrefix_(std::move(keyPrefix))
        {
        }

        cnn::GraphBuilder b;

        cnn::Operand constant(const Shape &shape, const std::vector<float> &values, const std::string &name = "")
        {
            return b.constant({cnn::DataType::Float32, shape}, values.data(), values.size() * sizeof(float),
                              name.empty() ? "" : keyPrefix_ + name);
        }

        cnn::Operand scalar(float value) { return constant({1}, {value}); }

        cnn::Operand weight(const std::string &name, const Shape &shape)
        {
            return constant(shape, readWeight(weights_, name, shape), name);
        }

        // nn.Linear: [rows, in] -> [rows, out]
        cnn::Operand linear(cnn::Operand x, const std::string &name, std::int64_t in, std::int64_t out,
                            bool hasBias = true)
        {
            return linear(x, name, in, out, readWeight(weights_, name + ".weight", {out, in}),
                          hasBias ? readWeight(weights_, name + ".bias", {out}) : std::vector<float>{});
        }

        // nn.Linear + nn.BatchNorm1d, as one linear layer: outside training, the
        // normalization is a fixed scale and shift.
        cnn::Operand linearBatchNorm(cnn::Operand x, const std::string &name, const std::string &norm, std::int64_t in,
                                     std::int64_t out)
        {
            std::vector<float> w = readWeight(weights_, name + ".weight", {out, in});
            std::vector<float> c = readWeight(weights_, name + ".bias", {out});
            const std::vector<float> scale = readWeight(weights_, norm + ".weight", {out});
            const std::vector<float> shift = readWeight(weights_, norm + ".bias", {out});
            const std::vector<float> mean = readWeight(weights_, norm + ".running_mean", {out});
            const std::vector<float> variance = readWeight(weights_, norm + ".running_var", {out});
            for (std::int64_t o = 0; o < out; ++o)
            {
                const float s = scale[o] / std::sqrt(variance[o] + kBatchNormEps);
                for (std::int64_t i = 0; i < in; ++i)
                    w[o * in + i] *= s;
                c[o] = (c[o] - mean[o]) * s + shift[o];
            }
            return linear(x, name, in, out, w, c);
        }

        cnn::Operand layerNorm(cnn::Operand x, const std::string &name, std::int64_t size, float eps)
        {
            return b.layerNorm(x, weight(name + ".weight", {size}), weight(name + ".bias", {size}), eps);
        }

        cnn::Operand plainLayerNorm(cnn::Operand x, std::int64_t size, float eps)
        {
            return b.layerNorm(x, constant({size}, std::vector<float>(size, 1.0f)),
                               constant({size}, std::vector<float>(size, 0.0f)), eps);
        }

        cnn::Operand silu(cnn::Operand x) { return b.mul(x, b.sigmoid(x)); }

        // q, k, v: [batch * tokens, heads * headSize], and so is the result.
        cnn::Operand attention(cnn::Operand q, cnn::Operand k, cnn::Operand v, std::int64_t batch, std::int64_t tokens,
                               std::int64_t heads, std::int64_t headSize, bool causal)
        {
            auto split = [&](cnn::Operand x) {
                return b.transpose(b.reshape(x, {batch, tokens, heads, headSize}), {0, 2, 1, 3});
            };
            cnn::Operand scores = b.matmul(split(q), b.transpose(split(k), {0, 1, 3, 2}));
            scores = b.mul(scores, scalar(1.0f / std::sqrt(static_cast<float>(headSize))));
            if (causal && tokens > 1)
            {
                std::vector<float> mask(static_cast<std::size_t>(tokens * tokens), 0.0f);
                for (std::int64_t row = 0; row < tokens; ++row)
                    for (std::int64_t column = row + 1; column < tokens; ++column)
                        mask[row * tokens + column] = -1e9f;
                scores = b.add(scores, constant({tokens, tokens}, mask));
            }
            cnn::Operand out = b.matmul(b.softmax(scores, -1), split(v));
            return b.reshape(b.transpose(out, {0, 2, 1, 3}), {batch * tokens, heads * headSize});
        }

    private:
        cnn::Operand linear(cnn::Operand x, const std::string &name, std::int64_t in, std::int64_t out,
                            const std::vector<float> &w, const std::vector<float> &bias)
        {
            // PyTorch keeps [out, in]; campello_nn multiplies by [in, out].
            std::vector<float> transposed(w.size());
            for (std::int64_t o = 0; o < out; ++o)
                for (std::int64_t i = 0; i < in; ++i)
                    transposed[i * out + o] = w[o * in + i];
            cnn::Operand weightOperand = constant({in, out}, transposed, name + ".weight");
            if (bias.empty())
                return b.matmul(x, weightOperand);
            return b.gemm(x, weightOperand, constant({out}, bias, name + ".bias"), 1.0f, 1.0f);
        }

        const cw::WeightsFile &weights_;
        std::string keyPrefix_;
    };

    // Lets every graph of a model share its weights in GPU memory. Keys have to be
    // different for each model of the same context.
    std::string nextKeyPrefix()
    {
        static std::atomic<std::uint64_t> next{0};
        return "campello_jepa." + std::to_string(next++) + ".";
    }

    std::int64_t readSize(const cw::SafetensorsFile &file, const char *key)
    {
        auto it = file.metadata().find(key);
        if (it == file.metadata().end())
            fail(std::string("the file has no '") + key + "' in its metadata; was it made with tools/lewm/convert.py?");
        const std::string &text = it->second;
        std::int64_t value = 0;
        auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error != std::errc() || end != text.data() + text.size() || value <= 0)
            fail(std::string("'") + key + "' in the file's metadata isn't a positive number");
        return value;
    }
} // namespace

namespace systems::leal::campello_jepa
{

    struct LeWorldModel::Impl
    {
        struct Program
        {
            std::shared_ptr<cnn::Graph> graph;
            std::unordered_map<std::string, std::shared_ptr<cnn::Tensor>> inputs;
            std::unordered_map<std::string, std::shared_ptr<cnn::Tensor>> outputs;
            std::size_t outputCount = 0;
        };

        std::shared_ptr<cnn::Context> context;
        std::shared_ptr<const cw::WeightsFile> weights;
        LeWorldModelConfig config;
        std::string keyPrefix = nextKeyPrefix();
        std::map<std::int64_t, Program> encoders;                            // by batch
        std::map<std::pair<std::int64_t, std::int64_t>, Program> predictors; // by batch and frames

        Program finish(Layers &net, cnn::Operand output, const Shape &outputShape,
                       const std::vector<std::pair<std::string, Shape>> &inputs)
        {
            Program program;
            program.graph = net.b.build({{"output", output}});
            if (program.graph == nullptr)
                fail("the graph couldn't be compiled");
            for (const auto &[name, shape] : inputs)
                program.inputs[name] = context->createTensor({cnn::DataType::Float32, shape, false, true});
            program.outputs["output"] = context->createTensor({cnn::DataType::Float32, outputShape, true, false});
            program.outputCount = static_cast<std::size_t>(elementCount(outputShape));
            return program;
        }

        std::vector<float> run(Program &program)
        {
            context->dispatch(*program.graph, program.inputs, program.outputs)->wait();
            std::vector<float> result(program.outputCount);
            program.outputs.at("output")->read(result.data(), result.size() * sizeof(float));
            return result;
        }

        // Linear, BatchNorm, GELU, Linear
        cnn::Operand projector(Layers &net, cnn::Operand x, const std::string &name)
        {
            const std::int64_t size = config.embeddingSize;
            x = net.linearBatchNorm(x, name + ".net.0", name + ".net.1", size, config.projectorSize);
            return net.linear(net.b.gelu(x), name + ".net.3", config.projectorSize, size);
        }

        Program &encoder(std::int64_t batch)
        {
            auto found = encoders.find(batch);
            if (found != encoders.end())
                return found->second;

            const std::int64_t size = config.embeddingSize;
            const std::int64_t side = config.imageSize / config.patchSize;
            const std::int64_t patches = side * side;
            const std::int64_t tokens = patches + 1;
            const std::int64_t rows = batch * tokens;

            Layers net(context, *weights, keyPrefix);
            cnn::GraphBuilder &b = net.b;
            const Shape pixelShape = {batch, 3, config.imageSize, config.imageSize};
            cnn::Operand pixels = b.input("pixels", {cnn::DataType::Float32, pixelShape});

            const std::string embeddings = "encoder.embeddings.";
            cnn::Conv2dDescriptor conv;
            conv.strideX = conv.strideY = config.patchSize;
            const std::string projection = embeddings + "patch_embeddings.projection";
            cnn::Operand x = b.conv2d(
                pixels, net.weight(projection + ".weight", {size, 3, config.patchSize, config.patchSize}), conv);
            x = b.transpose(b.reshape(x, {batch, size, patches}), {0, 2, 1});
            x = b.add(x, net.constant({size}, readWeight(*weights, projection + ".bias", {size}), projection + ".bias"));

            const std::vector<float> cls = readWeight(*weights, embeddings + "cls_token", {1, 1, size});
            std::vector<float> clsPerImage;
            for (std::int64_t i = 0; i < batch; ++i)
                clsPerImage.insert(clsPerImage.end(), cls.begin(), cls.end());
            x = b.concat({net.constant({batch, 1, size}, clsPerImage), x}, 1);
            x = b.add(x, net.weight(embeddings + "position_embeddings", {1, tokens, size}));
            x = b.reshape(x, {rows, size});

            for (std::int64_t i = 0; i < config.encoderLayers; ++i)
            {
                const std::string layer = "encoder.encoder.layer." + std::to_string(i) + ".";
                const std::string self = layer + "attention.attention.";
                cnn::Operand h = net.layerNorm(x, layer + "layernorm_before", size, kVitEps);
                h = net.attention(net.linear(h, self + "query", size, size), net.linear(h, self + "key", size, size),
                                  net.linear(h, self + "value", size, size), batch, tokens, config.encoderHeads,
                                  size / config.encoderHeads, false);
                x = b.add(x, net.linear(h, layer + "attention.output.dense", size, size));

                h = net.layerNorm(x, layer + "layernorm_after", size, kVitEps);
                h = b.gelu(net.linear(h, layer + "intermediate.dense", size, config.encoderMlpSize));
                x = b.add(x, net.linear(h, layer + "output.dense", config.encoderMlpSize, size));
            }

            // Only the first token goes on.
            x = b.slice(b.reshape(x, {batch, tokens, size}), {0, 0, 0}, {batch, 1, size});
            x = net.layerNorm(b.reshape(x, {batch, size}), "encoder.layernorm", size, kVitEps);
            x = projector(net, x, "projector");
            return encoders.emplace(batch, finish(net, x, {batch, size}, {{"pixels", pixelShape}})).first->second;
        }

        Program &predictor(std::int64_t batch, std::int64_t frames)
        {
            const auto key = std::make_pair(batch, frames);
            auto found = predictors.find(key);
            if (found != predictors.end())
                return found->second;

            const std::int64_t size = config.embeddingSize;
            const std::int64_t actionSize = config.actionSize;
            const std::int64_t rows = batch * frames;
            const std::int64_t inner = config.predictorHeads * config.predictorHeadSize;

            Layers net(context, *weights, keyPrefix);
            cnn::GraphBuilder &b = net.b;
            cnn::Operand embeddings = b.input("embeddings", {cnn::DataType::Float32, {batch, frames, size}});
            cnn::Operand actions = b.input("actions", {cnn::DataType::Float32, {rows, actionSize}});

            // A convolution with a kernel of 1 over the frames is a linear layer.
            std::vector<float> smooth =
                readWeight(*weights, "action_encoder.patch_embed.weight", {actionSize, actionSize, 1});
            std::vector<float> smoothT(smooth.size());
            for (std::int64_t o = 0; o < actionSize; ++o)
                for (std::int64_t i = 0; i < actionSize; ++i)
                    smoothT[i * actionSize + o] = smooth[o * actionSize + i];
            cnn::Operand c = b.gemm(
                actions, net.constant({actionSize, actionSize}, smoothT, "action_encoder.patch_embed.weight"),
                net.weight("action_encoder.patch_embed.bias", {actionSize}), 1.0f, 1.0f);
            c = net.silu(net.linear(c, "action_encoder.embed.0", actionSize, config.actionMlpSize));
            c = net.linear(c, "action_encoder.embed.2", config.actionMlpSize, size);
            c = net.silu(c); // Every block starts with it.

            std::vector<float> positions =
                readWeight(*weights, "predictor.pos_embedding", {1, config.historySize, size});
            positions.resize(static_cast<std::size_t>(frames * size));
            cnn::Operand x = b.add(embeddings, net.constant({1, frames, size}, positions));
            x = b.reshape(x, {rows, size});

            cnn::Operand one = net.scalar(1.0f);
            for (std::int64_t i = 0; i < config.predictorLayers; ++i)
            {
                const std::string layer = "predictor.transformer.layers." + std::to_string(i) + ".";
                cnn::Operand modulation = net.linear(c, layer + "adaLN_modulation.1", size, 6 * size);
                // Shift, scale and gate for the attention, and then for the MLP.
                auto part = [&](std::int64_t index) { return b.slice(modulation, {0, index * size}, {rows, size}); };
                auto modulated = [&](cnn::Operand h, std::int64_t first) {
                    h = net.plainLayerNorm(h, size, kConditionedEps);
                    return b.add(b.mul(h, b.add(part(first + 1), one)), part(first));
                };

                cnn::Operand h = net.layerNorm(modulated(x, 0), layer + "attn.norm", size, kLayerNormEps);
                cnn::Operand qkv = net.linear(h, layer + "attn.to_qkv", size, 3 * inner, false);
                auto third = [&](std::int64_t index) { return b.slice(qkv, {0, index * inner}, {rows, inner}); };
                h = net.attention(third(0), third(1), third(2), batch, frames, config.predictorHeads,
                                  config.predictorHeadSize, true);
                h = net.linear(h, layer + "attn.to_out.0", inner, size);
                x = b.add(x, b.mul(part(2), h));

                h = net.layerNorm(modulated(x, 3), layer + "mlp.net.0", size, kLayerNormEps);
                h = b.gelu(net.linear(h, layer + "mlp.net.1", size, config.predictorMlpSize));
                h = net.linear(h, layer + "mlp.net.4", config.predictorMlpSize, size);
                x = b.add(x, b.mul(part(5), h));
            }
            x = net.layerNorm(x, "predictor.transformer.norm", size, kLayerNormEps);
            x = projector(net, x, "pred_proj");
            return predictors
                .emplace(key, finish(net, x, {rows, size},
                                     {{"embeddings", {batch, frames, size}}, {"actions", {rows, actionSize}}}))
                .first->second;
        }
    };

    std::unique_ptr<LeWorldModel> LeWorldModel::loadFromFile(std::shared_ptr<cnn::Context> context,
                                                             const std::string &path)
    {
        std::shared_ptr<const cw::SafetensorsFile> file = cw::loadSafetensorsFromFile(path);
        auto type = file->metadata().find("model_type");
        if (type == file->metadata().end() || type->second != "lewm")
            fail("'" + path + "' isn't a LeWorldModel made with tools/lewm/convert.py");
        LeWorldModelConfig config;
        config.imageSize = readSize(*file, "image_size");
        config.patchSize = readSize(*file, "patch_size");
        config.encoderLayers = readSize(*file, "encoder_layers");
        config.encoderHeads = readSize(*file, "encoder_heads");
        config.encoderMlpSize = readSize(*file, "encoder_mlp_size");
        config.predictorLayers = readSize(*file, "predictor_layers");
        config.predictorHeads = readSize(*file, "predictor_heads");
        config.predictorHeadSize = readSize(*file, "predictor_head_size");
        config.predictorMlpSize = readSize(*file, "predictor_mlp_size");
        config.historySize = readSize(*file, "history_size");
        config.embeddingSize = readSize(*file, "embedding_size");
        config.projectorSize = readSize(*file, "projector_size");
        config.actionSize = readSize(*file, "action_size");
        config.actionMlpSize = readSize(*file, "action_mlp_size");
        return std::make_unique<LeWorldModel>(std::move(context), std::move(file), config);
    }

    LeWorldModel::LeWorldModel(std::shared_ptr<cnn::Context> context, std::shared_ptr<const cw::WeightsFile> weights,
                               const LeWorldModelConfig &config)
        : impl_(std::make_unique<Impl>())
    {
        if (context == nullptr || weights == nullptr)
            fail("a context and weights are needed");
        if (config.imageSize % config.patchSize != 0)
            fail("the image size must be a multiple of the patch size");
        if (config.embeddingSize % config.encoderHeads != 0)
            fail("the embedding size must be a multiple of the encoder's heads");
        impl_->context = std::move(context);
        impl_->weights = std::move(weights);
        impl_->config = config;
    }

    LeWorldModel::~LeWorldModel() = default;

    const LeWorldModelConfig &LeWorldModel::config() const { return impl_->config; }

    std::vector<float> LeWorldModel::preprocess(std::span<const std::uint8_t> rgb) const
    {
        const std::size_t count = static_cast<std::size_t>(impl_->config.imageSize * impl_->config.imageSize);
        if (rgb.size() != count * 3)
            throw std::invalid_argument("campello_jepa: preprocess() takes an RGB image of the model's size");
        constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
        constexpr float deviation[3] = {0.229f, 0.224f, 0.225f};
        std::vector<float> planar(count * 3);
        for (std::size_t channel = 0; channel < 3; ++channel)
            for (std::size_t i = 0; i < count; ++i)
                planar[channel * count + i] =
                    (static_cast<float>(rgb[i * 3 + channel]) / 255.0f - mean[channel]) / deviation[channel];
        return planar;
    }

    std::vector<float> LeWorldModel::encode(std::span<const float> pixels)
    {
        const std::size_t imageCount = static_cast<std::size_t>(3 * impl_->config.imageSize * impl_->config.imageSize);
        if (pixels.empty() || pixels.size() % imageCount != 0)
            throw std::invalid_argument("campello_jepa: encode() takes whole images of the model's size");
        Impl::Program &program = impl_->encoder(static_cast<std::int64_t>(pixels.size() / imageCount));
        program.inputs.at("pixels")->write(pixels.data(), pixels.size_bytes());
        return impl_->run(program);
    }

    std::vector<float> LeWorldModel::predict(std::span<const float> embeddings, std::span<const float> actions,
                                             std::int64_t frames)
    {
        const LeWorldModelConfig &config = impl_->config;
        if (frames < 1 || frames > config.historySize)
            throw std::invalid_argument("campello_jepa: predict() takes from 1 to historySize frames");
        const std::size_t perBatch = static_cast<std::size_t>(frames * config.embeddingSize);
        const std::size_t batch = embeddings.size() / perBatch;
        if (batch == 0 || embeddings.size() != batch * perBatch ||
            actions.size() != batch * static_cast<std::size_t>(frames * config.actionSize))
            throw std::invalid_argument("campello_jepa: predict()'s embeddings and actions don't match");
        Impl::Program &program = impl_->predictor(static_cast<std::int64_t>(batch), frames);
        program.inputs.at("embeddings")->write(embeddings.data(), embeddings.size_bytes());
        program.inputs.at("actions")->write(actions.data(), actions.size_bytes());
        return impl_->run(program);
    }

    std::vector<float> LeWorldModel::rollout(std::span<const float> history, std::span<const float> pastActions,
                                             std::span<const float> candidates, std::int64_t steps)
    {
        const std::size_t size = static_cast<std::size_t>(impl_->config.embeddingSize);
        const std::size_t actionSize = static_cast<std::size_t>(impl_->config.actionSize);
        const std::size_t seen = history.size() / size;
        if (seen == 0 || history.size() != seen * size || pastActions.size() != (seen - 1) * actionSize)
            throw std::invalid_argument("campello_jepa: rollout() takes one past action less than frames");
        if (steps < 1)
            throw std::invalid_argument("campello_jepa: rollout() needs at least one step");
        const std::size_t stepCount = static_cast<std::size_t>(steps);
        const std::size_t count = candidates.size() / (stepCount * actionSize);
        if (count == 0 || candidates.size() != count * stepCount * actionSize)
            throw std::invalid_argument("campello_jepa: rollout()'s candidates aren't whole sequences");

        std::vector<float> result(count * stepCount * size);
        std::vector<float> embeddings, actions;
        for (std::size_t step = 0; step < stepCount; ++step)
        {
            // Frame f is a seen one below `seen`, and a predicted one from there on. The
            // action taken at it is a past one before the last seen frame.
            const std::size_t end = seen + step;
            const std::size_t frames = std::min(end, static_cast<std::size_t>(impl_->config.historySize));
            embeddings.clear();
            actions.clear();
            for (std::size_t candidate = 0; candidate < count; ++candidate)
                for (std::size_t f = end - frames; f < end; ++f)
                {
                    const float *embedding = f < seen ? history.data() + f * size
                                                      : result.data() + (candidate * stepCount + f - seen) * size;
                    embeddings.insert(embeddings.end(), embedding, embedding + size);
                    const float *action = f + 1 < seen
                                              ? pastActions.data() + f * actionSize
                                              : candidates.data() + (candidate * stepCount + f + 1 - seen) * actionSize;
                    actions.insert(actions.end(), action, action + actionSize);
                }
            const std::vector<float> next = predict(embeddings, actions, static_cast<std::int64_t>(frames));
            for (std::size_t candidate = 0; candidate < count; ++candidate)
                std::copy_n(next.data() + ((candidate + 1) * frames - 1) * size, size,
                            result.data() + (candidate * stepCount + step) * size);
        }
        return result;
    }

    std::vector<float> LeWorldModel::goalCosts(std::span<const float> history, std::span<const float> pastActions,
                                               std::span<const float> goal, std::span<const float> candidates,
                                               std::int64_t steps)
    {
        const std::size_t size = static_cast<std::size_t>(impl_->config.embeddingSize);
        if (goal.size() != size)
            throw std::invalid_argument("campello_jepa: goalCosts() takes the embedding of one goal");
        const std::vector<float> futures = rollout(history, pastActions, candidates, steps);
        const std::size_t length = static_cast<std::size_t>(steps) * size;
        std::vector<float> costs(futures.size() / length);
        for (std::size_t candidate = 0; candidate < costs.size(); ++candidate)
        {
            const float *last = futures.data() + (candidate + 1) * length - size;
            for (std::size_t i = 0; i < size; ++i)
                costs[candidate] += (last[i] - goal[i]) * (last[i] - goal[i]);
        }
        return costs;
    }

} // namespace systems::leal::campello_jepa
