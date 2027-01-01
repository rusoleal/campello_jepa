# campello_jepa

JEPA (Joint-Embedding Predictive Architecture) world models in C++20, for apps and games.

**Status: early.** LeWorldModel runs, and matches PyTorch. There is no planner yet.

A JEPA model predicts the *embedding* of what comes next, not its pixels. With actions as an input it becomes a
world model that a planner can search: try many action sequences in embedding space, and keep the one that ends
closest to the goal.

## LeWorldModel

[LeWorldModel](https://arxiv.org/abs/2603.19312) is a small world model (18M parameters) that learns from pixels
and actions. Get a [checkpoint](https://huggingface.co/quentinll/lewm-pusht) (`weights.pt` and `config.json`, MIT)
and convert it once:

```bash
pip install -r tools/lewm/requirements.txt
python tools/lewm/convert.py <folder with the checkpoint> model.safetensors
```

```cpp
#include <campello_jepa/le_world_model.hpp>

using namespace systems::leal;

auto context = campello_nn::Context::create({campello_nn::DeviceType::Gpu}); // or Cpu
auto model = campello_jepa::LeWorldModel::loadFromFile(context, "model.safetensors");

// What the current image (224 x 224, RGB) and the goal look like to the model
std::vector<float> now = model->encode(model->preprocess(image));
std::vector<float> goal = model->encode(model->preprocess(goalImage));

// Where each of many candidate action sequences, of 5 steps, would lead:
// [candidates, 5, embeddingSize]. The best one ends closest to `goal`.
std::vector<float> futures = model->rollout(now, {}, candidates, 5);
```

Actions have to be normalized as in training, with the mean and deviation of the training data. The official
checkpoints don't include those.

**Accuracy:** with the Push-T checkpoint, embeddings, predictions and 5-step rollouts are within 0.00001 of the
official PyTorch code (they have a deviation of about 1), on the CPU, MPSGraph and campello_gpu's Metal.

**Choose `DeviceType::Gpu` on Apple devices.** `GpuGeneric`, the one there is for Android and Linux, is still much
slower: 27 s rather than 1.1 s for 300 candidates of 5 steps on an Intel UHD 630.

## Plan

1. ~~LeWorldModel~~
2. Planner: cross-entropy method with replanning.
3. Faster matrix multiplication in campello_nn's `GpuGeneric`.
4. Other models, such as V-JEPA 2.

Inference only: models are trained elsewhere, in PyTorch.

## Tests

```bash
cmake -B build -DCAMPELLO_JEPA_BUILD_TESTS=ON
cmake --build build --target campello_jepa_tests
ctest --test-dir build -R LeWorldModel
```

They compare with what the official PyTorch code answered for a tiny model with random weights. To compare with a
real checkpoint too, make its reference with `tools/lewm/reference.py`, and set `CAMPELLO_JEPA_LEWM_DIR` to its
folder.

## Dependencies

- [campello_nn](https://github.com/rusoleal/campello_nn) runs the models (CPU, MPSGraph, DirectML, or Metal and
  Vulkan through campello_gpu).
- [campello_weights](https://github.com/rusoleal/campello_weights) reads their weights.

Model weights aren't part of this repository. Each model has its own license, and some don't allow commercial use.

## License

MIT (the code)
