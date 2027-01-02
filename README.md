# campello_jepa

JEPA (Joint-Embedding Predictive Architecture) world models in C++20, for apps and games.

**Status: early.** LeWorldModel runs and plans, and matches PyTorch. Whether its plans solve
the task, in the Push-T simulation, hasn't been tested yet.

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

// The 5 actions that lead closest to the goal (#include <campello_jepa/cem_planner.hpp>)
campello_jepa::CemPlannerConfig config;
config.actionSize = model->config().actionSize;
campello_jepa::CemPlanner planner(config);
auto plan = planner.plan([&](std::span<const float> candidates) {
    return model->goalCosts(now, {}, goal, candidates, config.horizon);
});
```

To replan after taking some steps, pass the rest of `plan.actions` to `plan()` as the start. `rollout()` gives the
embeddings that action sequences lead to, for a cost of your own.

Actions, also the plan's, have to be normalized as in training, with the mean and deviation of the training data. The official
checkpoints don't include those.

**Accuracy:** with the Push-T checkpoint, embeddings, predictions and 5-step rollouts are within 0.00001 of the
official PyTorch code (they have a deviation of about 1), on the CPU, MPSGraph and campello_gpu's Metal.

With the same random values, the planner gives the same plans as the official one, too.

**Planning needs less than the defaults**, which are the paper's. This is how much of the distance to the goal was
left, in the mean of 10 goals that the Push-T checkpoint says can be reached. It measures the search, not whether
the plans work in the real world:

| Candidates (a tenth are elites) | 5 iterations | 10 iterations | 30 iterations |
|---|---|---|---|
| 50 | 5.2% | 2.5% | 2.0% |
| 100 | 8.1% | 3.5% | 1.5% |
| 300 (default) | 16.2% | 7.7% | 1.6% |

**Speed:** an iteration on a 6-core Intel Mac, whose GPU is a UHD 630:

| Candidates | `Cpu` | `Gpu` (MPSGraph) |
|---|---|---|
| 50 | 0.12 s | 0.66 s |
| 300 | 0.68 s | 1.03 s |

With `GpuGeneric`, the GPU there is for Android and Linux, on a Galaxy Tab S7 FE (Adreno 642L):

| Candidates | `Cpu` | `GpuGeneric` |
|---|---|---|
| 50 | 0.98 s | 0.41 s |
| 300 | 3.1 s | 2.4 s |

Encoding an image is faster on that tablet's CPU: 0.14 s, against 0.32 s. So which device is best depends on the
hardware: measure with `benchmarks/lewm_plan_benchmark.cpp`. Apple Silicon hasn't been measured. On a Mac, `GpuGeneric`
is much slower than `Gpu`.

## Plan

1. ~~LeWorldModel~~
2. ~~Planner: cross-entropy method~~
3. Speed, in campello_nn: ~~the CPU~~ (now about as fast as PyTorch), ~~`GpuGeneric` on Android~~, then its convolutions.
4. Other models, such as V-JEPA 2.

Inference only: models are trained elsewhere, in PyTorch.

## Tests

```bash
cmake -B build -DCAMPELLO_JEPA_BUILD_TESTS=ON
cmake --build build --target campello_jepa_tests
ctest --test-dir build -R "CemPlanner|LeWorldModel"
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
