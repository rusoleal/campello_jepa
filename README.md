# campello_jepa

JEPA (Joint-Embedding Predictive Architecture) world models in C++20, for apps and games.

**Status: early.** LeWorldModel runs and plans, matches PyTorch, and its plans solve 94% of the tests in the
Push-T simulation.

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
checkpoints don't include those: for Push-T, the mean is (-0.0087, 0.0068) and the deviation (0.2019, 0.2002). Use
those of the whole dataset. With the mean of its first 619 episodes, the error 5 steps ahead was 4 times as large.

**Accuracy:** with the Push-T checkpoint, embeddings, predictions and 5-step rollouts are within 0.00001 of the
official PyTorch code (they have a deviation of about 1), on the CPU, MPSGraph and campello_gpu's Metal.

With the same random values, the planner gives the same plans as the official one, too.

**The task:** in Push-T, a disc has to push a T-shaped block to where a goal image shows it. As in the paper, each
test starts from a recorded situation, with the one 25 steps later as its goal, and 50 steps to reach it. This is how
many of 50 tests were solved:

| Who acts | Solved |
|---|---|
| Nobody, or random actions | 0% |
| The planner, with 50 candidates and 10 iterations | 70% |
| The planner, with its defaults, which are the paper's (300 and 30) | **94%** |
| The planner, with 50 and 10, and a new plan after every step of the model | 30% |
| The recorded actions | 100% |

With 50 tests, the 94% could be from about 84% to 98%. Carry out the whole plan before making the next one, as the
paper does. `tools/lewm/push_t/evaluate.py` runs these tests:

```bash
pip install -r tools/lewm/push_t/requirements.txt
python tools/lewm/push_t/situations.py <folder>   # downloads 400 MB
cmake -B build -DCAMPELLO_JEPA_BUILD_BENCHMARKS=ON && cmake --build build --target lewm_push_t
python tools/lewm/push_t/evaluate.py build/lewm_push_t model.safetensors <folder>/situations.npz
```

**Cheaper searches** come close to the goal as the model sees it, but that isn't enough to solve the task as often:
50 candidates and 10 iterations leave 2.5% of the distance here, and solve 70%. This is how much of the distance was
left, in the mean of 10 goals that the checkpoint says can be reached:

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
