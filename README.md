# campello_jepa

JEPA (Joint-Embedding Predictive Architecture) world models in C++20, for apps and games.

**Status: planned. There is no code yet.**

A JEPA model predicts the *embedding* of what comes next, not its pixels. With actions as an input it becomes a
world model that a planner can search: try many action sequences in embedding space, and keep the one that ends
closest to the goal.

## Plan

1. **LeWorldModel** ([paper](https://arxiv.org/abs/2603.19312), [code](https://github.com/lucas-maes/le-wm)):
   encoder and predictor, with outputs checked against PyTorch.
2. **Planner:** cross-entropy method with replanning.
3. Other models, such as V-JEPA 2.

Inference only: models are trained elsewhere, in PyTorch.

## Dependencies

- [campello_nn](https://github.com/rusoleal/campello_nn) runs the models (CPU, MPSGraph, DirectML, or Metal and
  Vulkan through campello_gpu).
- [campello_weights](https://github.com/rusoleal/campello_weights) reads their weights.

Model weights aren't part of this repository. Each model has its own license, and some don't allow commercial use.

## License

MIT (the code)
