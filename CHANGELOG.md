# Changelog

## [0.1.0] - Unreleased

### Added
- `LeWorldModel`: embeds images, predicts the embedding that follows an action, and rolls out candidate action
  sequences. Checked against the official PyTorch code.
- `CemPlanner`: searches for the actions that lead to a goal, with the cross-entropy method. Checked against the
  official planner. `LeWorldModel::goalCosts()` is its cost function.
- `tools/lewm`: converts the official checkpoints, and makes the references for the tests.
