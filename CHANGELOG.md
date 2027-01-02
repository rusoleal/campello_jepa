# Changelog

## [Unreleased]

### Added
- `tools/lewm/push_t`: tests whether the plans solve the Push-T task. With the defaults of `CemPlanner`, 47 of 50 do.

### Changed
- The README no longer says that planning needs less than the defaults: 50 candidates and 10 iterations solve 35 of 50.
  When speed matters it recommends 100 and 30, which solve 45 in about a third of the time.

## [0.1.0] - 2027-01-02

### Added
- `LeWorldModel`: embeds images, predicts the embedding that follows an action, and rolls out candidate action
  sequences. Checked against the official PyTorch code.
- `CemPlanner`: searches for the actions that lead to a goal, with the cross-entropy method. Checked against the
  official planner. `LeWorldModel::goalCosts()` is its cost function.
- `tools/lewm`: converts the official checkpoints, and makes the references for the tests.
