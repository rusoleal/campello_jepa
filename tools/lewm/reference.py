"""Saves what the official PyTorch code answers, for the tests to compare with.

    git clone https://github.com/lucas-maes/le-wm   # made with commit 8edfeb3
    git clone https://github.com/galilai-group/stable-worldmodel   # commit 21446f1
    python reference.py <le-wm> <stable-worldmodel> tiny <folder>
    python reference.py <le-wm> <stable-worldmodel> checkpoint <folder with weights.pt and config.json>

`tiny` makes a small model with random weights (tests/fixtures); `checkpoint` uses a real one. Both write
model.safetensors and reference.safetensors in the folder.
"""

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import ViTConfig, ViTModel

from convert import ENCODER_HEADS, save

parser = argparse.ArgumentParser()
parser.add_argument("lewm", type=Path)
parser.add_argument("worldmodel", type=Path)
parser.add_argument("kind", choices=["tiny", "checkpoint"])
parser.add_argument("folder", type=Path)
args = parser.parse_args()
sys.path.append(str(args.lewm))
from jepa import JEPA  # noqa: E402
from module import MLP, ARPredictor, Embedder  # noqa: E402

torch.manual_seed(7)
rng = np.random.default_rng(7)

if args.kind == "tiny":
    vit = dict(hidden_size=24, num_hidden_layers=2, num_attention_heads=3, intermediate_size=40, image_size=28, patch_size=14)
    # inner size (2 * 8) unlike the embedding's (24), so that mixing them up shows
    predictor = dict(num_frames=3, depth=2, heads=2, mlp_dim=32, input_dim=24, hidden_dim=24, output_dim=24, dim_head=8)
    action = dict(input_dim=4, smoothed_dim=4, emb_dim=24)
    projector_size = 48
else:
    config = json.loads((args.folder / "config.json").read_text())
    size = config["predictor"]["input_dim"]
    vit = dict(
        hidden_size=size, num_hidden_layers=12, num_attention_heads=ENCODER_HEADS[config["encoder"]["size"]],
        intermediate_size=4 * size, image_size=config["encoder"]["image_size"], patch_size=config["encoder"]["patch_size"],
    )
    predictor = {k: v for k, v in config["predictor"].items() if k != "_target_"}
    action = {k: v for k, v in config["action_encoder"].items() if k != "_target_"}
    action.setdefault("smoothed_dim", 10)
    projector_size = config["projector"]["hidden_dim"]

size = vit["hidden_size"]
mlp = lambda: MLP(size, projector_size, size, norm_fn=torch.nn.BatchNorm1d)
model = JEPA(
    ViTModel(ViTConfig(**vit), add_pooling_layer=False, use_mask_token=False),
    ARPredictor(**predictor), Embedder(**action), mlp(), mlp(),
)
if args.kind == "tiny":
    # Everything random: as initialized, the gates are 0 and would hide the predictor's blocks.
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if name.endswith("running_var"):
                value.uniform_(0.5, 2)
            elif value.is_floating_point():
                value.normal_(0, 0.3)
                if "norm" in name and name.endswith("weight") or name.endswith("net.1.weight") and value.dim() == 1:
                    value.add_(1)
else:
    model.load_state_dict(torch.load(args.folder / "weights.pt", map_location="cpu", weights_only=True), strict=True)
model.eval()

save(
    model.state_dict(), args.folder / "model.safetensors", image_size=vit["image_size"], patch_size=vit["patch_size"],
    encoder_heads=vit["num_attention_heads"], predictor_heads=predictor["heads"], predictor_head_size=predictor["dim_head"],
)

# Three frames of a square that moves over a light background.
side = vit["image_size"]
frames = np.full((3, side, side, 3), 255, np.uint8)
frames[:, side // 2 :, : side // 3] = (119, 136, 153)
for i in range(3):
    at = side // 4 + i * side // 8
    frames[i, at : at + side // 4, at : at + side // 4] = (65, 105, 225)
frames = np.clip(frames.astype(int) - rng.integers(0, 12, frames.shape), 0, 255).astype(np.uint8)
pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255
pixels = (pixels - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]

COUNT, STEPS = 4, 5
past = torch.from_numpy(rng.standard_normal((2, action["input_dim"]), np.float32))
candidates = torch.from_numpy(rng.standard_normal((COUNT, STEPS, action["input_dim"]), np.float32))


def rollout(history):
    """history: how many frames were seen"""
    actions = torch.cat([past[3 - history :].expand(COUNT, -1, -1), candidates], 1)
    seen = pixels[3 - history :].expand(1, COUNT, -1, -1, -1, -1)
    return model.rollout({"pixels": seen}, actions[None])["predicted_emb"][0, :, history:]


with torch.no_grad():
    embeddings = model.encode({"pixels": pixels[None]})["emb"][0]
    actions = torch.cat([past, candidates[0, :1]])
    out = {
        "rgb": torch.from_numpy(frames),
        "pixels": pixels,
        "embeddings": embeddings,
        "past_actions": past,
        "candidates": candidates,
        "predicted": model.predict(embeddings[None], model.action_encoder(actions[None]))[0],
        "rollout_1": rollout(1),
        "rollout_3": rollout(3),
    }


def official_solver():
    """stable-worldmodel's CEMSolver, without what its package needs for the environments and we don't."""
    for name in ["stable_worldmodel", "stable_worldmodel.planning", "stable_worldmodel.planning.solver"]:
        package = sys.modules[name] = types.ModuleType(name)
        package.__path__ = [str(args.worldmodel.joinpath(*name.split(".")))]
    gym, spaces = types.ModuleType("gymnasium"), types.ModuleType("gymnasium.spaces")
    gym.Space = spaces.Space = type("Space", (), {})
    gym.spaces, spaces.Box = spaces, type("Box", (gym.Space,), {})
    sys.modules.update({"gymnasium": gym, "gymnasium.spaces": spaces})
    from stable_worldmodel.planning.solver.cem import CEMSolver

    return CEMSolver, spaces.Box


# Plan from the first frame to the last one, and keep the random values, for ours to use the same.
CEMSolver, Box = official_solver()
CANDIDATES, ITERATIONS = (32, 4) if args.kind == "tiny" else (64, 3)
noise, costs = [], []
randn, get_cost = torch.randn, model.get_cost
torch.randn = lambda *a, **k: noise.append(randn(*a, **k)) or noise[-1].clone()
model.get_cost = lambda *a: costs.append(get_cost(*a)) or costs[-1]
solver = CEMSolver(model, num_samples=CANDIDATES, n_steps=ITERATIONS, topk=CANDIDATES // 8, seed=7)
space = Box()
space.shape = (1, action["input_dim"])
solver.configure(action_space=space, n_envs=1, config=types.SimpleNamespace(horizon=STEPS, action_block=1))
plan = solver.solve({"pixels": pixels[None, :1], "goal": pixels[None, 2:], "action": torch.zeros(1, 1, action["input_dim"])})
torch.randn = randn
out |= {
    "plan_noise": torch.cat(noise),
    "plan_costs": torch.cat(costs),
    "plan_actions": plan["actions"][0],
    "plan_deviation": plan["var"][0][0],  # it calls it var, but it's the deviation
}
# If the last elite and the next one cost almost the same, rounding could swap them.
ordered = out["plan_costs"].sort(1).values
print("relative gap after the elites:", (ordered[:, CANDIDATES // 8] / ordered[:, CANDIDATES // 8 - 1] - 1).tolist())
save_file({k: v.contiguous().clone() for k, v in out.items()}, args.folder / "reference.safetensors")
for k, v in out.items():
    print(k, tuple(v.shape), f"mean {v.float().mean():.4f} std {v.float().std():.4f}")
