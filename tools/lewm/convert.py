"""Converts an official LeWorldModel checkpoint (weights.pt + config.json) for campello_jepa.

    python convert.py <folder with weights.pt and config.json> <output.safetensors>

Checkpoints: https://huggingface.co/quentinll/lewm-pusht (also -cube, -tworooms and -reacher).
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

ENCODER_HEADS = {"tiny": 3, "small": 6, "base": 12, "large": 16, "huge": 16}  # stable_pretraining's vit_hf


def metadata(state, *, image_size, patch_size, encoder_heads, predictor_heads, predictor_head_size):
    """What campello_jepa reads. Sizes come from the weights; the rest can't be told from them."""

    def layers(prefix):
        return 1 + max(int(k[len(prefix):].split(".")[0]) for k in state if k.startswith(prefix))

    values = {
        "image_size": image_size,
        "patch_size": patch_size,
        "encoder_layers": layers("encoder.encoder.layer."),
        "encoder_heads": encoder_heads,
        "encoder_mlp_size": state["encoder.encoder.layer.0.intermediate.dense.weight"].shape[0],
        "predictor_layers": layers("predictor.transformer.layers."),
        "predictor_heads": predictor_heads,
        "predictor_head_size": predictor_head_size,
        "predictor_mlp_size": state["predictor.transformer.layers.0.mlp.net.1.weight"].shape[0],
        "history_size": state["predictor.pos_embedding"].shape[1],
        "embedding_size": state["predictor.pos_embedding"].shape[2],
        "projector_size": state["projector.net.0.weight"].shape[0],
        "action_size": state["action_encoder.patch_embed.weight"].shape[1],
        "action_mlp_size": state["action_encoder.embed.0.weight"].shape[0],
    }
    if any("input_proj" in k or "output_proj" in k or "cond_proj" in k for k in state):
        raise SystemExit("A predictor whose width isn't the embedding's isn't supported.")
    return {"model_type": "lewm", **{k: str(v) for k, v in values.items()}}


def save(state, path, **config):
    meta = metadata(state, **config)
    tensors = {
        k: v.float().contiguous().clone() for k, v in state.items() if not k.endswith("num_batches_tracked")
    }
    save_file(tensors, path, metadata=meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    # weights_only: a .pt file can otherwise run code when it's loaded.
    state = torch.load(args.checkpoint / "weights.pt", map_location="cpu", weights_only=True)
    print(
        save(
            state,
            args.output,
            image_size=config["encoder"]["image_size"],
            patch_size=config["encoder"]["patch_size"],
            encoder_heads=ENCODER_HEADS[config["encoder"]["size"]],
            predictor_heads=config["predictor"]["heads"],
            predictor_head_size=config["predictor"]["dim_head"],
        )
    )
