"""Run a trained SmolVLA checkpoint on recorded SO-101 frames without a robot."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference

from contract import AXES, CAMERA_MAP, MODEL_CONTRACT, TASK, check_features, checked_target, position_vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if args.root is not None and not (args.root / "meta/info.json").is_file():
        parser.error("--root must contain meta/info.json")
    if not (args.checkpoint / "model.safetensors").is_file():
        parser.error("--checkpoint must point to the exported pretrained_model directory")
    manifest = args.checkpoint / "vla-contract.json"
    if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")) != MODEL_CONTRACT:
        parser.error("Checkpoint must carry the Hardaton SO-101 action and camera contract")
    device = torch.device(args.device)
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable, use --device cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    dataset = LeRobotDataset(
        args.repo_id, root=args.root, revision=args.revision, episodes=[args.episode], video_backend="pyav",
    )
    check_features(dataset.features)
    limits = json.loads(args.limits.read_text(encoding="utf-8"))
    policy_class = get_policy_class("smolvla")
    config = policy_class.config_class.from_pretrained(args.checkpoint)
    if config.type != "smolvla":
        raise ValueError(f"Expected a SmolVLA checkpoint, got {config.type}")
    config.device = args.device
    config.n_action_steps = 1  # Replan from each recorded observation.
    if config.action_feature is None or config.action_feature.shape != (6,):
        raise ValueError("Checkpoint must output six SO-101 position commands")
    if config.adapt_to_pi_aloha or config.use_delta_joint_actions_aloha:
        raise ValueError("SO-101 expects absolute targets with ALOHA conversions disabled")
    if not set(CAMERA_MAP.values()) <= config.image_features.keys():
        raise ValueError("Checkpoint must use camera1 (top) and camera2 (wrist)")
    policy = policy_class.from_pretrained(args.checkpoint, config=config)
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=args.checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": args.device},
            "rename_observations_processor": {"rename_map": CAMERA_MAP},
        },
    )
    errors, timings = [], []
    with torch.inference_mode():
        for sample in (dataset[i] for i in range(min(len(dataset), args.frames))):
            if sample["task"] != TASK:
                raise ValueError(f"Unexpected task: {sample['task']!r}")
            state = position_vector(sample["observation.state"].numpy()).astype(np.float32)
            reference = position_vector(sample["action"].numpy())
            observation = {"observation.state": state}
            for key in CAMERA_MAP:
                observation[key] = sample[key].permute(1, 2, 0).contiguous().numpy()
            started = time.perf_counter()
            batch = prepare_observation_for_inference(observation, device, TASK, dataset.meta.robot_type)
            output = post(policy.select_action(pre(batch))).detach().cpu().numpy()
            if output.shape != (1, 6):
                raise ValueError(f"Expected output (1, 6), got {output.shape}")
            timings.append(time.perf_counter() - started)
            target = checked_target(output[0], limits)
            errors.append(np.abs(output[0] - reference))
            print(json.dumps({"frame": int(sample["frame_index"]), "target": target}))
    if not errors:
        raise ValueError("No frames available for inference")
    print(json.dumps({
        "mean_absolute_error": dict(zip(AXES, np.mean(errors, axis=0).tolist(), strict=True)),
        "mean_ms": 1000 * float(np.mean(timings)),
    }))


if __name__ == "__main__":
    main()
