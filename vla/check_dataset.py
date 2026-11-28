"""Check LeRobotDataset v3 demonstrations before training."""

import argparse
import json
from pathlib import Path

import numpy as np

from contract import AXES, CAMERA_MAP, TASK, check_features, position_vector


def check_dataset(dataset, video_stride):
    check_features(dataset.features)
    fps = float(dataset.fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid dataset FPS: {fps}")

    # Read every numeric row without decoding a video for each row.
    columns = ["episode_index", "frame_index", "timestamp", "observation.state", "action", "task_index"]
    rows = dataset.hf_dataset.select_columns(columns)
    states, actions = [], []
    episodes = {}
    previous = None
    for index, row in enumerate(rows):
        episode, frame = int(row["episode_index"]), int(row["frame_index"])
        timestamp = float(row["timestamp"])
        try:
            if not np.isfinite(timestamp) or timestamp < 0:
                raise ValueError("invalid timestamp")
            if episode != previous:
                if episode in episodes or frame != 0:
                    raise ValueError("episode rows must be contiguous and start at frame 0")
                episodes[episode] = []
            elif abs(timestamp - last_timestamp - 1 / fps) > 1e-4:
                raise ValueError("nonuniform timestamps or dropped numeric rows")
            if frame != len(episodes[episode]):
                raise ValueError("nonconsecutive frame indices")
            task_index = int(row["task_index"])
            if not 0 <= task_index < len(dataset.meta.tasks) or dataset.meta.tasks.iloc[task_index].name != TASK:
                raise ValueError(f"expected task {TASK!r}")
            states.append(position_vector(row["observation.state"]))
            actions.append(position_vector(row["action"]))
        except ValueError as error:
            raise ValueError(f"Episode {episode}, frame {frame}: {error}") from error
        episodes[episode].append(index)
        previous, last_timestamp = episode, timestamp

    if not episodes:
        raise ValueError("Dataset has no episodes")
    actions = np.asarray(actions)
    warnings = []
    for episode, indices in episodes.items():
        if len(indices) < 2:
            raise ValueError(f"Episode {episode} has fewer than two frames")
        if np.ptp(actions[indices, -1]) <= 1e-3:
            warnings.append(f"Episode {episode}: gripper action does not change")
        signatures = {key: set() for key in CAMERA_MAP}
        for index in sorted({*indices[::video_stride], indices[-1]}):
            try:
                sample = dataset[index]
                if sample["task"] != TASK:
                    raise ValueError(f"expected task {TASK!r}, got {sample['task']!r}")
                for key in CAMERA_MAP:
                    image = sample[key].numpy()
                    if image.ndim != 3 or image.shape[0] != 3 or not np.isfinite(image).all():
                        raise ValueError(f"{key}: invalid decoded RGB frame {image.shape}")
                    if image.min() < 0 or image.max() > 1:
                        raise ValueError(f"{key}: decoded RGB must be in [0, 1]")
                    signatures[key].add(image[:, ::16, ::16].tobytes())
            except Exception as error:
                raise ValueError(f"Episode {episode}, row {index}: {error}") from error
        for key, seen in signatures.items():
            if len(seen) == 1:
                warnings.append(f"Episode {episode}: sampled {key} frames appear frozen")

    positions = np.concatenate((states, actions))
    bounds = {
        axis: {"min": float(low), "max": float(high)}
        for axis, low, high in zip(AXES, positions.min(0), positions.max(0), strict=True)
    }
    return {
        "episode_ids": list(episodes), "frames": len(rows), "fps": fps, "video_stride": video_stride,
        "observed_bounds": bounds, "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--video-stride", type=int, default=10)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.video_stride < 1:
        parser.error("--video-stride must be positive")
    if args.root is not None and not (args.root / "meta/info.json").is_file():
        parser.error("--root must contain meta/info.json")

    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset(
        args.repo_id, root=args.root, revision=args.revision, video_backend="pyav"
    )
    report = json.dumps(check_dataset(dataset, args.video_stride), indent=2)
    print(report)
    if args.report:
        args.report.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
