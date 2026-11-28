"""SO-101 position contract shared by dataset checks and offline inference."""

import math

import numpy as np

TASK = "Pick up the tea bag and place it in the mug."
AXES = (
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
)
CAMERA_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}
MODEL_CONTRACT = {
    "axes": list(AXES),
    "camera_map": CAMERA_MAP,
    "action_semantics": "absolute_positions",
    "units": ["degrees"] * 5 + ["lerobot_0_100"],
    "task": TASK,
}


def check_features(features):
    for key in ("observation.state", "action"):
        feature = features.get(key, {})
        if tuple(feature.get("shape", ())) != (6,) or tuple(feature.get("names") or ()) != AXES:
            raise ValueError(f"{key}: expected six columns in order {AXES}")
    for key in CAMERA_MAP:
        feature = features.get(key, {})
        shape = tuple(feature.get("shape", ()))
        if feature.get("dtype") != "video" or len(shape) != 3 or shape[-1] != 3:
            raise ValueError(f"{key}: expected an RGB video stream")


def position_vector(values):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (6,) or not np.isfinite(vector).all():
        raise ValueError("Expected six finite position values")
    if not 0 <= vector[-1] <= 100:
        raise ValueError(f"Gripper must be in [0, 100], got {vector[-1]:.4g}")
    return vector


def checked_target(values, limits, *, current=None):
    """Return named absolute targets. No hardware I/O."""
    vector = position_vector(values)
    if set(limits) != set(AXES):
        raise ValueError("Limits must name all six SO-101 axes")
    current_vector = position_vector(current) if current is not None else None
    for index, (axis, value) in enumerate(zip(AXES, vector, strict=True)):
        bound = limits[axis]
        low, high = float(bound["min"]), float(bound["max"])
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError(f"{axis}: invalid limits")
        if not low <= value <= high:
            raise ValueError(f"{axis}: {value:.4g} outside [{low:.4g}, {high:.4g}]")
        if current_vector is not None:
            step = float(bound["max_step"])
            if not math.isfinite(step) or step <= 0 or abs(value - current_vector[index]) > step:
                raise ValueError(f"{axis}: target exceeds configured step limit")
    return dict(zip(AXES, map(float, vector), strict=True))
