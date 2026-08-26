"""Load one UR3 sample through the OpenPI π0.5 transforms."""

import argparse
import json

import numpy as np

from openpi import transforms
from openpi.training import config as _config
from openpi.training import data_loader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", default="pi05_ur3_lora_smoke")
    args = parser.parse_args()

    config = _config.get_config(args.config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    prepare = transforms.compose(
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            *data_config.model_transforms.inputs,
        ]
    )
    sample = prepare(dataset[0])

    expected_action_shape = (config.model.action_horizon, config.model.action_dim)
    if tuple(sample["actions"].shape) != expected_action_shape:
        raise ValueError(f"Expected action shape {expected_action_shape}, got {sample['actions'].shape}")
    if tuple(sample["state"].shape) != (config.model.action_dim,):
        raise ValueError(f"Expected padded state dimension {config.model.action_dim}, got {sample['state'].shape}")

    print(
        json.dumps(
            {
                "config": config.name,
                "dataset_frames": len(dataset),
                "state_shape": list(sample["state"].shape),
                "action_shape": list(sample["actions"].shape),
                "image_shapes": {key: list(value.shape) for key, value in sample["image"].items()},
                "image_mask": {key: bool(value) for key, value in sample["image_mask"].items()},
                "finite_state": bool(np.isfinite(sample["state"]).all()),
                "finite_actions": bool(np.isfinite(sample["actions"]).all()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
