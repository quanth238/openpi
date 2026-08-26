import numpy as np

from openpi.models import model as _model
from openpi.policies import ur3_policy


def test_ur3_inputs_use_only_the_front_camera() -> None:
    data = {
        "observation/image": np.full((3, 16, 20), 0.5, dtype=np.float32),
        "observation/state": np.arange(7, dtype=np.float32),
        "actions": np.zeros((10, 7), dtype=np.float32),
        "prompt": "pick up the object",
    }

    result = ur3_policy.UR3Inputs(_model.ModelType.PI05)(data)

    assert result["image"]["base_0_rgb"].shape == (16, 20, 3)
    assert result["image"]["base_0_rgb"].dtype == np.uint8
    assert result["image_mask"] == {
        "base_0_rgb": np.True_,
        "left_wrist_0_rgb": np.False_,
        "right_wrist_0_rgb": np.False_,
    }
    np.testing.assert_array_equal(result["state"], data["observation/state"])
    np.testing.assert_array_equal(result["actions"], data["actions"])


def test_ur3_outputs_truncate_padding() -> None:
    actions = np.arange(64, dtype=np.float32).reshape(2, 32)
    result = ur3_policy.UR3Outputs()({"actions": actions})
    np.testing.assert_array_equal(result["actions"], actions[:, :7])
