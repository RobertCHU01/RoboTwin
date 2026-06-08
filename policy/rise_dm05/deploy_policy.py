"""RoboTwin policy adapter for RISE DM05 models.

Usage:
    python script/eval_policy.py --config policy/rise_dm05/deploy_policy.yml \
        --overrides \
        --task_name adjust_bottle \
        --task_config demo_clean \
        --train_config_name Policy_dm05_dex_robotwin_adjust_bottle \
        --checkpoint_dir /path/to/checkpoints/Policy_dm05_dex_robotwin_adjust_bottle/exp/400 \
        --ckpt_setting 400 \
        --seed 0 \
        --policy_name rise_dm05
"""

import os
import sys

import numpy as np

# Locate the dm05 package relative to this file.
# File is at: <RISE_ROOT>/thirdparts/RoboTwin/policy/rise_dm05/deploy_policy.py
_RISE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../"))
_DM05_SRC = os.path.join(_RISE_ROOT, "policy_and_value/policy_offline_and_value/src")
if _DM05_SRC not in sys.path:
    sys.path.insert(0, _DM05_SRC)

from dm05.policies import policy_config as _policy_config
from dm05.training.config import get_dm05_config


class RiseDm05Policy:
    """Thin wrapper around DM05 Policy that exposes the RoboTwin interface."""

    def __init__(self, policy, dm05_step: int = 50):
        self.policy = policy
        self.dm05_step = dm05_step
        self.instruction: str | None = None

    def set_language(self, instruction: str) -> None:
        self.instruction = instruction
        print(f"[rise_dm05] Instruction set: {instruction}")

    def get_action(self, images: dict, state: np.ndarray) -> np.ndarray:
        """Return (action_horizon, 14) actions for the given observation."""
        obs = {
            "images": images,
            "state": np.array(state, dtype=np.float32),
            "prompt": self.instruction,
        }
        return self.policy.infer(obs)["actions"]

    def reset(self) -> None:
        self.instruction = None
        print("[rise_dm05] Model reset.")


# ---------------------------------------------------------------------------
# RoboTwin-required interface: get_model / eval / reset_model
# ---------------------------------------------------------------------------

def get_model(usr_args: dict) -> RiseDm05Policy:
    train_config_name: str = usr_args["train_config_name"]
    checkpoint_dir: str = usr_args["checkpoint_dir"]
    dm05_step: int = int(usr_args.get("dm05_step", 50))
    diffusion_steps: int = int(usr_args.get("diffusion_steps", 10))
    pytorch_device: str = usr_args.get("pytorch_device", "cuda")

    config = get_dm05_config(train_config_name)
    policy = _policy_config.create_trained_policy(
        config,
        checkpoint_dir,
        pytorch_device=pytorch_device,
        diffusion_steps=diffusion_steps,
    )
    print(f"[rise_dm05] Model loaded from: {checkpoint_dir}")
    return RiseDm05Policy(policy, dm05_step=dm05_step)


def eval(TASK_ENV, model: RiseDm05Policy, observation: dict) -> None:
    """Called every decision step by eval_policy.py.

    RoboTwin observation layout:
        observation["observation"]["head_camera"]["rgb"]   -> (H, W, 3) uint8
        observation["observation"]["right_camera"]["rgb"]  -> (H, W, 3) uint8
        observation["observation"]["left_camera"]["rgb"]   -> (H, W, 3) uint8
        observation["joint_action"]["vector"]              -> (14,) float
    """
    if model.instruction is None:
        model.set_language(TASK_ENV.get_instruction())

    images = {
        "top_head": observation["observation"]["head_camera"]["rgb"],
        "hand_right": observation["observation"]["right_camera"]["rgb"],
        "hand_left": observation["observation"]["left_camera"]["rgb"],
    }
    state = observation["joint_action"]["vector"]

    actions = model.get_action(images, state)[: model.dm05_step]
    for action in actions:
        TASK_ENV.take_action(action)
        if TASK_ENV.eval_success:
            break


def reset_model(model: RiseDm05Policy) -> None:
    model.reset()
