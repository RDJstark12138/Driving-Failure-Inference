"""Run sequential tests for the historical six behavior metrics."""
from .behavior_recommendation import AXES
from .sequential_testing import run_arm


def run_behavior_arm(cube, *, method, axis, oracle, output, checkpoint=None, device="cpu"):
    if method == "random" and axis is None:
        axis = 0
    if type(axis) is not int or not 0 <= axis < len(AXES):
        raise ValueError("Choose one behavior axis")
    return run_arm(cube, method=method, oracle=oracle, output=output, metrics=AXES,
                   objective=AXES[axis], checkpoints={"regressor": checkpoint}, device=device)
