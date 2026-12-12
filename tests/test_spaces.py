"""Action mapping, and the baseline's use of it (runs without Isaac)."""

from types import SimpleNamespace

import numpy as np
import pytest

from baselines.nav2_runner import Nav2Policy
from env.spaces import ActionSpec, scale_action, unscale_action

SPEC = ActionSpec(lin_vel_range=(-0.5, 1.5), ang_vel_range=(-1.5, 1.5))


@pytest.mark.parametrize("lin,ang", [(0.0, 0.0), (1.5, -1.5), (-0.5, 1.5), (0.7, 0.3)])
def test_unscale_inverts_scale(lin, ang):
    assert scale_action(unscale_action(lin, ang, SPEC), SPEC) == pytest.approx([lin, ang], abs=1e-6)


def _policy(path):
    policy = object.__new__(Nav2Policy)
    policy.cfg = SimpleNamespace(
        heading_gain=2.0, slow_down_angle_rad=1.047, lookahead_distance_m=0.6,
        max_lin_vel=1.5, max_ang_vel=1.5,
    )
    policy._env = SimpleNamespace(action_spec=SPEC)
    policy._paths = [path]
    policy._waypoint_idx = [0]
    return policy


@pytest.mark.parametrize(
    "path,expected_lin",
    [
        (None, 0.0),           # no plan: stop
        ([(0.0, 2.0)], 0.0),   # target 90 deg off: turn in place
        ([(2.0, 0.0)], 1.5),   # aligned: full speed
    ],
)
def test_baseline_forward_speed(path, expected_lin):
    action = _policy(path)._pure_pursuit(0, np.array([0.0, 0.0]), yaw=0.0)
    assert scale_action(action, SPEC)[0] == pytest.approx(expected_lin, abs=1e-6)
