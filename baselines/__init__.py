"""Classical controllers using imaging observations and tip proprioception only."""

from pathlib import Path

import yaml

from common.task_spec import MotionSpec, TaskSpec


def load_controller(name: str, spec: TaskSpec):
    """Load tuned SI gains and construct a batched controller."""
    from baselines.gating import GatingController
    from baselines.pid import PIDController
    from baselines.pid_kalman import PIDKalmanController

    gains = yaml.safe_load(Path(__file__).with_name("gains.yaml").read_text())
    classes = {"pid": PIDController, "pid_kalman": PIDKalmanController, "gating": GatingController}
    # Untuned device profiles reuse realistic gains with their own measurement noise.
    rates = dict.fromkeys(
        (MotionSpec.imaging(key).frame_rate_hz for key in MotionSpec.ALL_IMAGING), "realistic"
    )
    rates.update({MotionSpec.imaging(key).frame_rate_hz: key for key in gains})
    profile = rates.get(spec.motion.frame_rate_hz)
    if profile is None:
        raise ValueError("Baseline requires a named imaging frame rate")
    selected = gains[profile][name].copy()
    if name != "pid":
        selected["measurement_noise"] = (
            sum(spec.motion.observation_noise_std_m) / len(spec.motion.observation_noise_std_m)
        ) ** 2
    return classes[name](spec, **selected)
