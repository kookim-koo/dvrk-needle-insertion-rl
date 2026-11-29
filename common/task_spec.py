"""Immutable task constants in SI units; workspace coordinates use the rcm frame."""

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from typing import ClassVar


@dataclass(frozen=True)
class ControlSpec:
    dt: float = 0.04
    step_limit_m: float = 0.002
    history_len: int = 25
    obs_dim: int = 13
    action_dim: int = 3
    pos_scale_m: float = 0.01
    vel_scale_mps: float = 0.05


@dataclass(frozen=True)
class EncoderSpec:
    """Dimensionless network widths and counts for a roughly 100k parameter budget."""

    feature_dim: int = 128
    mlp_hidden_sizes: tuple[int, ...] = (192, 128)
    lstm_hidden_size: int = 128
    gru_hidden_size: int = 144
    recurrent_layers: int = 1
    transformer_dim: int = 64
    transformer_feedforward_dim: int = 192
    transformer_layers: int = 2
    transformer_heads: int = 4
    tcn_channels: int = 84  # (tune)
    tcn_kernel_size: int = 3  # (tune)
    tcn_dilations: tuple[int, ...] = (1, 2, 4, 5)  # (tune)
    cfc_hidden_size: int = 144  # (tune)
    param_budget: int = 100_000


@dataclass(frozen=True)
class PhaseSpec:
    assist_radius_m: float = 0.020
    full_auto_radius_m: float = 0.005
    start_distance_m: tuple[float, float] = (0.005, 0.020)
    align_tol_m: float = 0.0015
    align_hold_s: float = 0.5
    align_timeout_s: float = 3.0
    insert_speed_mps: float = 0.003
    gated_insert_speed_mps: float = 0.015
    hold_s: float = 2.0
    retract_speed_mps: float = 0.003  # TODO(T-18): tune withdrawal speed
    retract_clearance_m: float = 0.005
    takeover_jump_m: float = 0.010


@dataclass(frozen=True)
class MotionSpec:
    """Translation ranges: main x, secondary z, tertiary y; ratios are dimensionless.

    Horizon and periods are seconds; displacement ranges are meters.
    Variation is the fractional magnitude of symmetric breath-to-breath changes.
    Cardiac amplitude is single-sided, while main motion is peak-to-peak.
    """

    TRAINABLE_IMAGING: ClassVar[tuple[str, ...]] = (
        "optimistic",
        "realistic",
        "em",
        "us_fast",
        "us_standard",
    )
    DEFAULT_EVAL_IMAGING: ClassVar[tuple[str, ...]] = ("optimistic", "realistic", "degraded")
    ALL_IMAGING: ClassVar[tuple[str, ...]] = (*TRAINABLE_IMAGING, "degraded", "us_3d")

    horizon_s: float = 90.0
    main_peak_to_peak_m: tuple[float, float] = (0.005, 0.020)
    secondary_ratio: tuple[float, float] = (0.20, 0.40)
    tertiary_ratio: tuple[float, float] = (0.10, 0.25)
    period_s: tuple[float, float] = (3.0, 6.0)
    variation: tuple[float, float] = (0.15, 0.25)
    waveform_exponents: tuple[int, ...] = (1, 2, 3)
    cardiac_amplitude_m: tuple[float, float] = (0.0005, 0.0010)
    cardiac_frequency_hz: tuple[float, float] = (1.0, 1.3)
    observation_noise_std_m: tuple[float, float] = (0.0003, 0.001)
    delay_steps: tuple[int, int] = (1, 3)
    frame_rate_hz: tuple[float, float] = (25.0, 25.0)
    cough_enabled: bool = False
    cough_step_m: float = 0.010
    cough_time_s: tuple[float, float] = (3.0, 8.0)

    @classmethod
    def imaging(cls, name: str, base: "MotionSpec | None" = None) -> "MotionSpec":
        """Apply imaging noise (m), delay (steps), and frame rate (Hz)."""
        profiles = {
            "optimistic": ((0.0003, 0.001), (1, 3), (25.0, 25.0)),
            "realistic": ((0.0005, 0.0015), (2, 5), (10.0, 25.0)),
            "degraded": ((0.0025, 0.0025), (10, 10), (6.0, 6.0)),
            "em": ((0.0002, 0.00045), (0, 1), (25.0, 25.0)),
            "us_fast": ((0.0007, 0.0011), (3, 4), (15.0, 25.0)),
            "us_standard": ((0.0004, 0.0007), (6, 10), (10.0, 20.0)),
            "us_3d": ((0.0016, 0.0029), (8, 12), (4.0, 8.0)),
        }
        if name not in profiles:
            raise ValueError(f"Unknown imaging profile: {name}")
        noise, delay, rate = profiles[name]
        return replace(
            base or cls(), observation_noise_std_m=noise, delay_steps=delay, frame_rate_hz=rate
        )

    @classmethod
    def validate_training_imaging(cls, name: str) -> None:
        """Reject unknown and evaluation-only profiles for training."""
        if name not in cls.ALL_IMAGING:
            raise ValueError(f"Unknown imaging profile: {name}")
        if name not in cls.TRAINABLE_IMAGING:
            raise ValueError(
                f"Imaging profile {name} is evaluation-only and cannot be used for training"
            )

    @classmethod
    def heldout(cls, name: str, base: "MotionSpec | None" = None) -> "MotionSpec":
        """Apply a held-out motion to the supplied profile or training defaults (SI units)."""
        changes = {
            "fast_breath": {"period_s": (2.5, 2.5)},
            "large": {"main_peak_to_peak_m": (0.025, 0.025)},
            "irregular": {"variation": (0.40, 0.40)},
            "cough": {"cough_enabled": True},
        }
        if name not in changes:
            raise ValueError(f"Unknown held-out motion: {name}")
        return replace(base or cls(), **changes[name])


@dataclass(frozen=True)
class RewardSpec:
    """Positive penalty weights and distance scales in meters, per plan section 7."""

    waypoint_weight: float = 1.0
    waypoint_scale_m: float = 0.01
    lateral_weight: float = 0.5
    lateral_scale_m: float = 0.001
    action_weight: float = 0.01
    action_change_weight: float = 0.05
    hold_inside_bonus: float = 1.0
    # Training-only coefficient, excluded from serialized runtime specs.
    gated_time_cost: ClassVar[float] = 0.05  # (tune) Reward units per step.
    termination_penalty: float = 1000.0  # (tune) Workspace exit; exceeds full-horizon cost.


@dataclass(frozen=True)
class WorkspaceSpec:
    """Safety box in rcm and shaft insertion limits, all in meters."""

    clamp_termination_steps: int = 10
    x_range_m: tuple[float, float] = (-0.06, 0.06)  # TODO(T-02): verify on dVRK
    y_range_m: tuple[float, float] = (-0.06, 0.06)  # TODO(T-02): verify on dVRK
    z_range_m: tuple[float, float] = (0.03, 0.20)  # TODO(T-02): verify on dVRK
    insertion_range_m: tuple[float, float] = (0.0, 0.24)  # TODO(T-02): verify on dVRK


@dataclass(frozen=True)
class PSMSpec:
    """Provisional spherical PSM calibration; radians and meters, base = R @ rcm + t."""

    rcm_to_base_rotation: tuple[tuple[float, ...], ...] = (  # TODO(T-12): verify on dVRK
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    rcm_to_base_translation_m: tuple[float, ...] = (0.0, 0.0, 0.0)  # TODO(T-12): verify on dVRK
    outer_yaw_limits_rad: tuple[float, float] = (-1.57, 1.57)  # TODO(T-12): verify on dVRK
    outer_pitch_limits_rad: tuple[float, float] = (-0.79, 0.79)  # TODO(T-12): verify on dVRK
    insertion_limits_m: tuple[float, float] = (0.0, 0.24)  # TODO(T-12): verify on dVRK
    tool_tip_offset_m: float = 0.0  # TODO(T-12): verify on dVRK
    drive_stiffness: float = 1e4  # TODO(T-12): verify on dVRK
    drive_damping: float = 1e2  # TODO(T-12): verify on dVRK


@dataclass(frozen=True)
class PSMCheckSpec:
    """Tip error in meters, settling time in seconds, and samples per joint axis."""

    max_error_m: float = 0.002  # (tune)
    grid_points_per_axis: int = 3  # (tune)
    settle_s: float = 2.0  # (tune)


@dataclass(frozen=True)
class IncisionSpec:
    """Normalized canvas bounds (left, top, right, bottom) and stroke settings in meters."""

    canvas_rect: tuple[float, float, float, float] = (0.2, 0.2, 0.8, 0.8)  # (tune)
    guide_radius_m: float = 0.005  # (tune)
    max_point_jump_m: float = 0.008  # (tune)
    smoothing_window: int = 3  # (tune)
    resample_spacing_m: float = 0.001  # (tune)
    min_length_m: float = 0.005  # (tune)
    max_entry_distance_m: float = 0.003  # (tune)


@dataclass(frozen=True)
class ProcedureSpec:
    """Handover distance in meters and clutch gain in meters per image unit."""

    arm_distance_m: float = 0.020
    # TODO(T-24): Tune the image XYZ gain and verify axis signs with webcam trials.
    approach_scale: float = 0.10  # (tune)
    feedback_timeout_s: float = 0.2  # (tune)


@dataclass(frozen=True)
class VideoSpec:
    """Comparison recording count, display settings and playback rate."""

    episodes_to_record: int = 1
    fps: float = 1 / ControlSpec().dt
    figsize: tuple[float, float] = (12, 9)
    dpi: int = 100
    controller_colors: tuple[str, ...] = ("#0072b2", "#d55e00", "#009e73", "#8e479b")
    playback_speed: float = 1.0
    record_num_envs: int = 1  # (tune)
    record_imaging: str = "us_fast"
    record_condition: str = "train"
    record_seed: int = 0
    record_slots: tuple[int, ...] = (0,)
    record_frame_size: tuple[int, int] = (1280, 720)  # Width, height in pixels (tune).
    tissue_color_rgb: tuple[float, float, float] = (0.6, 0.3, 0.3)  # (tune)
    lesion_color_rgb: tuple[float, float, float] = (1.0, 0.8, 0.0)  # (tune)
    tissue_edge_width_m: float = 0.001  # (tune)
    key_light_intensity: float = 1000.0  # (tune)
    # Source elevation above the horizontal and azimuth about world +z (tune).
    key_light_angles_rad: tuple[float, float] = (0.6, 0.8)
    dome_light_intensity: float = 100.0  # (tune)
    # World-frame offsets from the tissue top-surface center (tune).
    camera_eye_offset_world_m: tuple[float, float, float] | None = (0.12, 0.12, 0.10)
    camera_target_offset_world_m: tuple[float, float, float] = (0.0, 0.0, -0.012)

    grid_num_envs: int = 16  # (tune)
    grid_env_spacing_m: float = 1.0  # (tune)
    # World-frame offsets from the mean tissue top-surface center (tune).
    grid_camera_eye_offset_world_m: tuple[float, float, float] = (3.8, 3.8, 2.4)
    grid_camera_target_offset_world_m: tuple[float, float, float] = (0.0, 0.0, 0.25)


@dataclass(frozen=True)
class TaskSpec:
    control: ControlSpec = field(default_factory=ControlSpec)
    phase: PhaseSpec = field(default_factory=PhaseSpec)
    motion: MotionSpec = field(default_factory=MotionSpec)
    reward: RewardSpec = field(default_factory=RewardSpec)
    workspace: WorkspaceSpec = field(default_factory=WorkspaceSpec)
    encoder: EncoderSpec = field(default_factory=EncoderSpec)
    # Export validation only, excluded from the serialized spec and its hash.
    # Maximum absolute difference between normalized actions (dimensionless).
    onnx_action_atol: ClassVar[float] = 1e-4  # (tune)

    @classmethod
    def default(cls) -> "TaskSpec":
        """Return the plan defaults, using meters, seconds and the rcm frame."""
        return cls()


def spec_hash(spec: TaskSpec, encoder_kind: str | None = None) -> str:
    """SHA256 of UTF-8 JSON of asdict(spec), sorted keys, compact separators.

    JSON arrays represent tuples; all SI-valued fields participate in the hash.
    Include new architecture fields for TCN/CfC exports and preserve legacy hashes.
    """
    data = asdict(spec)
    if encoder_kind not in ("tcn", "cfc"):
        for name in ("tcn_channels", "tcn_kernel_size", "tcn_dilations", "cfc_hidden_size"):
            del data["encoder"][name]
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class BaselineTuningSpec:
    """Modest CPU tuning grid; gains use meters and seconds, noise is variance."""

    kp: tuple[float, ...] = (12.0, 24.0)
    kd: tuple[float, ...] = (0.0, 0.1)
    ki: float = 0.0
    integral_limit_m_s: float = 0.01
    process_noise: tuple[float, ...] = (0.0001, 0.001, 0.01, 0.1)
    speed_threshold_mps: tuple[float, ...] = (0.004, 0.008)
    displacement_band_m: tuple[float, ...] = (0.003, 0.006)
    failure_penalty_mm: float = 10.0
    episodes: int = 32
    num_envs: int = 32
    seed: int = 0


@dataclass(frozen=True)
class HandSpec:
    """Gesture thresholds in hand sizes or normalized image units, and durations in seconds."""

    pinch_distance: float = 0.25  # (tune)
    extension_distance: float = 0.20  # (tune)
    thumb_up_distance: float = 0.35  # (tune)
    confirm_hold_s: float = 1.0  # (tune)
    clear_hold_s: float = 1.0  # (tune)
    start_hold_s: float = 1.0  # (tune)
    abort_hold_s: float = 0.5  # (tune)
    lost_timeout_s: float = 0.3  # (tune)
    jump_distance_image: float = 0.10  # (tune)
    smoothing_factor: float = 0.4  # (tune)


@dataclass(frozen=True)
class RandomizationSpec:
    """Reset sampling ranges in meters, along the rcm/tissue axes."""

    start_radius_m: float = ProcedureSpec().arm_distance_m  # (tune)
    tissue_offset_xy_m: float = 0.030  # (tune)
    lesion_margin_m: float = 0.008  # (tune)
    lesion_depth_m: tuple[float, float] = (0.012, 0.035)  # (tune)
    lesion_diameter_m: tuple[float, float] = (0.005, 0.008)  # (tune)


@dataclass(frozen=True)
class LiverSpec:
    """Offline liver reset table settings in meters and radians."""

    stl_unit_m: float = 0.001  # (tune)
    # TODO(T-49): Confirm the liver-frame up axis on the T-50 preview.
    up_axis_liver: tuple[float, float, float] = (0.0, 0.0, 1.0)  # (tune)
    max_surface_tilt_rad: float = 0.35  # (tune)
    patch_radius_m: float = 0.030  # (tune)
    lesions_per_entry: int = 8  # (tune)
    table_seed: int = 0  # (tune)
    entry_candidates: int = 256  # (tune)
    lesion_attempts: int = 24  # (tune)


@dataclass(frozen=True)
class SessionBSpec:
    """Cloud PPO smoke run settings."""

    throughput_num_envs: int = 32  # (tune)
    throughput_duration_s: float = 180.0  # (tune)


@dataclass(frozen=True)
class SessionCDSpec:
    """Isaac job matrix and run budgets in transitions, episodes and seconds."""

    combos: tuple[str, ...] = ("ppo_mlp", "ppo_tcn", "ppo_tcn_kf")
    imaging: tuple[str, ...] = ("us_fast",)
    seeds: tuple[int, ...] = (0, 1, 2)
    evaluation_profiles: tuple[str, ...] = ("em", "us_fast", "us_standard", "us_3d")
    num_envs: int = 32  # (tune)
    steps_scale: float = 1.0  # (tune)
    evaluation_episodes: int = 100
    probe_duration_s: float = 120.0
    smoke_rollouts: int = 1  # (tune)
    smoke_episodes: int = 1  # (tune)


@dataclass(frozen=True)
class SessionRandSpec(SessionCDSpec):
    """Isaac job matrix for randomized training and matched evaluation."""

    combos: tuple[str, ...] = ("ppo_tcn_rand",)
    imaging: tuple[str, ...] = ("us_fast", "em")


@dataclass(frozen=True)
class SessionLiverSpec(SessionCDSpec):
    """Isaac job matrix for liver-sampled training."""

    combos: tuple[str, ...] = ("ppo_tcn_liver",)
    imaging: tuple[str, ...] = ("us_fast", "em")


@dataclass(frozen=True)
class PortPlacementSpec:
    """Lateral tissue offsets in rcm (m) and per-lesion experiment settings."""

    offsets_m: tuple[float, ...] = (0.0, -0.030, -0.015, 0.015, 0.030)  # (tune)
    episodes: int = 32  # (tune)
    motion_trials: int = 64  # (tune)
    success_margin: float = 0.05  # (tune) Absolute success rate difference.
    seed: int = 0


@dataclass(frozen=True)
class ImagingMapSpec:
    """Fixed imaging sweep settings in meters, control steps and hertz."""

    noise_std_m: tuple[float, ...] = (0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025)  # (tune)
    delay_steps: tuple[int, ...] = (0, 1, 2, 3, 5, 7, 10)  # (tune)
    frame_rate_hz: float = 25.0  # (tune)
    episodes: int = 100  # (tune)
    num_envs: int = 32  # (tune)
    seed: int = 0  # (tune)
    target_success: float = 0.5  # (tune)


@dataclass(frozen=True)
class SceneSpec:
    """RViz appearance and STL placement in the tissue frame.

    Mesh angles use extrinsic X, then Y, then Z rotations in radians. Entry offset
    is measured from the rotated bounding-box center along tissue x and y in meters.
    """

    true_rgba: tuple[float, ...] = (0.9, 0.25, 0.2, 0.35)  # (tune)
    estimated_rgba: tuple[float, ...] = (0.2, 0.65, 1.0, 0.35)  # (tune)
    guide_rgba: tuple[float, ...] = (0.4, 1.0, 0.5, 1.0)  # (tune)
    line_width_m: float = 0.001  # (tune)
    circle_segments: int = 40  # (tune)
    mesh_rotation_xyz_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (tune)
    mesh_entry_offset_m: tuple[float, float] = (0.0, 0.0)  # (tune)
    ray_margin_m: float = 0.001  # (tune)
    ray_parallel_tol_m2: float = 1e-14  # (tune)
    seed: int = 0  # (tune)
    udp_port: int = 5005  # (tune)
    hand_queue_depth: int = 64  # (tune)
