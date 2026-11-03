import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def slugify(text):
    out = []
    for c in text.lower():
        out.append(c if c.isalnum() else "_")
    return "_".join(part for part in "".join(out).split("_") if part)


def resolve_path(path_string):
    p = Path(path_string)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


# =============================================================================
# Bootstrap parser.
#
# Normal invocation = supervisor.
# --worker-policy-index = one fresh Isaac process for exactly one policy.
# =============================================================================

bootstrap_parser = argparse.ArgumentParser(add_help=False)
bootstrap_parser.add_argument(
    "--config",
    type=str,
    default="configs/benchmarks/aggressiveness_benchmark.json",
)
bootstrap_parser.add_argument(
    "--device",
    type=str,
    default="cuda:0",
)
bootstrap_parser.add_argument(
    "--worker-policy-index",
    type=int,
    default=None,
)
bootstrap_parser.add_argument(
    "--skip-runs",
    action="store_true",
)

bootstrap_args, _ = bootstrap_parser.parse_known_args()


# =============================================================================
# SUPERVISOR MODE
# =============================================================================

if bootstrap_args.worker_policy_index is None:
    import numpy as np
    import matplotlib.pyplot as plt

    config_path = resolve_path(bootstrap_args.config)
    cfg = json.loads(config_path.read_text())

    output_root = resolve_path(cfg["output_dir"])
    output_root.mkdir(parents=True, exist_ok=True)

    policies = cfg["policies"]

    if not bootstrap_args.skip_runs:
        for i, policy in enumerate(policies):
            print()
            print("=" * 110)
            print(f"POLICY {i + 1}/{len(policies)}")
            print(policy["label"])
            print("=" * 110)

            cmd = [
                sys.executable,
                "-m",
                "rl.eval_identified_actuator_diagnostic",
                "--config",
                str(config_path),
                "--worker-policy-index",
                str(i),
                "--device",
                bootstrap_args.device,
            ]

            print("Launching:")
            print(" ".join(cmd))
            print()

            subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                check=True,
            )

    # -------------------------------------------------------------------------
    # Load per-policy results.
    # -------------------------------------------------------------------------

    rows = []
    traces = []

    for i, policy in enumerate(policies):
        policy_dir = (
            output_root
            / f"{i:02d}_{slugify(policy['label'])}"
        )

        metrics_path = policy_dir / "metrics.json"
        trace_path = policy_dir / "trace.npz"

        if not metrics_path.is_file():
            raise FileNotFoundError(metrics_path)

        if not trace_path.is_file():
            raise FileNotFoundError(trace_path)

        row = json.loads(metrics_path.read_text())
        rows.append(row)

        trace = np.load(trace_path)

        traces.append(
            {
                "label": policy["label"],
                "t": trace["t"],
                "distance_xy": trace["distance_xy"],
                "speed_xy": trace["speed_xy"],
                "tilt_deg": trace["tilt_deg"],
            }
        )

    # -------------------------------------------------------------------------
    # Progression relative to first deployed policy.
    # -------------------------------------------------------------------------

    reference = rows[0]

    progression_keys = [
        "t_rel_75_s",
        "t_rel_50_s",
        "t_rel_25_s",
        "peak_xy_speed_mps",
        "mean_xy_accel_first_0p3s_mps2",
    ]

    for row in rows:
        for key in progression_keys:
            a = row.get(key, float("nan"))
            b = reference.get(key, float("nan"))

            try:
                valid = (
                    np.isfinite(float(a))
                    and np.isfinite(float(b))
                    and abs(float(b)) > 1.0e-12
                )
            except (TypeError, ValueError):
                valid = False

            row[f"{key}_over_first_policy"] = (
                float(a) / float(b)
                if valid
                else float("nan")
            )

    # -------------------------------------------------------------------------
    # CSV.
    # -------------------------------------------------------------------------

    csv_path = output_root / "sim_policy_metrics.csv"

    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    # -------------------------------------------------------------------------
    # Distance plot.
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    for trace in traces:
        ax.plot(
            trace["t"],
            trace["distance_xy"],
            linewidth=2,
            label=trace["label"],
        )

    ax.set_xlabel("Time from goal step (s)")
    ax.set_ylabel("EE XY distance to goal (m)")
    ax.set_title("IsaacLab deployed-policy aggressiveness")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_root / "distance_to_goal.png",
        dpi=300,
    )
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Speed plot.
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    for trace in traces:
        ax.plot(
            trace["t"],
            trace["speed_xy"],
            linewidth=2,
            label=trace["label"],
        )

    ax.set_xlabel("Time from goal step (s)")
    ax.set_ylabel("EE XY speed (m/s)")
    ax.set_title("IsaacLab deployed-policy XY speed")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_root / "xy_speed.png",
        dpi=300,
    )
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Tilt plot.
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    for trace in traces:
        ax.plot(
            trace["t"],
            trace["tilt_deg"],
            linewidth=2,
            label=trace["label"],
        )

    ax.set_xlabel("Time from goal step (s)")
    ax.set_ylabel("Vehicle tilt (deg)")
    ax.set_title("IsaacLab deployed-policy tilt")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        output_root / "tilt.png",
        dpi=300,
    )
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Console summary.
    # -------------------------------------------------------------------------

    print()
    print("=" * 120)
    print("ISAACLAB AGGRESSIVENESS SUMMARY")
    print("=" * 120)

    for row in rows:
        print()
        print(row["label"])

        print(
            f"  body-rate scales          : "
            f"XY={row['body_rate_scale_xy']:.2f}, "
            f"yaw={row['body_rate_scale_z']:.2f} rad/s"
        )

        print(
            f"  initial XY distance       : "
            f"{row['initial_distance_m']:.4f} m"
        )

        print(
            f"  t75                       : "
            f"{row['t_rel_75_s']:.4f} s"
        )

        print(
            f"  t50                       : "
            f"{row['t_rel_50_s']:.4f} s"
        )

        print(
            f"  t25                       : "
            f"{row['t_rel_25_s']:.4f} s"
        )

        print(
            f"  peak XY speed             : "
            f"{row['peak_xy_speed_mps']:.4f} m/s"
        )

        print(
            f"  mean accel first 0.3 s    : "
            f"{row['mean_xy_accel_first_0p3s_mps2']:.4f} m/s^2"
        )

        print(
            f"  peak tilt                 : "
            f"{row['peak_tilt_deg']:.2f} deg"
        )

        print(
            f"  peak |roll/pitch action|  : "
            f"{row['peak_xy_rate_action_abs']:.3f}"
        )

        print(
            f"  roll/pitch saturation     : "
            f"{100.0 * row['xy_rate_saturation_fraction']:.1f}%"
        )

        print(
            f"  peak commanded XY rate    : "
            f"{row['peak_commanded_xy_rate_radps']:.3f} rad/s"
        )

        print(
            f"  settle 10 cm              : "
            f"{row['settle_0p10m_s']}"
        )

        print(
            f"  settle 5 cm               : "
            f"{row['settle_0p05m_s']}"
        )

        print(
            f"  terminated early          : "
            f"{row['terminated_early']}"
        )

    print()
    print("[OK] CSV    :", csv_path)
    print("[OK] Output :", output_root)

    sys.exit(0)


# =============================================================================
# WORKER MODE — Isaac is imported ONLY here.
# =============================================================================

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(
    description="Single-policy IsaacLab aggressiveness worker."
)

parser.add_argument(
    "--config",
    type=str,
    required=True,
)

parser.add_argument(
    "--worker-policy-index",
    type=int,
    required=True,
)

AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()

args_cli.headless = True
args_cli.enable_cameras = False

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import yaml
import gymnasium as gym
import numpy as np
import torch

import envs

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
)

from isaaclab_tasks.utils.hydra import (
    hydra_task_config,
)

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
)


CONFIG_PATH = resolve_path(args_cli.config)
CONFIG = json.loads(CONFIG_PATH.read_text())

POLICY_INDEX = int(args_cli.worker_policy_index)
POLICY = CONFIG["policies"][POLICY_INDEX]

TASK = CONFIG["task"]
LABEL = POLICY["label"]
RUN_NAME = POLICY["run"]
CHECKPOINT_NAME = POLICY["checkpoint"]

RUN_DIR = (
    REPO_ROOT
    / "logs"
    / "rsl_rl"
    / "B1_EE"
    / RUN_NAME
)

CHECKPOINT_PATH = RUN_DIR / CHECKPOINT_NAME
ENV_YAML_PATH = RUN_DIR / "params" / "env.yaml"
AGENT_YAML_PATH = RUN_DIR / "params" / "agent.yaml"

OUTPUT_ROOT = resolve_path(CONFIG["output_dir"])

OUTPUT_DIR = (
    OUTPUT_ROOT
    / f"{POLICY_INDEX:02d}_{slugify(LABEL)}"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def load_yaml(path):
    with path.open() as f:
        return yaml.load(
            f,
            Loader=yaml.UnsafeLoader,
        )


def set_cfg_value(cfg, key, value):
    if hasattr(cfg, key):
        setattr(cfg, key, value)
        return True

    return False


def zero_like_cfg_value(value):
    if isinstance(value, tuple):
        return tuple(0.0 for _ in value)

    if isinstance(value, list):
        return [0.0 for _ in value]

    if isinstance(value, (int, float)):
        return type(value)(0)

    return value


def first_crossing_time(t, distance, threshold):
    if len(t) == 0:
        return math.nan

    if distance[0] <= threshold:
        return float(t[0])

    for i in range(1, len(t)):
        if (
            distance[i] <= threshold
            and distance[i - 1] > threshold
        ):
            d_prev = float(distance[i - 1])
            d_now = float(distance[i])

            t_prev = float(t[i - 1])
            t_now = float(t[i])

            denom = d_prev - d_now

            if abs(denom) < 1.0e-12:
                return t_now

            alpha = (
                d_prev - threshold
            ) / denom

            return (
                t_prev
                + alpha
                * (t_now - t_prev)
            )

    return math.nan


def settling_time(
    t,
    distance,
    threshold,
    dwell,
):
    for i in range(len(t)):
        if distance[i] > threshold:
            continue

        end_t = t[i] + dwell

        j = np.searchsorted(
            t,
            end_t,
            side="right",
        )

        if j <= i:
            continue

        if t[j - 1] < end_t - 0.01:
            continue

        if np.all(
            distance[i:j] <= threshold
        ):
            return float(t[i])

    return math.nan


def quat_tilt_deg(q):
    q = (
        q.detach()
        .cpu()
        .numpy()
    )

    w, x, y, z = [
        float(v)
        for v in q
    ]

    # cos(tilt) = body-z dot world-z = R[2,2]
    rzz = (
        1.0
        - 2.0
        * (
            x * x
            + y * y
        )
    )

    rzz = np.clip(
        rzz,
        -1.0,
        1.0,
    )

    return float(
        np.degrees(
            np.arccos(rzz)
        )
    )


@hydra_task_config(
    TASK,
    "rsl_rl_cfg_entry_point",
)
def worker_main(
    env_cfg:
        ManagerBasedRLEnvCfg
        | DirectRLEnvCfg,
    agent_cfg,
):
    for required in [
        CHECKPOINT_PATH,
        ENV_YAML_PATH,
        AGENT_YAML_PATH,
    ]:
        if not required.is_file():
            raise FileNotFoundError(required)

    saved_env = load_yaml(
        ENV_YAML_PATH
    )

    saved_agent = load_yaml(
        AGENT_YAML_PATH
    )

    print()
    print("=" * 110)
    print("ISAACLAB POLICY AGGRESSIVENESS WORKER")
    print("=" * 110)
    print("Label      :", LABEL)
    print("Run        :", RUN_NAME)
    print("Checkpoint :", CHECKPOINT_NAME)
    print("Output     :", OUTPUT_DIR)
    print("=" * 110)

    # -------------------------------------------------------------------------
    # Deterministic one-environment setup.
    # -------------------------------------------------------------------------

    env_cfg.scene.num_envs = 1
    env_cfg.seed = int(
        CONFIG.get("seed", 0)
    )

    env_cfg.eval_mode = True

    if hasattr(env_cfg, "visual_dr_enabled"):
        env_cfg.visual_dr_enabled = False

    if hasattr(env_cfg, "debug_vis"):
        env_cfg.debug_vis = False

    if hasattr(env_cfg, "enable_onboard_camera"):
        env_cfg.enable_onboard_camera = False

    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    agent_cfg.device = env_cfg.sim.device

    # -------------------------------------------------------------------------
    # Restore policy-specific action/observation contract.
    # -------------------------------------------------------------------------

    policy_contract_keys = [
        "policy_rate_hz",
        "sim_rate_hz",
        "decimation",
        "control_mode",
        "body_rate_scale_xy",
        "body_rate_scale_z",
        "use_previous_actions",
        "action_history_length",
        "use_full_ori_matrix",
        "use_grav_vector",
        "observation_space",
        "num_observations",
        "task_body",
        "goal_body",
        "reward_task_body",
        "reward_goal_body",
        "trajectory_horizon",
    ]

    print()
    print("POLICY CONTRACT")
    print("-" * 110)

    for key in policy_contract_keys:
        if key not in saved_env:
            continue

        value = saved_env[key]

        if set_cfg_value(
            env_cfg,
            key,
            value,
        ):
            print(
                f"{key:34s} = {value}"
            )

    # Timing consistency.
    if (
        hasattr(env_cfg, "sim_rate_hz")
        and hasattr(env_cfg, "policy_rate_hz")
    ):
        env_cfg.sim.dt = (
            1.0
            / float(env_cfg.sim_rate_hz)
        )

        env_cfg.decimation = int(
            round(
                float(env_cfg.sim_rate_hz)
                / float(env_cfg.policy_rate_hz)
            )
        )

        if hasattr(
            env_cfg.sim,
            "render_interval",
        ):
            env_cfg.sim.render_interval = (
                env_cfg.decimation
            )

    # -------------------------------------------------------------------------
    # Common nominal plant for every policy.
    # -------------------------------------------------------------------------

    benchmark_plant = CONFIG[
        "benchmark_plant"
    ]

    print()
    print("COMMON BENCHMARK PLANT")
    print("-" * 110)

    for key, value in (
        benchmark_plant.items()
    ):
        if set_cfg_value(
            env_cfg,
            key,
            value,
        ):
            print(
                f"{key:34s} = {value}"
            )

    # Domain randomization OFF.
    if hasattr(env_cfg, "dr_dict"):
        env_cfg.dr_dict = {
            key: 0.0
            for key in env_cfg.dr_dict
        }

    # Initial-state noise OFF wherever supported.
    for key in [
        "init_pos_ranges",
        "init_lin_vel_ranges",
        "init_yaw_ranges",
        "init_ang_vel_ranges",
    ]:
        if hasattr(env_cfg, key):
            current = getattr(
                env_cfg,
                key,
            )

            setattr(
                env_cfg,
                key,
                zero_like_cfg_value(
                    current
                ),
            )

    if hasattr(
        env_cfg,
        "random_shift_trajectory",
    ):
        env_cfg.random_shift_trajectory = False

    pre_hover_s = float(
        CONFIG["pre_hover_s"]
    )

    duration_s = float(
        CONFIG["duration_s"]
    )

    dwell_s = float(
        CONFIG["settling_dwell_s"]
    )

    env_cfg.episode_length_s = (
        pre_hover_s
        + duration_s
        + 2.0
    )

    # -------------------------------------------------------------------------
    # Restore actor architecture from saved run.
    # -------------------------------------------------------------------------

    agent_cfg_dict = (
        agent_cfg.to_dict()
    )

    saved_policy_cfg = (
        saved_agent.get(
            "policy",
            {},
        )
    )

    if "policy" in agent_cfg_dict:
        for key in [
            "class_name",
            "actor_hidden_dims",
            "critic_hidden_dims",
            "activation",
        ]:
            if key in saved_policy_cfg:
                agent_cfg_dict[
                    "policy"
                ][key] = (
                    saved_policy_cfg[key]
                )

    if (
        "empirical_normalization"
        in saved_agent
    ):
        agent_cfg_dict[
            "empirical_normalization"
        ] = saved_agent[
            "empirical_normalization"
        ]

    # -------------------------------------------------------------------------
    # Environment + policy.
    # -------------------------------------------------------------------------

    envs_gym = gym.make(
        TASK,
        cfg=env_cfg,
        render_mode=None,
    )

    envs = RslRlVecEnvWrapper(
        envs_gym
    )

    runner = OnPolicyRunner(
        envs,
        agent_cfg_dict,
        log_dir=None,
        device=agent_cfg.device,
    )

    print()
    print(
        "[INFO] Loading checkpoint:",
        CHECKPOINT_PATH,
    )

    runner.load(
        str(CHECKPOINT_PATH)
    )

    agent = (
        runner.get_inference_policy(
            device=envs.unwrapped.device
        )
    )

    env = envs.unwrapped
    device = env.device

    obs, extras = (
        envs.get_observations()
    )

    obs_dict = extras.get(
        "observations",
        env._get_observations(),
    )

    # -------------------------------------------------------------------------
    # Benchmark-only physical action latency.
    #
    # quadrotor_env.py writes the newest action to queue[-1]. Therefore:
    #
    #   queue[-1] = 0-step delay
    #   queue[-2] = 1-step delay
    #   ...
    #   queue[0]  = maximum delay
    #
    # The environment's historical control_latency_steps variable is used
    # directly as a queue index, so cfg=12 with a 13-element queue actually
    # selects the newest action. Here we explicitly convert the desired
    # PHYSICAL delay into the corresponding queue index.
    # -------------------------------------------------------------------------

    benchmark_delay_steps = int(
        CONFIG.get(
            "benchmark_control_delay_steps",
            0,
        )
    )

    queue_length = int(
        env._action_queue.shape[0]
    )

    max_delay_steps = (
        queue_length - 1
    )

    if not (
        0
        <= benchmark_delay_steps
        <= max_delay_steps
    ):
        raise ValueError(
            "Requested benchmark delay is incompatible with "
            f"action queue: requested={benchmark_delay_steps}, "
            f"maximum={max_delay_steps}, "
            f"queue_length={queue_length}"
        )

    benchmark_delay_queue_index = (
        max_delay_steps
        - benchmark_delay_steps
    )

    env._control_latency_steps[:] = (
        benchmark_delay_queue_index
    )

    # Diagnostic only: replace this environment instance's
    # actuator/wrench backend. Production quadrotor_env.py
    # and the normal aggressiveness evaluator remain untouched.
    from rl.identified_actuator_diagnostic_backend import (
        install_identified_actuator_diagnostic_backend,
    )

    install_identified_actuator_diagnostic_backend(
        env
    )

    benchmark_delay_s = (
        benchmark_delay_steps
        / float(env_cfg.policy_rate_hz)
    )

    print()
    print("=" * 110)
    print("BENCHMARK ACTION LATENCY")
    print("=" * 110)
    print(
        "Physical delay steps :",
        benchmark_delay_steps,
    )
    print(
        "Policy rate          :",
        env_cfg.policy_rate_hz,
        "Hz",
    )
    print(
        "Physical delay       :",
        f"{1000.0 * benchmark_delay_s:.3f} ms",
    )
    print(
        "Action queue length  :",
        queue_length,
    )
    print(
        "Selected queue index :",
        benchmark_delay_queue_index,
    )
    print("=" * 110)

    # -------------------------------------------------------------------------
    # Hold whatever EE state the deterministic reset produced.
    #
    # This gives every policy time to reach a steady pre-command condition.
    # -------------------------------------------------------------------------

    (
        initial_ee_pos,
        initial_ee_ori,
        _,
        _,
    ) = env.get_frame_state_from_task(
        env.cfg.task_body
    )

    fixed_goal_pos = (
        initial_ee_pos
        .detach()
        .clone()
    )

    fixed_goal_ori = (
        initial_ee_ori
        .detach()
        .clone()
    )

    original_update_goal_state = (
        env.update_goal_state
    )

    def benchmark_update_goal_state():
        original_update_goal_state()

        env._desired_pos_w[:] = (
            fixed_goal_pos
        )

        env._desired_ori_w[:] = (
            fixed_goal_ori
        )

        if hasattr(
            env,
            "_desired_pos_traj_w",
        ):
            env._desired_pos_traj_w[:] = (
                fixed_goal_pos.unsqueeze(1)
            )

        if hasattr(
            env,
            "_desired_ori_traj_w",
        ):
            env._desired_ori_traj_w[:] = (
                fixed_goal_ori.unsqueeze(1)
            )

    env.update_goal_state = (
        benchmark_update_goal_state
    )

    env.update_goal_state()
    obs_dict = env._get_observations()

    policy_rate_hz = float(
        env_cfg.policy_rate_hz
    )

    dt = (
        1.0
        / policy_rate_hz
    )

    pre_hover_steps = int(
        round(
            pre_hover_s
            * policy_rate_hz
        )
    )

    print()
    print("=" * 110)
    print("PRE-HOVER")
    print("=" * 110)
    print(
        f"{pre_hover_s:.3f} s "
        f"({pre_hover_steps} policy steps)"
    )

    with torch.no_grad():
        for step in range(
            pre_hover_steps
        ):
            actions = agent(
                obs_dict["policy"]
            )

            (
                _,
                _,
                dones,
                extras,
            ) = envs.step(
                actions
            )

            if bool(
                dones.any().item()
            ):
                raise RuntimeError(
                    "Policy terminated during "
                    f"pre-hover at step {step}."
                )

            obs_dict = extras.get(
                "observations",
                env._get_observations(),
            )

    # -------------------------------------------------------------------------
    # Position step from the ACTUAL state after pre-hover.
    #
    # No yaw step is introduced. Orientation target is reset to the current
    # pre-step EE orientation.
    # -------------------------------------------------------------------------

    (
        ee_start,
        ee_start_ori,
        _,
        _,
    ) = env.get_frame_state_from_task(
        env.cfg.task_body
    )

    distance_m = float(
        CONFIG[
            "horizontal_distance_m"
        ]
    )

    angle_rad = math.radians(
        float(
            CONFIG[
                "horizontal_angle_deg"
            ]
        )
    )

    dz = float(
        CONFIG[
            "vertical_offset_m"
        ]
    )

    goal_offset = torch.tensor(
        [
            [
                distance_m
                * math.cos(angle_rad),

                distance_m
                * math.sin(angle_rad),

                dz,
            ]
        ],
        dtype=ee_start.dtype,
        device=device,
    )

    fixed_goal_pos.copy_(
        ee_start
        + goal_offset
    )

    fixed_goal_ori.copy_(
        ee_start_ori
    )

    env.update_goal_state()
    obs_dict = env._get_observations()

    initial_xy_distance = float(
        torch.linalg.norm(
            ee_start[0, :2]
            - fixed_goal_pos[0, :2]
        ).item()
    )

    print()
    print("=" * 110)
    print("MEASUREMENT")
    print("=" * 110)

    print(
        "Initial EE:",
        ee_start[0]
        .detach()
        .cpu()
        .numpy(),
    )

    print(
        "Goal EE   :",
        fixed_goal_pos[0]
        .detach()
        .cpu()
        .numpy(),
    )

    print(
        f"XY distance: "
        f"{initial_xy_distance:.6f} m"
    )

    print(
        "Rate scales: "
        f"XY={env_cfg.body_rate_scale_xy}, "
        f"yaw={env_cfg.body_rate_scale_z}"
    )

    print("=" * 110)

    measurement_steps = int(
        round(
            duration_s
            * policy_rate_hz
        )
    )

    times = []
    positions = []
    velocities = []
    distance_xy_log = []
    speed_xy_log = []
    tilt_log = []
    body_rate_log = []
    action_log = []

    terminated_early = False
    termination_step = None

    with torch.no_grad():
        for step in range(
            measurement_steps
        ):
            t_now = (
                step * dt
            )

            (
                ee_pos,
                _,
                ee_vel,
                _,
            ) = env.get_frame_state_from_task(
                env.cfg.task_body
            )

            root_quat = (
                env._robot.data.root_quat_w[
                    0
                ]
            )

            root_ang_vel_b = (
                env._robot.data.root_ang_vel_b[
                    0
                ]
            )

            distance_xy = (
                torch.linalg.norm(
                    ee_pos[0, :2]
                    - fixed_goal_pos[
                        0, :2
                    ]
                )
            )

            speed_xy = (
                torch.linalg.norm(
                    ee_vel[0, :2]
                )
            )

            actions = agent(
                obs_dict["policy"]
            )

            times.append(
                t_now
            )

            positions.append(
                ee_pos[0]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )

            velocities.append(
                ee_vel[0]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )

            distance_xy_log.append(
                float(
                    distance_xy.item()
                )
            )

            speed_xy_log.append(
                float(
                    speed_xy.item()
                )
            )

            tilt_log.append(
                quat_tilt_deg(
                    root_quat
                )
            )

            body_rate_log.append(
                root_ang_vel_b
                .detach()
                .cpu()
                .numpy()
                .copy()
            )

            action_log.append(
                actions[0]
                .detach()
                .cpu()
                .numpy()
                .copy()
            )

            (
                _,
                _,
                dones,
                extras,
            ) = envs.step(
                actions
            )

            obs_dict = extras.get(
                "observations",
                env._get_observations(),
            )

            if bool(
                dones.any().item()
            ):
                terminated_early = True
                termination_step = step
                break

    # -------------------------------------------------------------------------
    # Metrics.
    # -------------------------------------------------------------------------

    t = np.asarray(
        times,
        dtype=np.float64,
    )

    positions = np.asarray(
        positions,
        dtype=np.float64,
    )

    velocities = np.asarray(
        velocities,
        dtype=np.float64,
    )

    distance_xy = np.asarray(
        distance_xy_log,
        dtype=np.float64,
    )

    speed_xy = np.asarray(
        speed_xy_log,
        dtype=np.float64,
    )

    tilt_deg = np.asarray(
        tilt_log,
        dtype=np.float64,
    )

    body_rate_radps = np.asarray(
        body_rate_log,
        dtype=np.float64,
    )

    actions_raw = np.asarray(
        action_log,
        dtype=np.float64,
    )

    if len(t) < 2:
        raise RuntimeError(
            "Benchmark produced fewer "
            "than two measurement samples."
        )

    d0 = float(
        distance_xy[0]
    )

    acceleration_xy = np.gradient(
        speed_xy,
        dt,
    )

    first_03 = (
        t <= 0.30
    )

    peak_speed_idx = int(
        np.argmax(
            speed_xy
        )
    )

    peak_tilt_idx = int(
        np.argmax(
            tilt_deg
        )
    )

    omega_xy = np.linalg.norm(
        body_rate_radps[:, :2],
        axis=1,
    )

    first_05 = (
        t <= 0.50
    )

    peak_omega_xy_idx = int(
        np.argmax(
            omega_xy
        )
    )

    peak_omega_xy_03_idx = np.flatnonzero(
        first_03
    )[
        int(
            np.argmax(
                omega_xy[first_03]
            )
        )
    ]

    peak_omega_xy_05_idx = np.flatnonzero(
        first_05
    )[
        int(
            np.argmax(
                omega_xy[first_05]
            )
        )
    ]

    raw_xy_rate_action_abs = np.max(
        np.abs(
            actions_raw[:, 1:3]
        ),
        axis=1,
    )

    actions_applied = np.clip(
        actions_raw,
        -1.0,
        1.0,
    )

    applied_xy_rate_action_abs = np.max(
        np.abs(
            actions_applied[:, 1:3]
        ),
        axis=1,
    )

    peak_raw_xy_rate_action_abs = float(
        np.max(
            raw_xy_rate_action_abs
        )
    )

    peak_xy_rate_action_abs = float(
        np.max(
            applied_xy_rate_action_abs
        )
    )

    xy_rate_saturation_fraction = float(
        np.mean(
            raw_xy_rate_action_abs
            >= 1.0
        )
    )

    peak_commanded_xy_rate_radps = (
        peak_xy_rate_action_abs
        * float(
            env_cfg.body_rate_scale_xy
        )
    )

    metrics = {
        "label":
            LABEL,

        "run":
            RUN_NAME,

        "checkpoint":
            CHECKPOINT_NAME,

        "policy_rate_hz":
            policy_rate_hz,

        "body_rate_scale_xy":
            float(
                env_cfg.body_rate_scale_xy
            ),

        "body_rate_scale_z":
            float(
                env_cfg.body_rate_scale_z
            ),

        "initial_distance_m":
            d0,

        "t_rel_75_s":
            first_crossing_time(
                t,
                distance_xy,
                0.75 * d0,
            ),

        "t_rel_50_s":
            first_crossing_time(
                t,
                distance_xy,
                0.50 * d0,
            ),

        "t_rel_25_s":
            first_crossing_time(
                t,
                distance_xy,
                0.25 * d0,
            ),

        "t_rel_10_s":
            first_crossing_time(
                t,
                distance_xy,
                0.10 * d0,
            ),

        "t_abs_1m_s":
            first_crossing_time(
                t,
                distance_xy,
                1.0,
            ),

        "t_abs_0p5m_s":
            first_crossing_time(
                t,
                distance_xy,
                0.50,
            ),

        "t_abs_0p25m_s":
            first_crossing_time(
                t,
                distance_xy,
                0.25,
            ),

        "t_abs_0p10m_s":
            first_crossing_time(
                t,
                distance_xy,
                0.10,
            ),

        "peak_xy_speed_mps":
            float(
                speed_xy[
                    peak_speed_idx
                ]
            ),

        "time_to_peak_speed_s":
            float(
                t[
                    peak_speed_idx
                ]
            ),

        "mean_xy_accel_first_0p3s_mps2":
            float(
                np.mean(
                    acceleration_xy[
                        first_03
                    ]
                )
            ),

        "settle_0p10m_s":
            settling_time(
                t,
                distance_xy,
                0.10,
                dwell_s,
            ),

        "settle_0p05m_s":
            settling_time(
                t,
                distance_xy,
                0.05,
                dwell_s,
            ),

        "minimum_xy_error_m":
            float(
                np.min(
                    distance_xy
                )
            ),

        "peak_tilt_deg":
            float(
                tilt_deg[
                    peak_tilt_idx
                ]
            ),

        "time_to_peak_tilt_s":
            float(
                t[
                    peak_tilt_idx
                ]
            ),

        "peak_omega_xy_radps":
            float(
                omega_xy[
                    peak_omega_xy_idx
                ]
            ),

        "peak_omega_xy_first_0p3s_radps":
            float(
                omega_xy[
                    peak_omega_xy_03_idx
                ]
            ),

        "peak_omega_xy_first_0p5s_radps":
            float(
                omega_xy[
                    peak_omega_xy_05_idx
                ]
            ),

        "time_to_peak_omega_xy_first_0p5s_s":
            float(
                t[
                    peak_omega_xy_05_idx
                ]
            ),

        "mean_omega_xy_first_0p3s_radps":
            float(
                np.mean(
                    omega_xy[
                        first_03
                    ]
                )
            ),

        "peak_abs_roll_rate_radps":
            float(
                np.max(
                    np.abs(
                        body_rate_radps[:, 0]
                    )
                )
            ),

        "peak_abs_pitch_rate_radps":
            float(
                np.max(
                    np.abs(
                        body_rate_radps[:, 1]
                    )
                )
            ),

        "peak_raw_xy_rate_action_abs":
            peak_raw_xy_rate_action_abs,

        "peak_xy_rate_action_abs":
            peak_xy_rate_action_abs,

        "xy_rate_saturation_fraction":
            xy_rate_saturation_fraction,

        "peak_commanded_xy_rate_radps":
            peak_commanded_xy_rate_radps,

        "terminated_early":
            bool(
                terminated_early
            ),

        "termination_step":
            termination_step,

        "measurement_duration_s":
            float(
                t[-1]
            ),
    }

    # -------------------------------------------------------------------------
    # Save trace + metrics.
    # -------------------------------------------------------------------------

    trace_path = (
        OUTPUT_DIR
        / "trace.npz"
    )

    np.savez_compressed(
        trace_path,
        t=t,
        ee_position=positions,
        ee_velocity=velocities,
        goal_position=(
            fixed_goal_pos[0]
            .detach()
            .cpu()
            .numpy()
        ),
        distance_xy=distance_xy,
        speed_xy=speed_xy,
        acceleration_xy=acceleration_xy,
        tilt_deg=tilt_deg,
        body_rate_radps=body_rate_radps,
        omega_xy_radps=omega_xy,
        actions_raw=actions_raw,
        actions_applied=actions_applied,
    )

    metrics_path = (
        OUTPUT_DIR
        / "metrics.json"
    )

    metrics_path.write_text(
        json.dumps(
            metrics,
            indent=2,
            allow_nan=True,
        )
        + "\n"
    )

    print()
    print("=" * 110)
    print("POLICY RESULT")
    print("=" * 110)

    for key in [
        "initial_distance_m",
        "t_rel_75_s",
        "t_rel_50_s",
        "t_rel_25_s",
        "t_rel_10_s",
        "peak_xy_speed_mps",
        "time_to_peak_speed_s",
        "mean_xy_accel_first_0p3s_mps2",
        "settle_0p10m_s",
        "settle_0p05m_s",
        "minimum_xy_error_m",
        "peak_tilt_deg",
        "peak_omega_xy_first_0p3s_radps",
        "mean_omega_xy_first_0p3s_radps",
        "time_to_peak_omega_xy_first_0p5s_s",
        "peak_xy_rate_action_abs",
        "xy_rate_saturation_fraction",
        "peak_commanded_xy_rate_radps",
        "terminated_early",
    ]:
        print(
            f"{key:40s}: "
            f"{metrics[key]}"
        )

    print()
    print("[OK] Trace   :", trace_path)
    print("[OK] Metrics :", metrics_path)

    envs.close()


if __name__ == "__main__":
    try:
        worker_main()
    finally:
        simulation_app.close()
