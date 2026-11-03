import math
from types import MethodType

import torch


# ============================================================================
# Real-B3 effective differential-channel fits
#
# Identified directly from:
#
#     recorded firmware motor PWM -> recorded gyro
#
# using finite-horizon angular-momentum regression with leave-one-maneuver-out
# validation.
#
# IMPORTANT:
# These are EFFECTIVE PWM -> body-rate parameters.
# The delay must not be interpreted as a literal ESC/electrical delay.
# ============================================================================

ROLL_TAU_S = 0.006
ROLL_EFFECTIVE_DELAY_S = 0.018
ROLL_AUTHORITY_GAIN = 0.259470

PITCH_TAU_S = 0.028
PITCH_EFFECTIVE_DELAY_S = 0.009
PITCH_AUTHORITY_GAIN = 0.411248

IDENTIFIED_REFERENCE_K_ETA = 0.338
IDENTIFIED_REFERENCE_BASE_TAU_S = 0.051


def install_identified_actuator_diagnostic_backend(env):
    """
    Diagnostic-only replacement of env._apply_action().

    Everything upstream remains unchanged:

        deployed RL policy
        -> existing CTBR controller
        -> existing wrench allocation
        -> existing desired motor commands

    Everything not identified remains unchanged:

        collective thrust:
            existing simulator 51 ms motor state

        yaw moment:
            existing simulator 51 ms motor state

    Only roll/pitch physical moment reconstruction is replaced:

        roll:
            desired motor command
            -> 18 ms effective delay
            -> 6 ms first-order response
            -> existing k_eta * u^2 force law
            -> existing geometry
            -> Tx * 0.259470

        pitch:
            desired motor command
            -> 9 ms effective delay
            -> 28 ms first-order response
            -> existing k_eta * u^2 force law
            -> existing geometry
            -> Ty * 0.411248

    This is an ablation backend, NOT a production plant model.
    """

    if env.cfg.control_mode != "CTBR":
        raise RuntimeError(
            "Identified actuator diagnostic requires CTBR, "
            f"got {env.cfg.control_mode!r}."
        )

    if env.cfg.skip_motor_dynamics:
        raise RuntimeError(
            "Identified actuator diagnostic requires motor dynamics enabled."
        )

    physics_dt = float(env.physics_dt)

    roll_delay_steps = int(
        round(
            ROLL_EFFECTIVE_DELAY_S
            / physics_dt
        )
    )

    pitch_delay_steps = int(
        round(
            PITCH_EFFECTIVE_DELAY_S
            / physics_dt
        )
    )

    realized_roll_delay_s = (
        roll_delay_steps
        * physics_dt
    )

    realized_pitch_delay_s = (
        pitch_delay_steps
        * physics_dt
    )

    device = env._motor_speeds.device
    dtype = env._motor_speeds.dtype

    # ------------------------------------------------------------------------
    # Guard against accidentally running the fitted gains on a different
    # nominal force law / baseline actuator than the one used for fitting.
    # ------------------------------------------------------------------------

    k_eta = env._k_eta.detach().reshape(-1)

    if not torch.allclose(
        k_eta,
        torch.full_like(
            k_eta,
            IDENTIFIED_REFERENCE_K_ETA,
        ),
        atol=1.0e-5,
        rtol=1.0e-5,
    ):
        raise RuntimeError(
            "Identified actuator fit assumes k_eta=0.338. "
            f"Current environment has {k_eta.detach().cpu().tolist()}."
        )

    tau_base = env._tau_m.detach().reshape(-1)

    if not torch.allclose(
        tau_base,
        torch.full_like(
            tau_base,
            IDENTIFIED_REFERENCE_BASE_TAU_S,
        ),
        atol=1.0e-5,
        rtol=1.0e-5,
    ):
        raise RuntimeError(
            "Identified actuator diagnostic assumes the unchanged baseline "
            "collective/yaw tau_m=0.051 s. "
            f"Current environment has {tau_base.detach().cpu().tolist()}."
        )

    # ------------------------------------------------------------------------
    # Initialize the new branches from the current physical actuator state.
    #
    # The evaluator's RL pre-hover will subsequently warm both filters and
    # both delay histories before the benchmark command is issued.
    # ------------------------------------------------------------------------

    initial_motor_state = (
        env._motor_speeds
        .detach()
        .clone()
    )

    env._identified_roll_motor_state = (
        initial_motor_state.clone()
    )

    env._identified_pitch_motor_state = (
        initial_motor_state.clone()
    )

    max_delay_steps = max(
        roll_delay_steps,
        pitch_delay_steps,
    )

    env._identified_motor_command_history = (
        initial_motor_state
        .unsqueeze(0)
        .repeat(
            max_delay_steps + 1,
            1,
            1,
        )
        .clone()
    )

    env._identified_roll_delay_steps = (
        roll_delay_steps
    )

    env._identified_pitch_delay_steps = (
        pitch_delay_steps
    )

    env._identified_roll_realized_delay_s = (
        realized_roll_delay_s
    )

    env._identified_pitch_realized_delay_s = (
        realized_pitch_delay_s
    )

    env._identified_roll_tau_s = (
        ROLL_TAU_S
    )

    env._identified_pitch_tau_s = (
        PITCH_TAU_S
    )

    env._identified_roll_gain = (
        ROLL_AUTHORITY_GAIN
    )

    env._identified_pitch_gain = (
        PITCH_AUTHORITY_GAIN
    )

    # Useful diagnostic outputs.
    env._identified_last_baseline_wrench = torch.zeros(
        env.num_envs,
        4,
        device=device,
        dtype=dtype,
    )

    env._identified_last_roll_wrench = torch.zeros(
        env.num_envs,
        4,
        device=device,
        dtype=dtype,
    )

    env._identified_last_pitch_wrench = torch.zeros(
        env.num_envs,
        4,
        device=device,
        dtype=dtype,
    )

    env._identified_last_applied_wrench = torch.zeros(
        env.num_envs,
        4,
        device=device,
        dtype=dtype,
    )

    env._identified_original_apply_action = (
        env._apply_action
    )

    alpha_roll = math.exp(
        -physics_dt
        / ROLL_TAU_S
    )

    alpha_pitch = math.exp(
        -physics_dt
        / PITCH_TAU_S
    )

    def identified_apply_action(self):
        # --------------------------------------------------------------------
        # Preserve the ORIGINAL CTBR inner loop.
        #
        # At 1000 Hz physics / 500 Hz PD, this refreshes desired motor
        # commands every second physics tick exactly as the normal env does.
        # --------------------------------------------------------------------

        if (
            self.pd_loop_counter
            % self.cfg.pd_loop_decimation
            == 0
        ):
            self._wrench_des[:, 1:] = (
                self._get_moment_from_ctbr(
                    self._actions
                )
            )

            if hasattr(
                self,
                "_compute_motor_speeds_des",
            ):
                self._motor_speeds_des = (
                    self._compute_motor_speeds_des()
                )
            else:
                # Compatibility with older environment revisions.
                self._motor_speeds_des = (
                    self._compute_motor_speeds(
                        self._wrench_des
                    )
                )

        self.pd_loop_counter += 1

        desired_motor = (
            self._motor_speeds_des
            .clamp(
                self.cfg.motor_speed_min,
                self.cfg.motor_speed_max,
            )
        )

        # --------------------------------------------------------------------
        # BASELINE branch.
        #
        # Keep the existing simulator motor state untouched. This branch owns
        # collective thrust and yaw moment.
        # --------------------------------------------------------------------

        alpha_base = torch.exp(
            -self.physics_dt
            / self._tau_m
        ).unsqueeze(-1)

        self._motor_speeds = (
            alpha_base
            * self._motor_speeds
            + (1.0 - alpha_base)
            * desired_motor
        ).clamp(
            self.cfg.motor_speed_min,
            self.cfg.motor_speed_max,
        )

        # --------------------------------------------------------------------
        # Effective input-delay history.
        #
        # After this update:
        #
        #   history[-1]       = current desired motor command
        #   history[-1 - d]   = command d physics steps earlier
        # --------------------------------------------------------------------

        self._identified_motor_command_history = (
            torch.roll(
                self._identified_motor_command_history,
                shifts=-1,
                dims=0,
            )
        )

        self._identified_motor_command_history[
            -1
        ].copy_(
            desired_motor
        )

        roll_motor_command = (
            self._identified_motor_command_history[
                -1
                - self._identified_roll_delay_steps
            ]
        )

        pitch_motor_command = (
            self._identified_motor_command_history[
                -1
                - self._identified_pitch_delay_steps
            ]
        )

        # --------------------------------------------------------------------
        # Independently identified roll and pitch motor-response branches.
        # --------------------------------------------------------------------

        self._identified_roll_motor_state = (
            alpha_roll
            * self._identified_roll_motor_state
            + (1.0 - alpha_roll)
            * roll_motor_command
        ).clamp(
            self.cfg.motor_speed_min,
            self.cfg.motor_speed_max,
        )

        self._identified_pitch_motor_state = (
            alpha_pitch
            * self._identified_pitch_motor_state
            + (1.0 - alpha_pitch)
            * pitch_motor_command
        ).clamp(
            self.cfg.motor_speed_min,
            self.cfg.motor_speed_max,
        )

        # --------------------------------------------------------------------
        # Use the SAME static force law used by the model identification:
        #
        #       F_i = k_eta * u_i^2
        #
        # No old B3 thrust polynomial is introduced here.
        # --------------------------------------------------------------------

        k_eta = self._k_eta.unsqueeze(-1)

        baseline_motor_forces = (
            k_eta
            * self._motor_speeds.square()
        )

        roll_motor_forces = (
            k_eta
            * self._identified_roll_motor_state.square()
        )

        pitch_motor_forces = (
            k_eta
            * self._identified_pitch_motor_state.square()
        )

        baseline_wrench = torch.bmm(
            self.f_to_TM,
            baseline_motor_forces.unsqueeze(-1),
        ).squeeze(-1)

        roll_wrench = torch.bmm(
            self.f_to_TM,
            roll_motor_forces.unsqueeze(-1),
        ).squeeze(-1)

        pitch_wrench = torch.bmm(
            self.f_to_TM,
            pitch_motor_forces.unsqueeze(-1),
        ).squeeze(-1)

        # --------------------------------------------------------------------
        # Wrench-level channel substitution.
        #
        # KEEP:
        #   Fz from baseline
        #   Tz from baseline
        #
        # REPLACE ONLY:
        #   Tx with identified roll branch
        #   Ty with identified pitch branch
        # --------------------------------------------------------------------

        applied_wrench = (
            baseline_wrench.clone()
        )

        applied_wrench[:, 1] = (
            ROLL_AUTHORITY_GAIN
            * roll_wrench[:, 1]
        )

        applied_wrench[:, 2] = (
            PITCH_AUTHORITY_GAIN
            * pitch_wrench[:, 2]
        )

        self._thrust[:, 0, 2] = (
            applied_wrench[:, 0]
        )

        self._moment[:, 0, :] = (
            applied_wrench[:, 1:]
        )

        self._robot.set_external_force_and_torque(
            self._thrust,
            self._moment,
            body_ids=self._body_id,
        )

        self._identified_last_baseline_wrench.copy_(
            baseline_wrench
        )

        self._identified_last_roll_wrench.copy_(
            roll_wrench
        )

        self._identified_last_pitch_wrench.copy_(
            pitch_wrench
        )

        self._identified_last_applied_wrench.copy_(
            applied_wrench
        )

    env._apply_action = MethodType(
        identified_apply_action,
        env,
    )

    print()
    print("=" * 100)
    print("REAL-DATA IDENTIFIED ACTUATOR DIAGNOSTIC")
    print("=" * 100)
    print(
        "baseline collective/yaw tau :",
        tau_base.detach().cpu().tolist(),
        "s",
    )
    print(
        "static force law             : "
        "existing k_eta * u^2"
    )
    print(
        "k_eta                        :",
        k_eta.detach().cpu().tolist(),
    )
    print("-" * 100)
    print(
        "roll tau                     :",
        ROLL_TAU_S,
        "s",
    )
    print(
        "roll requested delay         :",
        ROLL_EFFECTIVE_DELAY_S,
        "s",
    )
    print(
        "roll realized delay          :",
        realized_roll_delay_s,
        "s",
        f"({roll_delay_steps} physics steps)",
    )
    print(
        "roll authority gain          :",
        ROLL_AUTHORITY_GAIN,
    )
    print("-" * 100)
    print(
        "pitch tau                    :",
        PITCH_TAU_S,
        "s",
    )
    print(
        "pitch requested delay        :",
        PITCH_EFFECTIVE_DELAY_S,
        "s",
    )
    print(
        "pitch realized delay         :",
        realized_pitch_delay_s,
        "s",
        f"({pitch_delay_steps} physics steps)",
    )
    print(
        "pitch authority gain         :",
        PITCH_AUTHORITY_GAIN,
    )
    print("-" * 100)
    print("collective thrust             : UNCHANGED baseline branch")
    print("yaw moment                    : UNCHANGED baseline branch")
    print("CTBR controller               : UNCHANGED")
    print("=" * 100)
