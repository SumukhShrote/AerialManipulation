import math
from types import MethodType

import torch


UINT16_MAX = 65535.0
INT16_MAX = 32767.0

# Runtime values observed on the deployed brushless Crazyflie.
RATE_KP_XY = 150.0
RATE_KI_XY = 250.0
RATE_KD_XY = 2.0

RATE_KP_Z = 120.0
RATE_KI_Z = 16.7
RATE_KD_Z = 0.0

RATE_I_LIMIT_XY = 33.3
RATE_I_LIMIT_Z = 166.7

IDLE_THRUST = 10000.0


def install_firmware_ctbr_diagnostic_backend(env):
    """
    Replace ONLY env._apply_action() for this environment instance.

    The normal quadrotor environment source is not modified.

    Policy interpretation:
        action[0] -> collective UINT16 command
        action[1] -> roll-rate command
        action[2] -> pitch-rate command, negated as in controller_rl.c
        action[3] -> yaw-rate command

    Inner loop:
        deployed Crazyflie 500 Hz rate PID
        -> signed-int16 actuator saturation
        -> legacy power distribution
        -> common-mode upper clipping
        -> firmware-to-Isaac motor permutation
        -> existing Isaac motor lag and rigid-body plant
    """

    if env.cfg.control_mode != "CTBR":
        raise RuntimeError(
            f"Firmware CTBR diagnostic requires CTBR, "
            f"got {env.cfg.control_mode!r}."
        )

    if env.cfg.skip_motor_dynamics:
        raise RuntimeError(
            "Firmware CTBR diagnostic expects motor dynamics enabled."
        )

    if int(env.cfg.pd_loop_rate_hz) != 500:
        raise RuntimeError(
            "Diagnostic is intended for the deployed 500 Hz rate loop; "
            f"got pd_loop_rate_hz={env.cfg.pd_loop_rate_hz}."
        )

    if int(env.cfg.pd_loop_decimation) != 2:
        raise RuntimeError(
            "Expected 1000 Hz physics / 500 Hz PID => decimation 2; "
            f"got {env.cfg.pd_loop_decimation}."
        )

    device = env.device
    dtype = env._motor_speeds.dtype

    # pidInit() initializes prevMeasured and integral to zero.
    env._fw_rate_integral = torch.zeros(
        env.num_envs,
        3,
        device=device,
        dtype=dtype,
    )

    env._fw_rate_prev_measured_deg = torch.zeros(
        env.num_envs,
        3,
        device=device,
        dtype=dtype,
    )

    env._fw_last_desired_rate_deg = torch.zeros(
        env.num_envs,
        3,
        device=device,
        dtype=dtype,
    )

    env._fw_last_measured_rate_deg = torch.zeros(
        env.num_envs,
        3,
        device=device,
        dtype=dtype,
    )

    env._fw_last_pid_output = torch.zeros(
        env.num_envs,
        3,
        device=device,
        dtype=dtype,
    )

    env._fw_last_motor_command = torch.zeros(
        env.num_envs,
        4,
        device=device,
        dtype=dtype,
    )

    env._fw_pid_update_count = 0

    original_apply_action = env._apply_action
    env._diagnostic_original_apply_action = original_apply_action

    kp = torch.tensor(
        [RATE_KP_XY, RATE_KP_XY, RATE_KP_Z],
        device=device,
        dtype=dtype,
    ).view(1, 3)

    ki = torch.tensor(
        [RATE_KI_XY, RATE_KI_XY, RATE_KI_Z],
        device=device,
        dtype=dtype,
    ).view(1, 3)

    kd = torch.tensor(
        [RATE_KD_XY, RATE_KD_XY, RATE_KD_Z],
        device=device,
        dtype=dtype,
    ).view(1, 3)

    i_limit = torch.tensor(
        [
            RATE_I_LIMIT_XY,
            RATE_I_LIMIT_XY,
            RATE_I_LIMIT_Z,
        ],
        device=device,
        dtype=dtype,
    ).view(1, 3)

    rad_to_deg = 180.0 / math.pi
    pid_dt = 1.0 / float(env.cfg.pd_loop_rate_hz)

    def firmware_apply_action(self):
        # --------------------------------------------------------------
        # Firmware controller update at 500 Hz.
        # _pre_physics_step() resets pd_loop_counter=0 every 250 Hz
        # policy step. With 1000 Hz physics and decimation=2, this runs
        # on physics ticks 0 and 2 -> exactly 500 Hz.
        # --------------------------------------------------------------
        if (
            self.pd_loop_counter
            % self.cfg.pd_loop_decimation
            == 0
        ):
            actions = self._actions.clone().clamp(
                -1.0,
                1.0,
            )

            # ----------------------------------------------------------
            # Actual rates supplied to attitudeControllerCorrectRatePID:
            #
            #   gyro.x
            #   -gyro.y
            #   gyro.z
            #
            # Firmware PID works in deg/s.
            # ----------------------------------------------------------
            measured_deg = (
                self._robot.data.root_ang_vel_b
                * rad_to_deg
            ).clone()

            measured_deg[:, 1] *= -1.0

            # ----------------------------------------------------------
            # Desired rates from controller_rl.c:
            #
            # roll  = +a1 * scale_xy
            # pitch = -a2 * scale_xy
            # yaw   = +a3 * scale_z
            # ----------------------------------------------------------
            desired_deg = torch.zeros_like(
                measured_deg
            )

            desired_deg[:, 0] = (
                actions[:, 1]
                * float(self.cfg.body_rate_scale_xy)
                * rad_to_deg
            )

            desired_deg[:, 1] = (
                -actions[:, 2]
                * float(self.cfg.body_rate_scale_xy)
                * rad_to_deg
            )

            desired_deg[:, 2] = (
                actions[:, 3]
                * float(self.cfg.body_rate_scale_z)
                * rad_to_deg
            )

            # Exact pidUpdate() error sign.
            error = (
                desired_deg
                - measured_deg
            )

            # Exact Crazyflie derivative:
            #
            # delta = -(measured - prevMeasured)
            # deriv = delta / dt
            #
            # This is derivative-on-measurement, NOT derivative of error.
            derivative = -(
                measured_deg
                - self._fw_rate_prev_measured_deg
            ) / pid_dt

            # Exact firmware integral update.
            self._fw_rate_integral += (
                error * pid_dt
            )

            self._fw_rate_integral = torch.maximum(
                torch.minimum(
                    self._fw_rate_integral,
                    i_limit,
                ),
                -i_limit,
            )

            pid_output = (
                kp * error
                + ki * self._fw_rate_integral
                + kd * derivative
            )

            # attitudeControllerCorrectRatePID() then uses
            # saturateSignedInt16(). C cast truncates toward zero.
            pid_output = torch.trunc(
                torch.clamp(
                    pid_output,
                    -INT16_MAX,
                    INT16_MAX,
                )
            )

            self._fw_rate_prev_measured_deg.copy_(
                measured_deg
            )

            self._fw_last_desired_rate_deg.copy_(
                desired_deg
            )
            self._fw_last_measured_rate_deg.copy_(
                measured_deg
            )
            self._fw_last_pid_output.copy_(
                pid_output
            )

            self._fw_pid_update_count += 1

            control_roll = pid_output[:, 0]
            control_pitch = pid_output[:, 1]

            # controller_rl.c:
            #     control->yaw = -control->yaw;
            control_yaw = -pid_output[:, 2]

            # Collective command used by deployed RL controller.
            control_thrust = torch.trunc(
                (
                    actions[:, 0] + 1.0
                )
                * 0.5
                * UINT16_MAX
            )

            # ----------------------------------------------------------
            # Exact legacy mixer structure.
            #
            # C:
            #   int16_t r = control->roll / 2.0f;
            #   int16_t p = control->pitch / 2.0f;
            # ----------------------------------------------------------
            r = torch.trunc(
                control_roll / 2.0
            )
            p = torch.trunc(
                control_pitch / 2.0
            )

            # Firmware motor order M1 M2 M3 M4.
            motor_raw = torch.stack(
                [
                    control_thrust - r + p + control_yaw,
                    control_thrust - r - p - control_yaw,
                    control_thrust + r - p + control_yaw,
                    control_thrust + r + p - control_yaw,
                ],
                dim=1,
            )

            # powerDistributionCap():
            # subtract a common excess if ANY motor exceeds UINT16_MAX.
            highest = torch.max(
                motor_raw,
                dim=1,
            ).values

            reduction = torch.clamp(
                highest - UINT16_MAX,
                min=0.0,
            )

            motor_capped = (
                motor_raw
                - reduction.unsqueeze(1)
            )

            motor_capped = torch.clamp(
                motor_capped,
                min=IDLE_THRUST,
                max=UINT16_MAX,
            )

            # Firmware -> Isaac rotor mapping already validated in the
            # firmware Mellinger work:
            #
            # Isaac = [FW M4, FW M1, FW M2, FW M3]
            motor_normalized = (
                motor_capped[:, [3, 0, 1, 2]]
                / UINT16_MAX
            )

            self._motor_speeds_des.copy_(
                motor_normalized
            )

            self._fw_last_motor_command.copy_(
                motor_normalized
            )

        self.pd_loop_counter += 1

        # --------------------------------------------------------------
        # Everything below remains the EXISTING Isaac plant.
        # We are intentionally changing only controller/mixer semantics.
        # --------------------------------------------------------------
        alpha = torch.exp(
            -self.physics_dt
            / self._tau_m
        ).unsqueeze(-1)

        self._motor_speeds = (
            alpha * self._motor_speeds
            + (1.0 - alpha)
            * self._motor_speeds_des
        )

        self._motor_speeds = self._motor_speeds.clamp(
            self.cfg.motor_speed_min,
            self.cfg.motor_speed_max,
        )

        motor_forces = (
            self._k_eta.unsqueeze(1)
            * self._motor_speeds ** 2
        )

        wrench = torch.bmm(
            self.f_to_TM,
            motor_forces.unsqueeze(2),
        ).squeeze(2)

        self._thrust[:, 0, 2] = wrench[:, 0]
        self._moment[:, 0, :] = wrench[:, 1:]

        self._robot.set_external_force_and_torque(
            self._thrust,
            self._moment,
            body_ids=self._body_id,
        )

    env._apply_action = MethodType(
        firmware_apply_action,
        env,
    )

    print()
    print("=" * 110)
    print("FIRMWARE CTBR DIAGNOSTIC BACKEND INSTALLED")
    print("=" * 110)
    print(f"rate loop              : {env.cfg.pd_loop_rate_hz} Hz")
    print(f"physics rate           : {env.cfg.sim_rate_hz} Hz")
    print(f"rate-loop decimation   : {env.cfg.pd_loop_decimation}")
    print(f"roll/pitch PID         : P={RATE_KP_XY}, I={RATE_KI_XY}, D={RATE_KD_XY}")
    print(f"yaw PID                : P={RATE_KP_Z}, I={RATE_KI_Z}, D={RATE_KD_Z}")
    print(f"roll/pitch iLimit      : {RATE_I_LIMIT_XY}")
    print(f"yaw iLimit             : {RATE_I_LIMIT_Z}")
    print(f"derivative filter      : disabled")
    print(f"PID output saturation  : +/-{INT16_MAX:.0f}")
    print(f"idle motor command     : {IDLE_THRUST:.0f}")
    print(f"XY policy rate scale   : {env.cfg.body_rate_scale_xy} rad/s")
    print(f"yaw policy rate scale  : {env.cfg.body_rate_scale_z} rad/s")
    print("=" * 110)
