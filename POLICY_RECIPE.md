# Best policy recipe (Crazyflie B3 + manipulator arm)

Checkpoint: `logs/rsl_rl/B1_EE/2026-11-02_15-02-09_fin_sm05_s2/model_1747.pt`
Exported for firmware: same folder, `exported/policy.h`

## What it achieves on hardware

Measured from ROS2 bags, 2.1 m lateral step, same timing convention for all three:

| | time to 50% | inside 10 cm | overshoot | peak lean | peak speed | hover wobble |
|---|---|---|---|---|---|---|
| Mellinger firmware | 0.604 s | ~2.9 s | 15 cm | 75 deg | 3.90 m/s | - |
| June baseline policy | 0.688 s | 1.91 s | - | 43 deg | 2.89 m/s | 1.03 deg |
| **this policy** | **0.632 s** | **1.54 s** | **~3 cm** | 55 deg | 3.10 m/s | **0.28 deg** |

Matches Mellinger on approach, settles roughly twice as fast with a fifth of the
overshoot. Approach speed is close to the physical ceiling: at thrust-to-weight
2.78 the deepest lean that still holds altitude is 68.9 deg, and leaning past it
buys at most 8% more horizontal acceleration while giving up all vertical
support. The remaining lever is sensing latency, not reward tuning.

## Training chain

Three stages. Each fine-tune resumes from a checkpoint whose exploration noise
has been reset -- see "Why the std reset matters" below, it is not optional.

### Stage 1 -- base policy, from scratch

`base_args.sh` holds the full argument array. 4096 envs, 750 iterations,
CTBR at 250 Hz, 128x128 actor and critic, gamma 0.995.

```bash
source base_args.sh
python ./rl/train_rslrl.py "${BASE[@]}" --headless
```

Produces `2026-05-20_15-56-18_CTBR_250Hz_128_128_updated_URDF_prev_br_penalty_-0.1_br_norm_-0.05/model_749.pt`
(converged std ~[0.040, 0.034, 0.040, 0.067]).

### Reset 1

Copy `model_749.pt` to `logs/rsl_rl/B1_EE/2026-10-29_23-00-00_June_stdreset/`
with std raised to `[0.15, 0.20, 0.20, 0.10]`.

### Stage 2 -- firmware simulator + reward levers, 500 iterations, seed 2

```bash
source base_args.sh
python ./rl/train_rslrl.py "${BASE[@]}" --headless \
  agent.resume=True \
  agent.load_run=2026-10-29_23-00-00_June_stdreset \
  agent.load_checkpoint=model_749.pt \
  agent.max_iterations=500 \
  agent.seed=2 env.seed=2 \
  env.actuator_model=b3_firmware \
  env.fw_rate_kp=[150.0,150.0,120.0] \
  env.fw_rate_ki=[250.0,250.0,16.7] \
  env.fw_rate_kd=[2.0,2.0,0.0] \
  env.fw_rate_ilimit=[33.3,33.3,166.7] \
  env.fw_pwm_to_thrust=[0.126414663,0.187453678,0.0] \
  env.fw_idle_pwm=10000 \
  env.fw_motor_tau=0.012 \
  env.fw_motor_delay_steps=12 \
  env.fw_inertia=[1.0e-4,7.5e-5,3.5e-5] \
  env.fw_thrust_scale=1.0 \
  env.latency_delay_steps_range=[5,12] \
  env.mass=0.046 \
  env.pos_error_reward_scale=-2.0 \
  env.ori_weight_base=0.0 \
  env.smooth_weight_near=1.0 \
  env.smooth_weight_inner=2.0 \
  env.body_rate_scale_xy=7.0
```

Domain randomisation was also tightened: mass range 0.2 -> 0.05, k_eta 0.2 -> 0.1,
and kp_omega / kd_omega ranges of 0.1 added.

Produces `2026-11-01_15-30-40_ftFWFs_r70_ori0_perr2_s2/model_1248.pt`.

What each lever did on the real bot:
- firmware actuator chain: closed most of the sim-to-real gap (see below)
- latency band [5,12] steps = 20-48 ms: removed a slow hover wobble
- `pos_error_reward_scale` -1 -> -2 (pull doubled): faster approach
- `ori_weight_base` 0.75 -> 0 (tilt penalty off far from goal): largest single gain
- `body_rate_scale_xy` 5 -> 7: faster approach. 8 and 9 were both worse at
  realistic latency -- they lean to 68-73 deg, leaving no throttle margin.

### Reset 2

Copy `model_1248.pt` to `logs/rsl_rl/B1_EE/2026-11-02_00-00-00_FWFs_stdreset/`
with std raised to `[0.10, 0.15, 0.15, 0.08]`.

### Stage 3 -- final, 500 iterations, seed 2

Exactly one change from stage 2: `smooth_weight_base` 0.15 -> 0.05, relaxing the
action-smoothness penalty during the dash while keeping it tight near the goal
(near 1.0, inner 2.0 from stage 2).

```bash
source base_args.sh
python ./rl/train_rslrl.py "${BASE[@]}" --headless \
  agent.resume=True \
  agent.load_run=2026-11-02_00-00-00_FWFs_stdreset \
  agent.load_checkpoint=model_1248.pt \
  agent.max_iterations=500 \
  agent.run_name=fin_sm05_s2 \
  agent.seed=2 env.seed=2 \
  env.smooth_weight_base=0.05 \
  <all stage 2 env.* overrides repeated>
```

Produces `2026-11-02_15-02-09_fin_sm05_s2/model_1747.pt`.

## Why the std reset matters

Fine-tuning a converged policy without it does almost nothing. The checkpoint
carries a collapsed action std (~0.03); with `entropy_coef: 0` and an adaptive
KL schedule at `desired_kl: 0.01`, the policy mean can move only ~0.004 per
update, so the run burns its iterations and lands back where it started. Every
fine-tune conclusion drawn before this was understood had to be rerun.

```python
import os, torch
src = "logs/rsl_rl/B1_EE/<parent_run>/model_749.pt"
dst = "logs/rsl_rl/B1_EE/2026-10-29_23-00-00_June_stdreset/model_749.pt"
ck = torch.load(src, map_location="cpu")
std = ck["model_state_dict"]["std"]
ck["model_state_dict"]["std"] = torch.tensor(
    [0.15, 0.20, 0.20, 0.10]).reshape(std.shape).to(std.dtype)
os.makedirs(os.path.dirname(dst), exist_ok=True)
torch.save(ck, dst)
```

Only `std` changes; all other tensors are copied untouched, so a reset folder is
byte-identical to its parent apart from that one entry.

## Simulator changes behind these flags

Both default to off, so existing behaviour is unchanged unless you ask for them.

`actuator_model="b3_firmware"` replaces the simplified actuator path with the
CF21BL firmware chain: rate PID at 500 Hz in deg/s with the D term on the
measured rate, the legacy mixer in PWM counts, `powerDistributionCap` lowering
all four motors by the excess rather than clamping per motor, the measured
thrust curve `F(u) = 0.126414663 u^2 + 0.187453678 u` N per rotor, then a
12-step transport delay and a 12 ms first-order rotor lag. Six things were wrong
before: thrust mapping, rate-loop structure, saturation handling, motor response
(51 ms pure lag explained 12-13% of real 20 ms body-rate changes; 12 ms delay +
12 ms lag explains 56-57%), inertia (URDF 3e-5 -> fitted 1.0e-4 / 7.5e-5 /
3.5e-5 by three-band hover matching), and policy latency.

`latency_delay_steps_range=[min,max]` randomises the policy action delay per
episode, in 4 ms policy steps. This is needed because `control_latency_steps`
alone produces no delay at all -- the action queue reads the newest entry unless
the delay is randomised.

The corrected simulator reproduces the real lean (43.8 vs 44 deg), acceleration
(10.2 m/s^2, exact), thrust cut timing (0.56 vs 0.55-0.61 s), hover command,
the 2-3 cm low settle and the hover chatter -- and predicted two new policies'
approach before they flew.

## Evaluating a candidate

```bash
python -m rl.eval_policy_aggressiveness --config configs/benchmarks/fin_d10.json
```

Configs live in `configs/benchmarks/`; `fin_d10` is the 40 ms-latency
hardware-plant benchmark. Each writes `runs/<name>/NN_<policy>/trace.npz` and
`metrics.json`. Evaluate at more than one heading -- a +X-only evaluation is
misleading.

## Screening bad seeds -- do this before trusting a policy

The same recipe at a different seed can wobble badly on hardware: seed 42 of
stage 3 hovers at 6.40 deg where seed 2 hovers at 0.28 deg. **The simulator
cannot predict this in either direction** and should not be trusted for it.

So screen on hardware: hover for 30 s and reject anything above 1 deg. It costs
30 seconds and it is reliable.

Attempts to reproduce the wobble in simulation that did **not** work, so nobody
repeats them:
- estimator lag and sensor noise on the policy's observations (first-order lag
  on position/velocity and attitude/rate, plus noise). Best separation between
  the clean and wobbling policy was 2x against a real 23x, and the oscillation
  produced is noise-forced rather than a limit cycle -- amplitude tracks the
  injected noise and never grows. Attitude-channel lag made no difference at all
  (6, 15 and 25 ms gave identical results). Pushing position-channel lag higher
  grows the amplitude but moves the mode to 2.6 Hz, away from the real 4.9-6.0 Hz.
- an untested idea worth trying if someone picks this up: the simulated firmware
  rate loop differentiates a perfectly clean body rate, while `fw_rate_kd = 2.0`
  on the bot differentiates a noisy 500 Hz gyro sitting behind 24 ms of motor
  lag. That is a plausible 5-6 Hz limit-cycle generator and a completely
  different path from the observation-noise experiments above.

## Known gaps

- Hover stability is not predictable in simulation (above). Screen on hardware.
- A 5-6 cm settled lateral offset in body-x on the real bot; simulation shows 1-2 cm.
- Yaw dynamics were never identified.
- Policy latency is ~40 ms, but this is **not** a measured number. It came from
  matching hover wobble frequency, and that method is degenerate: 40 ms of pure
  transport and 70 ms split between transport and filtering both produce the
  same ~6 Hz oscillation. Direct measurement from SD logs failed because the
  timestamps are asynchronous and bursty. Treat 40 ms as an estimate.
