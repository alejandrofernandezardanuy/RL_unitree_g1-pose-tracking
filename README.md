



# G1 Pose Tracking — walk to a visual goal and stand still

Reinforcement-learning policy that makes a **Unitree G1 (23 DoF)** humanoid walk to a goal given by an **ArUco marker** and **stop and stand still** in front of it. Trained in simulation with [mjlab](https://github.com/mujocolab/mjlab) + RSL-RL (PPO) and deployed **zero-shot on the real robot**.



| Real robot | Simulation (MuJoCo) |
|:---:|:---:|
| <video src="https://github.com/user-attachments/assets/984eafab-43f1-42ee-960b-7b71b8daf71f" controls width="400"></video> | <video src="https://github.com/user-attachments/assets/d3a80050-b2a9-43f2-ba14-05b974cf6d7e" controls width="400"></video> |


---

## How it works

```
 RealSense camera ─► aruco_ros (marker 57) ─┐
                                            ├──► goal_pose_node.py ──► /goal_pose (Pose2D, robot frame)
 Livox MID-360 ──► FAST-LIO (/Odometry) ────┘                                   │
                                                                                ▼
                                          g1_ctrl (PoseTracking state) ◄── policy.onnx @ 50 Hz
                                                    │
                                                    ▼
                                          joint position targets (PD) ──► G1
```

1. **Perception** — the RealSense camera detects the ArUco marker; its pose is expressed directly in the robot frame. If the marker is lost, its last position is kept in the FAST-LIO odometry map.
2. **Goal node** (`g1-pose-tracking/ros2_node/goal_pose_node.py`) — turns the marker pose into a 2D goal `(x, y, θ)` relative to the robot:
   - EMA filter (α = 0.2) to remove detection jitter;
   - **arrival box** (1.0 m × ±0.3 m): inside it the goal becomes `(0, 0, 0)` → "you have arrived";
   - safeties: marker lost > 3 s or goal > 7 m → goal `(0, 0, 0)` (stand still).
3. **Policy** — an MLP (512-256-128, ELU) running at **50 Hz** inside `g1_ctrl`, outputting joint position targets for the 23 joints.

### Policy inputs (history of 5 steps)

| Observation | Size |
|---|---|
| Base angular velocity (IMU) | 3 |
| Projected gravity | 3 |
| Pose command `(x, y, heading)` | 3 |
| Gait phase `(sin, cos)`, period 0.6 s — switched off at the goal | 2 |
| Joint positions / velocities | 23 + 23 |
| Last action | 23 |

No base linear velocity and no global position: everything the policy needs is available on the real robot.

### Training (highlights)

- **Task rewards:** track position and heading of the goal, velocity toward the goal (capped by a speed limit), **stand still at the goal** and penalty for base velocity at the goal.
- **Gait shaping:** foot gait synchronised with the phase clock, foot clearance, foot slip, soft landing, straight feet (hip yaw), base height.
- **Posture & smoothness:** torso orientation / pitch, angular velocity and momentum, arm and waist deviation, action rate, joint acceleration and limits, self-collisions.
- **Commands:** goals in x ∈ [-0.5, 1.5] m, y ∈ [-0.75, 0.75] m, 25 % of goals are `(0, 0, 0)` to practise standing still.
- **Sim-to-real (domain randomisation):** per-foot friction (0.3–1.6), joint encoder bias (±0.035 rad), CoM offset (±5 cm), random pushes every 5–6 s, observation noise.
- **PPO:** γ = 0.99, λ = 0.95, clip 0.2, adaptive LR (desired KL 0.01), 4096 parallel envs.

All weights and parameters are in `g1-pose-tracking/training/pose_tracking/pose_tracking_env_cfg.py` and `g1-pose-tracking/training/pose_tracking/config/g1_23dof/env_cfgs.py`.

---

## Repository structure

```
g1-pose-tracking/
├── policy/
│   ├── exported/policy.onnx     # trained policy
│   └── params/deploy.yaml       # observations, action scales, PD gains for g1_ctrl
├── deploy/
│   └── config_snippet.yaml      # lines to add to g1_ctrl's config.yaml
├── training/
│   └── pose_tracking/           # full mjlab task (env cfg, rewards, commands, observations, ...)
├── ros2_node/
│   ├── goal_pose_node.py        # ArUco + odometry -> /goal_pose
│   ├── goal_pose.launch.py      # RealSense + aruco_ros + Livox + FAST-LIO + goal node
│   └── run.sh
└── media/
    ├── real.mp4                 # real robot
    └── sim.mp4                  # Sim2Sim in MuJoCo
```

---

## Usage

### Run the policy (Sim2Sim or real robot)

Requires [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) and its `g1_ctrl` deploy for the G1 23-DoF.

1. Copy `g1-pose-tracking/policy/` to `deploy/robots/g1_23dof/config/policy/pose_tracking/g1_pose_tracking/`.
2. Add the lines from `g1-pose-tracking/deploy/config_snippet.yaml` to `deploy/robots/g1_23dof/config/config.yaml` (choose a free key and FSM id).
3. Start `g1_ctrl` (Sim2Sim with `unitree_mujoco`, or on the robot), go to **FixStand**, then press the policy key.
4. Publish goals on `/goal_pose` — on the robot, launch the perception stack:
   ```bash
   ./g1-pose-tracking/ros2_node/run.sh
   ```
   (needs `realsense2_camera`, `aruco_ros`, `livox_ros_driver2`, `fast_lio` and `unitree_ros2`; adjust the workspace paths in `run.sh`).

> ⚠️ On the real robot always use a safety gantry/crane and keep the emergency stop at hand.

### Train it yourself

1. Copy `g1-pose-tracking/training/pose_tracking/` into `src/tasks/` of `unitree_rl_mjlab`.
2. Train:
   ```bash
   python scripts/train.py Unitree-G1-23Dof-PoseTracking-Flat --env.scene.num-envs=4096
   ```
3. Visualise:
   ```bash
   python scripts/play.py Unitree-G1-23Dof-PoseTracking-Flat --checkpoint-file <logs/.../model_XXXX.pt>
   ```

---

## Acknowledgements

- [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab), [mjlab](https://github.com/mujocolab/mjlab), [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
- [aruco_ros](https://github.com/pal-robotics/aruco_ros), [FAST-LIO](https://github.com/hku-mars/FAST_LIO)
- Developed by **Alejandro Fernández Ardanuy** during an internship at The Construct.
