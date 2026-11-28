# FIM-MPPI on the real Go2: integration notes (2026-11-17)

These notes are for a follow-up session about running FIM-MPPI (Nav2-style MPPI plus the
failure-risk critic, `failbench/mppi/risk_critic.py`) on the lab's Go2. The robot's working
code is in `/home/aaron/workspace/robot-safety/dynamics_nav_1113/dynamics_nav`. No
integration code has been written yet.

## 1. FIM-MPPI as it runs today (simulation)

- The planner is `failbench/mppi/nav2.py` `Nav2Mppi`:
  - 1000 samples, 30 steps of 0.1 s (a 3 s horizon), one optimisation pass;
  - it replans on a 0.1 s grid, so 10 Hz at most.
- The critic is `RiskCritic`. For every candidate it imagines 8 faults (the
  `REPRESENTATIVE_FAULTS` limp/lock joints) and predicts where each fault throws the robot.
  The prediction comes from the impact model (`benchmark_results/failbench/models/impact_v5_p1.pt`,
  `failbench/model/model.py`). It then charges for contact with the severity fields:
  wall 4, box 8, glass 25, person 50, plus drops.
- The impact model's inputs (`MODEL_INPUTS`): `state` [33], `him_latent` [16],
  `history` [20, 52] (2 s), `fault` [24], and `map` [2, 64, 64]. The map is a 0.05 m crop
  (3.2 m) of heights relative to the trunk, plus a known mask, centred on the robot in its
  yaw frame. Obstacles are flattened to the floor (`blank_obstacles`); the critic prices
  them from the severity map instead.
- Locomotion is the HIM policy (`go2_him`, HIMLoco, Long et al. ICLR 2024). The impact model
  is trained on its behaviour, with joint faults injected in MuJoCo.

### Timing (RTX 3070, one robot, real-time emulation)

| Setup | ms per plan | Rate |
|---|---|---|
| Stock Nav2 MPPI | ~30–42 | 10 Hz |
| Ours, top-64 + prebuilt fields | ~65 | 10 Hz |
| Ours, top-128 + clear + prebuilt fields | ~72–79 | 10 Hz |
| Nominal + learned healthy model | ~71–75 | 10 Hz |
| Ours, full critic (1000 × 8) | ~172–183 | ~5 Hz |

- A stage-by-stage profile is queued in
  `/tmp/claude-1000/-home-aaron-workspace-robot-safety-mjlab/2f21a600-90ef-4ba8-bcd9-c399dffef531/scratchpad/profile/`
  (`prof.py`, `run.sh`, one `<setup>.json` and `.log` per setup). It runs after the
  distillation labels finish.
- Code reading suggests one waste: `ImpactDynamics.predict` re-encodes the robot's context
  for each of the 8 faults and for each chunk. The encoder doesn't use the fault
  (`fault_in_decoder=True`), so one encoding per cycle would do.
- Speed-up options:
  - the distilled student critic (in progress, `failbench/distill`), aiming for ~5–10 ms
    for all 1000 × 8;
  - bf16, CUDA graphs and `torch.compile`;
  - TensorRT, mainly for an onboard Jetson.

## 2. What `dynamics_nav` is

It's a ROS 2 Humble stack. The docs are in Chinese; the main one is
`dynamics_planner_nav/docs/0919_dynamics_planner_nav.md`.

- **`nav_loc_localization`**:
  - Point-LIO fusing the HESAI XT16 (`/lidar_points`) with leg odometry from
    `/sportmodestate`, published as `/odometry/filtered`;
  - `elevation_grid.py`, a rolling height map from the Unitree L1 (`/utlidar/cloud`);
  - `joint_state_bridge.py` (`/lowstate` → `/joint_states`);
  - scan filters;
  - one perception launch shared by four platforms: real robot, Gazebo, Isaac, MuJoCo.
- **`nav_loc_navigation`**:
  - Nav2 params;
  - `cmd_vel_to_sport.py`, which turns `/cmd_vel` into a sport-mode Move
    (`/api/sport/request`, api_id 1008). Its defaults are max x 1.0, y 0.3, yaw 0.6, and it
    stops if no command arrives for 0.5 s;
  - `estop.py`, `global_path_provider.py`, `fixed_route.py`, `slope_cost_layer.py`.
- **`dynamics_planner_nav`** (C++17, runs on the PC, 20 Hz):
  - samplers: DDP / MPPI / DWA / TEB, about 1050 candidates, a 15-step time-warped 2 s
    horizon;
  - learned dynamics models hand-ported to C++/Eigen (no PyTorch at runtime;
    parity-tested against PyTorch): TerrainAttention, LidarPatch, FDM, VertiAdaptor,
    Kulkarni, BodyGraph. They plug into the `RolloutModel` interface
    (`src/dynamicsModels/RolloutModel.hpp`), where one call rolls out a whole candidate;
  - recovery behaviours;
  - inputs: `/plan`, `/odometry/filtered`, `/front/scan_filter`, `/local_costmap/costmap`,
    `/robot_collision_models`, `/local_elevation/{grid,slope_map}`, `/goal_pose`;
  - output: `/cmd_vel`.
- **`elevation_grid.py` output** (`/local_elevation/grid` and the other layers):
  - message layout: Float32MultiArray `[ox, oy, res, rows, cols, stamp, heights…]`,
    row-major, NaN = unknown;
  - the window is odom-aligned with a default resolution of **0.10 m**, 3 m ahead and
    1 m behind, published at 5 Hz;
  - ground is the 2nd-lowest return; `height_max` is the 2nd-highest, i.e. the tops of
    obstacles;
  - other layers: per-cell `age`, `slope_*`, `step_map`, `height_ub`.
- **Camera:** none of this code uses it.

## 3. What FIM-MPPI needs against what's available

| FIM-MPPI input | Available | Gap / work |
|---|---|---|
| Pose, velocity | `/odometry/filtered` | Transform into our yaw frame |
| Global path / goal | `/plan`, `/goal_pose` | None |
| Stock costmap | `/local_costmap/costmap`, `/front/scan_filter`, or build from the elevation grid | Choose one |
| Impact model map (0.05 m, 64×64, robot-centred, trunk-relative, known mask, obstacles flattened) | `/local_elevation/grid` (0.10 m, odom-aligned, 3 m ahead / 1 m behind) | Run the grid at 0.05 m with ≥1.6 m behind; rotate, crop, take heights relative to the trunk, flatten obstacles using `height_max`; check against sim inputs (as `run_mppi --live-map model` did in sim) |
| State, 2 s history, HIM latent | `/lowstate` (IMU and joints at 500 Hz) | **No HIM latent: the robot doesn't run our policy** |
| Severity map (walls, boxes, glass, people) | Nothing | Hand-annotated map of a test room first (glass must be manual, because LiDAR sees through it); live person detection from the camera later |
| Output | `/cmd_vel` → `cmd_vel_to_sport` → sport mode | Works for driving, but see §4 |

## 4. The blocker: sport mode against the HIM policy

The real robot walks with Unitree's built-in sport-mode controller. The impact model:
- takes the HIM latent and HIM-style history as inputs, which don't exist under sport mode;
- predicts how the **HIM policy** reacts to a fault, not how Unitree's controller reacts;
- can't be tested against faults at all under sport mode, because sport mode gives no
  joint-level access to fake a limp or locked joint.

Options:
1. **Deploy our HIM policy on the Go2 (recommended).**
   - Write a low-level node at 50 Hz on `/lowcmd`, building the observation from
     `/lowstate` exactly as in training.
   - Model inputs then match training, and a software fault (zero or limit one joint's
     torque, or hold its position) is a few lines in that loop.
   - HIMLoco has been deployed on a Go2 before, but it needs a careful bring-up (hung,
     then supervised, then free walking) and a hardware e-stop.
2. **Keep sport mode and run FIM-MPPI "open-loop".** The planner still avoids risky places,
   but its predictions don't describe this robot and faults can't be tested. Only good as a
   demo of the planner's behaviour.

## 5. Proposed architecture

- **New `fim_mppi_node`:** Python/rclpy on the PC's GPU, wrapping `failbench`'s `Nav2Mppi` +
  `RiskCritic` (the same code path as in sim).
  - It subscribes to `/odometry/filtered`, `/plan`, `/local_elevation/grid` and
    `height_max`, `/lowstate`, and the HIM latent (published by the deploy node).
  - It loads a static severity map and publishes `/cmd_vel` at 10 Hz, plus RViz markers
    (plan, imagined throws).
- It replaces `dynamics_planner_nav` as the local planner through a launch option.
  Localisation, the elevation grid, the e-stop and the `/cmd_vel` timeout stay as they are.
- **Why not a C++ port:** the transformer plus the 8-fault sweep is a big port. A C++
  `RolloutModel` port becomes realistic once the student critic (small CNN + 1D conv) works.
- **The PC needs a desktop-class GPU.** The stack's docs mention a Jetson budget, which is
  far too slow for the full critic.

## 6. Steps (each one a go/no-go)

1. **Staging in the stack's MuJoCo platform:**
   - `perception.launch.py` supports it, and `pointlio_odom.py` mentions a
     `/go2_mujoco_rl` node;
   - run `fim_mppi_node` there to test the topics, frames and timing;
   - if that sim runs our HIM policy, it's an exact match.
2. HIM policy deploy node on the real Go2: hung, then supervised, then joystick through
   `/cmd_vel`.
3. Map check: record a bag and compare the 0.05 m crop to the sim-trained input (holes,
   noise, offsets).
4. Stock MPPI through `fim_mppi_node` on the robot, with a hand-annotated severity map.
5. FIM-MPPI fault-free against stock: clearance, time to goal.
6. Software-faked faults in the deploy node, next to soft stand-ins only (foam, mannequins;
   never real glass or people).

## 7. Open questions for the user

1. Does the stack's MuJoCo platform (`/go2_mujoco_rl`) run a learned policy? Where is
   that code?
2. What GPU does the PC-side workstation have?
3. Run our HIM policy on the real Go2 (option 1), or stay on sport mode for now?
4. Which camera is on the robot, and is any person detector already running elsewhere?

## 8. Work in flight elsewhere (as of 2026-11-17 ~15:30)

- **Distillation proof of concept:**
  - local labels on the 3070, 8 layouts × 2 drivers × 30 s, option B
    (`--distill-cheap`, commit 44ad0de), saved to
    `benchmark_results/failbench/distill/labels/train_poc/`; expected done ~18:00;
  - then a training pilot. The val and val_new labels are copied down from Hopper to
    `benchmark_results/failbench/distill/labels/`.
- **Runpod:**
  - $20 credit, SSH key registered;
  - a "Deploy when available" subscription for 1× A100 SXM ($2.20/h, SSH-only PyTorch
    CUDA 13.2 template, 50 GB `/workspace`), watching until Nov 18 3:05 pm;
  - a session cron (job 58fcfb47) checks every 10 min. When the pod appears it sets it up,
    runs a 10 s benchmark and stops the pod.
  - If the session is closed, stop the pod from the console (Stop, not Terminate).
- **Hopper:** the train-label job was cancelled; the cluster is unusable for days (low
  fairshare).
