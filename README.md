# Go2 EDU Intelligent Tracking & Obstacle Avoidance (`go2_intelligent_tracking`)

ROS 2 Humble system for autonomous target detection, Camera-LiDAR 3D tracking, occlusion re-identification, local obstacle avoidance, hand-gesture interaction, and real-time web supervision on **Unitree Go2 EDU** (Gazebo Classic 11 simulation, MuJoCo step-sim, and physical hardware via Unitree SDK2).

## 项目来源与我的贡献

本仓库 Fork 自 [ZENGSZ27/go2-intelligent-tracking](https://github.com/ZENGSZ27/go2-intelligent-tracking)，保留上游项目和提交历史。

### Go2 V2 跟随仿真优化与复测

我调整了 Gazebo 相机配置、CPU 推理分辨率和 Fast DDS 图像传输，调校了仿真跟随控制，并补齐了离线复测脚本与结果。 [上游提交 `259e7e5`](https://github.com/ZENGSZ27/go2-intelligent-tracking/commit/259e7e54ae1ee7c904137ed60331554d5e823710)

以下数据来自 VMware Ubuntu 22.04.5、ROS 2 Humble 和 Gazebo Classic 11 上的 **CPU 直线跟随（1a）**。 [复测记录](docs/V2_TRACKING_BASELINE_2026-12-08.md) · [优化前 JSON](go2_tests/results/2026-12-08_vmware_cpu_1a.json) · [优化后 JSON](go2_tests/results/2026-12-08_vmware_cpu_1a_optimized.json)

| 指标 | 优化前 | 优化后 |
| --- | ---: | ---: |
| 视觉消息频率 | 1.01 FPS | 11.20 FPS |
| 平均跟随距离偏差 | 1.751 m | 0.314 m |
| 通过的验收断言 | 7/11 | 11/11 |

### 行人倒地识别与 Go2 鸣笛

我在上游协作分支贡献了**行人倒地识别与 Go2 鸣笛联动**。这项功能使用官方 YOLOv8n-Pose，识别「看到人摔倒」和「发现时已经倒地」，并将疑似倒地事件发到网页和 Go2 鸣笛节点。 [上游提交 `1c94318`](https://github.com/ZENGSZ27/go2-intelligent-tracking/commit/1c943180d0caad94b5bd81a3da16d57a1673097b)

[运行步骤与模型权重下载](#35-human-fall-detection-and-go2-speaker)

---

## 1. System Versions & Capabilities

| Tier | Core Pipeline | Key Capabilities |
| :--- | :--- | :--- |
| **V1.0** | `stage3_tracking_only.launch.py` (`v1_safety_zone`) | YOLOv8n + ByteTrack visual detection, Camera-LiDAR 3D fusion, dual-loop PID+FF tracking controller, S-curve smoother, `50 Hz` safety supervisor (`200 ms` watchdog + scan cones). |
| **V2.0** | `tracking_sim.launch.py` (`planner_mode:=v2_dwa`) | Torso-core HSV+Lab ReID gallery + crossover swap-guard, 6-state Kalman occlusion prediction + bounded search, omnidirectional dynamic-window local planner (`v2_dwa`), MediaPipe gesture control, FastAPI/WebSocket/React dashboard. |
| **V3.0** | `tracking_sim.launch.py` / `tracking_real.launch.py` (`planner_mode:=v3_mppi_nav2`) | Nav2 MPPI Omni local costmap & `collision_monitor` (`v3_mppi_nav2`), physical Go2 EDU hardware driver (`go2_driver`: GStreamer/VideoClient camera, L1 `Rx(π)`/calibrated cloud, SportClient `1008`/`1003` with `allow_hardware_tx:=false` default interlock). |

---

## 2. Workspace Layout (15 Package/Doc Directories + Workspace Scripts)

```
go2_intelligent_tracking/
├── docs/                  # ARCHITECTURE_SPEC.md, DEPLOYMENT_AND_CALIBRATION_GUIDE.md
├── scripts/               # setup_env.sh, env.sh [sim|real|build], build.sh
├── go2_interfaces/        # Custom .msg (TargetState, TargetArray, GestureCommand, BehaviorState, SafetyStatus, SystemMetrics) & .srv
├── go2_description/       # Go2 EDU 12-DOF URDF/xacro, L1 LiDAR, IMU, 110° pitched front RGB camera, meshes, RViz
├── go2_driver/            # Real robot bridges: go2_sport_driver_node, go2_camera_driver_node, go2_sensor_driver_node
├── go2_simulation/        # Gazebo worlds (tracking_open, tracking_obstacles, tracking_dynamic), CHAMP sim adapters, actor/obstacle controllers, MuJoCo adapter
├── go2_perception/        # yolo_bytetrack_node (PyTorch CUDA / ONNX / mock) + HSV+Lab appearance ReID gallery
├── go2_fusion/            # lidar_scan_node (/lidar/points -> /scan + dynamic clusters) & camera_lidar_fusion_node (/perception/target)
├── go2_control/           # tracking_controller_node (/tracking/cmd_vel) & S-curve velocity_smoother_node (/control/cmd_vel)
├── go2_navigation/        # local_planner_node (v1_safety_zone | v2_dwa | v3_mppi_nav2) -> /planning/cmd_vel
├── go2_behavior/          # behavior_manager_node (Priority BT/FSM, Kalman occlusion prediction, ReID re-acquisition) -> /behavior/state
├── go2_safety/            # Independent 50 Hz safety_supervisor_node (200 ms cmd watchdog, scan hysteresis, /safety/estop) -> /cmd_vel
├── go2_interaction/       # gesture_node (MediaPipe Hands hold-decider) & interactive_cli
├── go2_dashboard/         # dashboard_bridge_node + FastAPI/WebSocket/React live telemetry & video/map console
├── go2_bringup/           # Master launches (tracking_sim, stage3_tracking_only, tracking_real) & tracking_system.yaml
└── go2_tests/             # Unit tests (run_all_unit_tests.sh) & headless Gazebo E2E benchmarks (run_e2e_benchmarks.sh)
```

---

## 3. Quickstart Commands (WSL2 `Ubuntu-22.04`)

All ROS 2 / Gazebo / CUDA commands run inside `Ubuntu-22.04` (build artifacts reside on native ext4 at `~/go2_tracking_ws_build`). `setup_env.sh` and `build.sh` auto-reexec into `Ubuntu-22.04` when invoked from Ubuntu 24.04.

### 3.1 Environment Setup & Build
```bash
# 1. One-time Python/CUDA venv (~/go2_tracking_venv) + YOLOv8n assets (~/go2_tracking_assets)
bash go2_intelligent_tracking/scripts/setup_env.sh

# 2. Build all 14 ROS 2 packages into ~/go2_tracking_ws_build/{build,install}
bash go2_intelligent_tracking/scripts/build.sh
```

### 3.2 Simulation Launches
```bash
# Inside Ubuntu-22.04 (or via: wsl.exe -d Ubuntu-22.04 -e /bin/bash -lc "..." </dev/null)
source go2_intelligent_tracking/scripts/env.sh sim

# Full V2.0 stack in Gazebo (quadruped CHAMP physics, v2_dwa, PyTorch CUDA, dashboard on :8080)
ros2 launch go2_bringup tracking_sim.launch.py \
  world:=tracking_open headless:=true sim_mode:=quadruped \
  trajectory:=straight planner_mode:=v2_dwa perception_backend:=pytorch

# Fast dynamic/occlusion test with RViz + GUI (v3_mppi_nav2 also supported)
ros2 launch go2_bringup tracking_sim.launch.py \
  world:=tracking_dynamic headless:=false sim_mode:=quadruped \
  trajectory:=multi_target_cross planner_mode:=v2_dwa enable_rviz:=true auto_lock_on_start:=true

# Stage 3 tracking-only baseline (direct /tracking/cmd_vel -> velocity_smoother_node, no go2_navigation)
ros2 launch go2_bringup stage3_tracking_only.launch.py \
  world:=tracking_open headless:=true sim_mode:=quadruped trajectory:=straight
```

### 3.3 Real-Robot Launch (Safety-Interlocked Default)
```bash
source go2_intelligent_tracking/scripts/env.sh real

# Safe dry-run / read-only telemetry mode (default: allow_hardware_tx:=false)
ros2 launch go2_bringup tracking_real.launch.py \
  net_iface:=eth0 allow_hardware_tx:=false dry_run:=false

# Physical motion unlocked ONLY after pre-flight safety verification (see docs/DEPLOYMENT_AND_CALIBRATION_GUIDE.md)
ros2 launch go2_bringup tracking_real.launch.py \
  net_iface:=eth0 allow_hardware_tx:=true planner_mode:=v2_dwa
```

### 3.4 Automated Verification & Benchmarks
```bash
# Build + run all workspace unit/integration tests (asserts 0 failures, 0 errors, 0 skipped)
bash go2_intelligent_tracking/go2_tests/scripts/run_all_unit_tests.sh

# Run headless Gazebo E2E benchmark suite (scenarios: 1a, 1b, 2, 3, 4, 5, 6_7, 8a, 8b, or all)
bash go2_intelligent_tracking/go2_tests/scripts/run_e2e_benchmarks.sh --scenario all
```

### 3.5 Human Fall Detection and Go2 Speaker

With the project's Ultralytics environment active, download the pretrained pose weights once:

```bash
mkdir -p ~/go2_tracking_assets
(cd ~/go2_tracking_assets && python -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt')")
```

Add `enable_fall_detection:=true` to `tracking_sim.launch.py` or `tracking_real.launch.py`.
Use `perception_device:=cpu` for a CPU-only host and `fall_model_path:=/path/to/weights.pt`
for an alternate local pose checkpoint. The pose node defaults to a 640-pixel inference size.
Set `fall_imgsz` to a multiple of 32 to tune CPU load and distant-person detection.
The node publishes `/perception/fall_alert` and the
dashboard records a warning after a tracked person drops quickly from upright and remains
horizontal for about 0.65 seconds. If the person is already horizontal on the first valid
observation, the node also alerts after 3 seconds of horizontal posture with little shoulder
or hip movement. Both rules need multiple valid frames and tolerate gaps of up to 0.85 seconds.
A new tracking ID can inherit the previous state when the position and pose overlap and the
match is unambiguous. Longer gaps or a conflicting pose restart confirmation. Overlapping tracks
with nearly identical shoulder and hip locations share a single horn request. The same alert
and horn serve both cases, and standing back up rearms detection. Someone lying down to rest
can also trigger the second rule. Camera motion, occlusion, and falls toward the camera can
affect detection. Validate with footage
from the mounted camera before choosing detection thresholds for deployment.

For the Go2 EDU speaker, import [fall_horn.wav](go2_driver/assets/fall_horn.wav) into the
robot's audio library using the Unitree Go audio player. Select its non-looping playback mode.
Use the recording's AudioHub `unique_id` for `fall_horn_audio_id`. To find it over the
robot's DDS network, echo `/api/audiohub/response` with type `unitree_api/msg/Response`
in one terminal, then query the recording list from another terminal:

```bash
ros2 topic pub --once /api/audiohub/request unitree_api/msg/Request \
  "{header: {identity: {id: 1, api_id: 1001}}, parameter: '{}'}"
```

```bash
source scripts/env.sh real
ros2 launch go2_bringup tracking_real.launch.py \
  net_iface:=eth0 enable_fall_detection:=true fall_horn_audio_id:=RECORDING_UUID
```

A configured recording enables physical playback separately from the motion interlock.
Without a recording ID, fall detection still posts its alert. With `dry_run:=true`,
real bringup logs the horn trigger without sending a request to the robot. On real
hardware the horn node logs AudioHub acknowledgements, rejections, and timeouts.

---

## 4. Safety Invariants & Defaults

- **Hardware TX Interlock**: `go2_sport_driver_node` enforces `allow_hardware_tx:=false` by default and strictly refuses `/lowcmd` actuation (high-level `SportClient` `Move 1008` / `StopMove 1003` only).
- **Single `/cmd_vel` Authority**: Only `go2_safety/safety_supervisor_node` (`50 Hz` `STEADY_TIME` clock) publishes `/cmd_vel`, enforcing a **`200 ms` command watchdog**, **`500 ms` `/scan` freshness watchdog**, directional hysteresis cones (`stop=0.46 m`, `slow=0.90 m`, `omni=0.28 m`), and `/safety/estop` (`go2_interfaces/srv/SafetyEstop`).
- **Physical Velocity Envelope**: Real-robot launch (`tracking_real.launch.py`) overrides limits conservatively to `vx ∈ [-0.20, 0.30] m/s`, `|vy| ≤ 0.15 m/s`, `|wz| ≤ 0.50 rad/s`.

---

## 5. Documentation & Verification Results

- **Architecture & Interface Contract**: [ARCHITECTURE_SPEC.md](docs/ARCHITECTURE_SPEC.md)
- **WSL2 Simulation, Real-Robot Deployment, Calibration & Tuning**: [DEPLOYMENT_AND_CALIBRATION_GUIDE.md](docs/DEPLOYMENT_AND_CALIBRATION_GUIDE.md)
- **Quantitative Benchmark Report**: [benchmark_report.md](go2_tests/results/benchmark_report.md) / `go2_tests/results/benchmark_report.json`
- **VMware CPU and CHAMP Reproduction**: [V2_TRACKING_BASELINE_2026-12-08.md](docs/V2_TRACKING_BASELINE_2026-12-08.md)

### Summary of Final Verified Metrics (`2026-12-08`)
- **Workspace Build & Unit Tests (`run_all_unit_tests.sh`)**: `14/14` ROS 2 packages built cleanly (`12.8 s`); `136/136` `colcon test` checks passed (`129` unique unit tests across `12` tested packages + workspace contracts, `0` failures / `0` errors / `0` skipped).
- **Standalone GPU Visual Perception (`1280x720`, RTX 4060 Laptop)**: `50.81 FPS` (PyTorch `yolov8n.pt` + ByteTrack + ReID) and `54.29 FPS` (ONNX `yolov8n.onnx`).
- **Full-Stack Headless Gazebo E2E (`run_e2e_benchmarks.sh --scenario all`)**: **5/10 scenarios passed** (`~48 Hz` control rate, `30–50 ms` perception-to-control latency):
  - **Passed**: `1a_straight_tracking` (`disp=4.66 m`, `derr=0.115 m`, `0` coll), `2_curve_tracking` (`tracked=99.9%`, `derr=0.126 m`, `0` coll), `7_fault_injection_safety` (`200 ms` cmd watchdog, `500 ms` scan watchdog, `/safety/estop` verified), `8a_nav2_mppi_smoke` (`disp=3.17 m`, `tracked=99.8%`, `0` coll, sole `/cmd_vel` authority), `8b_real_hardware_dry_run` (`allow_hardware_tx=False`, `tx_blocked=True`).
  - **Known Residual Caveats**: `5_dynamic_multi_target_reid` achieved `0` collisions, `0.105 m` min clearance, `0` distractor switches, and `0.221 m` target error, missing only `tracked_ratio >= 0.80` (`78.4%`); `3_static_obstacle_avoidance` regressed after final DWA edits (`19` coll, `-0.012 m` min clr, `tracked=38.4%`); `1b` (`stop_odom=0.145 m/s` vs `0.140` CHAMP sway threshold), `4` (`final_cmd.wz=0.0215` vs `0.02` slew tail), and `6` (`START_RESUME` gesture cooldown timing under full-stack load) missed borderline tolerances. Physical Go2 EDU floor trials remain pending on-hardware verification (`allow_hardware_tx:=true`).
